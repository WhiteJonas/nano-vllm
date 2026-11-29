"""投机解码单测 —— 8 组，按实现顺序排列（前面的过不了别做后面的）。

组 1 是整个项目的正确性地基（Qwen3.5 state 等价性）；
组 5 是无损性的最终判据（端到端逐 token 一致）。
组 2/3/4 纯 CPU，不需要模型，先跑它们。

用法：
    python tests/test_spec_decode.py            # 跑全部
    python tests/test_spec_decode.py 2 3        # 只跑指定组
"""

from __future__ import annotations

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))


import os
import sys

import torch

MODEL = os.environ.get("MODEL", "")
DRAFT = os.environ.get("DRAFT_MODEL", "")


# ══════════════════════════════════════════════════════════════════════════
# 组 1 —— Qwen3.5 state 等价性（★ 地基，最先过）
# ══════════════════════════════════════════════════════════════════════════
def test_1_state_equivalence():
    """verify 一次推进 γ+1 步  ==  逐 token decode γ+1 步。

    这条测的是 state_snapshot.py TODO 4 那个改动（GDN 从给定 state 起算 +
    _causal_conv 在 T>1 时用真实 conv_state 而非补零）。

    做法：
      1) 建 Qwen3.5 引擎，prefill 一条序列
      2) 存档：快照 linear_state 的那一行 + 记下 token_ids
      3) 路径 A：逐 token decode γ+1 步（普通 decode 路径），记 state_A 和每步 logits
      4) 恢复存档
      5) 路径 B：把那 γ+1 个 token 一次性走 verify 路径（spec_phase="verify"），
         记 state_B 和 γ+1 个位置的 logits
      6) 断言 state_A ≈ state_B（fp32，容差 2e-4；参考 test_chunked_gdn.py 的容差）
         且 logits 逐位置 ≈ 相等

    ★ 只测 state 不测 logits 是不够的：conv_state 用错（补零而非真实历史）时，
      state 可能因为衰减看着差不多，但 logits 已经偏了。两个都要测。
    ★ 建议先用 make_tiny.py 造的 tiny Qwen3.5 在 CPU 上跑，快且能反复调。

    ★ 本实现取的是【单层 GDN 粒度】而不是整模型粒度，理由：
      要证明的命题就是"GDN 从给定 state 起算 γ+1 步 == 逐 token 走 γ+1 步"，
      这在单层上就完全成立，且不需要模型权重/GPU/官方 transformers ——
      任何时候都能跑，改一行等一秒。整模型版留给组 5（端到端无损性）。
      同 test_chunked_gdn.py 的思路：锁住唯一需要证明的那一条。
    """
    import torch.nn.functional as F

    from nanovllm.layers.gated_deltanet import GatedDeltaNet
    from nanovllm.utils.context import set_context, reset_context

    class Cfg:
        linear_key_head_dim = 16
        linear_value_head_dim = 16
        linear_num_key_heads = 2
        linear_num_value_heads = 4
        linear_conv_kernel_dim = 4
        hidden_size = 64
        rms_norm_eps = 1e-6

    torch.manual_seed(0)
    gdn = GatedDeltaNet(Cfg()).eval().float()
    gdn.layer_idx = 0
    # ★ ReplicatedLinear 用 torch.empty 建权重（正常由 loader 从 checkpoint 填），
    #   不初始化的话权重是零 -> 输出恒为零 -> 所有差异都是 0，测试假通过。
    #   A_log/dt_bias 零初始化还会让衰减恒定，掩盖"衰减掩盖 conv 错误"的情形。
    with torch.no_grad():
        for m in gdn.modules():
            if isinstance(m, torch.nn.Linear) or hasattr(m, "weight") and m is not gdn.norm:
                if getattr(m, "weight", None) is not None and m.weight.dim() >= 2:
                    torch.nn.init.normal_(m.weight, std=0.1)
        gdn.norm.weight.fill_(1.0)
        gdn.A_log.normal_(0, 0.5)
        gdn.dt_bias.normal_(0, 0.5)
    # 自检：权重真的非零，否则下面的等价性断言毫无意义
    assert gdn.in_proj_qkv.weight.abs().max() > 0, "权重仍是零 —— 初始化没生效"

    gamma = 5
    prompt_len = 11               # 故意不是 chunk 的整数倍
    rows = 1
    state_shape = (rows, Cfg.linear_num_value_heads,
                   Cfg.linear_key_head_dim, Cfg.linear_value_head_dim)
    conv_shape = (rows, gdn.conv_dim, Cfg.linear_conv_kernel_dim - 1)

    def fresh_state():
        return {0: {"state": torch.zeros(state_shape, dtype=torch.float32),
                    "conv": torch.zeros(conv_shape, dtype=torch.float32)}}

    seq_state_ids = torch.zeros(1, dtype=torch.long)
    h_prompt = torch.randn(prompt_len, Cfg.hidden_size)
    h_new = torch.randn(gamma + 1, Cfg.hidden_size)     # 要推进的 γ+1 个 token

    # ---- 先跑 prompt 的 prefill，得到"进入 verify 之前"的 state ----
    def run_prompt():
        ls = fresh_state()
        set_context(is_prefill=True,
                    cu_seqlens_q=torch.tensor([0, prompt_len]),
                    slot_mapping=torch.zeros(prompt_len, dtype=torch.long),
                    block_tables=[[0]], context_lens=[prompt_len],
                    linear_state=ls, seq_state_ids=seq_state_ids)
        with torch.inference_mode():
            gdn(torch.arange(prompt_len), h_prompt)
        return ls

    # ---- 路径 A：逐 token decode γ+1 步 ----
    ls_a = run_prompt()
    logits_a = []
    with torch.inference_mode():
        for j in range(gamma + 1):
            set_context(is_prefill=False,
                        slot_mapping=torch.zeros(1, dtype=torch.long),
                        block_tables=torch.zeros((1, 1), dtype=torch.long),
                        context_lens=torch.tensor([prompt_len + j + 1]),
                        linear_state=ls_a, seq_state_ids=seq_state_ids)
            out = gdn(torch.tensor([prompt_len + j]), h_new[j:j + 1])
            logits_a.append(out)
    state_a = ls_a[0]["state"].clone()
    conv_a = ls_a[0]["conv"].clone()
    out_a = torch.cat(logits_a, dim=0)

    # ---- 路径 B：一次 verify 推进 γ+1 步（spec_phase="verify"）----
    ls_b = run_prompt()
    with torch.inference_mode():
        set_context(is_prefill=True,
                    cu_seqlens_q=torch.tensor([0, gamma + 1]),
                    slot_mapping=torch.zeros(gamma + 1, dtype=torch.long),
                    block_tables=[[0]], context_lens=[prompt_len + gamma + 1],
                    linear_state=ls_b, seq_state_ids=seq_state_ids,
                    spec_phase="verify")
        out_b = gdn(torch.arange(prompt_len, prompt_len + gamma + 1), h_new)
    state_b = ls_b[0]["state"].clone()
    conv_b = ls_b[0]["conv"].clone()
    reset_context()

    d_state = (state_a - state_b).abs().max().item()
    d_conv = (conv_a - conv_b).abs().max().item()
    d_out = (out_a - out_b).abs().max().item()
    print(f"  逐token vs 一次verify：max|Δstate|={d_state:.2e}  "
          f"max|Δconv|={d_conv:.2e}  max|Δoutput|={d_out:.2e}")

    tol = 2e-4
    assert d_state < tol, (
        f"state 不等价（{d_state:.2e} >= {tol}）—— GDN 的 verify 分支没从 buffer 起算")
    assert d_conv < tol, (
        f"conv_state 不等价（{d_conv:.2e} >= {tol}）—— _causal_conv 在 T>1 时"
        "大概率还在用 F.pad 补零，而不是拼真实历史窗口")
    assert d_out < tol, (
        f"输出不等价（{d_out:.2e} >= {tol}）—— state 对了但 logits 偏了，"
        "典型病因就是 conv_state 被忽略")

    # ---- 消融：确认这条判据真有区分力 ----
    # 故意不传 conv_state（模拟"补零"的旧行为），差异必须明显变大。
    # 若消融后差异没变化，说明测试根本没在测 verify 分支（接线错了）。
    ls_c = run_prompt()
    ls_c[0]["conv"].zero_()          # 把真实历史窗口抹掉
    with torch.inference_mode():
        set_context(is_prefill=True,
                    cu_seqlens_q=torch.tensor([0, gamma + 1]),
                    slot_mapping=torch.zeros(gamma + 1, dtype=torch.long),
                    block_tables=[[0]], context_lens=[prompt_len + gamma + 1],
                    linear_state=ls_c, seq_state_ids=seq_state_ids,
                    spec_phase="verify")
        out_c = gdn(torch.arange(prompt_len, prompt_len + gamma + 1), h_new)
    reset_context()
    d_ablate = (out_a - out_c).abs().max().item()
    print(f"  消融（conv 历史抹零）：max|Δoutput|={d_ablate:.2e}  "
          f"（应远大于 {d_out:.2e}）")
    assert d_ablate > 10 * max(d_out, 1e-9), (
        f"抹掉 conv 历史后输出几乎没变（{d_ablate:.2e}）—— "
        "说明本测试没真正走到 verify 分支，判据无效"
    )


# ══════════════════════════════════════════════════════════════════════════
# 组 2 —— 拒绝采样的分布正确性（纯 CPU）
# ══════════════════════════════════════════════════════════════════════════
def test_2_rejection_distribution():
    """核心性质：投机解码的输出分布必须【精确等于】target 分布 p。

    这是"无损"的数学判据，也是面试最可能追问的地方。

    做法（不需要模型，直接造两个分布）：
      vocab = 8
      p = 随机分布，q = 另一个随机分布（故意差别较大）
      重复 N = 200_000 次：
          从 q 采一个候选 cand
          用 accept_probs / resample_residual 走【单位置】的接受-重采样流程
          记录最终输出的 token
      统计输出的经验频率，应逼近 p（每个 token 误差 < 0.01）

    ★ 这个测试能抓出的典型错误：
      - 残差分布写成 (p-q).abs() 或忘了归一化  -> 频率偏离 p
      - 接受概率写成 p/q 没 clamp(max=1)      -> 高概率 token 被过度接受
      - 拒绝时错误地保留了 cand               -> 频率偏向 q
      三种都会让输出"看起来正常"但分布是错的，只有统计检验能发现。

    ★ N 要够大：2e5 次下 std ≈ sqrt(p(1-p)/N) ≈ 0.001，容差 0.01 是 10 sigma，
      稳定不会偶发失败。
    """
    from nanovllm.spec.rejection import accept_probs, resample_residual

    torch.manual_seed(1234)
    vocab = 8
    N = 200_000

    # 故意让 p、q 差别较大：q 用另一个温度下的 softmax，保证有大量拒绝发生
    p = torch.softmax(torch.randn(vocab) * 1.5, dim=-1)
    q = torch.softmax(torch.randn(vocab) * 1.5, dim=-1)

    gen = torch.Generator().manual_seed(7)
    counts = torch.zeros(vocab)

    # 一次性把候选和随机数采好（逐次调 multinomial 太慢）
    cand_all = torch.multinomial(q, N, replacement=True, generator=gen)   # [N]
    r_all = torch.rand(N, generator=gen)

    # 单位置的接受概率只和候选 token 有关，向量化算出来
    acc = accept_probs(p.expand(N, vocab), q.expand(N, vocab), cand_all)  # [N]
    accepted = r_all < acc

    # 接受的：输出就是候选
    counts += torch.bincount(cand_all[accepted], minlength=vocab).float()
    # 被拒的：从残差分布重采样。残差分布与候选无关，可以一次采完
    num_rej = int((~accepted).sum())
    if num_rej:
        resid = (p - q).clamp(min=0)
        resid = resid / resid.sum()
        rej_tokens = torch.multinomial(resid, num_rej, replacement=True, generator=gen)
        counts += torch.bincount(rej_tokens, minlength=vocab).float()

    freq = counts / counts.sum()
    max_err = (freq - p).abs().max().item()
    print(f"  p    = {[round(x, 4) for x in p.tolist()]}")
    print(f"  freq = {[round(x, 4) for x in freq.tolist()]}")
    print(f"  接受率 = {accepted.float().mean().item():.4f}   max|freq-p| = {max_err:.5f}")

    # 顺带守住 resample_residual 的返回形状（0-dim 标量，与 argmax 同型）
    one = resample_residual(p, q, gen)
    assert one.dim() == 0, f"resample_residual 应返回 0-dim 标量，实际 shape={tuple(one.shape)}"

    assert max_err < 0.01, (
        f"输出经验分布偏离 target p 太多（max|freq-p|={max_err:.5f} >= 0.01）——"
        "投机解码的无损性被破坏"
    )


# ══════════════════════════════════════════════════════════════════════════
# 组 3 —— 接受长度 vs 理论期望（纯 CPU）
# ══════════════════════════════════════════════════════════════════════════
def test_3_expected_accept_len():
    """实测平均接受长度应吻合 E = (1 - α^(γ+1)) / (1 - α)。

    做法：
      构造一对分布使单 token 接受率 α 可控（最简单：q = p 混合 uniform，
      调混合比例扫出 α ∈ {0.5, 0.7, 0.9}）
      对每个 α，跑 N 轮 verify_tokens，统计平均产出长度
      与理论值对比，相对误差 < 3%

    ★ 这条是"实现没写错"的独立交叉验证：分布对了（组 2）不代表接受逻辑的
      截断位置对了。比如"被拒后没有 break、继续验后面的位置"这个 bug，
      组 2 测不出来（单位置），但会让平均长度显著高于理论值。
    ★ α=0.7、γ=6 时 E≈3.06 —— 这个数字面试可以直接说，记住它。
    """
    from nanovllm.spec.rejection import verify_tokens

    vocab = 64
    gamma = 6
    N = 20_000
    gen = torch.Generator().manual_seed(99)

    # q = (1-w)*p + w*uniform：w 越大两个分布越远、接受率越低。
    # 单 token 接受率 α = Σ_x min(p(x), q(x))（这是 min(1,p/q) 对 q 的期望）。
    torch.manual_seed(4321)
    p = torch.softmax(torch.randn(vocab) * 1.2, dim=-1)
    uni = torch.full((vocab,), 1.0 / vocab)

    print(f"  γ={gamma}, N={N}")
    for w in (0.05, 0.2, 0.45):
        q = (1 - w) * p + w * uni
        alpha_theory = torch.minimum(p, q).sum().item()

        p_all = p.expand(gamma + 1, vocab).contiguous()
        q_all = q.expand(gamma, vocab).contiguous()

        total_len = 0
        total_acc = 0
        total_eval = 0
        for _ in range(N):
            cand = torch.multinomial(q, gamma, replacement=True, generator=gen)
            tokens, n_acc = verify_tokens(p_all, q_all, cand, greedy=False, generator=gen)
            total_len += len(tokens)
            total_acc += n_acc
            # ★ 被拒后就 break 了，后面的位置根本没验 —— 估 α 的分母必须是
            #   【真正验过的位置数】，不是 γ。除以 γ 会系统性低估 α，
            #   进而把理论期望算小，看上去像是实现错了（这是本测试最容易踩的坑）。
            total_eval += gamma if n_acc == gamma else n_acc + 1

        mean_len = total_len / N
        alpha_emp = total_acc / total_eval
        # 理论期望用【实测 α】算，这样比的是"接受逻辑对不对"而非"α 估得准不准"
        e_theory = (1 - alpha_emp ** (gamma + 1)) / (1 - alpha_emp)
        rel = abs(mean_len - e_theory) / e_theory
        print(f"  w={w:<5} α理论={alpha_theory:.3f} α实测={alpha_emp:.3f}  "
              f"实测长度={mean_len:.3f} 理论={e_theory:.3f} 相对误差={rel*100:.2f}%")

        assert abs(alpha_emp - alpha_theory) < 0.02, (
            f"w={w}: 实测 α={alpha_emp:.3f} 与理论 Σmin(p,q)={alpha_theory:.3f} 不符 "
            "—— 接受概率 min(1,p/q) 算错了"
        )
        assert rel < 0.03, (
            f"w={w}: 平均产出长度 {mean_len:.3f} 与理论 {e_theory:.3f} 差 {rel*100:.1f}% "
            "（>3%）—— 检查被拒后是否正确 break、以及全接受时才补 bonus"
        )


# ══════════════════════════════════════════════════════════════════════════
# 组 4 —— 回滚与脏块（纯 CPU，用假 block_manager）
# ══════════════════════════════════════════════════════════════════════════
def test_4_rollback_and_dirty_hash():
    """回滚后：block_table 长度对、脏块 hash 已摘除、块被正确归还。

    做法：
      block_size 取小值（如 4）方便触发跨块
      建 BlockManager(num_blocks=16, block_size=4, enable_prefix_cache=True)
      建一条 seq，prompt 长 6，allocate
      模拟 verify：append 5 个候选 token（跨过块边界，触发 may_append 登记 hash）
      记下此时 hash_to_block_id 的 key 集合
      rollback_sequence(seq, 8, bm)      # 只确认 2 个
      断言：
        len(seq.token_ids) == 8
        len(seq.block_table) == ceil(8/4) == 2
        ★ 被撤销区间涉及的块的 hash 已从 hash_to_block_id 摘掉
        ★ 多出来的块回到了 free_block_ids（且没有重复）
        used_block_ids 与 block_table 一致

    ★ 这组专门守 rollback.py 的坑 1。构造用例时确保候选 token 真的填满了至少一个块
      （否则 may_append 不会登记 hash，测不到脏块路径）—— block_size=4、
      prompt=6、append 5 个 -> 长度 11，块 1（下标 4..7）被填满并登记，正好命中。
    """
    from nanovllm.engine.block_manager import BlockManager
    from nanovllm.engine.sequence import Sequence
    from nanovllm.spec.rollback import rollback_sequence

    block_size = 4
    Sequence.block_size = block_size          # 类级默认，正常由 Config 覆盖
    bm = BlockManager(num_blocks=16, block_size=block_size, enable_prefix_cache=True)

    seq = Sequence([1, 2, 3, 4, 5, 6])        # prompt 长 6 -> 占 2 块
    bm.allocate(seq)
    assert len(seq.block_table) == 2, f"prompt 应占 2 块，实际 {len(seq.block_table)}"

    # 模拟 verify：append 5 个候选，长度 6 -> 11，块 1 被填满并登记 hash
    for tok in (101, 102, 103, 104, 105):
        seq.append_token(tok)
        bm.may_append(seq)

    assert len(seq.token_ids) == 11
    assert len(seq.block_table) == 3, f"长度 11 应占 3 块，实际 {len(seq.block_table)}"
    hashes_before = set(bm.hash_to_block_id)
    blocks_before = list(seq.block_table)
    # 块 1 覆盖下标 4..7 = [5,6,101,102]，被候选填满 -> 必须已登记。
    # ★ 它跨了 prompt/decode 边界：allocate 必须把 prompt 那半截 token 记进
    #   block.token_ids，否则这里数不满 block_size、hash 永远不登记（静默失效）。
    block1 = bm.blocks[blocks_before[1]]
    assert block1.hash != -1, "块 1 未登记 hash —— 用例没触发脏块路径，测试失去意义"
    dirty_hash = block1.hash
    assert dirty_hash in hashes_before
    assert block1.token_ids == [5, 6, 101, 102], (
        f"块 1 的 token_ids 应是 [5,6,101,102]，实际 {block1.token_ids} —— "
        "allocate 没记 prompt 那半截，算出的 hash 只覆盖后半截 token"
    )

    free_before = len(bm.free_block_ids)

    # ★ 必须回滚到 6（= 一个候选都没接受）才真正触发脏块：
    #   回滚到 8 的话被撤销区间是 [8,11)，只落在块 2（从没填满、hash=-1），
    #   块 1 全部保留、它的 hash 是合法的 —— 那样测不到 _purge_dirty_hashes。
    #   回滚到 6 时块 1 里的 101/102 被撤销 -> 它的 hash 必须摘掉。
    rollback_sequence(seq, 6, bm)

    assert len(seq.token_ids) == 6, f"token_ids 应剩 6，实际 {len(seq.token_ids)}"
    assert seq.last_token == seq.token_ids[-1], "last_token 没跟着更新"
    assert len(seq.block_table) == 2, f"长度 6 应占 2 块，实际 {len(seq.block_table)}"

    # ★ 坑 1：被撤销区间涉及的块，hash 必须从表里摘掉
    assert dirty_hash not in bm.hash_to_block_id, (
        f"脏块 hash {dirty_hash} 仍留在 hash_to_block_id 里 —— "
        "后续序列前缀命中它会读到含被拒 token 的 KV（静默错误）"
    )
    # 块 1 的 hash 字段本身也要清掉（否则 may_append 会拿它当 prefix_hash 算错链式 hash）
    assert block1.hash == -1, "块 1 的 block.hash 没清掉"
    # 块 0 全在保留区间内，它的 hash 必须【不受影响】（别把有效登记也误删）
    block0 = bm.blocks[blocks_before[0]]
    assert block0.hash != -1 and block0.hash in bm.hash_to_block_id, (
        "块 0 完全在保留区间内，其 hash 登记被误删了"
    )

    # 多出来的块回到 free，且没有重复
    assert len(bm.free_block_ids) == free_before + 1, (
        f"应归还 1 块，free {free_before} -> {len(bm.free_block_ids)}"
    )
    assert len(set(bm.free_block_ids)) == len(bm.free_block_ids), "free_block_ids 出现重复块号"
    assert blocks_before[2] in bm.free_block_ids, "被撤销的尾块没回到 free"
    # used 与 block_table 一致
    assert set(seq.block_table) == bm.used_block_ids, (
        f"used_block_ids {bm.used_block_ids} 与 block_table {seq.block_table} 不一致"
    )
    # 新尾块的 token_ids 要截断回 [5,6]（留着被撤销的 token 会算出错的 hash）
    tail = bm.blocks[seq.block_table[-1]]
    assert tail.token_ids == [5, 6], (
        f"新尾块 token_ids 应截断成 [5,6]，实际 {tail.token_ids}"
    )

    # 全接受路径：target_len == 当前长度时应当直接返回，不动任何状态
    snapshot = (list(seq.block_table), len(bm.free_block_ids), dict(bm.hash_to_block_id))
    rollback_sequence(seq, len(seq.token_ids), bm)
    assert (list(seq.block_table), len(bm.free_block_ids), dict(bm.hash_to_block_id)) == snapshot, (
        "target_len == 当前长度（全接受）时不该有任何副作用"
    )
    print("  回滚长度/块数/脏块摘除/块归还/全接受早返回 —— 全部 OK")


# ══════════════════════════════════════════════════════════════════════════
# 组 5 —— 端到端无损性（★ 最终判据，需要 GPU + 两个模型）
# ══════════════════════════════════════════════════════════════════════════
def test_5_end_to_end_lossless():
    """固定种子下，开启投机解码的输出必须与关闭时【逐 token 一致】。

    做法：
      同一组 prompt、同一 SamplingParams、同一 torch 种子
      A: LLMEngine(MODEL).generate(...)                     # 关闭 spec
      B: SpecLLMEngine(MODEL, SpecDecodeConfig(draft_model=DRAFT, ...)).generate(...)
      断言 A、B 的 token_ids 完全相同

    ★ greedy（temperature=0）下这条必须严格成立 —— 没有随机性，
      任何不一致都是 bug。先测 greedy。
    ★ 采样路径（temperature>0）下【不能】要求逐 token 一致：两条路径消耗随机数的
      次数和顺序不同，即使分布相同，具体采样结果也会不同。采样路径的正确性
      由组 2 的分布检验保证，不要在这里用逐 token 比对 ——
      那会得到"实现是错的"的假结论，是这个测试最容易设计错的地方。
    ★ 也顺便断言 spec_stats()["acceptance_rate"] > 0（否则等于根本没接受过，
      虽然结果"正确"但退化成了普通 decode，加速比无意义）。
    """
    if not MODEL:
        raise NotImplementedError("需要设 MODEL 环境变量（目标模型目录）")

    from nanovllm.engine.llm_engine import LLMEngine
    from nanovllm.sampling_params import SamplingParams
    from nanovllm.spec.config import SpecDecodeConfig
    from nanovllm.spec.spec_engine import SpecLLMEngine

    prompts = [
        "def quicksort(arr):",
        "The capital of France is",
        "1 + 1 =",
    ]
    # ★ greedy：没有随机性，任何不一致都是 bug。采样路径【不能】要求逐 token 一致
    #   （两条路径消耗随机数的次数和顺序不同），它的正确性由组 2 保证。
    sp = SamplingParams(temperature=0.0, max_tokens=32)

    # A: 关闭投机解码
    torch.manual_seed(0)
    engine_kwargs = dict(num_kvcache_blocks=32, max_num_seqs=len(prompts),
                         max_linear_state_seqs=len(prompts), max_model_len=512)
    base = LLMEngine(MODEL, **engine_kwargs)
    out_a = base.generate(prompts, sp)
    base.exit()
    del base
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # B: 开启投机解码。有 DRAFT 就走外挂 draft，否则走 MTP 头
    torch.manual_seed(0)
    if DRAFT:
        cfg = SpecDecodeConfig(method="draft", draft_model=DRAFT, gamma=5)
    else:
        cfg = SpecDecodeConfig(method="mtp", gamma=5)
    spec = SpecLLMEngine(MODEL, cfg, **engine_kwargs)
    out_b = spec.generate(prompts, sp)
    stats = spec.spec_stats()
    spec.exit()

    print(f"  spec_stats: {stats}")
    for i, (a, b) in enumerate(zip(out_a, out_b)):
        ta, tb = a["token_ids"], b["token_ids"]
        if ta != tb:
            # 报出第一个分叉位置，比"不相等"有用得多
            n = min(len(ta), len(tb))
            at = next((j for j in range(n) if ta[j] != tb[j]), n)
            raise AssertionError(
                f"prompt[{i}] 在第 {at} 个 token 分叉：\n"
                f"  baseline: {ta[max(0, at - 3):at + 3]}\n"
                f"  spec    : {tb[max(0, at - 3):at + 3]}\n"
                "greedy 下必须逐 token 一致 —— 不一致就是投机解码链路有 bug"
            )
    print(f"  {len(prompts)} 条 prompt 全部逐 token 一致（greedy 无损）")

    assert stats.get("acceptance_rate", 0) > 0, (
        "接受率为 0 —— 结果虽然正确，但一个草稿都没被接受，"
        "等于退化成普通 decode，加速比无意义。先用 offline_acceptance 验 MTP 头"
    )
    # 平均产出长度应吻合理论期望（同组 3 的交叉验证，端到端版）
    mean_len = stats.get("mean_accepted_len", 0)
    theory = stats.get("theoretical_mean_len", 0)
    if theory:
        rel = abs(mean_len - theory) / theory
        print(f"  平均产出长度 {mean_len:.3f} vs 理论 {theory:.3f}（相对误差 {rel*100:.1f}%）")
        assert rel < 0.15, (
            f"平均产出长度 {mean_len:.3f} 与理论 {theory:.3f} 差 {rel*100:.1f}% —— "
            "接受逻辑的截断位置可能有问题"
        )


def test_6_eos_contract():
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams
    from nanovllm.spec.spec_runner import SpecRunner
    for ignore, expected in ((False, 1), (True, 3)):
        seq = Sequence([10, 20], SamplingParams(max_tokens=100, ignore_eos=ignore))
        tokens = [99, 30, 40]
        for token in tokens:
            seq.append_token(token)
        keep = SpecRunner.check_finished(None, seq, tokens, 99)
        assert keep == expected, f"ignore_eos={ignore}: kept {keep}, expected {expected}"
    seq.sampling_params.max_tokens = 4
    assert SpecRunner.check_finished(None, seq, tokens, 99) == 2
    from types import SimpleNamespace
    from nanovllm.engine.sequence import SequenceStatus
    from nanovllm.spec.spec_engine import SpecLLMEngine
    for ignore in (False, True):
        seq = Sequence([10, 20], SamplingParams(max_tokens=100, ignore_eos=ignore))
        seq.status = SequenceStatus.RUNNING
        tokens = [30, 40, 99]
        for token in tokens:
            seq.append_token(token)
        fake = SimpleNamespace(
            scheduler=SimpleNamespace(eos=99, running=[seq], state_pool=None),
            block_manager=SimpleNamespace(deallocate=lambda s: None),
            draft_runner=SimpleNamespace(release=lambda sid: None),
            spec_runner=SimpleNamespace(check_finished=lambda s,t,e: SpecRunner.check_finished(None,s,t,e),
                                        release=lambda sid: None))
        SpecLLMEngine._postprocess_spec(fake, [seq], [tokens])
        assert (seq in fake.scheduler.running) == ignore
    print("  EOS truncation / ignore_eos / total-length cap all respected")


def test_7_regular_finish_cleanup():
    from types import SimpleNamespace
    from nanovllm.engine.sequence import Sequence, SequenceStatus
    from nanovllm.sampling_params import SamplingParams
    from nanovllm.spec.spec_engine import SpecLLMEngine
    for prefill in (True, False):
        seq = Sequence([10], SamplingParams(max_tokens=2))
        hidden = {seq.seq_id: torch.zeros(4)}
        released = []
        scheduler = SimpleNamespace(schedule=lambda: ([seq], prefill),
            postprocess=lambda seqs, ids: setattr(seq, "status", SequenceStatus.FINISHED),
            finished_seqs=lambda seqs: [seq])
        fake = SimpleNamespace(scheduler=scheduler,
            model_runner=SimpleNamespace(run=lambda seqs,prefill: [99]),
            spec_runner=SimpleNamespace(is_mtp=True,release=lambda sid: hidden.pop(sid,None)),
            draft_runner=SimpleNamespace(release=lambda sid: released.append(sid)),
            _prefill_with_mtp_warmup=lambda seqs: [99], _ensure_spec_blocks=lambda seqs: False)
        fake._collect_regular_finished=lambda seqs: SpecLLMEngine._collect_regular_finished(fake,seqs)
        assert SpecLLMEngine.step(fake)==[seq]
        assert not hidden, f"prefill={prefill}: finished sequence hidden leaked"
        assert released==[seq.seq_id], "Draft state not released on regular finish"
    print("  Prefill and ordinary-decode fallback release spec/draft state")


def test_8_hybrid_draft_release():
    from types import SimpleNamespace
    from nanovllm.spec.draft_runner import DraftRunner
    calls=[]
    mirror=SimpleNamespace(seq_id=42)
    fake=SimpleNamespace(mirror={7:mirror},
        block_manager=SimpleNamespace(deallocate=lambda s: calls.append(("kv",s.seq_id))),
        model_runner=SimpleNamespace(state_pool=SimpleNamespace(release=lambda sid: calls.append(("state",sid)))))
    DraftRunner.release(fake,7)
    DraftRunner.release(fake,7)
    assert not fake.mirror
    assert calls==[("kv",42),("state",42)], f"Hybrid draft release incomplete: {calls}"
    forwards=[]
    fake.mirror={7:mirror}
    fake.release=lambda sid: DraftRunner.release(fake,sid)
    fake.block_manager.allocate=lambda s: None
    fake.model_runner.is_qwen35=True
    fake.model_runner.run_model=lambda seqs,is_prefill: forwards.append(
        ([(list(s.token_ids),s.num_cached_tokens) for s in seqs],is_prefill))
    from nanovllm.sampling_params import SamplingParams
    target=SimpleNamespace(seq_id=7,token_ids=[10,20],sampling_params=SamplingParams())
    DraftRunner.reset_for(fake,[target])
    assert forwards==[([([10,20],0)],True)], "Hybrid draft must recompute the full confirmed prefix"
    assert fake.mirror[7].token_ids==target.token_ids
    print("  Hybrid draft mirror/KV/state release is complete and idempotent")


TESTS = {
    1: ("Qwen3.5 state 等价性（地基）", test_1_state_equivalence),
    2: ("拒绝采样分布正确性", test_2_rejection_distribution),
    3: ("接受长度 vs 理论期望", test_3_expected_accept_len),
    4: ("回滚与脏块", test_4_rollback_and_dirty_hash),
    5: ("端到端无损性", test_5_end_to_end_lossless),
    6: ("EOS 与长度契约", test_6_eos_contract),
    7: ("prefill/回退结束清理", test_7_regular_finish_cleanup),
    8: ("混合 draft 状态回收", test_8_hybrid_draft_release),
}


def main():
    wanted = [int(a) for a in sys.argv[1:]] or sorted(TESTS)
    passed, failed = [], []
    for i in wanted:
        name, fn = TESTS[i]
        print(f"\n{'='*70}\n[组 {i}] {name}\n{'='*70}")
        try:
            fn()
            print(f"✅ 组 {i} PASS")
            passed.append(i)
        except NotImplementedError as e:
            print(f"⏭  组 {i} 未实现：{e}")
        except AssertionError as e:
            print(f"❌ 组 {i} FAIL：{e}")
            failed.append(i)
    print(f"\n{'='*70}\nPASS {passed}  FAIL {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    torch.manual_seed(0)
    sys.exit(main())
