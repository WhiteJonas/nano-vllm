"""Qwen3.5 线性注意力 state 的快照 / 恢复 —— 混合栈上做投机解码的核心难点。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
为什么分页 KV 能"截断"、线性 state 不能：

  全注意力层：每个 token 一份 K/V 躺在分页池里 -> 回退 n 个 token = 少读 n 个槽位
  线性注意力层：所有历史被压成一个点 S -> 【无法从 S_t 反推 S_{t-n}】

这正是 model_runner.py:133-136 关掉 Qwen3.5 前缀缓存的同一个原因。投机解码撞上的是
它的另一面：verify 会把 state 推进 γ+1 步，一旦部分被拒就必须退回去 —— 只能靠
"进去之前先拷一份"。

所以混合栈上的投机解码有一项全注意力模型没有的固有开销。这个开销必须被量出来
（bench_spec_decode.py --sweep snapshot），因为它会吃掉一部分收益。面试问到
"投机解码在 Mamba/线性注意力混合模型上有什么不同"，答案就是这里。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

buffer 布局（来自 model_runner._linear_state_shapes，别自己重推）：
    linear_state[layer_idx]["state"] : [rows, num_v_heads, k_head_dim, v_head_dim]  fp32
    linear_state[layer_idx]["conv"]  : [rows, conv_dim, conv_kernel - 1]            模型 dtype
其中 rows 是 LinearStatePool 的行号维度，一条序列固定占一行（按 seq_id 绑定）。
"""

from __future__ import annotations

import torch

from nanovllm.utils.context import set_context

class LinearStateSnapshot:
    """一轮 verify 的 state 快照。只拷本 batch 涉及的行，不整池拷。

    ★ 为什么不能整池拷：每行每层约 37 MiB（config.py:32），36 个线性层。
      256 行整池就是 9.4 GiB —— 每轮 verify 拷一遍，收益全被拷贝带宽吃光。
      只拷本 batch 的行（通常几十行）才有意义。
    """

    def __init__(self, linear_state: dict, rows: torch.Tensor):
        """
        linear_state: model_runner.linear_state，dict[layer_idx -> {"state","conv"}]
        rows:         本 batch 各序列的行号（= ctx.seq_state_ids，[batch] long tensor）
        """
        self.linear_state = linear_state
        self.rows = rows
        self.saved: dict[int, dict[str, torch.Tensor]] = {}

    def save(self) -> None:
        """把 rows 指定的那些行从两个 buffer 里拷出来。

        TODO：
          for layer_idx, bufs in self.linear_state.items():
              self.saved[layer_idx] = {
                  "state": bufs["state"][self.rows].clone(),
                  "conv":  bufs["conv"][self.rows].clone(),
              }

        ★ 必须 .clone()：`buf[rows]` 是 advanced indexing，返回的已经是新张量（拷贝），
          但如果哪天改成切片/view 就会变成原 buffer 的视图，restore 时读到的是被
          verify 改过的值 —— 快照等于没做。显式 clone 把这个隐患钉死。
        ★ 别 .cpu()：GPU->CPU->GPU 往返会把这项开销放大一个量级。留在显存里。
        """

        for layer_idx, bufs in self.linear_state.items():
            self.saved[layer_idx] = {
                "state": bufs["state"][self.rows].clone(),
                "conv": bufs["conv"][self.rows].clone(),
            }

    def restore(self) -> None:
        """把快照写回 buffer（部分候选被拒时调）。

        TODO：
          for layer_idx, bufs in self.linear_state.items():
              s = self.saved[layer_idx]
              bufs["state"][self.rows] = s["state"]
              bufs["conv"][self.rows] = s["conv"]

        ★ 用 index_copy_ 或直接 index 赋值都行，但注意 rows 必须和 save 时【完全一致】
          （同样的序列、同样的顺序）。中间若有序列结束/被抢占导致行号变化，
          这个快照就作废了 —— spec_runner 里 verify 是同步的一步，不会发生，
          但如果将来改成异步就要重新审这条。
        """
        for layer_idx, bufs in self.linear_state.items():
            bufs["state"][self.rows] = self.saved[layer_idx]["state"]
            bufs["conv"][self.rows] = self.saved[layer_idx]["conv"]

    def nbytes(self) -> int:
        """本次快照占了多少字节（bench 报开销用）。"""
        total = 0
        for bufs in self.saved.values():
            for t in bufs.values():
                total += t.numel() * t.element_size()
        return total

def advance_state_after_reject(spec_runner, seqs, accepted_tokens: list[list[int]]) -> None:
    """恢复快照后，用【真正被确认的】token 重新把 state 推进一遍。

    为什么需要这一步：restore 把 state 退回到 verify 之前（= 上一轮结束时的位置），
    但本轮确实产出了 num_accepted+1 个真 token，state 必须包含它们，
    否则下一轮的 recurrent 递推起点是错的（静默算错，输出通顺但分布不对）。

    seqs:            本 batch 的序列
    accepted_tokens: 每条序列本轮最终确认的 token 列表（verify_tokens 的返回值）

    TODO：
      - 组一次"短 prefill"：query 就是各序列的 accepted_tokens
        （长度 1..γ+1，各序列不同 -> 变长，正好走 cu_seqlens_q 那条路）
      - 用 spec_phase="advance" 调 model.forward，让 GDN 从当前 state 起算（见下）
      - 全注意力层的 KV 在 verify 时已经写进分页池了，这一步会重复写同样的槽位 ——
        值完全相同（同样的 token、同样的 position），幂等，无害。
        ★ 但要确认 slot_mapping 算的是同一批槽位，否则会写脏别人的槽。

    ★ 可优化（先跑通再说，作为"后续优化思路"讲）：num_accepted == γ 时全部接受，
      state 正好是对的，整个 restore + advance 都可以跳过。接受率高的场景
      （代码补全）大部分轮次都命中这条快路径。
    """
    target = spec_runner.target
    block_size = target.config.block_size
    device = target.device

    input_ids: list[int] = []
    positions: list[int] = []
    slot_mapping: list[int] = []
    cu_seqlens_q = [0]
    context_lens: list[int] = []
    block_tables: list[list[int]] = []
    rows: list[int] = []

    for seq, toks in zip(seqs, accepted_tokens):
        if not toks:
            continue
        n = len(seq.token_ids)
        base_len = n - len(toks)

        # ★★ 要推进的窗口是 [base_len-1, n-1)，不是末尾的 len(toks) 个 —— 两头各差一格：
        #
        # 不变式：GDN 的 state / conv_state 覆盖【位置 0 .. len(token_ids)-2】。
        #   最后一个 token 是从 logits 采样出来的，从未经过 GDN（它由 postprocess 追加），
        #   所以 state 永远【滞后一个 token】。
        #
        # 本轮开始前 state 覆盖 0..base_len-2，结束时必须覆盖 0..new_n-2，
        # 所以要处理的是位置 base_len-1 .. new_n-2，共 (new_n-base_len) = n_acc+1 个。
        #
        #   start_pos = base_len - 1  <- 往前一格：上一轮那个"已确认但还没进 GDN"的 token
        #   end_pos   = n - 1         <- 往后去掉一格：本轮刚采样、还没进 GDN 的那个
        #
        # 与 verify 路径自洽：verify 处理位置 base_len-1 .. base_len+γ-1，
        # 全接受时 new_n-2 = base_len+γ-1，正好是同一段。
        #
        # ★ 写成"末尾 len(toks) 个"会整体右移一格：既漏掉 base_len-1、又
        #   把从未进过 GDN 的最后一个 token 喂了进去。alpha=0 时症状被掩盖
        #   （每轮只差一格、且随机权重下 state 影响小），alpha≈0.7 的真实权重上
        #   第 2 轮就炸到 state 偏差 2.86（实测）。
        start_pos, end_pos = base_len - 1, n - 1
        advance_ids = seq.token_ids[start_pos:end_pos]
        assert len(advance_ids) == len(toks), (
            f"要推进的窗口长 {len(advance_ids)}，应为 len(tokens)={len(toks)} —— "
            "advance 必须在 rollback+append 之后调用"
        )
        assert end_pos >= start_pos, f"窗口非法: [{start_pos}, {end_pos})"

        input_ids.extend(advance_ids)
        positions.extend(range(start_pos, end_pos))
        cu_seqlens_q.append(len(input_ids))
        # ★★ context_lens 必须是 end_pos（= n-1），不是 n！
        #
        # 全注意力层用 prefix_len = ctx_len - q_len 反推 query 的起始位置，
        # 再据此构造 causal mask：q_pos = arange(prefix_len, ctx_len)。
        # 本函数的 query 是 [start_pos, end_pos)，即【不含最后一个 token】——
        # 而 ctx_len = n 会让 q_pos 变成 [n-q_len, n) = [base_len-1, n-1)，
        # 比真实位置整体【右移一格】：mask 每行都多看到一个未来的 key。
        #
        # 后果：attention 层的输出错 -> 喂给后面 GDN 层的 hidden 错 -> 那层的 state 错。
        # 症状很有辨识度：layer 0/1/2 的 state 是对的（它们的输入只来自 GDN/embedding），
        # 而 layer 4 起开始错（它上面隔着 layer 3 这个全注意力层）。
        # 实测 fp32 下 state 偏差 8e-2，且输出与 baseline 逐 token 分叉。
        context_lens.append(end_pos)
        block_tables.append(seq.block_table)
        rows.append(target.state_pool.seq_to_row[seq.seq_id])

        # ★ 与 verify 时算的是同一批槽位（同 token、同 position）-> 幂等重写，无害。
        #   算错的话会写脏别人的槽，所以用和 model_runner.prepare_prefill 完全一样的式子。
        for i in range(start_pos, end_pos):
            slot_mapping.append(seq.block_table[i // block_size] * block_size + i % block_size)

    if not input_ids:
        return

    set_context(
        is_prefill=True,
        cu_seqlens_q=torch.tensor(cu_seqlens_q, device=device),
        slot_mapping=torch.tensor(slot_mapping, device=device),
        block_tables=block_tables,
        context_lens=context_lens,
        linear_state=target.linear_state,
        seq_state_ids=torch.tensor(rows, dtype=torch.long, device=device),
        # ★ 让 GatedDeltaNet 从 buffer 里的当前 state 起算，而不是从零
        spec_phase="advance",
    )

    # 只为推进 state 和幂等重写 KV，不需要 logits（vocab 248320，算了纯浪费）
    target.model(
        torch.tensor(input_ids, device=device),
        torch.tensor(positions, device=device),
    )


# ══════════════════════════════════════════════════════════════════════════════
# TODO 4 —— 需要改一处已有文件：让 GatedDeltaNet 支持"从给定 state 起算"
# ══════════════════════════════════════════════════════════════════════════════
#
# 位置：nanovllm/layers/gated_deltanet.py 的 forward()，prefill 分支内。
#
# 现状（gated_deltanet.py:391-394）——硬编码从零起算：
#
#     state = torch.zeros(1, self.num_v_heads, self.k_head_dim, self.v_head_dim,
#                         device=hidden_states.device, dtype=torch.float32)
#     qkv_conv_i, conv_state = self._causal_conv(qkv_i, conv_state=None)
#
# verify / advance 需要的是"在已有 state 上继续推进"，不是从零开始。改成：
#
#     row = ctx.seq_state_ids[i].item()
#     if getattr(ctx, "spec_phase", None) in ("verify", "advance"):
#         # 从 buffer 读出当前 state 作为递推起点
#         state = ctx.linear_state[self.layer_idx]["state"][row].unsqueeze(0).clone()
#         conv_in = ctx.linear_state[self.layer_idx]["conv"][row].unsqueeze(0)
#     else:
#         state = torch.zeros(1, self.num_v_heads, self.k_head_dim, self.v_head_dim,
#                             device=hidden_states.device, dtype=torch.float32)
#         conv_in = None
#     qkv_conv_i, conv_state = self._causal_conv(qkv_i, conv_state=conv_in)
#
# ★ 三个坑：
#   1) state 要 .clone()：不 clone 的话 _chunked_forward 若原地改它，就把 buffer
#      提前改了 —— 快照还没来得及被 restore 就已经被污染。
#   2) conv_state 也必须传：conv 是个滑动窗口，同样不能从零起算。
#      漏了它 decode 第二步就开始偏，而且偏得很平滑、肉眼看不出来
#      （和 _causal_conv 里注释的那个坑同类）。
#   3) _causal_conv 现在的分支条件是 `if conv_state is None or T > 1`。
#      verify 时 T = γ+1 > 1，会走【重新 pad 从零卷积】那条路 —— 即使传了
#      conv_state 也被忽略！这条判据必须改：T > 1 且有 conv_state 时，
#      应该把 conv_state 拼到 x 前面再卷（而不是 F.pad 补零）：
#          x_in = torch.cat([conv_state, x_in], dim=-1)   # 用真实历史替代零填充
#          y = self.conv1d(x_in)                          # 输出长度正好是 T
#      这是本任务【最容易漏】的一处，也是 test_spec_decode.py 第 1 组专门测的东西。
#
# 还要在 utils/context.py 的 Context 里加一个字段：
#     spec_phase: str | None = None    # None / "verify" / "advance"
# 以及 set_context 的同名参数（照现有 linear_state / seq_state_ids 的写法加）。
#
# ★ 正确性判据（第 1 组单测）：对同一条序列，
#     "verify 一次推进 γ+1 步" 的输出与 state 必须等于 "逐 token decode γ+1 步"。
#   这是整个项目的地基，先过这条再往下做。不过这条就往下做的话，
#   后面所有加速比数字都是错的。
