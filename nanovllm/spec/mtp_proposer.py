"""MTP proposer —— 用 Qwen3.5 自带的 MTP 头产候选，替代外挂 draft 模型。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
与 draft_runner.py（外挂小模型）的对比 —— 这是本文件存在的意义：

|                | 外挂 draft (draft_runner.py) | MTP 头 (本文件)              |
|----------------|------------------------------|------------------------------|
| 权重           | 另一套完整模型               | 主 checkpoint 自带的 1 层    |
| 显存           | 独立 KV 池 + 权重            | 1 层 KV，2 KiB/token         |
| 序列同步       | mirror 序列 + reset_for      | 【不需要】—— 共用 target 的  |
| KV 回滚        | 两套 cache 都要回滚          | 【自动】—— 同一个 block_table|
| 词表一致性     | 要 assert                    | 天然一致                     |
| 第 1 步接受率  | 一般                         | 高（用了 target 的特征）     |
| 后续步衰减     | 平缓                         | 快（自递归 off-distribution）|

★ 最大的简化在"KV 回滚"那行：MTP 层作为【第 13 个全注意力层】挂进主 KV 池，
  共用同一套 block_table / slot_mapping，只在 kv_cache 的 layer 维多占一个平面。
  候选被拒时 rollback_sequence 截断 block_table —— target 在 verify 时写的 KV 和
  MTP 在 draft 时写的 KV【一起】被撤掉，本来就该一起撤。
  骨架里 rollback.py 的 rollback_draft（TODO 2c）因此整个不需要。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

★ MTP 头必须参与 prefill（最容易漏的一条，漏了读到未初始化显存）：
  MTP 层是全注意力层，draft 时要 attend 到全部历史位置。若只在 decode 阶段跑它，
  prompt 那些位置的 KV 从来没写过 -> gather_kv_for_decode 读到 torch.zeros 之外的
  垃圾（kv_cache 是 zeros 初始化，所以症状是"attend 到一堆零向量"，输出通顺但错）。

  因为输入要错位一格，prefill 能覆盖位置 0..L-2（位置 i 需要 t_{i+1}，
  最后一位的 t_L 还没采出来）；位置 L-1 的 KV 由第一次 draft 补上，正好接得上。
  代价是 prefill 多一层 ≈ 1/48，可忽略。
"""

from __future__ import annotations

import copy

import torch

from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import get_context, set_context


class MTPProposer:
    """用 MTP 头连续跑 γ 步产候选。

    对外三个方法（与 DraftRunner 的接口刻意保持相似，方便 spec_runner 两条路都能接）：
      warmup_prefill(seqs, hidden)  —— prefill 时填 MTP 层的 KV（见文件头）
      draft_step(seqs, gamma, hidden) —— 连续 γ 步，返回 (候选 token, 每步分布 q)
      release(seq_id)               —— 无状态，空实现（对齐 DraftRunner 接口）
    """

    def __init__(self, target_runner, spec_config, block_manager=None):
        """
        target_runner: ModelRunner（持有 model / kv_cache）
        spec_config:   SpecDecodeConfig
        block_manager: ★ BlockManager。注意它挂在【LLMEngine】上，不在 ModelRunner 上，
                      `getattr(target_runner, "block_manager", None)` 拿不到（恒为 None）。
                      MTP 头复用主干的 KV 池（MTP 层是另一个 layer 平面），所以必须
                      由 SpecLLMEngine 显式传进来。

        ★ 不建 Config、不建 ModelRunner、不建 BlockManager —— 全部复用 target 的。
          这是 MTP 相对外挂 draft 省掉的那一大块。
        """
        self.target = target_runner
        self.cfg = spec_config
        self.gamma = spec_config.gamma

        model = target_runner.model
        self.mtp = getattr(model, "mtp", None)
        assert self.mtp is not None, (
            "target 模型上没有 mtp 属性 —— 该 checkpoint 可能不带 MTP 头权重。"
            "注意 config.json 声明了 mtp_num_hidden_layers 不代表 safetensors 里【有】"
            "权重（社区有这样的 checkpoint）。先 dump 权重名确认 mtp.* 存在，"
            "或改用 draft_runner.py 的外挂 draft 路径。"
        )
        # embed_tokens / lm_head 都复用主干的（MTP 头没有自己的）
        self.embed_tokens = model.model.embed_tokens
        self.compute_logits = model.compute_logits

        self.device = target_runner.device
        self.block_size = target_runner.block_size
        #: draft 要往【尚未 verify】的位置写 KV，可能跨块边界 -> 需要补块。
        #: 见 _ensure_blocks 的注释。
        self.block_manager = block_manager
        assert self.block_manager is not None, (
            "MTPProposer 没有拿到 block_manager —— 它挂在 LLMEngine 上而非 ModelRunner 上，"
            "SpecLLMEngine 构造时必须显式传入 self.block_manager。"
        )

    # ------------------------------------------------------------------
    # 小工具
    # ------------------------------------------------------------------
    def _slot_of(self, seq: Sequence, pos: int) -> int:
        """位置 pos 在 KV 池里的全局槽号（与 model_runner.prepare_decode 同式）。"""
        bs = self.block_size
        return seq.block_table[pos // bs] * bs + pos % bs

    def _ensure_blocks(self, seq: Sequence, max_pos: int) -> None:
        """保证 block_table 能覆盖到位置 max_pos。

        ★ 为什么需要：draft 写的位置最大到 n+γ-3（n = 进入时的 token 数），而
          block_table 只覆盖到 n-1 那一格所在的块。n 靠近块边界时（bs=256，
          n=256、γ=5 -> 要写 258）就会索引越界。而 draft 跑在 prepare_verify
          补块【之前】，指望不上它。

        ★ 这里【不能】用 block_manager.may_append —— 它按 seq.num_tokens 判断要不要
          开新块，而此刻候选还没 append 进 token_ids，它会认为块够了直接返回。
          所以直接从 free_block_ids 取。

        ★ hash 置 -1（不登记进 hash_to_block_id）：这些块里马上要写投机 token，
          其中被拒的那些不该被别的序列前缀命中。等 prepare_verify -> may_append
          真正把 token 填进去、且确认下来之后，hash 才该由那条路径算。
        """
        bm = self.block_manager
        need = max_pos // self.block_size + 1
        while len(seq.block_table) < need:
            assert bm is not None and bm.free_block_ids, (
                f"draft 需要 {need} 块（写到位置 {max_pos}），"
                f"当前 {len(seq.block_table)} 块且无空闲块可补。"
                f"调小 gamma 或给 KV 池更多显存。"
            )
            block_id = bm.free_block_ids[0]
            # _allocate_block -> block.reset() 已置好 ref_count=1 / hash=-1
            # （block_manager.py:38-42），不用再设一遍。
            bm._allocate_block(block_id)
            seq.block_table.append(block_id)

    # ------------------------------------------------------------------
    # prefill 时填 MTP 层的 KV
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def warmup_prefill(self, seqs: list[Sequence], hidden: torch.Tensor,
                       input_ids: torch.Tensor, positions: torch.Tensor) -> None:
        """prefill 之后立刻跑一遍 MTP 头，把 prompt 位置的 KV 写进池子。

        seqs:      本批序列
        hidden:    [T, hidden]  主干 prefill 的输出（已过 model.norm）
        input_ids: [T]          本批拼平的 token id
        positions: [T]          对应位置编号

        TODO：
          1) 按错位取 embedding。变长批下【不能整批 roll】—— 每条序列各自错位，
             跨序列边界 roll 会把上一条的 token 喂给下一条：
                 ctx = get_context()
                 cu = ctx.cu_seqlens_q          # [num_seqs+1]
                 逐序列取 [start, end)：
                     hidden 用 [start, end-1)      （最后一位没有下一个 token）
                     input_ids 用 [start+1, end)   （错开一位）
                     positions 用 [start, end-1)
             把各序列的片段 cat 起来，同时算出新的 cu_seqlens_q。

          2) ★ slot_mapping 必须重算 —— 它是"每个 query token 写到 KV 池的哪个槽"。
             query 少了每条序列的最后一个 token，所以原 slot_mapping 不能直接用，
             要按同样的逐序列切法取子集。
             ★ 这里错了的症状是 KV 写到别人的槽位上，输出逐渐变乱，极难查。
             建议：切 slot_mapping 时和切 hidden 用【同一套下标】，别分别算。

          3) set_context 打上新的 cu_seqlens_q / slot_mapping（其余字段沿用），
             然后 self.mtp(positions_shifted, hidden_shifted, embeds_shifted)。
             ★ 不需要 logits —— 这一步只为写 KV。算了也是浪费（vocab 248320）。

          4) 恢复原 context（调用方后续可能还要用）。建议 save/restore 整个 ctx 对象。

        ★ 为什么不能跳过这一步：见文件头。跳过的话第一次 draft 时 MTP 层
          attend 到的历史 KV 全是零向量 —— 不报错，输出通顺，接受率莫名很低。
        """
        ctx = get_context()
        # ★ 一次转成 python int：cu[i] 是 0-dim tensor，让它参与下面的算术会把
        #   now_cu 变成 int/tensor 混合列表（torch.tensor 不吃 0-dim 混合），
        #   而且每次索引都是一次 D2H 同步。
        cu = ctx.cu_seqlens_q.tolist()          # [num_seqs+1]

        now_positions = []
        now_hidden = []
        now_ids = []
        now_slot_mapping = []
        now_cu = [0]
        now_context_lens = []
        # ★ block_tables 必须跟着一起过滤：prefill 分支用 cu_seqlens_q 定 batch_size，
        #   却用 block_tables 的第 i 项去 gather 第 i 段的 KV（attention.py:189/211）。
        #   跳过某条序列后两边编号就错开了 —— 静默读到别人的 KV。
        now_block_tables = []

        for i in range(len(cu) - 1):
            start, end = cu[i], cu[i + 1]
            # ★ 该序列只有 1 个未缓存 token -> 错位后没有 query，整段跳过。
            #   前缀缓存几乎全命中时会真的发生（allocate 最多缓存 num_blocks-1 块）。
            #   不跳的话 q_len=0 的空段会进 SDPA。
            if end - start < 2:
                continue

            now_cu.append(now_cu[-1] + end - start - 1)

            # 用【同一套下标】切四样东西，别分别算（切错的症状是 KV 写到别人槽位）
            now_hidden.append(hidden[start:end - 1])
            now_positions.append(positions[start:end - 1])
            now_ids.append(input_ids[start + 1:end])          # 错开一位
            now_slot_mapping.append(ctx.slot_mapping[start:end - 1])
            # ★ context_lens 必须同步 -1：prefill 分支按
            #   prefix_len = ctx_len - q_len 反推 query 的起始位置
            #   （attention.py:203-204）。query 少了 1 而 ctx_len 不变的话
            #   prefix_len 多算 1，causal mask 整体偏一格 —— 每个 query 都多看
            #   一个未来的 key，且位置 L-1 的 slot 本轮没写、读到零向量。
            now_context_lens.append(ctx.context_lens[i] - 1)
            now_block_tables.append(ctx.block_tables[i])

        if not now_hidden:                       # 整批都是单 token，无事可做
            return

        shifted_hidden = torch.cat(now_hidden, dim=0)            # [T', hidden]
        shifted_positions = torch.cat(now_positions, dim=0)      # [T']
        shifted_input_ids = torch.cat(now_ids, dim=0)            # [T']
        shifted_slot_mapping = torch.cat(now_slot_mapping, dim=0)
        shifted_cu = torch.tensor(now_cu, device=self.device,
                                  dtype=ctx.cu_seqlens_q.dtype)

        shifted_embeds = self.embed_tokens(shifted_input_ids)

        # 只存要改的字段（其余直接沿用 ctx 的引用）
        orig_cu = ctx.cu_seqlens_q
        orig_slot = ctx.slot_mapping
        orig_ctxlens = ctx.context_lens
        orig_max_q = ctx.max_seqlen_q

        set_context(
            is_prefill=True,
            cu_seqlens_q=shifted_cu,
            slot_mapping=shifted_slot_mapping,
            block_tables=now_block_tables,
            context_lens=now_context_lens,
            max_seqlen_q=max(now_cu[i + 1] - now_cu[i] for i in range(len(now_cu) - 1)),
            linear_state=ctx.linear_state,
            seq_state_ids=ctx.seq_state_ids,
        )

        # ★ 不取 logits —— 这一步只为写 KV（vocab 248320，算了纯浪费）
        self.mtp(shifted_positions, shifted_hidden, shifted_embeds)

        set_context(
            is_prefill=True,
            cu_seqlens_q=orig_cu,
            slot_mapping=orig_slot,
            block_tables=ctx.block_tables,
            context_lens=orig_ctxlens,
            max_seqlen_q=orig_max_q,
            linear_state=ctx.linear_state,
            seq_state_ids=ctx.seq_state_ids,
        )
    # ------------------------------------------------------------------
    # 核心：连续 γ 步
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def draft_step(self, seqs: list[Sequence], gamma: int,
                   hidden: torch.Tensor) -> tuple[list[list[int]], torch.Tensor]:
        """让 MTP 头连续自递归 γ 步。

        seqs:   本批序列（decode 阶段，每条取最后一个位置）
        gamma:  草稿长度 γ
        hidden: [batch, hidden]  各序列在【最后一个已确认位置】的 hidden state。
                首步来自 target 的上一次前向；本方法内部第 2 步起换成自己的输出。

        返回:
          cand:  [batch][gamma]          每条序列的 γ 个候选 token
          q_all: [batch, gamma, vocab]   每步的概率分布
                 ★ 必须存【分布】不只是 token：拒绝采样要 q(x̂)，被拒时还要
                   完整的 q 算残差分布 norm(max(0, p-q))。

        ★ 已知缺陷（不影响输出正确性，只压接受率）—— 两条都源自"MTP 平面上有些格子
          是用 MTP 自己的 hidden 写的、而非 target 的"：

          a) 本方法写位置 n-2 .. n+γ-3。全接受那轮 n' = n+γ+1，下轮起点 n'-2 = n+γ-1，
             于是 **n+γ-2 那一格没人写过**，下轮 attend 到它时读零向量。
             部分接受时不漏（起点 n+n_acc-1 ≤ n+γ-2，与上轮区间相接）。
             所以这个缺陷只在高接受率时出现 —— 越调好越容易碰上。
          b) 被拒位置上留着 MTP 自递归写的 KV（rollback 只按块截断）。

          两条的根治办法是同一个：verify 之后用 target 的 hidden 重跑一次 MTP，
          覆盖确认区间的 KV。这里没做，因为 draft_step 拿不到 verify 后的 hidden
          （得在 spec_runner 步 4 之后调）。**建议先量一下修 vs 不修差多少接受率**
          —— 这本身是个能写进报告的实验，别默认它一定值得修。

        ★ target verify 只读主干 48 层、从不读 MTP 平面，所以以上两条都不影响
          输出的无损性。
        """
        assert hidden.shape[0] == len(seqs), (
            f"hidden 有 {hidden.shape[0]} 行但本批 {len(seqs)} 条序列。"
            "★ hidden 是按【行序】对应 seqs 的，而 batch 成员会因 eos 退出/抢占/"
            "新序列插入而变化 —— 这个 assert 只能挡住 size 变了的情况，挡不住"
            "'一进一出、size 不变'。要根治得让 spec_runner 按 seq_id 存 "
            "_last_hidden（同 model_runner.py:453-459 对线性 state 的处理）。"
        )
        old_ctx = copy.copy(get_context())
        block_tables = [s.block_table for s in seqs]

        # ── 起点：位置 n-2，配 token_ids[-1] 的 embedding ──
        # ★ 为什么是 n-2 而不是 n-1：传进来的 hidden 是 verify 时 query 下标 n_acc
        #   的输出，对应序列位置 L-1+n_acc；而 n = L+n_acc+1，所以就是 n-2。
        #   （prefill 那轮同样成立：prompt 长 L -> hidden 在 L-1，采出 t_L 后 n=L+1。）
        #   它要配的 t_{i+1} 正是 token_ids[-1] —— 已经在手上，不需要"未来"的 token。
        # ★ pos_list 保持 python int：算 slot 用它，避免循环里 .item() 同步 GPU。
        pos_list = [len(s.token_ids) - 2 for s in seqs]
        cur_ids = torch.tensor([s.token_ids[-1] for s in seqs],
                               device=self.device, dtype=torch.long)

        # 一次性把块补够：draft 会写到位置 n-2+(γ-1) = n+γ-3
        for seq, p0 in zip(seqs, pos_list):
            self._ensure_blocks(seq, p0 + gamma - 1)

        temps = torch.tensor([s.sampling_params.temperature for s in seqs],
                             device=self.device, dtype=torch.float32)   # [B]
        is_greedy = temps == 0
        greedy_rows = is_greedy.nonzero(as_tuple=True)[0]
        all_greedy = bool(is_greedy.all())
        safe_temps = temps.clamp(min=1e-5)[:, None]                     # [B,1]

        out_ids = []
        q_all = []

        for _ in range(gamma):
            # ★ decode 分支只读这 4 个字段（attention.py:177-238）：
            #   is_prefill / slot_mapping / block_tables / context_lens。
            #   context_lens = pos+1：store_kvcache 在 gather 之前执行
            #   （attention.py:179 vs 238），本步自己的 KV 已在池中，
            #   query 必须能 attend 到自己那一格。
            #   ★ context_lens 必须是 list[int]：gather_kv_for_decode 拿它做
            #     max() 和张量切片，放张量会每步同步一次 GPU。
            set_context(
                is_prefill=False,
                slot_mapping=torch.tensor(
                    [self._slot_of(s, p) for s, p in zip(seqs, pos_list)],
                    device=self.device, dtype=torch.long),
                block_tables=block_tables,
                context_lens=[p + 1 for p in pos_list],
            )

            # ★ 自递归的全部就在这个覆盖赋值上：o 扮演"位置 p+1 的 hidden"，
            #   正是下一步要查的位置，所以不需要任何 shift。
            #   漏了这句不报错、输出合法，只是每步都在同一位置重复预测。
            hidden = self.mtp(positions=torch.tensor(pos_list, device=self.device,
                                                     dtype=torch.long),
                              hidden_states=hidden,
                              inputs_embeds=self.embed_tokens(cur_ids))

            # o 已过 MTP 自己的 norm（qwen3_5_mtp.py:212），直接喂 lm_head
            logits = self.compute_logits(hidden)                        # [B, vocab]
            # ★ .float() 必须有：bf16 下 q(x̂) 会下溢成 0，accept_probs 里
            #   p_x/q_x.clamp(min=eps) 得到巨大值、clamp(max=1) 后变 1.0
            #   —— 看起来"接受了"，实为数值事故（rejection.py:43-46）。
            q = torch.softmax(logits.float() / safe_temps, dim=-1)      # [B, vocab]

            if all_greedy:
                cur_ids = logits.argmax(-1)
            else:
                cur_ids = torch.where(is_greedy, logits.argmax(-1),
                                      torch.multinomial(q, 1).squeeze(1))
            # ★ greedy 行的 q 换成精确 one-hot：verify_tokens(greedy=True) 不读 q，
            #   但 q_all 是整批一个张量，混批时 greedy 行照样会被 accept_probs 读到。
            #   softmax(logits/1e-5) 只是"接近" one-hot，比值会偏。
            if greedy_rows.numel():
                q[greedy_rows] = 0.0
                q[greedy_rows, cur_ids[greedy_rows]] = 1.0

            out_ids.append(cur_ids)
            q_all.append(q)
            pos_list = [p + 1 for p in pos_list]

        set_context(is_prefill=old_ctx.is_prefill,
                    cu_seqlens_q=old_ctx.cu_seqlens_q,
                    slot_mapping=old_ctx.slot_mapping,
                    block_tables=old_ctx.block_tables,
                    context_lens=old_ctx.context_lens,
                    max_seqlen_q=old_ctx.max_seqlen_q,
                    linear_state=old_ctx.linear_state,
                    seq_state_ids=old_ctx.seq_state_ids)

        # 一次转换，别在循环里 .item()（那是 γ×B 次 GPU 同步）
        return (torch.stack(out_ids, dim=1).tolist(),      # [B][gamma]
                torch.stack(q_all, dim=1))                 # [B, gamma, vocab]


    def release(self, seq_id: int) -> None:
        """对齐 DraftRunner 接口。MTP 头无独立状态，无需回收。

        （KV 由 target 的 block_manager 统一管；MTP 层的平面随 block 一起释放。）
        """
        pass

    def exit(self) -> None:
        """对齐 DraftRunner 接口。MTP 头随主模型一起销毁。"""
        pass


# ══════════════════════════════════════════════════════════════════════════
# 离线接受率评估 —— 验证 MTP 头实现是否正确的【主力判据】
# ══════════════════════════════════════════════════════════════════════════
@torch.inference_mode()
def offline_acceptance(model, input_ids: torch.Tensor, positions: torch.Tensor,
                       temp: float = 0.0) -> dict:
    """teacher forcing 下一次 prefill 就量出接受率，不碰 draft-verify 循环。

    ★ 为什么这条是主力判据：draft token 没有"正确"可言（它是猜测，猜错是正常的）。
      能验的只有"我的 MTP 头是否等于它应该是的那个函数"。而 MTP 头的训练目标是
      "给定 h_i 和 emb(t_{i+1}) 预测 t_{i+2}"—— target 自己在位置 i+1 的预测
      【也是】t_{i+2}。两者应当高度一致。

      所以：拿一段真实文本，一次 prefill 拿到全部位置的 hidden 和 target logits，
      再让 MTP 头错位跑一遍，比两边的 argmax。**agree 就是 greedy 接受率 α 的
      无偏估计**，真实权重上应落在 0.6-0.8；< 0.1 就是实现错了。

      价值在于把"要跑通整个投机解码才知道 MTP 头对不对"变成"一次前向"。
      写 draft 循环【之前】就能把 MTP 头调对。

    返回 dict:
      agree      —— MTP argmax 与 target 下一位置 argmax 的一致率（≈ α）
      top5       —— MTP top-1 落在 target top-5 里的比例（更平滑的指标）
      kl         —— KL(p_target[1:] || p_mtp)，越小越好
      xent       —— MTP 对真实 next-next token 的交叉熵（有 ground truth 时）

    TODO：
      h = model.forward(input_ids, positions)           # [T, hidden]，已过 model.norm
      p_t = softmax(model.compute_logits(h).float(), -1)  # [T, vocab]

      # MTP 在位置 i：输入 (h_i, emb(t_{i+1}))，预测目标是 t_{i+2}
      h_mtp = model.mtp(positions[:-1], h[:-1], model.model.embed_tokens(input_ids[1:]))
      p_m = softmax(model.compute_logits(h_mtp).float(), -1)   # [T-1, vocab]

      agree = (p_m.argmax(-1) == p_t[1:].argmax(-1)).float().mean()
      top5  = (p_m.argmax(-1, keepdim=True) == p_t[1:].topk(5, -1).indices).any(-1).float().mean()
      kl    = (p_t[1:] * (p_t[1:].clamp_min(1e-12).log() - p_m.clamp_min(1e-12).log())).sum(-1).mean()

    ★ 消融（跑出好数字之后必做，确认判据真的有区分力）：
      故意搞错每一处，看指标是否崩。若搞错了指标不变，说明你根本没在用 MTP 头的输出
      （接线错了、走了别的分支）—— 这类 bug 正向测试抓不到。

        | 故意改错                          | 预期                        |
        |----------------------------------|-----------------------------|
        | concat 顺序反过来                 | agree 崩到 ~0               |
        | 去掉错位（用 emb(t_i)）           | 崩（但不一定到 0，相邻相关）|
        | h 换成随机张量                    | 崩到 ~1/vocab               |
        | 三个 norm 的 residual_weight=False| 崩（1+w 权重≈0 -> 输出趋零）|

      这和验 loader 断言时"故意把 in_proj_b 改名"是同一个思路。

    ★ 这个判据在【随机权重的 tiny 模型】上没有意义（分布本来就乱，agree 天然接近
      1/vocab）。它需要真实权重。真实 122B 跑不动 -> 见 SPEC_DECODE_TASKS.md
      里关于换小模型（Qwen3.5-4B + MTP）的那条建议。
    """
    T = input_ids.shape[0]
    assert T >= 2, f"至少要 2 个 token 才能错位比对，当前 {T}"

    # 主干一次 prefill，拿到全部位置的 hidden（已过 model.norm）
    h = model(input_ids, positions)                          # [T, hidden]
    p_t = torch.softmax(model.compute_logits(h).float(), dim=-1)   # [T, vocab]

    # ★ MTP 层是【全注意力层】，forward 里会用 ctx.slot_mapping 往 KV 池写。
    #   下面把 query 错位缩短到 T-1，context 却还是主干那份 T 个槽位 ——
    #   index_copy_ 会直接报 "Number of indices (T) != source.size (T-1)"。
    #   （和 warmup_prefill 里 slot_mapping/context_lens/block_tables 必须
    #     跟着一起过滤是同一类问题，只是这里是单条序列。）
    #   所以先按同一套下标裁掉最后一个位置，算完再还原。
    ctx = get_context()
    saved = (ctx.cu_seqlens_q, ctx.slot_mapping, ctx.context_lens, ctx.max_seqlen_q)
    if ctx.slot_mapping is not None:
        set_context(
            is_prefill=True,
            cu_seqlens_q=(torch.tensor([0, T - 1], device=ctx.cu_seqlens_q.device,
                                       dtype=ctx.cu_seqlens_q.dtype)
                          if ctx.cu_seqlens_q is not None else None),
            slot_mapping=ctx.slot_mapping[:T - 1],
            block_tables=ctx.block_tables,
            context_lens=([T - 1] if ctx.context_lens is not None else None),
            linear_state=ctx.linear_state,
            seq_state_ids=ctx.seq_state_ids,
        )

    # MTP 在位置 i：输入 (h_i, emb(t_{i+1}))，预测目标是 t_{i+2}
    # 所以 hidden 取 [:-1]、embedding 取 input_ids[1:]（错开一位）
    try:
        h_mtp = model.mtp(positions[:-1], h[:-1],
                          model.model.embed_tokens(input_ids[1:]))
    finally:
        set_context(
            is_prefill=True,
            cu_seqlens_q=saved[0], slot_mapping=saved[1],
            block_tables=ctx.block_tables, context_lens=saved[2],
            max_seqlen_q=saved[3],
            linear_state=ctx.linear_state, seq_state_ids=ctx.seq_state_ids,
        )
    p_m = torch.softmax(model.compute_logits(h_mtp).float(), dim=-1)  # [T-1, vocab]

    # target 在位置 i+1 的预测【也是】t_{i+2} —— 两者应当高度一致，
    # 一致率就是 greedy 接受率 α 的无偏估计。
    p_ref = p_t[1:]                                          # [T-1, vocab]
    m_arg = p_m.argmax(-1)

    agree = (m_arg == p_ref.argmax(-1)).float().mean().item()
    top5 = (m_arg.unsqueeze(-1) == p_ref.topk(5, dim=-1).indices).any(-1).float().mean().item()
    kl = (p_ref * (p_ref.clamp_min(1e-12).log()
                   - p_m.clamp_min(1e-12).log())).sum(-1).mean().item()

    out = {
        "agree": round(agree, 4),
        "top5": round(top5, 4),
        "kl": round(kl, 4),
        "num_positions": T - 1,
    }

    # 有 ground truth（真实文本）时顺便报 MTP 对真实 next-next token 的交叉熵。
    # MTP 在位置 i 预测 t_{i+2}，所以标签是 input_ids[2:]，只有前 T-2 个位置有标签。
    if T >= 3:
        tgt = input_ids[2:]                                  # [T-2]
        xent = -p_m[:T - 2].clamp_min(1e-12).log().gather(
            -1, tgt.unsqueeze(-1)).squeeze(-1).mean().item()
        out["xent"] = round(xent, 4)

    # temp 参数保留给"按温度看分布一致性"的扩展；greedy 判据不需要它。
    if temp:
        p_m_t = torch.softmax(model.compute_logits(h_mtp).float() / temp, dim=-1)
        p_ref_t = torch.softmax(model.compute_logits(h).float()[1:] / temp, dim=-1)
        out["kl_at_temp"] = round(
            (p_ref_t * (p_ref_t.clamp_min(1e-12).log()
                        - p_m_t.clamp_min(1e-12).log())).sum(-1).mean().item(), 4)

    return out
