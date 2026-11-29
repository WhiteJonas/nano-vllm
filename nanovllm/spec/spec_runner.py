"""投机解码主循环 —— draft γ 步 -> verify 一次 -> 拒绝采样 -> 回滚/恢复。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
verify 的形状：query_len = γ+1，kv_len = 已确认长度 + γ。
这正是 attention.py prefill 路径已经支持的 `1 < query_len < kv_len` ——
它的偏移 causal mask（attention.py:215-218）本来是为前缀缓存命中写的：

    q_pos = arange(prefix_len, ctx_len)[:, None]
    k_pos = arange(ctx_len)[None, :]
    attn_mask = k_pos <= q_pos

verify 免费复用了它，【不需要改 attention】。面试可以讲"同一个机制服务了
前缀缓存和投机解码两个特性"——而且当初写它是为了修一个静默 bug（见 README）。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

为什么 query_len 是 γ+1 而不是 γ：
  记已确认长度 L，token 是 t_0..t_{L-1}，草稿是 c_0..c_{γ-1}。
  拒绝采样需要 target 在【γ+1 个位置】上的分布：
    位置 L-1 的 logits -> p_0，和 c_0 比
    位置 L   的 logits -> p_1，和 c_1 比        (输入是 c_0)
    ...
    位置 L+γ-1 的 logits -> p_γ，即全接受时的 bonus token
  所以 query 要包含 t_{L-1} 和全部 c_0..c_{γ-1}，共 γ+1 个。

  t_{L-1} 的 KV 上一轮已经写过，这里会【重复算一次并写回同一个槽位】——
  值完全相同（同 token、同 position、同权重），幂等无害，代价是每轮多算 1 个 token。
  另一种做法是复用上一步的 logits 拿 p_0（vLLM 走这条，省那 1 个 token），
  但要跨步传递 logits，接线复杂。这里选简单路线，并把代价如实写进文档。
"""

from __future__ import annotations

import time

import torch

from nanovllm.engine.sequence import Sequence
from nanovllm.spec.config import SpecStats
from nanovllm.spec.rejection import verify_tokens
from nanovllm.spec.rollback import rollback_sequence
from nanovllm.spec.state_snapshot import LinearStateSnapshot, advance_state_after_reject
from nanovllm.utils.context import get_context, set_context


def _now(collect: bool) -> float:
    """计时点。★ 必须先 synchronize：CUDA kernel 异步下发，不同步量到的是
    launch 时间而不是执行时间 —— 各阶段耗时占比会完全失真。
    不收集统计时跳过（synchronize 本身有开销，别让"测量"拖慢"生产"）。
    """
    if not collect:
        return 0.0
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()



class SpecRunner:
    """把 target 的 ModelRunner 和 DraftRunner 编排成投机解码的一步。"""

    def __init__(self, target_runner, draft_runner, block_manager, spec_config):
        self.target = target_runner
        self.draft = draft_runner
        self.block_manager = block_manager
        self.cfg = spec_config
        self.stats = SpecStats()
        self.is_qwen35 = getattr(target_runner, "is_qwen35", False)
        #: MTP 路线的 draft_step 需要额外传 target 的 last hidden state
        #: （外挂 draft 不需要 —— 它自己有完整模型）。
        #: ★ 所以 spec_step 里要把上一次 target 前向的 hidden 存下来，见 self._last_hidden。
        self.is_mtp = spec_config.enabled and spec_config.method == "mtp"
        #: seq_id -> [hidden]，上一次 target 前向在该序列"已消化完全部确认 token"位置的
        #: hidden state。MTP 的 draft 第 1 步要用它（这也正是 MTP 第 1 步接受率高的原因）。
        #: ★ 按 seq_id 存而不是按行序：batch 成员会因 eos 退出/抢占/新序列插入而变化，
        #:   按行序存的话"一进一出、size 不变"时会张冠李戴（挡不住的那类静默错误）。
        self._last_hidden: dict[int, torch.Tensor] = {}
        #: prefill 那次前向的 hidden，由 SpecLLMEngine.step 挂上、on_prefill 消费后清空。
        self._prefill_hidden = None

    # ---------------- verify 的输入准备（已实现，可直接用）----------------
    def prepare_verify(self, seqs: list[Sequence], cand: list[list[int]]) -> tuple[list, list]:
        """把候选 token 挂到序列上，复用 prepare_prefill 组出 verify 的输入。

        技巧：prepare_prefill 用 `seq.token_ids[seq.num_cached_tokens:]` 决定 query 切片。
        所以只要
            1) 把 γ 个候选 append 进 seq.token_ids
            2) 把 num_cached_tokens 设成 (原长度 - 1)
        query 就正好是 [t_{L-1}, c_0, ..., c_{γ-1}]，共 γ+1 个 —— 不用另写一套组批。

        ★ 副作用：本方法【修改了 seq.token_ids 和 num_cached_tokens】。
          调用方必须在 verify 之后调 rollback_sequence 把状态收回去（spec_step 已处理）。
          num_cached_tokens 也要还原成真实的前缀缓存命中数（保存在 saved_cached 里）。

        返回 (input_ids, positions)，以及把上下文设好（spec_phase="verify"）。
        """
        saved_cached = []
        for seq, c in zip(seqs, cand):
            saved_cached.append(seq.num_cached_tokens)
            confirmed_len = len(seq.token_ids)
            for tok in c:
                seq.token_ids.append(tok)
            seq.last_token = seq.token_ids[-1]
            # query 从 t_{L-1} 开始 -> 缓存到 L-1
            seq.num_cached_tokens = confirmed_len - 1
            # 候选可能跨块边界，先把块补够（may_append 每次只补一块，所以循环）
            # ★ may_append 没空闲块时返回 False。以前它静默返回、循环条件永远不变，
            #   块耗尽就【死循环挂住】（实测 90 秒零推进，栈顶落在这里）。
            #   正常路径下 SpecLLMEngine.step 已预先腾够块，走到这里失败说明前置检查有漏
            #   —— 报错比挂死好定位得多。
            while len(seq.block_table) < seq.num_blocks:
                if not self.block_manager.may_append(seq):
                    raise RuntimeError(
                        f"verify 前补块失败：序列 {seq.seq_id} 需要 {seq.num_blocks} 块、"
                        f"实有 {len(seq.block_table)} 块，但空闲块为 0。"
                        "SpecLLMEngine 的块预检没拦住这种情况。"
                    )

        self._saved_cached = saved_cached
        input_ids, positions = self.target.prepare_prefill(seqs)

        # 重新打上 spec_phase 标记：prepare_prefill 内部调了 set_context，
        # 但它不认识 spec_phase，所以这里补一次（保留它算好的其余字段）。
        ctx = get_context()
        set_context(
            is_prefill=True,
            cu_seqlens_q=ctx.cu_seqlens_q,
            slot_mapping=ctx.slot_mapping,
            block_tables=ctx.block_tables,
            context_lens=ctx.context_lens,
            linear_state=ctx.linear_state,
            seq_state_ids=ctx.seq_state_ids,
            spec_phase="verify",
        )
        return input_ids, positions

    def restore_cached_counts(self, seqs: list[Sequence]) -> None:
        """把 prepare_verify 改掉的 num_cached_tokens 还原。"""
        for seq, v in zip(seqs, self._saved_cached):
            seq.num_cached_tokens = v

    # ---------------- prefill 收尾（MTP 路线必须调）----------------
    @torch.inference_mode()
    def on_prefill(self, seqs: list[Sequence], input_ids, positions) -> None:
        """prefill 之后立刻补两件 MTP 需要的事。缺了它第一轮 draft 直接 assert。

        1) warmup MTP 层的 KV：MTP 是独立的一层，有自己的 KV 平面。prefill 只跑了
           主干 48 层，MTP 平面还是空的 —— 第一次 draft 时 attend 到的历史全是零向量，
           不报错、输出通顺、接受率莫名很低（见 mtp_proposer.warmup_prefill 文件头）。
        2) 填 _last_hidden：prompt 长 L 时 prefill 最后一个 hidden 在位置 L-1，
           target 采出 t_L 后确认长度 n = L+1，正好是 draft_step 要的 n-2 = L-1。
           ★ 这一句让 prefill 和 verify 两条路语义统一，draft_step 里不用分支判断
             "是不是第一轮"。

        必须在 model_runner 的 prefill 前向【之后】、序列 append 采样出的 token
        【之前或之后均可】调用（只要 hidden 还在手上）。
        """
        if not self.is_mtp:
            return

        ctx = get_context()
        cu = ctx.cu_seqlens_q.tolist()
        hidden = self._prefill_hidden
        assert hidden is not None, (
            "on_prefill 需要 prefill 那次前向的 hidden —— "
            "调用方要先把它挂到 self._prefill_hidden（见 SpecLLMEngine.step）")

        # 1) 先 warmup（它内部会改 context，所以必须在读完 cu 之后）
        self.draft.warmup_prefill(seqs, hidden, input_ids, positions)

        # 2) 每条序列取本段最后一个 hidden
        for i, seq in enumerate(seqs):
            self._last_hidden[seq.seq_id] = hidden[cu[i + 1] - 1].clone()
        self._prefill_hidden = None

    def release(self, seq_id: int) -> None:
        """序列结束时清掉它的 _last_hidden —— 否则每条结束的序列都留一个
        [hidden] 张量在字典里，长跑会缓慢涨显存（典型的隐性泄漏）。
        """
        self._last_hidden.pop(seq_id, None)

    # ---------------- 一轮完整的投机解码 ----------------
    @torch.inference_mode()
    def spec_step(self, seqs: list[Sequence]) -> list[list[int]]:
        """对本 batch 走一轮 draft-verify，返回每条序列本轮确认的 token 列表。

        完整流程（顺序不能乱，每一步的理由见注释）：

          1) 同步 draft 侧到已确认状态（MTP 无独立序列/KV，跳过 —— 它省的一大块）
          2) ★ 快照线性 state：必须在 verify 之前，verify 会把 state 推进 γ+1 步
          3) draft 连续 γ 步：★ 必须在 prepare_verify 之前（后者会 append 候选
             并改 last_token，而 MTP 要读 token_ids[-1] 当 embed_{t+1}）
          4) verify 一次前向（γ+1 个 query）：
             ★ 取 logits 的位置：prepare_prefill 是拼平的变长 batch，第 i 条序列的
               γ+1 个位置在 [cu_seqlens_q[i], cu_seqlens_q[i+1])。这里【不能】像普通
               prefill 那样只取每条的最后一个 —— 要全部 γ+1 个。
             ★ MTP 专属收尾：把"已消化完全部确认 token"位置的 hidden 存进
               self._last_hidden（位置 = cu[i] + n_acc_i），供下一轮 draft 第 1 步用。
               取错位置的症状是接受率明显偏低但不为 0，很难和"MTP 头本身实现有误"
               区分开 —— 所以先用 offline_acceptance 单独把 MTP 头验对再接这条线。
          5) 逐序列拒绝采样（p 要 .float()，bf16 会让接受率系统性偏移）
          6) 回滚 target 侧到"已确认 + 本轮产出"：
             ★ tokens_i 最后一个可能是【重采样出来的新 token】（不在 cand 里），
               所以不能简单"截断到 num_accepted"—— 先 rollback 到进入本轮时的长度，
               再逐个 append_token + may_append。
          7) 恢复线性 state：全接受时 state 正好是对的（快路径），否则
             restore + advance_state_after_reject
          8) 统计：各阶段耗时用 synchronize + perf_counter（见 _now）

        返回 tokens_all（每条序列本轮确认的 token 列表）。

        ★ 不变式（已 assert，出错时能立刻定位）：
            len(tokens_i) == n_acc_i + 1
            len(seq.token_ids) == 进入本轮时的长度 + len(tokens_i)
          token 数对不上会导致 KV 槽位错位，症状是输出逐渐变乱，非常难查。
        """
        gamma = self.cfg.gamma
        device = self.target.device
        collect = self.cfg.collect_stats
        # 进入本轮时的已确认长度（最后要用它校验不变式，也是 rollback 的目标）
        confirmed_lens = [len(s.token_ids) for s in seqs]

        # ---- 1) 同步 draft 侧到已确认状态 ----
        t0 = _now(collect)
        if not self.is_mtp:
            # MTP 无独立序列/KV，不需要同步（这是它省的一大块）
            self.draft.reset_for(seqs)

        # ---- 2) 快照线性 state（必须在 verify 之前：verify 会把 state 推进 γ+1 步）----
        snap = None
        if self.is_qwen35 and self.cfg.snapshot_linear_state:
            rows = self.target.state_pool.rows_of([s.seq_id for s in seqs])
            snap = LinearStateSnapshot(self.target.linear_state, rows)
            snap.save()

        # ---- 3) draft 连续 γ 步 ----
        # ★ 必须在 prepare_verify 之前：后者会 append 候选并改 seq.last_token，
        #   而 MTP 的 draft_step 要读 token_ids[-1] 当作 embed_{t+1}。
        if self.is_mtp:
            missing = [s.seq_id for s in seqs if s.seq_id not in self._last_hidden]
            assert not missing, (
                f"MTP 的 draft 第 1 步需要 target 的 last hidden state，但序列 {missing} "
                "还没有 —— 检查 prefill 阶段是否调了 on_prefill（它负责 warmup MTP 层的 KV "
                "并填 _last_hidden），见 mtp_proposer.warmup_prefill")
            hidden_in = torch.stack([self._last_hidden[s.seq_id] for s in seqs], dim=0)
            cand, q_all = self.draft.draft_step(seqs, gamma, hidden_in)
        else:
            cand, q_all = self.draft.draft_step(seqs, gamma)
        t_draft = _now(collect)

        # ---- 4) verify：一次前向拿到 γ+1 个位置的 logits ----
        input_ids, positions = self.prepare_verify(seqs, cand)
        hidden = self.target.model(
            torch.tensor(input_ids, device=device),
            torch.tensor(positions, device=device),
        )
        logits = self.target.model.compute_logits(hidden)
        # ★ 这里【不能】像普通 prefill 那样只取每条的最后一个 —— 要全部 γ+1 个。
        #   第 i 条序列的 γ+1 个位置在 [cu_seqlens_q[i], cu_seqlens_q[i+1])。
        cu = get_context().cu_seqlens_q.tolist()
        t_verify = _now(collect)

        # ---- 5) 逐序列拒绝采样 ----
        tokens_all: list[list[int]] = []
        n_accs: list[int] = []
        for i, seq in enumerate(seqs):
            lo, hi = cu[i], cu[i + 1]
            assert hi - lo == gamma + 1, (
                f"verify 的 query 段长 {hi - lo}，应为 γ+1={gamma + 1} —— "
                "prepare_verify 的 num_cached_tokens 设置或块补齐有问题"
            )
            temp = seq.sampling_params.temperature
            # ★ .float()：bf16 尾数不够，会让接受率系统性偏移
            logits_i = logits[lo:hi].float()
            if temp == 0:
                p_i = torch.softmax(logits_i, dim=-1)
            else:
                p_i = torch.softmax(logits_i / temp, dim=-1)
            q_i = q_all[i] if q_all is not None else None
            cand_i = torch.tensor(cand[i], device=device)
            tokens_i, n_acc = verify_tokens(
                p_i, q_i, cand_i, greedy=(temp == 0),
            )
            tokens_all.append(tokens_i)
            n_accs.append(n_acc)

        # ---- 4') MTP 收尾：存下一轮 draft 第 1 步要用的 hidden ----
        # ★ 位置 = cu[i] + n_acc_i（"已消化完全部确认 token"那一步的输出）。
        #   取错位置的症状是接受率偏低但不为 0，很难和"MTP 头实现有误"区分开。
        # ★ 放在这里而不是函数末尾：步 7 的 advance_state_after_reject 会再跑一次
        #   前向并改掉 context，紧挨着 verify 取值语义最清楚，也不依赖后续步骤的顺序。
        # ★ 按 seq_id 存而不是行序：batch 成员会因 eos 退出/抢占/新序列插入而变化，
        #   按行序存的话"一进一出、size 不变"时会张冠李戴（同 model_runner 对线性 state 的处理）。
        if self.is_mtp:
            for i, (seq, n_acc) in enumerate(zip(seqs, n_accs)):
                self._last_hidden[seq.seq_id] = hidden[cu[i] + n_acc].clone()

        # ---- 6) 回滚 target 侧到"已确认 + 本轮产出"----
        # ★ 先 rollback 到【进入本轮时的长度】，再逐个 append —— 不能"截断到
        #   num_accepted"，因为 tokens_i 最后一个可能是重采样出来的新 token（不在 cand 里）。
        for seq, tokens_i, base_len in zip(seqs, tokens_all, confirmed_lens):
            rollback_sequence(seq, base_len, self.block_manager)
            for tok in tokens_i:
                seq.append_token(tok)
                # ★ 这里失败会【静默】把 token 追加进序列却不给块 ——
                #   后续 slot_mapping 按 block_table 算就会越界或写脏别人的槽。
                #   块已由 SpecLLMEngine._ensure_spec_blocks 预先腾够，失败即前置有漏。
                assert self.block_manager.may_append(seq), (
                    f"回滚后追加 token 时块不足：序列 {seq.seq_id} 需要 "
                    f"{seq.num_blocks} 块、有 {len(seq.block_table)} 块、"
                    f"空闲 {len(self.block_manager.free_block_ids)}"
                )
        self.restore_cached_counts(seqs)

        # ---- 7) 恢复线性 state ----
        if snap is not None:
            if all(n == gamma for n in n_accs):
                # 快路径：全接受时 verify 推进的 state 正好是对的
                pass
            else:
                snap.restore()
                advance_state_after_reject(self, seqs, tokens_all)
        t_state = _now(collect)

        # ---- 8) 统计 ----
        if collect:
            # ★ num_rounds 记的是【序列-轮】而不是【批-轮】：
            #   num_drafted / num_emitted 都是按序列累加的，若这里只 +1，
            #   mean_accepted_len = emitted/rounds 就被批大小放大了 batch 倍
            #   （batch=3 时 α=0 也会报出 3.0，而理论值是 1.0）。
            #   两个计数器的口径必须一致，否则和 theoretical_mean_len 没法比。
            self.stats.num_rounds += len(seqs)
            self.stats.num_drafted += gamma * len(seqs)
            self.stats.num_accepted += sum(n_accs)
            # ★ 真正验过的位置：全接受时是 γ，否则是 n_acc+1（被拒那个也验过，之后 break）。
            #   这是估 α 的正确分母，见 SpecStats.num_evaluated。
            self.stats.num_evaluated += sum(
                gamma if n == gamma else n + 1 for n in n_accs)
            self.stats.num_emitted += sum(len(t) for t in tokens_all)
            self.stats.draft_seconds += t_draft - t0
            self.stats.verify_seconds += t_verify - t_draft
            self.stats.snapshot_seconds += t_state - t_verify

        # ---- 不变式 ----
        for seq, tokens_i, n_acc, base_len in zip(seqs, tokens_all, n_accs, confirmed_lens):
            assert len(tokens_i) == n_acc + 1, (
                f"len(tokens)={len(tokens_i)} != n_acc+1={n_acc + 1}")
            assert len(seq.token_ids) == base_len + len(tokens_i), (
                f"序列长度 {len(seq.token_ids)} != 进入时 {base_len} + 本轮 {len(tokens_i)}")

        return tokens_all

    # ---------------- 结束判定（已实现）----------------
    def check_finished(self, seq: Sequence, tokens: list[int], eos: int) -> int:
        """本轮产出的 token 里若含 eos 或超了 max_tokens，返回应保留的 token 数。

        ★ 投机解码特有的问题：一轮吐 γ+1 个 token，eos 可能出现在【中间】。
          eos 之后的 token 必须丢掉，否则序列会超出 eos 继续输出。
          普通 decode 一步一个 token，不会遇到这个情况 —— 容易漏。

        ★ 调用时 seq.token_ids 里【已经】含本轮的 tokens（spec_step 步 6 append 过了），
          所以要先减回去拿到"本轮之前"的长度，再逐位置判。
          直接用 len(seq.token_ids) + i + 1 会把本轮长度算两遍 —— 症状是每条序列
          都比 baseline 早停 γ+1 个 token 左右，而且 greedy 下前面的 token 完全一致，
          只在末尾"少一截"，很容易误判成 baseline 那边多输出了。
        """
        max_tokens = seq.sampling_params.max_tokens
        base_len = len(seq.token_ids) - len(tokens)
        for i, tok in enumerate(tokens):
            if tok == eos and not seq.sampling_params.ignore_eos:
                return i + 1                      # 保留到 eos（含）
            if base_len + i + 1 >= max_tokens:
                return i + 1
        return len(tokens)
