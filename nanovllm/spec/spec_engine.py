"""SpecLLMEngine —— 带投机解码的引擎入口。接线已完成，无需填 TODO。

和 LLMEngine 的关系：继承它，只覆写 step()。
  - prefill 批：走原路（投机解码只作用于 decode 阶段）
  - decode 批：改走 spec_runner.spec_step，一步吐 1..γ+1 个 token

★ 为什么投机解码只在 decode 阶段：prefill 本来就是并行处理整个 prompt、
  已经是 compute bound，没有"闲着的算力"可以利用。投机解码的收益来源是
  decode 阶段 memory bound（搬权重的时间远大于算的时间），这一点面试常问。
"""

from __future__ import annotations

import torch

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.spec.config import SpecDecodeConfig
from nanovllm.spec.draft_runner import DraftRunner
from nanovllm.spec.mtp_proposer import MTPProposer
from nanovllm.spec.spec_runner import SpecRunner
from nanovllm.utils.context import get_context


class SpecLLMEngine(LLMEngine):
    def __init__(self, model: str, spec_config: SpecDecodeConfig,
                 scheduling_policy=None, **kwargs):
        # ★ MTP 路线要在建模型【之前】把 with_mtp 传下去 —— MTP 头是模型的一部分，
        #   ModelRunner 一旦建完就来不及了（权重也加载过了）。
        if spec_config.enabled and spec_config.method == "mtp":
            kwargs["with_mtp"] = True

        super().__init__(model, scheduling_policy=scheduling_policy, **kwargs)

        # ★ 投机解码 + TP>1 会【挂死】而不是报错，所以在这里挡住。
        #   原因：普通路径走 ModelRunner.run()，它先 broadcast_object 把这一步的输入
        #   发给 workers，大家一起前向（all_reduce 才有对手方）。而 spec_step 里的
        #   三段前向（draft / verify / advance）都是直接调 self.target.model(...)，
        #   没有 broadcast —— worker 端不会执行，driver 撞上 all_reduce 就永远等下去。
        #   要支持得把这三段都做成 broadcast 命令、并让 worker_loop 认识它们。
        if spec_config.enabled and self.config.tensor_parallel_size > 1:
            raise NotImplementedError(
                f"投机解码暂不支持 tensor_parallel_size>1"
                f"（当前 {self.config.tensor_parallel_size}）。"
                "spec_step 的前向没有走 ModelRunner.run 的 broadcast，"
                "worker 进程不会参与，all_reduce 会挂死（不是报错）。"
            )
        self.spec_config = spec_config

        if not spec_config.enabled:
            self.spec_runner = None
            return

        if spec_config.method == "mtp":
            # MTP：候选来自主模型自带的头。不需要独立 KV 池 / mirror 序列 /
            # 词表断言（天然一致）—— 见 mtp_proposer.py 文件头的对比表。
            self.draft_runner = MTPProposer(self.model_runner, spec_config,
                                            self.block_manager)
        else:
            self.draft_runner = DraftRunner(spec_config, self.config)

            # ★ 词表必须一致，否则候选 token id 在 target 词表里是别的字
            #   —— 输出会通顺但完全错，且加速比看起来很好（因为"接受"了大量无意义 token）。
            #   别删这个断言。（MTP 路线不需要：同一个 lm_head。）
            tgt_vocab = self.config.hf_config.vocab_size
            dft_vocab = self.draft_runner.config.hf_config.vocab_size
            assert tgt_vocab == dft_vocab, (
                f"draft 与 target 词表不一致（{dft_vocab} vs {tgt_vocab}）。"
                "投机解码要求两个模型共享 tokenizer —— 请用同族模型。"
            )

        self.spec_runner = SpecRunner(
            self.model_runner, self.draft_runner, self.block_manager, spec_config,
        )

    def step(self) -> list[Sequence]:
        """一步：prefill 走原路，decode 走投机解码。"""
        scheduled = self.scheduler.schedule()
        if scheduled is None:
            return []
        seqs, is_prefill = scheduled

        if is_prefill or self.spec_runner is None:
            if self.spec_runner is not None and self.spec_runner.is_mtp:
                # MTP 路线：prefill 的 hidden 不能丢 —— 要用它 warmup MTP 层的 KV
                # 并填 _last_hidden（否则第一轮 draft 直接 assert）。
                token_ids = self._prefill_with_mtp_warmup(seqs)
            else:
                token_ids = self.model_runner.run(seqs, is_prefill)
            self.scheduler.postprocess(seqs, token_ids)
            return self._collect_regular_finished(seqs)

        # ---- decode：投机解码路径 ----
        # ★ 先腾块：一轮要一口气写 γ+1 个 token（还可能跨块），而 verify 前的补块
        #   走的是 may_append —— 没空闲块时会失败。普通 decode 有抢占护栏，
        #   spec 路径原来没有，块耗尽会在 prepare_verify 里死循环（实测挂死）。
        if not self._ensure_spec_blocks(seqs):
            # 腾不出地方：退化成普通 decode（每步只要 1 个 token 的块，需求最小）。
            # 投机解码是优化，退化永远是正确的兜底。
            token_ids = self.model_runner.run(seqs, False)
            self.scheduler.postprocess(seqs, token_ids)
            return self._collect_regular_finished(seqs)

        tokens_all = self.spec_runner.spec_step(seqs)
        self._postprocess_spec(seqs, tokens_all)
        return self.scheduler.finished_seqs(seqs)

    def _collect_regular_finished(self, seqs: list[Sequence]) -> list[Sequence]:
        """Release speculative state when prefill or fallback finishes a request."""
        finished = self.scheduler.finished_seqs(seqs)
        if self.spec_runner is not None:
            for seq in finished:
                self.draft_runner.release(seq.seq_id)
                self.spec_runner.release(seq.seq_id)
        return finished

    def _ensure_spec_blocks(self, seqs: list[Sequence]) -> bool:
        """保证本批序列都有足够块容纳「本轮最多 γ+1 个新 token」。

        不够就从 running 队尾抢占【本批之外】的序列腾地方；实在腾不出返回 False，
        由调用方退化成普通 decode。绝不抢占本批自己的序列 —— 它们正在被处理，
        抢掉会让 spec_step 拿到已被回收的 block_table。
        """
        gamma = self.spec_config.gamma
        bs = self.config.block_size

        def extra(seq: Sequence) -> int:
            # ★ 按 γ+1 预留，不是 γ：一轮最多产出 n_acc+1 个 token（全接受时是
            #   γ 个草稿 + 1 个 bonus）。只按 γ 算的话，当 L+γ 恰好是块边界整数倍时
            #   会少一块，正好撞上步 6 追加时的 assert。
            want = (len(seq.token_ids) + gamma + 1 + bs - 1) // bs
            return max(0, want - len(seq.block_table))

        while True:
            if sum(extra(s) for s in seqs) <= len(self.block_manager.free_block_ids):
                return True
            victim = next((s for s in reversed(self.scheduler.running)
                           if s not in seqs), None)
            if victim is None:
                return False
            self.scheduler.preempt(victim)

    @torch.inference_mode()
    def _prefill_with_mtp_warmup(self, seqs: list[Sequence]) -> list[int]:
        """prefill 前向 + 采样，同时把 hidden 交给 spec_runner.on_prefill。

        ★ 为什么不能直接用 model_runner.run：它内部只返回采样出的 token，
          hidden 在函数里就被丢掉了。MTP 需要那个 hidden（见 on_prefill）。
          这里复刻 run_model 的 prefill 分支 —— 只多做"把 hidden 留下来"这一件事。
        """
        runner = self.model_runner
        input_ids, positions = runner.prepare_prefill(seqs)
        ids_t = torch.tensor(input_ids, device=runner.device)
        pos_t = torch.tensor(positions, device=runner.device)

        temperatures = runner.prepare_sample(seqs)
        hidden = runner.model(ids_t, pos_t)

        # 采样只用每条序列的最后一个位置（同 run_model 的 prefill 分支）
        cu = get_context().cu_seqlens_q.tolist()
        last_indices = torch.tensor([cu[i + 1] - 1 for i in range(len(seqs))],
                                    device=runner.device)
        logits = runner.model.compute_logits(hidden[last_indices])
        token_ids = runner.sample(logits, temperatures)

        # ★ 必须在 sample 之后、context 还没被别人改掉之前调（on_prefill 要读 cu_seqlens_q）
        self.spec_runner._prefill_hidden = hidden
        self.spec_runner.on_prefill(seqs, ids_t, pos_t)
        return token_ids

    def _postprocess_spec(self, seqs: list[Sequence], tokens_all: list[list[int]]) -> None:
        """多 token 版的 postprocess。

        ★ 不能直接复用 scheduler.postprocess —— 它假设"每条序列本步只产出 1 个 token"
          （postprocess 里 `seq.append_token(token_ids[i])` 是单个）。
          投机解码一步吐 1..γ+1 个，结束判定、块追加都要按多 token 处理。

        注意 spec_step 内部已经把 token 写进 seq.token_ids 并补好了块
        （见 spec_runner TODO 步骤 6），所以这里只做【结束判定与资源回收】，
        不再 append —— 重复 append 会让序列长度翻倍。
        """
        eos = self.scheduler.eos
        for seq, tokens in zip(seqs, tokens_all):
            keep = self.spec_runner.check_finished(seq, tokens, eos)

            if keep < len(tokens):
                # eos 或 max_tokens 落在本轮中间：把多出来的 token 撤掉
                from nanovllm.spec.rollback import rollback_sequence
                over = len(tokens) - keep
                rollback_sequence(seq, len(seq.token_ids) - over, self.block_manager)

            finished = (
                keep < len(tokens)
                or (tokens and tokens[keep - 1] == eos and not seq.sampling_params.ignore_eos)
                or len(seq.token_ids) >= seq.sampling_params.max_tokens
            )
            if finished:
                seq.status = SequenceStatus.FINISHED
                self.scheduler.running.remove(seq)
                self.block_manager.deallocate(seq)
                if self.scheduler.state_pool is not None:
                    self.scheduler.state_pool.release(seq.seq_id)
                self.draft_runner.release(seq.seq_id)
                # 清掉 _last_hidden 里这条序列的残留（否则长跑缓慢涨显存）
                self.spec_runner.release(seq.seq_id)

    def spec_stats(self) -> dict:
        """接受率 / 平均产出长度 / 各阶段耗时。bench 脚本读它。"""
        if self.spec_runner is None:
            return {}
        s = self.spec_runner.stats
        out = s.summary()
        out["theoretical_mean_len"] = round(
            s.theoretical_mean_len(self.spec_config.gamma), 3)
        return out

    def exit(self) -> None:
        if self.spec_runner is not None:
            self.draft_runner.exit()
        super().exit()
