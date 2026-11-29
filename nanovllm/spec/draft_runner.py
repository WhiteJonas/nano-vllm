"""Draft 模型 runner —— 连续跑 γ 步产出候选 token 及其分布。

设计取舍：draft 独立持有一个 ModelRunner + BlockManager，而不是共用 target 的。
理由：
  - draft 的 KV 形状与 target 不同（层数/head 数都不一样），不可能共用一个池子
  - draft 的块【不该进前缀缓存】：草稿本来就是要被丢弃的，缓存它没意义，
    而且被拒的草稿块进了 hash 表就是脏数据源（见 rollback.py 坑 1）
    -> 所以这里 enable_prefix_cache=False，且 rollback 时不需要清 hash

★ 词表必须与 target 完全一致。不同 tokenizer 的话候选 token id 无意义 ——
  spec_engine 启动时会断言，别删那个断言。
"""

from __future__ import annotations

import torch

from nanovllm.config import Config
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.spec.rollback import rollback_sequence


class DraftRunner:
    """管理 draft 模型及其独立 KV 池。

    对外只有两个方法：
      reset_for(seqs)  —— 新一轮开始前，把 draft 侧序列同步到 target 的已确认状态
      draft_step(...)  —— 连续跑 γ 步，返回 (候选 token, 每步的概率分布)
    """

    def __init__(self, spec_config, target_config: Config):
        self.spec_config = spec_config
        self.gamma = spec_config.gamma

        # draft 的 Config 复用 target 的大部分设置，只换模型路径和显存比例。
        # ★ block_size 保持与 target 一致：两边的回滚逻辑共用 rollback_sequence，
        #   块大小不同的话"跨块边界"的判断要写两套，没必要。
        self.config = Config(
            model=spec_config.draft_model,
            block_size=target_config.block_size,
            gpu_memory_utilization=spec_config.draft_gpu_memory_utilization,
            num_kvcache_blocks=spec_config.draft_num_kvcache_blocks,
            enable_prefix_cache=False,          # ★ 见文件头
            max_num_seqs=target_config.max_num_seqs,
            max_num_batched_tokens=target_config.max_num_batched_tokens,
            max_model_len=target_config.max_model_len,
            eos=target_config.eos,
            device=target_config.device,
            dtype=target_config.dtype,
            tensor_parallel_size=1,             # draft 小，不切
        )

        self.model_runner = ModelRunner(self.config)
        self.block_manager = BlockManager(
            self.config.num_kvcache_blocks, self.config.block_size,
            enable_prefix_cache=False,
        )
        # target seq_id -> draft 侧的 Sequence（两边 token_ids 保持同步）
        self.mirror: dict[int, Sequence] = {}

    # ---- 与 target 侧同步 ----
    def reset_for(self, seqs: list[Sequence]) -> None:
        """把 draft 侧的镜像序列对齐到 target 的已确认 token。

        每轮 verify 结束后，target 侧的 token_ids 是"已确认"的真值。draft 侧可能
        比它长（上一轮草稿被拒的部分），也可能短（第一次见到这条序列）。

        TODO：
          对每条 seq：
            - 若 seq.seq_id 不在 mirror：新建一个 draft Sequence（token_ids 拷贝 target 的），
              block_manager.allocate 分块，记进 mirror。第一次要跑一次完整 prefill。
            - 若已在 mirror：比对长度
                draft 更长  -> rollback_sequence(mirror_seq, len(seq.token_ids), self.block_manager)
                draft 更短  -> 把缺的 token 追加，并标记需要补一次 prefill
                              （缺的 token = 上一轮 verify 确认但 draft 没见过的，
                                通常是 1..γ+1 个）
            - 同步 sampling_params（温度要跟 target 一致，否则 q 的分布对不上）

        ★ "draft 更短"是常态，不是异常：verify 一轮确认了 num_accepted+1 个 token，
          而 draft 只自己生成了 num_accepted 个（被拒那个位置 target 重采样了别的）。
          所以每轮都要把这些 token 喂给 draft 让它的 KV 跟上 —— 这次前向的成本
          要算进 draft_seconds 里（bench 要如实反映）。
        """
        need_prefill: list[Sequence] = []

        if getattr(self.model_runner, "is_qwen35", False):
            # Hybrid draft cannot recover a recurrent state from truncated KV alone.
            # Recompute its confirmed prefix to restore both conv and GDN state.
            for seq in seqs:
                self.release(seq.seq_id)
                mirror = Sequence(list(seq.token_ids), seq.sampling_params)
                self.block_manager.allocate(mirror)
                self.mirror[seq.seq_id] = mirror
                need_prefill.append(mirror)
            if need_prefill:
                self.model_runner.run_model(need_prefill, is_prefill=True)
                for mirror in need_prefill:
                    mirror.num_cached_tokens = len(mirror.token_ids)
            return

        for seq in seqs:
            mirror = self.mirror.get(seq.seq_id)

            if mirror is None:
                # 第一次见到这条序列：建镜像 + 分块 + 完整 prefill
                mirror = Sequence(list(seq.token_ids), seq.sampling_params)
                self.block_manager.allocate(mirror)
                self.mirror[seq.seq_id] = mirror
                need_prefill.append(mirror)
                continue

            # 温度要跟 target 一致，否则 q 的分布和 verify 时用的对不上
            mirror.sampling_params = seq.sampling_params

            if len(mirror.token_ids) > len(seq.token_ids):
                # draft 比 target 长：上一轮被拒的草稿，撤掉
                rollback_sequence(mirror, len(seq.token_ids), self.block_manager)
            elif len(mirror.token_ids) < len(seq.token_ids):
                # 常态：把上一轮 verify 确认但 draft 没见过的 token 补进去（1..γ+1 个）
                for tok in seq.token_ids[len(mirror.token_ids):]:
                    mirror.append_token(tok)
                    self.block_manager.may_append(mirror)
                need_prefill.append(mirror)

        if not need_prefill:
            return

        # 补一次 prefill 让 draft 的 KV 跟上。
        # ★ num_cached_tokens 要设成"已经算过 KV 的长度"，prepare_prefill 用它切 query。
        #   新建的序列 num_cached_tokens 由 allocate 里的前缀命中决定（这里关了前缀缓存
        #   所以是 0）；补 token 的序列则是"补之前的长度"。
        for mirror in need_prefill:
            if mirror.num_cached_tokens > len(mirror.token_ids) - 1:
                mirror.num_cached_tokens = len(mirror.token_ids) - 1
        self.model_runner.run_model(need_prefill, is_prefill=True)
        # prefill 之后这些 token 的 KV 都在池子里了
        for mirror in need_prefill:
            mirror.num_cached_tokens = len(mirror.token_ids)

    # ---- 核心：连续 γ 步 ----
    @torch.inference_mode()
    def draft_step(self, seqs: list[Sequence], gamma: int) -> tuple[list[list[int]], torch.Tensor]:
        """让 draft 连续自回归 γ 步。

        seqs: target 侧的序列（用 seq_id 找到 mirror）
        返回:
          cand:  [batch][gamma]           每条序列的 γ 个候选 token
          q_all: [batch, gamma, vocab]    每步的概率分布（★ 拒绝采样需要 q(x̂)，
                                           所以必须存分布，不能只存 token）

        TODO：
          for step in range(gamma):
              mirror_seqs = [self.mirror[s.seq_id] for s in seqs]
              logits, temps = self.model_runner.run_model(mirror_seqs, is_prefill=False)
              probs = softmax(logits.float() / temp)      # temp==0 时见下
              tok = 采样(probs)  或  argmax(probs)
              各 mirror_seq.append_token(tok)；block_manager.may_append(mirror_seq)
              记下 tok 和 probs

        ★ probs 必须 .float()：bf16 下 q(x̂) 的精度不够，接受概率 p/q 会系统性偏移，
          而接受率是本项目要报的核心指标（同 rejection.py 的注释）。

        ★ temperature == 0（greedy）时 q 是 one-hot。此时 p/q 要么是 p(x̂)（≤1，可能被拒）
          要么除零。所以 greedy 路径【不走拒绝采样】，走 verify_tokens(greedy=True)
          的 argmax 比对分支 —— 这也是数学上正确的做法（greedy 下 target 的分布就是
          one-hot，接受条件恰好退化成"两边 argmax 相同"）。
          此时 q_all 可以填 one-hot 或直接返回 None，由 spec_runner 按 greedy 分流。

        ★ 显存：q_all 是 [batch, gamma, vocab]。vocab 十万量级、batch 大时这个张量不小
          （batch=64, γ=5, vocab=150k, fp32 -> 180 MB）。可优化：拒绝采样只需要
          q 在【候选 token 那一个位置】的值 q(x̂)，以及被拒时的完整 q（用于残差分布）。
          先按完整分布跑通，优化时可以只存 q(x̂) 标量 + 惰性重算被拒那一步的完整分布。
          这条是个真实可讲的显存权衡，值得写进文档。
        """
        mirror_seqs = [self.mirror[s.seq_id] for s in seqs]
        cand_steps: list[torch.Tensor] = []
        q_steps: list[torch.Tensor] = []
        # temperature 逐序列可能不同；greedy 的那几条用 one-hot 填 q
        temps = torch.tensor(
            [float(s.sampling_params.temperature) for s in seqs],
            device=self.config.device, dtype=torch.float32,
        )
        greedy_rows = (temps == 0).nonzero(as_tuple=True)[0]
        denom = temps.clone()
        denom[greedy_rows] = 1.0                     # 占位，避免除零

        for _ in range(gamma):
            logits, _ = self.model_runner.run_model(mirror_seqs, is_prefill=False)
            # ★ .float()：bf16 下 q(x̂) 精度不够，接受概率 p/q 会系统性偏移，
            #   而接受率是本项目要报的核心指标。
            probs = torch.softmax(logits.float() / denom.unsqueeze(-1), dim=-1)

            tok = torch.multinomial(probs, num_samples=1).squeeze(-1)   # [batch]
            if greedy_rows.numel():
                # greedy 行：q 是 one-hot，且 token 取 argmax
                tok[greedy_rows] = probs[greedy_rows].argmax(-1)
                probs = probs.clone()
                probs[greedy_rows] = 0.0
                probs[greedy_rows, tok[greedy_rows]] = 1.0

            tok_list = tok.tolist()
            for mirror, t in zip(mirror_seqs, tok_list):
                mirror.append_token(t)
                # ★ 失败必须报错：草稿池不够时静默不追加块，下一步 prepare_decode
                #   按 block_table 算 slot 就会越界（或写脏别人的槽）。
                #   草稿池大小由 draft_num_kvcache_blocks 决定，太小就调大它。
                assert self.block_manager.may_append(mirror), (
                    f"draft 侧 KV 池块不足：序列 {mirror.seq_id} 需要 "
                    f"{mirror.num_blocks} 块、有 {len(mirror.block_table)} 块、"
                    f"空闲 {len(self.block_manager.free_block_ids)}。"
                    "调大 SpecDecodeConfig.draft_num_kvcache_blocks。"
                )
                # KV 已由本次前向写入，下一步的 query 只是这个新 token
                mirror.num_cached_tokens = len(mirror.token_ids) - 1

            cand_steps.append(tok)
            q_steps.append(probs)

        # 一次转换，别在循环里 .item()（那是 γ×B 次 GPU 同步）
        return (torch.stack(cand_steps, dim=1).tolist(),     # [batch][gamma]
                torch.stack(q_steps, dim=1))                 # [batch, gamma, vocab]

    def release(self, seq_id: int) -> None:
        """target 侧序列结束时，回收 draft 侧的镜像与块。"""
        seq = self.mirror.pop(seq_id, None)
        if seq is not None:
            self.block_manager.deallocate(seq)
            pool = getattr(self.model_runner, "state_pool", None)
            if pool is not None:
                pool.release(seq.seq_id)

    def exit(self) -> None:
        self.model_runner.exit()
