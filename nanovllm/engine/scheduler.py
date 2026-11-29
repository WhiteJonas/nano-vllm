"""调度器 —— 组 prefill / decode 批，block 不够时抢占。

骨架：双队列 + schedule/preempt/postprocess 的接线给好，预算与抢占逻辑留 TODO。
v3 与 v2 此文件一致——连续批调度是单卡也完整成立的核心，和你的调度研究直接相关。

调度核心（和 vLLM 一致的两阶段）：
  - 优先组 prefill 批：从 waiting 取序列，受 max_num_seqs、token 预算、
    block 是否够（can_allocate）三重约束，分配块、转 RUNNING。
  - 没有可 prefill 的就组 decode 批：running 里每个序列各推进一步；
    block 不够时从 running 队尾抢占（preempt）一个序列回 waiting。
"""

from __future__ import annotations

from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:
    def __init__(self, config: Config, block_manager: BlockManager, policy=None,
                 state_pool=None):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_manager = block_manager
        # Qwen3.5 线性注意力的 state 行分配器（非 3.5 模型为 None）。
        # 行号的生命周期和 block 完全一致，所以释放 block 的地方都要跟着释放行号。
        self.state_pool = state_pool
        self.enable_laps_scheduler = getattr(config, "enable_laps_scheduler", False)
        self.laps_length_threshold = getattr(config, "laps_length_threshold", 256)
        if type(self.laps_length_threshold) is not int or self.laps_length_threshold <= 0:
            raise ValueError("laps_length_threshold 必须是正整数")
        # waiting 保持唯一事实来源，兼容既有调用方直接移除/取消请求。
        # 每轮重建子队列，避免取消和抢占留下过期条目。
        self.short_queue: deque[Sequence] = deque()
        self.long_queue: deque[Sequence] = deque()
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        # 可插拔调度策略：决定 waiting 队列的 prefill 出队顺序。None -> FCFS。
        if policy is None:
            from nanovllm.engine.policy import FCFS
            policy = FCFS()
        self.policy = policy

    def add(self, seq: Sequence) -> None:
        self.policy.on_arrival(seq)
        self.waiting.append(seq)

    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def schedule(self) -> tuple[Sequence, bool] | None:
        """返回 (本步要跑的序列列表, isprefill)。      """
        seq_list = []
        is_prefill = False
        num_batched_tokens = 0
        num_seqs = 0

        if self.waiting:
            if self.enable_laps_scheduler:
                self.short_queue = deque(s for s in self.waiting
                                         if s.num_prompt_tokens <= self.laps_length_threshold)
                self.long_queue = deque(s for s in self.waiting
                                        if s.num_prompt_tokens > self.laps_length_threshold)
                queues = (self.short_queue, self.long_queue)
            else:
                queues = (self.waiting,)
            for queue in queues:
                seq_list = self._admit_prefill(queue)
                if seq_list:
                    # 只执行选中的一个类别，不能用长请求填充短批的余量。
                    is_prefill = True
                    break

        if(is_prefill): return (seq_list, True)

        if self.running:
            # 走到这里说明本步没 admit 任何 prefill（否则上面已 return），
            # 两个预算计数器都该从零起 —— 显式重置，不依赖"上面没加过"这个巧合。
            num_seqs = 0
            num_batched_tokens = 0
            for seq in self.running:
                if num_seqs + 1 > self.max_num_seqs: break
                if num_batched_tokens + 1 > self.max_num_batched_tokens: break

                seq_list.append(seq)
                num_batched_tokens += 1
                num_seqs += 1

            return (seq_list, False)

        return None

    def _admit_prefill(self, queue) -> list[Sequence]:
        """复用同一套准入约束；policy 仅决定选中队列内部的顺序。"""
        admitted = []
        num_tokens = 0
        num_live = len(self.running)
        for seq in self.policy.order_waiting(list(queue)):
            if num_live >= self.max_num_seqs:
                break
            if not self.block_manager.can_allocate(seq):
                continue
            # 分类用原始 prompt；预算仍计算本轮实际完整重算长度，含抢占后的输出。
            if num_tokens + len(seq.token_ids) > self.max_num_batched_tokens:
                continue
            self.block_manager.allocate(seq)
            num_tokens += len(seq.token_ids)
            num_live += 1
            admitted.append(seq)
            self.running.append(seq)
            seq.status = SequenceStatus.RUNNING
        for seq in admitted:
            self.waiting.remove(seq)
            if queue is not self.waiting:
                queue.remove(seq)
        return admitted

    def preempt(self, seq: Sequence) -> None:
        """抢占：释放该序列的块、状态回 WAITING、放回 waiting 队首。     """
        self.block_manager.deallocate(seq)
        # 线性 state 行一并归还：该序列回 waiting 后会重新 prefill，
        # 那时 acquire 重新给一行并清零 —— 这正是正确行为（重算必须从空状态起算）。
        if self.state_pool is not None:
            self.state_pool.release(seq.seq_id)
        seq.status = SequenceStatus.WAITING
        self.waiting.appendleft( seq )
        self.running.remove( seq )

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> None:
        """把本步采样出的 token 写回序列，处理结束判定。        """
        for i in range(len(seqs)):
            seq = seqs[i]

            seq.append_token(token_ids[i])
            # ★ ignore_eos=True 时 eos 不该让序列结束（bench_harness 用它强制
            #   生成满 output_len，保证 trace 可复现、时长可控）。
            #   max_tokens 仍生效（本引擎语义是【总长度】，含 prompt）。
            eos_stop = token_ids[i] == self.eos and not seq.sampling_params.ignore_eos
            if eos_stop or len(seq.token_ids) >= seq.sampling_params.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.running.remove(seq)
                self.block_manager.deallocate(seq)
                if self.state_pool is not None:
                    self.state_pool.release(seq.seq_id)
                continue

            # ★ 本步中被抢占过的序列（block_table 已空）不能再走块管理：
            #   块已归还，token 也已经追加进序列，等它重新 prefill 时会连这个
            #   token 一起重算 —— 这里什么都不用做。
            #   不能往下走的原因：can_append 只看"有没有空闲块"，block_table 为空
            #   时它照样返回 True；而 may_append 需要【一个已存在的尾块】才能写，
            #   两者对空 block_table 的判断不一致 -> may_append 里 block_table[-1] 崩。
            if not seq.block_table:
                continue

            # 追加块；不够就从 running 队尾抢占别的序列腾地方。
            # ★ 受害者要排除【本批全部】序列，不只是自己：本批其它序列马上也要
            #   走这段逻辑，抢掉它们会让它们变成上面那种"空 block_table"状态。
            #   （原实现抢 running[-1]，既可能抢到自己也可能抢到同批的别人。）
            while not self.block_manager.can_append(seq):
                victim = next((s for s in reversed(self.running) if s not in seqs), None)
                if victim is None:
                    # 只剩本批自己：抢占自己（回 waiting 重新 prefill），本轮不再追加
                    self.preempt(seq)
                    break
                self.preempt(victim)
            else:
                self.block_manager.may_append(seq)

    def finished_seqs(self, seqs: list[Sequence]):
        finished_seqs = []
        for seq in seqs:
            if seq.is_finished():
                finished_seqs.append(seq)

        return finished_seqs

