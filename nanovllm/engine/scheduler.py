from __future__ import annotations

from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager

class Scheduler:
    def __init__(self, config: Config, block_manager: BlockManager):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_manager = block_manager
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def add(self, seq: Sequence) -> None:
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
            while(self.waiting):
                seq = self.waiting[0]
                if not self.block_manager.can_allocate(seq): break
                if num_seqs + 1 > self.max_num_seqs: break
                if num_batched_tokens + len(seq.token_ids) > self.max_num_batched_tokens: break

                self.block_manager.allocate(seq)
                seq_list.append(seq)
                is_prefill = True
                num_batched_tokens += len(seq.token_ids)
                num_seqs += 1
                self.waiting.popleft()
                self.running.append(seq)
                seq.status = SequenceStatus.RUNNING

        if(is_prefill): return (seq_list, True)

        if self.running:
            for seq in self.running:
                if num_seqs + 1 > self.max_num_seqs: break
                if num_batched_tokens + 1 > self.max_num_batched_tokens: break

                seq_list.append(seq)
                num_batched_tokens += 1
                num_seqs += 1

            return (seq_list, False)

        return None

    def preempt(self, seq: Sequence) -> None:
        """抢占：释放该序列的块、状态回 WAITING、放回 waiting 队首。     """
        self.block_manager.deallocate(seq)
        seq.status = SequenceStatus.WAITING
        self.waiting.appendleft( seq )
        self.running.remove( seq )

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> None:
        """把本步采样出的 token 写回序列，处理结束判定。        """
        for i in range(len(seqs)):
            seq = seqs[i]

            seq.append_token(token_ids[i])
            if token_ids[i] == self.eos or len(seq.token_ids) >= seq.sampling_params.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.running.remove(seq)
                self.block_manager.deallocate(seq)
                continue

            while not self.block_manager.can_append(seq):
                if len(self.running) > 1:
                    self.preempt(self.running[-1])  # 抢队尾
                else:
                    self.preempt(seq)
                    break

            self.block_manager.may_append(seq)

    def finished_seqs(self, seqs: list[Sequence]):
        finished_seqs = []
        for seq in seqs:
            if seq.is_finished():
                finished_seqs.append(seq)

        return finished_seqs

