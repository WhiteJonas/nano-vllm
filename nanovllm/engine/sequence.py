from __future__ import annotations

from enum import Enum, auto
from itertools import count

class SequenceStatus(Enum):
    WAITING = auto()    # 在等待队列
    RUNNING = auto()    # 正在 prefill / decode
    FINISHED = auto()   # 已结束

class Sequence:
    """一个请求的完整状态。"""

    block_size = 256                 # 类级默认，运行时被 Config 覆盖
    _counter = count()               # 自增 seq_id

    def __init__(self, token_ids: list[int], sampling_params=None):
        self.seq_id = next(Sequence._counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = list(token_ids)        # prompt + 已生成
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0              # 前缀缓存命中的 token 数（prefix caching）
        self.block_table: list[int] = []        # 该序列占用的物理块号（逻辑顺序）
        self.sampling_params = sampling_params
        self.last_token = token_ids[-1] if token_ids else None

    def __len__(self) -> int:
        return len(self.token_ids)

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_completion_tokens(self) -> int:
        return len(self.token_ids) - self.num_prompt_tokens

    @property
    def num_blocks(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def num_cached_blocks(self) -> int:
        return self.num_cached_tokens // self.block_size

    @property
    def last_block_num_tokens(self) -> int:
        return self.num_tokens - self.block_size * (self.num_blocks - 1)

    def block(self, i: int) -> list[int]:
        begin_id = i * self.block_size
        end_id = (i + 1) * self.block_size
        return self.token_ids[ begin_id : end_id ]

    def append_token(self, token_id: int) -> None:
        self.token_ids.append(token_id)
        self.last_token = token_id

    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED
