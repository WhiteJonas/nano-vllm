"""请求/序列数据结构 —— PagedAttention 版（带 block_table 与前缀缓存计数）。

骨架：字段 + 属性签名给全，块相关计算留 TODO。
这里的 block_table（逻辑块号列表）和 num_cached_tokens（前缀缓存命中的 token 数）
是 PagedAttention / PrefixCache 的核心，v3 完整保留。
"""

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
        # benchmark/研究用：真实输出长度（OracleSJF 的 ground truth）。真实请求为 None。
        self.true_output_len: int | None = None
        # 预测器写入的估计输出长度（PredictedSJF 用；便于事后统计预测误差）。
        self.predicted_output_len: float | None = None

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
        # TODO: 当前 token 数需要多少块（向上取整 num_tokens / block_size）
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def num_cached_blocks(self) -> int:
        # TODO: 已被前缀缓存命中的完整块数（num_cached_tokens // block_size）
        return self.num_cached_tokens // self.block_size

    @property
    def last_block_num_tokens(self) -> int:
        # TODO: 最后一个块里实际占了多少 token
        return self.num_tokens - self.block_size * (self.num_blocks - 1)

    def block(self, i: int) -> list[int]:
        # TODO: 返回第 i 个块对应的 token_ids 切片（用于算块 hash 做前缀匹配）
        begin_id = i * self.block_size
        end_id = (i + 1) * self.block_size
        return self.token_ids[ begin_id : end_id ]

    def append_token(self, token_id: int) -> None:
        # TODO: 追加一个生成的 token，更新 last_token
        self.token_ids.append(token_id)
        self.last_token = token_id

    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED
