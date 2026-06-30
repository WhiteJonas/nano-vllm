from __future__ import annotations

from collections import deque

import xxhash  # 也可换 hashlib；要快用 xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence

class Block:
    """一个物理 KV 块的元数据（不含真实 KV 张量，张量在 model_runner 的池子里）。"""
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0          # 有多少序列在用这个块（前缀共享 -> >1）
        self.hash = -1              # 块内容 hash（满块才算；-1 表示未定）
        self.token_ids: list[int] = []

    def update(self, hash_: int, token_ids: list[int]) -> None:
        self.hash = hash_
        self.token_ids = token_ids

    def reset(self) -> None:
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []

class BlockManager:
    """管理物理块池 + 前缀缓存表。"""
    def __init__(self, num_blocks: int, block_size: int, enable_prefix_cache: bool = True):
        self.block_size = block_size
        self.enable_prefix_cache = enable_prefix_cache   # 关掉则不做前缀匹配，每次全量 prefill
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # 空闲块号队列（左端取、右端还）
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
        # 前缀缓存：块内容 hash -> 物理块号
        self.hash_to_block_id: dict[int, int] = {}
        # 统计：前缀缓存累计命中的 token 数（benchmark 用）
        self.num_cached_tokens_total = 0

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix_hash: int = -1) -> int:
        """算一个满块的内容 hash，把前缀 hash 串进去（保证"相同前缀+相同块"才命中）。

        """
        h = xxhash.xxh64()
        if prefix_hash != -1:
            h.update(prefix_hash.to_bytes(8, "little"))
        h.update(np.array(token_ids, dtype=np.int32).tobytes())
        return h.intdigest()

    # ---- 块分配 / 回收的内部小工具 ----
    def _allocate_block(self, block_id: int) -> Block:
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        block = self.blocks[ block_id ]
        block.reset()
        return block

    def _deallocate_block(self, block_id: int) -> None:
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # ---- 对调度器暴露的接口 ----
    def can_allocate(self, seq: Sequence) -> bool:
        now_num = seq.num_blocks
        if not self.enable_prefix_cache:
            return now_num <= len(self.free_block_ids)
        prefix_hash = -1
        for i in range(seq.num_blocks):
            token_ids = seq.block(i)
            if( len(token_ids) < self.block_size ) : break

            now_hash = self.compute_hash( token_ids, prefix_hash)
            prefix_hash = now_hash
            if not now_hash in self.hash_to_block_id: break

            if  self.hash_to_block_id[ now_hash ] in self.used_block_ids: now_num -= 1

        return now_num <= len(self.free_block_ids)

    def allocate(self, seq: Sequence) -> None:
        """给序列分配块，同时做前缀缓存匹配。"""
        if not self.can_allocate(seq): return

        prefix_hash = -1
        cached_blocks = 0

        loop_end = (seq.num_blocks - 1) if self.enable_prefix_cache else 0
        for i in range(loop_end):
            token_ids = seq.block(i)
            if (len(token_ids) < self.block_size): break

            now_hash = self.compute_hash(token_ids, prefix_hash)

            if now_hash in self.hash_to_block_id:
                seq.num_cached_tokens += self.block_size
                self.num_cached_tokens_total += self.block_size

                block = self.blocks[ self.hash_to_block_id[ now_hash ]  ]
                seq.block_table.append( block.block_id )
                block.ref_count += 1

                if not block.block_id in self.used_block_ids:
                    self.free_block_ids.remove(block.block_id)
                    self.used_block_ids.add(block.block_id)

            else: break

            prefix_hash = now_hash
            cached_blocks += 1

        for i in range(cached_blocks, seq.num_blocks):
            block_id = self.free_block_ids[0]
            block = self._allocate_block(block_id)
            block.ref_count = 1
            seq.block_table.append( block_id )

            token_ids = seq.block(i)
            if (len(token_ids) < self.block_size):
                block.hash = -1
            else:
                now_hash = self.compute_hash(token_ids, prefix_hash)
                prefix_hash = now_hash
                block.hash = now_hash
                self.hash_to_block_id[now_hash] = block_id

    def deallocate(self, seq: Sequence) -> None:
        """序列结束：逆序释放它的块。"""
        for i in range(len(seq.block_table) - 1, -1, -1):
            block_id = seq.block_table[i]
            block = self.blocks[ block_id ]
            block.ref_count -= 1

            if block.ref_count == 0:
                self._deallocate_block(block_id)

        seq.block_table = []

    def can_append(self, seq: Sequence) -> bool:
        if seq.num_blocks <= len(seq.block_table): return True

        if (seq.num_blocks > len(seq.block_table) and self.free_block_ids): return True

        return False

    def may_append(self, seq: Sequence) -> None:
        """decode 出新 token 后，按需给序列追加一个块，并维护最后一块的 hash。

        """
        block_id = seq.block_table[-1]
        block = self.blocks[block_id]
        token_id = seq.token_ids[-1]

        #不需要开新的页
        if seq.num_blocks <= len(seq.block_table):
            block.token_ids.append(token_id)

            # 刚好填满了一个块，计算哈希
            if len(block.token_ids) == self.block_size:
                if len(seq.block_table) == 1:
                    block.hash = self.compute_hash(block.token_ids, -1)
                else:
                    pre_block_id = seq.block_table[-2]
                    pre_block = self.blocks[pre_block_id]
                    block.hash = self.compute_hash(block.token_ids, pre_block.hash)

                self.hash_to_block_id[block.hash] = block_id

        # 需要开新的页
        elif (seq.num_blocks > len(seq.block_table) and self.free_block_ids):
            block_id = self.free_block_ids[0]
            block = self._allocate_block(block_id)
            seq.block_table.append(block_id)

            block.token_ids.append(token_id)