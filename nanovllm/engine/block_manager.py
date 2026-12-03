"""块管理器 —— PagedAttention + Prefix Caching 的核心。

骨架：聚焦两件事
  1. PagedAttention：把 KV 切成固定大小的物理块，序列按需占块、结束归还，
     用 block_table 记录"逻辑顺序 -> 物理块号"。
  2. Prefix Caching：相同内容的块用 hash 索引复用——新序列若前缀和已有块内容
     一致，直接复用那些块（ref_count++），跳过这部分 prefill 计算。

核心算法（算 hash、命中判断、引用计数增减）留 TODO 给你填。
这是面试最该讲透的文件：vLLM 为什么分块、前缀怎么省算、引用计数何时释放。
v3 与 v2 此文件完全一致——单卡不影响块管理逻辑，这部分就是项目的核心卖点。
"""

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
        # TODO: 设置该块的 hash 和 token_ids（块被填满、可作前缀缓存键时调用）
        self.hash = hash_
        self.token_ids = token_ids

    def reset(self) -> None:
        # TODO: 块被重新分配时清空：ref_count=1, hash=-1, token_ids=[]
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

        TODO：
          - 用 xxhash，把 prefix_hash（上一块的 hash）和本块 token_ids 一起喂进去
          - 返回整数 hash
        """
        h = xxhash.xxh64()
        if prefix_hash != -1:
            h.update(prefix_hash.to_bytes(8, "little"))
        h.update(np.array(token_ids, dtype=np.int32).tobytes())
        return h.intdigest()

    # ---- 块分配 / 回收的内部小工具 ----
    def _allocate_block(self, block_id: int) -> Block:
        # TODO: 从 free 取出该块，reset，移入 used，返回
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        block = self.blocks[ block_id ]
        block.reset()
        return block

    def _deallocate_block(self, block_id: int) -> None:
        # TODO: 该块 ref 归零后，移出 used、放回 free
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # ---- 对调度器暴露的接口 ----
    def can_allocate(self, seq: Sequence) -> bool:
        # TODO: 空闲块是否够这个序列首次 prefill（按 seq.num_blocks，未计前缀命中也可保守判断）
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
            # ★ token_ids 必须记下来（不只是满块）：它是算 hash 的输入。
            #   漏了的话，跨"prompt/decode 边界"的那个块在 decode 填满时，
            #   may_append 只看到 decode 追加的那几个 token —— 既数不满 block_size
            #   （hash 永远不登记，前缀缓存白丢一个块），万一数满了算出的 hash
            #   还是错的（只覆盖了后半截 token）。属静默失效，不报错。
            block.token_ids = list(token_ids)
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
        """decode 追加一个 token 时，块够不够。

        ★ block_table 为空 -> 一律 False：这时序列是被抢占过、需要【重新 prefill】，
          不是"再要一块"能解决的。而 may_append 需要一个已存在的尾块才能写
          （block_table[-1]），从空表出发它做不到。
          这两个函数对空表判断不一致曾经导致：can_append 说"可以" -> 进 may_append
          -> block_table[-1] 崩（实测在块耗尽 + 抢占时必现）。
        """
        if not seq.block_table:
            return False
        if seq.num_blocks <= len(seq.block_table): return True

        if (seq.num_blocks > len(seq.block_table) and self.free_block_ids): return True

        return False

    def may_append(self, seq: Sequence) -> bool:
        """decode 出新 token 后，按需给序列追加一个块，并维护最后一块的 hash。

        返回: 是否成功（False = 需要新块但没有空闲块，什么都没做）。

        ★ 为什么要有返回值：以前没块时这里【两个分支都不进、静默返回】，
          调用方看不出失败。普通 decode 的 while not can_append 循环靠重新检查
          条件脱身，但 spec_runner.prepare_verify 里的
              while len(block_table) < num_blocks: may_append(seq)
          条件永远不变 -> 死循环挂住（实测 90 秒零推进，栈顶就在这一行）。
          返回布尔值让调用方能立刻发现并报错，而不是挂死。
        """
        assert seq.block_table, (
            f"序列 {seq.seq_id} 的 block_table 为空却要 may_append —— "
            "通常是它刚被抢占（块已归还）却又被当成 running 序列追加 token"
        )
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
            return True

        # 需要开新的页
        if self.free_block_ids:
            block_id = self.free_block_ids[0]
            block = self._allocate_block(block_id)
            seq.block_table.append(block_id)

            block.token_ids.append(token_id)
            return True

        return False        # 需要新块但没空闲块
