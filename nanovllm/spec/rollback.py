"""分页 KV 回滚 —— 草稿被拒后把序列和它的 block_table 退回正确位置。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
两个坑（都是静默错误，输出通顺但结果不对，面试主动讲能加分）：

坑 1 — 脏块必须从 hash_to_block_id 摘掉。
  block_manager.may_append 在块被填满时会算 hash 并登记（block_manager.py:188-196）。
  verify 期间候选 token 可能刚好把某块填满并登记；这些 token 之后被拒，
  那个 hash 对应的块里就含【被拒绝的 token】。后续序列前缀命中它 -> 读到脏数据。
  这和 README 里那个 causal mask bug 是同一类错误：不做逐 token 对比根本发现不了。

坑 2 — 别急着还块。
  下一轮 verify 马上又要写回去。块内回退只改 token_ids 长度即可；
  只有真的跨块回退（num_blocks 变少）才归还尾块，避免每轮都在块边界抖动。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

本文件不依赖模型，可用假 block_manager 单测（test_spec_decode.py 第 4 组）。
"""

from __future__ import annotations

from nanovllm.engine.sequence import Sequence


def rollback_sequence(seq: Sequence, target_len: int, block_manager) -> None:
    """把序列回退到 target_len 个 token，同步修正 block_table 与前缀缓存表。

    seq:        要回退的序列（token_ids 长度当前 > target_len）
    target_len: 回退后的 token 总数（prompt + 已确认的输出）
    block_manager: BlockManager 实例

    调用时机：verify 之后，已知 num_accepted，需要把"多推进的那几个 token"撤掉。
    注意 verify 阶段我们把 γ+1 个候选都追加进了 seq.token_ids（为了复用
    prepare_prefill 组批），所以这里几乎每轮都要调一次。

    TODO：
      1) 边界：assert target_len >= seq.num_prompt_tokens
         （prompt 永远不能被回滚掉 —— 真发生说明 num_accepted 算错了）
         若 target_len == len(seq.token_ids)：直接 return（全接受，无需回滚）

      2) 先处理脏块（★ 必须在截断 token_ids 之前做，因为要用当前的 block_table）：
         调 _purge_dirty_hashes(seq, target_len, block_manager)

      3) 截断 token 序列：
         seq.token_ids = seq.token_ids[:target_len]
         seq.last_token = seq.token_ids[-1]

      4) 按新长度算需要几块，归还多出来的尾块（坑 2：只在真的变少时还）：
         new_num_blocks = (target_len + block_size - 1) // block_size
         while len(seq.block_table) > new_num_blocks:
             block_id = seq.block_table.pop()
             block = block_manager.blocks[block_id]
             block.ref_count -= 1
             if block.ref_count == 0:
                 block_manager._deallocate_block(block_id)

      5) 修正新尾块的 token_ids 列表（block.token_ids 用于算 hash）：
         尾块内被撤掉的 token 要从 block.token_ids 里去掉，
         否则下次 may_append 填满时算出的 hash 是错的（含已撤销的 token）。

    ★ 顺序很关键：2 必须在 3 之前（要读旧 block_table 和旧 token_ids 判断哪些块脏了），
      4 必须在 3 之后（要用新长度算块数）。写乱了不会报错，会静默留下脏块。
    """
    assert target_len >= seq.num_prompt_tokens, (
        f"回滚到 {target_len} 会吃掉 prompt（prompt 长 {seq.num_prompt_tokens}）——"
        "说明 num_accepted 算错了"
    )
    if target_len == len(seq.token_ids):
        return                      # 全接受，无需回滚（也别去动尾块 token_ids）
    assert target_len < len(seq.token_ids), (
        f"target_len={target_len} 比当前长度 {len(seq.token_ids)} 还大，回滚方向反了"
    )

    _purge_dirty_hashes(seq, target_len, block_manager)

    seq.token_ids = seq.token_ids[:target_len]
    seq.last_token = seq.token_ids[-1]
    block_size = block_manager.block_size

    now_num_blocks = (target_len + block_size - 1) // block_size

    while len(seq.block_table) > now_num_blocks:
        block_id = seq.block_table.pop()
        block = block_manager.blocks[block_id]

        block.ref_count -= 1

        if block.ref_count == 0:
            block_manager._deallocate_block(block_id)

    # 修正新尾块的 token_ids（它是算 hash 的输入，留着被撤销的 token 会算出错的 hash）。
    # ★ 用 last_block_id，不是上面 while 循环的残留变量 block_id ——
    #   while 一次都没执行时那个变量根本不存在（NameError），执行过则指向已归还的块。
    if seq.block_table:
        remainder = target_len - block_size * (len(seq.block_table) - 1)
        last_block_id = seq.block_table[-1]
        last_block = block_manager.blocks[last_block_id]
        last_block.token_ids = last_block.token_ids[:remainder]

def _purge_dirty_hashes(seq: Sequence, target_len: int, block_manager) -> None:
    """把"内容包含将被撤销 token"的块从前缀缓存表里摘掉（坑 1）。

    判据：块的 token 区间 [i*block_size, (i+1)*block_size) 与被撤销区间
    [target_len, len(seq.token_ids)) 有交集 -> 这个块脏了。

    TODO：
      block_size = block_manager.block_size
      first_dirty_block = target_len // block_size      # 含 target_len 那个位置的块
      for i in range(first_dirty_block, len(seq.block_table)):
          block = block_manager.blocks[seq.block_table[i]]
          if block.hash != -1:
              block_manager.hash_to_block_id.pop(block.hash, None)
              block.hash = -1

    ★ 为什么从 target_len // block_size 起（而不是 +1）：
      target_len 这个位置本身还没被写（token 下标 0..target_len-1 保留），
      但含它的那个块里有下标 >= target_len 的脏 token。举例 block_size=4、
      target_len=6：块 1 覆盖下标 4..7，其中 6、7 要撤 -> 块 1 脏。6//4 = 1 ✓

    ★ 用 pop(hash, None) 而不是 del：同一个 hash 可能已被别的序列的块顶替掉
      （hash_to_block_id[h] 现在指向别人），直接 del 会 KeyError。
      更严谨的做法是先检查 hash_to_block_id.get(block.hash) == block.block_id
      再摘 —— 否则可能把别人的有效登记误删。建议按这个严谨版本写。
    """
    block_size = block_manager.block_size
    first_block_id = target_len // block_size
    for i in range(first_block_id, len(seq.block_table) ) :
        block_id = seq.block_table[i]
        block = block_manager.blocks[block_id]

        h = block.hash
        # ★ 比的是 hash 表里登记的 block_id，不是循环下标 i ——
        #   拿 i 去比几乎永远不相等，脏 hash 就留在表里了（静默脏块，
        #   后续序列前缀命中它会读到含被拒 token 的 KV）。
        if h != -1 and block_manager.hash_to_block_id.get(h) == block_id:
            block_manager.hash_to_block_id.pop(h, None)
        # 无论登记是否被别人顶替，本块的 hash 都已失效，必须清掉：
        # 留着它 may_append 会拿它当 prefix_hash 去算下一块，算出错的链式 hash。
        block.hash = -1

def rollback_draft(seq_draft_len: dict[int, int], accepted_len: dict[int, int],
                   draft_runner) -> None:
    """回滚 draft 模型自己的 KV。

    ★ "两个 cache 都要回滚"的那一半 —— 只回滚 target 是最常见的漏写。
      draft 在本轮连续跑了 γ 步，它的 KV 里也有 γ 个 token；被拒的那些要撤掉。

    seq_draft_len: seq_id -> draft 侧当前 token 数
    accepted_len:  seq_id -> 本轮确认后的 token 数
    draft_runner:  DraftRunner 实例（持有自己的 block_manager）

    TODO：
      对每个 seq_id，若 seq_draft_len > accepted_len：
          用 draft_runner 侧的 Sequence 对象和 block_manager 调 rollback_sequence

    ★ draft 侧不需要处理脏 hash：DraftRunner 建 BlockManager 时
      enable_prefix_cache=False（草稿本来就是要被丢弃的，缓存它没意义且会污染）。
      这是骨架里已经定好的，见 draft_runner.py。
    """
    for seq_id, draft_len in seq_draft_len.items():
        acc_len = accepted_len[seq_id]
        if acc_len >= draft_len: continue

        seq = draft_runner.mirror[seq_id]

        rollback_sequence(seq, acc_len, draft_runner.block_manager)
