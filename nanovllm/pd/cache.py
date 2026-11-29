"""Rank-local KV serialization. Physical page IDs never cross the boundary."""
import torch


def page_count(tokens, size):
    return (tokens + size - 1) // size


def reserve(manager, seq, pages):
    if seq.block_table or pages <= 0:
        raise ValueError('Reservation requires an empty sequence and positive page count')
    if pages > len(manager.free_block_ids):
        raise RuntimeError('Insufficient decode pages; PD does not preempt requests')
    try:
        for _ in range(pages):
            block = manager.free_block_ids[0]
            manager._allocate_block(block)
            seq.block_table.append(block)
    except BaseException:
        manager.deallocate(seq)
        raise


@torch.inference_mode()
def export_pages(pool, seqs):
    """Return contiguous per-rank payload with zeroed unused tails."""
    size = pool.shape[3]
    blocks = [b for seq in seqs for b in seq.block_table[:page_count(seq.num_prompt_tokens, size)]]
    if not blocks or len(set(blocks)) != len(blocks):
        raise ValueError('PD export requires nonempty, exclusively owned prompt pages')
    payload = pool.index_select(2, torch.tensor(blocks, device=pool.device))
    offset = 0
    for seq in seqs:
        count = page_count(seq.num_prompt_tokens, size)
        tail = seq.num_prompt_tokens % size
        if tail:
            payload[:, :, offset + count - 1, tail:].zero_()
        offset += count
    return payload.contiguous()


@torch.inference_mode()
def import_pages(pool, seqs, payload):
    size = pool.shape[3]
    blocks = [b for seq in seqs for b in seq.block_table[:page_count(seq.num_prompt_tokens, size)]]
    expected = list(pool.shape)
    expected[2] = len(blocks)
    if list(payload.shape) != expected or payload.dtype != pool.dtype:
        raise ValueError('KV payload layout or dtype mismatch')
    if len(set(blocks)) != len(blocks):
        raise ValueError('Destination requests must have exclusive page ownership')
    pool.index_copy_(2, torch.tensor(blocks, device=pool.device), payload)
