"""Standalone per-layer/per-head KV compaction; never submit its state to Scheduler.

Logical RoPE positions and physical cache lengths are intentionally independent.
The underlying KV pool remains allocated: released pages become reusable, not
returned to CUDA. Kept K already contains RoPE and is copied without re-rotation.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from nanovllm.utils.context import set_context, reset_context
from .target_scorer import TargetImportanceScorer


def _forget_page_metadata(manager, block_ids):
    owned = set(block_ids)
    # Prefix caching is disabled, but the existing allocator still records hashes.
    for key, block_id in list(manager.hash_to_block_id.items()):
        if block_id in owned:
            del manager.hash_to_block_id[key]
    for block_id in owned:
        manager.blocks[block_id].hash = -1
        manager.blocks[block_id].token_ids = []


@torch.inference_mode()
def compact_paged_kv(engine, seq, keep_indices, *, prompt_tokens: int):
    """Pack to the leading owned pages, then release surplus pages.

    keep_indices: [layers, KV heads, kept tokens], ORIGINAL prompt positions.
    Each layer is gathered to scratch before any overlapping destination write.
    The caller owns seq and must deallocate it even if this operation fails.
    """
    cfg, manager = engine.config, engine.block_manager
    cache = engine.model_runner.kv_cache  # [layers,2,blocks,block_size,heads,dim]
    if cfg.enable_prefix_cache or manager.enable_prefix_cache:
        raise ValueError("Compacted head-specific KV cannot be used with prefix caching")
    if (cache.ndim != 6 or keep_indices.ndim != 3 or keep_indices.dtype != torch.long
            or keep_indices.shape[:2] != (cache.shape[0], cache.shape[4])):
        raise ValueError("Invalid KV pool or per-layer/head keep indices")
    kept = keep_indices.shape[2]
    if type(prompt_tokens) is not int or not 1 <= prompt_tokens <= len(seq):
        raise ValueError("Invalid original prompt length")
    if kept and ((keep_indices < 0).any() or (keep_indices >= prompt_tokens-1).any()):
        raise ValueError("Keep positions must exclude the last prompt token and all draft tokens")
    if kept > 1 and not (keep_indices[...,1:] > keep_indices[...,:-1]).all():
        raise ValueError("Keep positions must be unique and chronological per head")
    old_blocks = list(seq.block_table)
    if (len(old_blocks) != seq.num_blocks or len(set(old_blocks)) != len(old_blocks)
            or any(b not in manager.used_block_ids or manager.blocks[b].ref_count != 1 for b in old_blocks)):
        raise RuntimeError("Compaction requires a complete, exclusively owned allocation")
    if cache.shape[3] != cfg.block_size or kept > len(seq):
        raise ValueError("Invalid block size or retained length")
    device = cache.device
    table = torch.tensor(old_blocks, device=device, dtype=torch.long)
    positions = torch.arange(kept,device=device)
    destination = table[positions // cfg.block_size] * cfg.block_size + positions % cfg.block_size
    heads = torch.arange(cache.shape[4],device=device)[None,:]
    for layer in range(cache.shape[0]):
        selected = keep_indices[layer].to(device).T  # [kept,heads]
        source = table[selected // cfg.block_size] * cfg.block_size + selected % cfg.block_size
        key = cache[layer,0].view(-1,cache.shape[4],cache.shape[5])
        value = cache[layer,1].view_as(key)
        # Advanced indexing produces independent scratch tensors (overlap-safe).
        selected_key, selected_value = key[source,heads], value[source,heads]
        key.index_copy_(0,destination,selected_key)
        value.index_copy_(0,destination,selected_value)
    # Finish all gather/copy operations before making source pages reusable.
    if cache.is_cuda:
        torch.cuda.synchronize(device)
    _forget_page_metadata(manager,old_blocks)
    keep_blocks = (kept + cfg.block_size-1)//cfg.block_size
    released = old_blocks[keep_blocks:]
    for block_id in released:
        manager.blocks[block_id].ref_count = 0
        manager._deallocate_block(block_id)
    seq.block_table[:] = old_blocks[:keep_blocks]
    return {"prefill_pages":len(old_blocks),"compacted_pages":keep_blocks,
            "released_pages":len(released),"retained_tokens":kept,
            "free_pages_after_compaction":len(manager.free_block_ids)}


class CompressedSession:
    """Live single-request KV owned by StandaloneKVGenerator.prepare's context."""

    def __init__(self, engine, seq, prompt_tokens, keep_indices, stats):
        self.engine, self.seq = engine, seq
        self.keep_indices = keep_indices  # CPU original positions, per layer/head
        self.cache_length = keep_indices.shape[-1]
        self.next_position = prompt_tokens-1
        self.stats = stats
        self.trace = []
        self.closed = False
        self.failed = False

    @torch.inference_mode()
    def advance(self, token_id: int):
        """Append one real token at its original RoPE position, return its logits."""
        if self.closed or self.failed:
            raise RuntimeError("Compressed session is closed or failed")
        cfg, manager = self.engine.config, self.engine.block_manager
        if type(token_id) is not int or not 0 <= token_id < cfg.hf_config.vocab_size:
            raise ValueError("Invalid token ID")
        if self.next_position >= cfg.max_model_len:
            raise ValueError("Original position exceeds the model context limit")
        if self.cache_length >= cfg.num_kvcache_blocks * cfg.block_size:
            raise ValueError("Compressed KV pool is full")
        needed_pages = (self.cache_length+1+cfg.block_size-1)//cfg.block_size
        try:
            while len(self.seq.block_table) < needed_pages:
                if not manager.free_block_ids:
                    raise RuntimeError("No free page for compressed decode")
                block_id = manager.free_block_ids[0]
                manager._allocate_block(block_id)
                self.seq.block_table.append(block_id)
                _forget_page_metadata(manager,[block_id])
            block_id = self.seq.block_table[self.cache_length//cfg.block_size]
            slot = block_id*cfg.block_size + self.cache_length%cfg.block_size
            device = self.engine.model_runner.kv_cache.device
            set_context(is_prefill=False,slot_mapping=torch.tensor([slot],device=device),
                        block_tables=[list(self.seq.block_table)],context_lens=[self.cache_length+1])
            model = self.engine.model_runner.model
            hidden = model(torch.tensor([token_id],device=device),
                           torch.tensor([self.next_position],device=device))
            logits = model.compute_logits(hidden)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite compressed decode logits")
            self.trace.append({"position":self.next_position,"cache_write_index":self.cache_length,
                               "physical_slot":slot,"pages":len(self.seq.block_table)})
            self.cache_length += 1
            self.next_position += 1
            return logits
        except Exception:
            self.failed = True
            raise
        finally:
            reset_context()


@dataclass
class CompressedGeneration:
    token_ids: tuple[int,...]
    stop_reason: str
    cache_stats: dict
    decode_trace: list[dict]


class StandaloneKVGenerator(TargetImportanceScorer):
    """Target-only compression + greedy decode. Draft IDs come from stage 2.

    Reuses the existing model, Attention and page pool; does not enqueue requests
    into the continuous-batching scheduler or advertise prefix-cache integration.
    All generated tokens are retained; compression is performed once on the prompt.
    """

    @contextmanager
    def prepare(self, prompt_token_ids, draft_token_ids, *, before_compaction=None):
        prompt, draft = tuple(prompt_token_ids), tuple(draft_token_ids)
        if not prompt:
            raise ValueError("Prompt must not be empty")
        # Short prompts require no compression or draft-guided scoring.
        effective_draft = draft if len(prompt)-1 > self.config.max_capacity_prompt else ()
        with self._prefill_sequence(prompt+effective_draft) as seq:
            session = None
            try:
                result = self._score_allocated(prompt,effective_draft,seq)
                keep = torch.stack([r.keep_prompt_indices for r in result.layers])
                if before_compaction is not None:
                    # Diagnostic observer only; must not modify the live KV/state.
                    before_compaction(self.engine,seq,keep)
                stats = compact_paged_kv(self.engine,seq,keep,prompt_tokens=len(prompt))
                stats.update(prompt_tokens=len(prompt),lookahead_tokens=len(effective_draft),
                             selection_applied=not result.layers[0].bypassed)
                session = CompressedSession(self.engine,seq,len(prompt),keep,stats)
                yield session
            finally:
                if session is not None:
                    session.closed = True
                _forget_page_metadata(self.engine.block_manager,seq.block_table)

    def generate(self, prompt_token_ids, draft_token_ids, *, max_new_tokens: int = 256):
        prompt = tuple(prompt_token_ids)
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        cfg = self.engine.config
        kept = min(max(0,len(prompt)-1),self.config.max_capacity_prompt)
        if len(prompt)+max_new_tokens > cfg.max_model_len:
            raise ValueError("Prompt + output exceeds original context capacity")
        if kept+max_new_tokens > cfg.block_size*cfg.num_kvcache_blocks:
            raise ValueError("Retained history + output exceeds the KV page budget")
        with self.prepare(prompt,draft_token_ids) as session:
            token = prompt[-1]
            generated = []
            reason = "length"
            for _ in range(max_new_tokens):
                logits = session.advance(token)
                token = logits[0].argmax().item()
                generated.append(token)
                if token == cfg.eos:
                    reason = "eos"
                    break
            return CompressedGeneration(tuple(generated),reason,dict(session.stats),list(session.trace))
