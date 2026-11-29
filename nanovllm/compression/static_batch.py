"""Isolated static-batch experiment, with exclusive page ownership and no preemption.

All requests are prepared serially, then decoded as one fixed batch. This is
NOT continuous batching. Logical positions remain separate from compact KV
lengths. Neither Scheduler nor prefix cache may own any request during a run.
The same execution path is used for the uncompressed control.
"""

from dataclasses import dataclass
import time
from unittest.mock import patch

import torch

from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import set_context, reset_context, get_context
from .importance import ImportanceConfig
from .paged_cache import compact_paged_kv, _forget_page_metadata
from .target_scorer import TargetImportanceScorer


def pages_for(tokens, block_size):
    return (tokens + block_size - 1) // block_size


def required_pages(lengths, output_tokens, block_size, capacity=None, lookahead=64):
    """Peak pages for serial preparation followed by fixed-length batch decode.

    Full prefill supplies output #1, so its final KV has P+O-1 entries.
    Compressed replay supplies output #1, so its final KV has C+O entries.
    Reserve the worst-case lookahead even when draft EOS can occur earlier.
    """
    if not lengths or output_tokens <= 0 or block_size <= 0:
        raise ValueError("Nonempty lengths and positive output/block size required")
    live = peak = final = 0
    for length in lengths:
        if length <= 0:
            raise ValueError("Prompt lengths must be positive")
        if capacity is None:
            prefill = pages_for(length, block_size)
            retained = prefill
            final += pages_for(length + output_tokens - 1, block_size)
        else:
            kept = min(length - 1, capacity)
            extra = lookahead if length - 1 > capacity else 0
            prefill = pages_for(length + extra, block_size)
            retained = pages_for(kept, block_size)
            final += pages_for(kept + output_tokens, block_size)
        peak = max(peak, live + prefill)
        live += retained
    return max(peak, final)


class PageAdmissionError(RuntimeError):
    pass


def gather_static_batch_kv(k_cache, v_cache, block_tables, context_lens):
    """Vectorized paged gather, scoped to this experimental executor only.

    The address map is shared across layers of ONE forward context. Padding is
    masked exactly as in the original SDPA path; KV values are not transformed.
    Full and compressed controls both use this same routine.
    """
    ctx = get_context()
    if not hasattr(ctx, '_static_gather_map'):
        block_size = k_cache.shape[1]
        max_len = max(context_lens)
        max_blocks = pages_for(max_len, block_size)
        # Executors may reserve future decode pages. Only address live context;
        # use page zero for masked padding, never a future uninitialized page.
        live_tables = [list(row)[:pages_for(n, block_size)]
                       for row, n in zip(block_tables, context_lens)]
        if len(live_tables) != len(context_lens) or any(
                len(row) != pages_for(n, block_size)
                for row, n in zip(live_tables, context_lens)):
            raise ValueError('Insufficient block table for current context')
        table = torch.tensor([row+[0]*(max_blocks-len(row)) for row in live_tables],
                             dtype=torch.long,device=k_cache.device)
        positions = torch.arange(max_len,device=k_cache.device)
        slots = table[:,positions//block_size]*block_size+positions%block_size
        lens = torch.tensor(context_lens,device=k_cache.device)
        mask = (positions[None,:] < lens[:,None])[:,None,None,:]
        ctx._static_gather_map = (slots.reshape(-1),mask,len(context_lens),max_len)
    slots,mask,batch,max_len = ctx._static_gather_map
    heads,dim=k_cache.shape[-2:]
    key=k_cache.view(-1,heads,dim).index_select(0,slots).view(batch,max_len,heads,dim)
    value=v_cache.view(-1,heads,dim).index_select(0,slots).view(batch,max_len,heads,dim)
    return key,value,mask


@dataclass
class _Live:
    seq: object
    length: int
    position: int
    token: int
    output: list
    draft: list
    stats: dict


class StaticBatchKVGenerator(TargetImportanceScorer):
    def __init__(self, engine, config=ImportanceConfig()):
        cfg = engine.config
        if (cfg.hf_config.model_type != 'qwen3' or cfg.tensor_parallel_size != 1
                or cfg.enable_prefix_cache or cfg.with_mtp):
            raise ValueError('Static batch requires dense Qwen3, TP=1, no prefix/MTP')
        self.engine, self.config = engine, config

    def _assert_idle(self):
        e = self.engine
        if (not e.scheduler.is_finished() or e.block_manager.used_block_ids
                or len(e.block_manager.free_block_ids) != e.config.num_kvcache_blocks):
            raise RuntimeError('Static batch requires exclusive ownership of idle engine')

    def _tick(self):
        if self.engine.model_runner.kv_cache.is_cuda:
            torch.cuda.synchronize(self.engine.model_runner.kv_cache.device)
        return time.perf_counter()

    @torch.inference_mode()
    def _advance(self, rows):
        engine, manager = self.engine, self.engine.block_manager
        block_size = engine.config.block_size
        slots = []
        for row in rows:
            if row.position >= engine.config.max_model_len:
                raise ValueError('Original position exceeds model limit')
            while len(row.seq.block_table) < pages_for(row.length + 1, block_size):
                if not manager.free_block_ids:
                    raise PageAdmissionError('No page for decode; preemption is disabled')
                block_id = manager.free_block_ids[0]
                manager._allocate_block(block_id)
                row.seq.block_table.append(block_id)
                _forget_page_metadata(manager, [block_id])
            block_id = row.seq.block_table[row.length // block_size]
            slots.append(block_id * block_size + row.length % block_size)
        device = engine.model_runner.kv_cache.device
        try:
            set_context(is_prefill=False,
                        slot_mapping=torch.tensor(slots, device=device),
                        block_tables=[list(r.seq.block_table) for r in rows],
                        context_lens=[r.length + 1 for r in rows])
            model = engine.model_runner.model
            hidden = model(torch.tensor([r.token for r in rows], device=device),
                           torch.tensor([r.position for r in rows], device=device))
            logits = model.compute_logits(hidden)
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite batch logits')
            tokens = logits.argmax(-1).tolist()
            for row, token in zip(rows, tokens):
                row.length += 1
                row.position += 1
                row.token = token
                row.output.append(token)
            return logits
        finally:
            reset_context()

    def run(self, prompts, *, output_tokens, compressed, draft_generator=None,
            lookahead_tokens=64, fixed_drafts=None, observer=None):
        """Generate exactly output_tokens; target EOS is ignored for fixed-work timing.

        observer receives (decode step, logits) for validation only. fixed_drafts
        are ONLY a correctness-test aid; performance runs must generate live drafts.
        """
        import nanovllm.layers.attention as attention
        with patch.object(attention, 'gather_kv_for_decode', gather_static_batch_kv):
            return self._run(prompts,output_tokens=output_tokens,compressed=compressed,
                             draft_generator=draft_generator,lookahead_tokens=lookahead_tokens,
                             fixed_drafts=fixed_drafts,observer=observer)

    @torch.inference_mode()
    def _run(self, prompts, *, output_tokens, compressed, draft_generator,
             lookahead_tokens, fixed_drafts, observer):
        self._assert_idle()
        prompts = [tuple(p) for p in prompts]
        cfg, manager = self.engine.config, self.engine.block_manager
        lengths = [len(p) for p in prompts]
        if not lengths or any(not p for p in prompts):
            raise ValueError('Empty batch/prompt')
        if any(max(p) >= cfg.hf_config.vocab_size or min(p) < 0 for p in prompts):
            raise ValueError('Invalid token IDs')
        if any(n + max(output_tokens, lookahead_tokens if compressed else 0) > cfg.max_model_len
               for n in lengths):
            raise ValueError('Input/output exceeds model position capacity')
        if any(n + (lookahead_tokens if compressed else 0) > cfg.max_num_batched_tokens for n in lengths):
            raise ValueError('Input exceeds single-prefill token budget')
        required = required_pages(lengths, output_tokens, cfg.block_size,
                                  self.config.max_capacity_prompt if compressed else None,
                                  lookahead_tokens)
        if required > cfg.num_kvcache_blocks:
            raise PageAdmissionError(f'Batch requires {required} pages; pool has {cfg.num_kvcache_blocks}')
        if compressed and fixed_drafts is None and draft_generator is None:
            raise ValueError('Live draft generator required')
        if fixed_drafts is not None and len(fixed_drafts) != len(prompts):
            raise ValueError('Incorrect fixed draft count')
        rows, allocated = [], []
        peak_pages = 0
        draft_seconds = prepare_seconds = 0.
        start = self._tick()
        try:
            for i, prompt in enumerate(prompts):
                t = self._tick()
                if compressed:
                    draft = (list(fixed_drafts[i]) if fixed_drafts is not None else
                             list(draft_generator.generate(prompt, lookahead_tokens).draft_token_ids))
                    if len(draft) > lookahead_tokens:
                        raise ValueError('Draft exceeds reserved lookahead')
                else:
                    draft = []
                after_draft = self._tick()
                draft_seconds += after_draft - t
                effective_draft = draft if compressed and len(prompt)-1 > self.config.max_capacity_prompt else []
                seq = Sequence(list(prompt) + effective_draft, SamplingParams(temperature=0, max_tokens=len(prompt)))
                allocated.append(seq)
                if not manager.can_allocate(seq):
                    raise PageAdmissionError('No prefill pages; preemption is disabled')
                manager.allocate(seq)
                peak_pages = max(peak_pages, len(manager.used_block_ids))
                if compressed:
                    result = self._score_allocated(prompt, tuple(effective_draft), seq)
                    keep = torch.stack([r.keep_prompt_indices for r in result.layers])
                    stats = compact_paged_kv(self.engine, seq, keep, prompt_tokens=len(prompt))
                    row = _Live(seq, keep.shape[-1], len(prompt)-1, prompt[-1], [], draft, stats)
                    del result, keep
                else:
                    logits, _ = self.engine.model_runner.run_model([seq], True)
                    if not torch.isfinite(logits).all():
                        raise RuntimeError('Nonfinite prefill logits')
                    token = logits[0].argmax().item()
                    stats = dict(prefill_pages=len(seq.block_table), compacted_pages=len(seq.block_table),
                                 retained_tokens=len(prompt), released_pages=0)
                    row = _Live(seq, len(prompt), len(prompt), token, [token], [], stats)
                    del logits
                rows.append(row)
                reset_context()
                prepare_seconds += self._tick() - after_draft
            prepared = self._tick()
            after_prepare_pages = len(manager.used_block_ids)
            decode_steps = output_tokens if compressed else output_tokens-1
            for step in range(decode_steps):
                logits = self._advance(rows)
                if observer is not None:
                    observer(step, logits)
                peak_pages = max(peak_pages, len(manager.used_block_ids))
            decoded = self._tick()
            per_request = [dict(token_ids=r.output, draft_ids=r.draft, input_tokens=n,
                                final_cache_tokens=r.length, final_pages=len(r.seq.block_table),
                                next_position=r.position, cache_stats=r.stats)
                           for r,n in zip(rows,lengths)]
            final_pages = len(manager.used_block_ids)
            peak_bytes = torch.cuda.max_memory_allocated() if self.engine.model_runner.kv_cache.is_cuda else 0
        finally:
            reset_context()
            for seq in allocated:
                _forget_page_metadata(manager, seq.block_table)
                manager.deallocate(seq)
            self._assert_idle()
        end = self._tick()
        if any(len(r['token_ids']) != output_tokens for r in per_request):
            raise RuntimeError('Fixed output length mismatch')
        return dict(requests=per_request, batch_size=len(rows), output_tokens=output_tokens,
                    total_seconds=end-start, draft_seconds=draft_seconds,
                    target_prepare_seconds=prepare_seconds, decode_seconds=decoded-prepared,
                    cleanup_seconds=end-decoded, required_pages=required,
                    peak_target_live_pages=peak_pages, after_prepare_pages=after_prepare_pages,
                    final_target_live_pages=final_pages, peak_allocated_bytes=peak_bytes,
                    preemptions=0, recomputations=0, all_pages_released=True)
