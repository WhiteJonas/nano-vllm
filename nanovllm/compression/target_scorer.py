"""Single-request target prefill with temporary, read-only Q/K scoring hooks."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import reset_context
from .importance import ImportanceConfig, LayerImportance, score_target_qk


@dataclass
class TargetScoringResult:
    layers: list[LayerImportance]
    last_input_logits: torch.Tensor  # CPU; diagnostic, not the real answer logits
    prompt_tokens: int
    lookahead_tokens: int


class TargetImportanceScorer:
    """Exclusive idle dense Qwen3 engine, TP=1, prefix cache/MTP disabled.

    No scheduler submission or sampling. All temporary pages and hooks are
    released even on scoring failure. The result contains no live GPU KV.
    This entry is intentionally separate from continuous batching.
    """

    def __init__(self, engine, config: ImportanceConfig = ImportanceConfig()):
        cfg = engine.config
        if (cfg.hf_config.model_type != "qwen3" or cfg.tensor_parallel_size != 1
                or cfg.max_num_seqs != 1 or cfg.enable_prefix_cache or cfg.with_mtp):
            raise ValueError("Scorer requires single-request dense Qwen3, TP=1, no prefix cache/MTP")
        self.engine = engine
        self.config = config

    def _check_idle(self):
        e = self.engine
        if not e.scheduler.is_finished() or e.block_manager.used_block_ids:
            raise RuntimeError("Target scorer requires an exclusive idle engine")
        if len(e.block_manager.free_block_ids) != e.config.num_kvcache_blocks:
            raise RuntimeError("Target has outstanding KV pages")

    @contextmanager
    def _prefill_sequence(self, ids):
        self._check_idle()
        e = self.engine
        cfg = e.config
        if not ids or any(type(t) is not int or not 0 <= t < cfg.hf_config.vocab_size for t in ids):
            raise ValueError("Invalid target input token IDs")
        if len(ids) > min(cfg.max_model_len, cfg.max_num_batched_tokens,
                          cfg.num_kvcache_blocks * cfg.block_size):
            raise ValueError("Target input exceeds context, prefill or page capacity")
        # Sequence.block_size is global in the existing engine; reject cross-engine mismatch.
        if Sequence.block_size != cfg.block_size:
            raise RuntimeError("Sequence.block_size differs from the target engine")
        seq = Sequence(list(ids), SamplingParams(temperature=0, max_tokens=len(ids)))
        try:
            e.block_manager.allocate(seq)
            if len(seq.block_table) != seq.num_blocks or seq.num_cached_tokens:
                raise RuntimeError("Expected complete allocation without a cached prefix")
            yield seq
        finally:
            if seq.block_table:
                e.block_manager.deallocate(seq)
            reset_context()
            self._check_idle()

    @torch.inference_mode()
    def prefill_logits(self, token_ids) -> torch.Tensor:
        """Unmodified full-cache baseline, for testing hook transparency."""
        with self._prefill_sequence(tuple(token_ids)) as seq:
            logits, _ = self.engine.model_runner.run_model([seq], True)
            return logits.detach().cpu()

    @torch.inference_mode()
    def score(self, prompt_token_ids, draft_token_ids) -> TargetScoringResult:
        prompt, draft = tuple(prompt_token_ids), tuple(draft_token_ids)
        if not prompt:
            raise ValueError("Prompt must not be empty")
        with self._prefill_sequence(prompt + draft) as seq:
            return self._score_allocated(prompt, draft, seq)

    @torch.inference_mode()
    def _score_allocated(self, prompt, draft, seq) -> TargetScoringResult:
        """Score an owned allocation; caller controls its lifetime for compaction."""
        layers = self.engine.model_runner.model.model.layers
        results = [None] * len(layers)
        handles = []

        def make_hook(index):
            def observe(_module, args):
                q, k, _v = args
                if results[index] is not None or q.shape[0] != len(prompt) + len(draft):
                    raise RuntimeError("Expected one full target prefill per layer")
                results[index] = score_target_qk(q, k, prompt_tokens=len(prompt), config=self.config).cpu()
            return observe

        try:
            for index, layer in enumerate(layers):
                handles.append(layer.self_attn.attn.register_forward_pre_hook(make_hook(index)))
            logits, _ = self.engine.model_runner.run_model([seq], True)
            if not torch.isfinite(logits).all() or any(r is None for r in results):
                raise RuntimeError("Incomplete scoring or non-finite target logits")
            return TargetScoringResult(results, logits.detach().cpu(), len(prompt), len(draft))
        finally:
            for handle in handles:
                handle.remove()
