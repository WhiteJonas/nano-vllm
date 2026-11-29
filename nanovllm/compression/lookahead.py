"""Generate draft token IDs for a later target-model scoring pass.

This stage neither compresses KV nor performs speculative verification. Give it
an exclusively owned, idle Qwen3 draft engine; do not call it concurrently.
The caller must verify that target and draft share the same tokenizer.
"""

from dataclasses import dataclass

from nanovllm.sampling_params import SamplingParams


@dataclass(frozen=True)
class LookaheadResult:
    prompt_token_ids: tuple[int, ...]
    draft_token_ids: tuple[int, ...]
    requested_tokens: int
    stop_reason: str

    @property
    def actual_tokens(self) -> int:
        # Includes EOS, if generated. Never decode/re-encode before target scoring.
        return len(self.draft_token_ids)

    @property
    def target_input_ids(self) -> tuple[int, ...]:
        return self.prompt_token_ids + self.draft_token_ids


class DraftLookaheadGenerator:
    def __init__(self, engine, *, target_max_model_len: int):
        cfg = engine.config
        if cfg.enable_prefix_cache or cfg.max_num_seqs != 1 or cfg.with_mtp:
            raise ValueError("Lookahead requires prefix_cache=False, max_num_seqs=1, with_mtp=False")
        if cfg.hf_config.model_type != "qwen3":
            raise ValueError("This experiment supports dense Qwen3 only")
        if type(target_max_model_len) is not int or target_max_model_len <= 0:
            raise ValueError("target_max_model_len must be a positive integer")
        self.engine = engine
        self.target_max_model_len = target_max_model_len

    def _check_idle(self):
        engine = self.engine
        manager = engine.block_manager
        if not engine.scheduler.is_finished():
            raise RuntimeError("Draft engine has pending requests; use an exclusive idle engine")
        if manager.used_block_ids or len(manager.free_block_ids) != engine.config.num_kvcache_blocks:
            raise RuntimeError("Draft engine has outstanding KV pages")

    def generate(self, prompt_token_ids, lookahead_tokens: int = 64) -> LookaheadResult:
        if type(lookahead_tokens) is not int or lookahead_tokens < 0:
            raise ValueError("lookahead_tokens must be a nonnegative integer")
        prompt = tuple(prompt_token_ids)
        cfg = self.engine.config
        vocab_size = cfg.hf_config.vocab_size
        if not prompt or any(type(t) is not int or not 0 <= t < vocab_size for t in prompt):
            raise ValueError("prompt_token_ids must contain nonempty, in-vocabulary integer IDs")
        total = len(prompt) + lookahead_tokens
        capacity = min(cfg.max_model_len, self.target_max_model_len,
                       cfg.block_size * cfg.num_kvcache_blocks)
        if total > capacity:
            raise ValueError(f"Prompt + lookahead ({total}) exceeds context/page capacity ({capacity})")
        if len(prompt) > cfg.max_num_batched_tokens:
            raise ValueError("Prompt exceeds the draft prefill token budget")
        self._check_idle()
        if lookahead_tokens == 0:
            return LookaheadResult(prompt, (), 0, "disabled")

        outputs = self.engine.generate([list(prompt)], SamplingParams(
            temperature=0.0, max_tokens=total, ignore_eos=False,
        ))
        self._check_idle()
        if len(outputs) != 1:
            raise RuntimeError("Expected exactly one draft result")
        full = tuple(outputs[0]["token_ids"])
        if full[:len(prompt)] != prompt:
            raise RuntimeError("Draft engine changed the input token IDs")
        draft = full[len(prompt):]
        if not 0 < len(draft) <= lookahead_tokens:
            raise RuntimeError("Draft engine returned an invalid lookahead length")
        if any(type(t) is not int or not 0 <= t < vocab_size for t in draft):
            raise RuntimeError("Draft engine returned invalid token IDs")
        if cfg.eos in draft[:-1]:
            raise RuntimeError("Draft engine generated tokens after EOS")
        reason = "eos" if draft[-1] == cfg.eos else "length"
        if reason == "length" and len(draft) != lookahead_tokens:
            raise RuntimeError("Draft stopped early without EOS")
        return LookaheadResult(prompt, draft, lookahead_tokens, reason)
