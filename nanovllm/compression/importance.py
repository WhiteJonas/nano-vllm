"""SpecKV-style importance scoring on target Q/K after QK norm and RoPE.

Algorithm reference: furiosa-ai/draft-based-approx-llm, commit
d70fabb6ea21acb5128998775cce4c7defb4b4dc, speckv/{util,speckv}.py.
This module only produces scores and original position indices; it does not
gather, move, crop or free selected KV. Dense prefill stays unchanged.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ImportanceConfig:
    max_capacity_prompt: int = 1024
    window_size: int = 32
    kernel_size: int = 7
    reduction_type: str = "max"
    pool_type: str = "max"

    def __post_init__(self):
        for name in ("max_capacity_prompt", "window_size", "kernel_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_capacity_prompt <= self.window_size or self.kernel_size % 2 != 1:
            raise ValueError("Require capacity > window_size and an odd kernel_size")
        if self.reduction_type not in ("max", "mean") or self.pool_type not in ("max", "mean"):
            raise ValueError("Reduction and pooling must be max or mean")


@dataclass
class LayerImportance:
    scores: torch.Tensor  # [KV heads, historical candidates], after pooling
    selected_history_indices: torch.Tensor  # [KV heads, C-W], chronological
    keep_prompt_indices: torch.Tensor  # [KV heads, C], excluding last prompt token
    query_start: int
    query_count: int
    bypassed: bool

    def cpu(self):
        return LayerImportance(self.scores.cpu(), self.selected_history_indices.cpu(),
                               self.keep_prompt_indices.cpu(), self.query_start,
                               self.query_count, self.bypassed)


@torch.inference_mode()
def score_target_qk(q, k, *, prompt_tokens: int, config: ImportanceConfig) -> LayerImportance:
    """q=[P+L,Hq,D], k=[P+L,Hkv,D], single unpadded sequence.

    Observe W+L+1 queries, normalize against ALL causally visible keys, then
    reduce over observation queries and query heads sharing each KV head.
    Candidate positions are [0,P-W-1). Keep C-W candidates plus [P-W-1,P-1).
    P-1 is deliberately excluded: later decode must recompute it at position P-1.
    Ties choose the smaller original position; kept positions are chronological.
    This can differ from upstream topk's unspecified tie/order, not its score.
    """
    if q.ndim != 3 or k.ndim != 3 or q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2]:
        raise ValueError("Q/K must have compatible [tokens, heads, head_dim] shapes")
    n, hq, dim = q.shape
    hk = k.shape[1]
    if not hk or not hq or not dim or hq % hk or q.dtype != k.dtype or q.device != k.device:
        raise ValueError("Q/K must have matching dtype/device and valid GQA dimensions")
    if not q.is_floating_point() or type(prompt_tokens) is not int or not 1 <= prompt_tokens <= n:
        raise ValueError("Require floating Q/K and 1 <= prompt_tokens <= total tokens")
    if not torch.isfinite(q).all() or not torch.isfinite(k).all():
        raise ValueError("Non-finite target Q/K")
    p = prompt_tokens
    if p - 1 <= config.max_capacity_prompt:
        keep = torch.arange(p - 1, device=q.device).expand(hk, -1)
        empty = torch.empty((hk, 0), device=q.device, dtype=torch.float32)
        return LayerImportance(empty, keep[:, :0], keep, n, 0, True)

    start = p - config.window_size - 1
    count = n - start  # W + actual L + 1, including EOS if present in draft IDs.
    queries = q[start:].transpose(0, 1)
    keys = k.repeat_interleave(hq // hk, dim=1).permute(1, 2, 0)
    # Match upstream: QK matmul/scaling in model dtype, softmax in float32.
    logits = torch.matmul(queries, keys) / dim ** 0.5
    future = torch.arange(n, device=q.device)[None, :] > torch.arange(start, n, device=q.device)[:, None]
    logits.masked_fill_(future, float("-inf"))
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    historical = probs[..., :start].reshape(hk, (hq // hk) * count, start)
    scores = historical.amax(dim=1) if config.reduction_type == "max" else historical.mean(dim=1)
    pool = F.max_pool1d if config.pool_type == "max" else F.avg_pool1d
    scores = pool(scores.unsqueeze(0), config.kernel_size, stride=1,
                  padding=config.kernel_size // 2).squeeze(0)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite importance scores")
    top = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :config.max_capacity_prompt - config.window_size]
    top = top.sort(dim=-1).values
    tail = torch.arange(start, p - 1, device=q.device).expand(hk, -1)
    return LayerImportance(scores, top, torch.cat((top, tail), dim=-1), start, count, False)
