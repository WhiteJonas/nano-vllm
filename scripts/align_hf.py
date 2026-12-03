"""nano-vllm 的 Qwen3.5 实现 vs 官方 HF 实现，逐 token 对齐。

在服务器上跑（需要 GPU + 官方 transformers）：
    CUDA_VISIBLE_DEVICES=0 <venv>/python scripts/align_hf.py [模型目录]

先比 prefill 最后一个位置的 logits —— 权重加载 / 结构 / 数值一次性验掉。
不一致时看 argmax 和 cosine：argmax 都对但 cosine 略低是 bf16 正常误差；
argmax 就不同说明有实质 bug。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import sys
import os

import torch

sys.path.insert(0, str(_PROJECT_ROOT))

MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    str(_PROJECT_ROOT), "tiny_qwen35")
DEV = "cuda"
torch.manual_seed(0)

PROMPT = [10, 20, 30, 40, 50, 60, 7, 8, 9, 11, 12, 13]   # 12 个 token

# ---------- 1) HF 参考 ----------
from transformers import AutoModelForCausalLM

hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV).eval()
ids = torch.tensor([PROMPT], device=DEV)
with torch.no_grad():
    hf_logits = hf(ids).logits[0].float()          # [T, vocab]
print("HF   logits:", tuple(hf_logits.shape), "last5=", hf_logits[-1, :5].tolist())
del hf
torch.cuda.empty_cache()

# ---------- 2) nano-vllm ----------
from nanovllm.config import Config
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

cfg = Config(model=MODEL, device=DEV, max_num_seqs=4, max_model_len=256,
             gpu_memory_utilization=0.30, block_size=256,
             max_linear_state_seqs=4)
print("model_type       =", getattr(cfg.hf_config, "model_type", None))
print("num_hidden_layers=", cfg.hf_config.num_hidden_layers)
print("layer_types      =", getattr(cfg.hf_config, "layer_types", None))
cfg.eos = 0

runner = ModelRunner(cfg)
print("linear_layer_ids   =", runner.model.linear_layer_ids)
print("full_attn_layer_ids=", runner.model.full_attn_layer_ids)
print("num_kvcache_blocks =", cfg.num_kvcache_blocks)

Sequence.block_size = cfg.block_size
seq = Sequence(PROMPT, SamplingParams(temperature=0.0, max_tokens=4))
nblocks = (len(PROMPT) + cfg.block_size - 1) // cfg.block_size
seq.block_table = list(range(nblocks))

with torch.no_grad():
    logits, _ = runner.run_model([seq], True)
nv_last = logits[0].float()
print("nano logits:", tuple(logits.shape), "last5=", nv_last[:5].tolist())

# ---------- 3) 比对最后一个位置 ----------
ref = hf_logits[-1]
diff = (nv_last - ref).abs()
cos = torch.nn.functional.cosine_similarity(nv_last[None], ref[None]).item()
print("\n=== 最后位置 logits 比对 ===")
print("max_abs_diff  =", round(diff.max().item(), 4))
print("mean_abs_diff =", round(diff.mean().item(), 4))
print("cosine        =", round(cos, 6))
print("argmax  HF =", ref.argmax().item(), " nano =", nv_last.argmax().item())
print("top5    HF =", ref.topk(5).indices.tolist())
print("        nano=", nv_last.topk(5).indices.tolist())

ok = (ref.argmax().item() == nv_last.argmax().item()) and cos > 0.99
print("\n" + ("PASS 对齐" if ok else "FAIL 不对齐"))
sys.exit(0 if ok else 1)
