"""nano-vllm 的 Qwen3.5-MoE vs 官方 HF：prefill + decode 对齐。

    CUDA_VISIBLE_DEVICES=0 <venv>/python scripts/align_moe.py

用 scripts/make_tiny_moe.py 造的 8 专家 tiny 模型。专家数缩小不影响结构正确性：
router 的 top-k 选择、专家加权求和、shared_expert 门控这三条路径都走到了。

★ 全程 fp32：bf16 下 MoE 的 top-k 选择可能因舍入而翻转（两个专家分数接近时），
  那会让"专家选错"和"计算错"混在一起没法区分。fp32 先把结构验干净。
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
    str(_PROJECT_ROOT), "tiny_qwen35moe")
DEV = "cuda"
DTYPE = torch.float32
N_NEW = 6

PROMPTS = [
    [10, 20, 30, 40, 50, 60, 7, 8, 9, 11, 12, 13],
    [5, 6, 7, 100, 101, 102],
    [200, 201, 202, 203, 204, 205, 206, 207, 208],
]

# ---------- 1) HF 参考 ----------
from transformers import AutoModelForCausalLM

hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to(DEV, DTYPE).eval()
assert next(hf.parameters()).dtype == DTYPE, "HF 没进 fp32"

ref_logits, hf_gen = [], []
for p in PROMPTS:
    ids = torch.tensor([p], device=DEV)
    with torch.no_grad():
        ref_logits.append(hf(ids).logits[0, -1].float())
        out = hf.generate(ids, max_new_tokens=N_NEW, do_sample=False,
                          use_cache=True, pad_token_id=0)
    hf_gen.append(out[0, len(p):].tolist())
    t2 = ref_logits[-1].topk(2)
    print(f"HF   len={len(p):>2} argmax={ref_logits[-1].argmax().item():>3} "
          f"gap={t2.values[0]-t2.values[1]:.4f} gen={hf_gen[-1]}")
del hf
torch.cuda.empty_cache()

# ---------- 2) nano-vllm：先看权重能不能加载 ----------
from nanovllm.config import Config
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

cfg = Config(model=MODEL, device=DEV, max_num_seqs=8, max_model_len=256,
             gpu_memory_utilization=0.30, block_size=256,
             max_linear_state_seqs=8, dtype=DTYPE)
cfg.eos = -999
print("\nmodel_type  =", getattr(cfg.hf_config, "model_type", None))
print("num_experts =", getattr(cfg.hf_config, "num_experts", None),
      " top_k =", getattr(cfg.hf_config, "num_experts_per_tok", None))
print("layer_types =", getattr(cfg.hf_config, "layer_types", None))

runner = ModelRunner(cfg)          # 权重名对不上会在这里 assert
print("linear_layer_ids   =", runner.model.linear_layer_ids)
print("full_attn_layer_ids=", runner.model.full_attn_layer_ids)
mlp0 = runner.model.model.layers[0].mlp
print("layer0.mlp 类型     =", type(mlp0).__name__,
      "| has_shared_expert =", getattr(mlp0, "has_shared_expert", None))

Sequence.block_size = cfg.block_size

# ---------- 3) prefill 对齐 ----------
print("\n=== prefill：最后位置 logits ===")
prefill_ok = True
for i, p in enumerate(PROMPTS):
    s = Sequence(list(p), SamplingParams(temperature=0.0, max_tokens=999))
    s.block_table = [i]
    with torch.no_grad():
        lg, _ = runner.run_model([s], True)
    lg = lg[0].float()
    ref = ref_logits[i]
    cos = torch.nn.functional.cosine_similarity(lg[None], ref[None]).item()
    same = lg.argmax().item() == ref.argmax().item()
    prefill_ok &= same
    print(f"  len={len(p):>2} argmax={lg.argmax().item():>3} (HF={ref.argmax().item():>3}) "
          f"cos={cos:.8f} max_diff={(lg-ref).abs().max().item():.6f} "
          f"{'OK' if same else '<-- 不一致'}")

del runner
torch.cuda.empty_cache()

# ---------- 4) decode 对齐（走完整引擎）----------
from nanovllm.engine.llm_engine import LLMEngine

engine = LLMEngine(MODEL, device=DEV, max_num_seqs=8, max_model_len=256,
                   gpu_memory_utilization=0.30, block_size=256,
                   max_linear_state_seqs=8, eos=-999, dtype=DTYPE)
# max_tokens 语义是 prompt+生成 的总长（见 scheduler.postprocess）
sps = [SamplingParams(temperature=0.0, max_tokens=len(p) + N_NEW) for p in PROMPTS]
outs = engine.generate([list(p) for p in PROMPTS], sps)
nv_gen = [o["token_ids"][len(p):] for o, p in zip(outs, PROMPTS)]

print("\n=== decode：逐 token ===")
decode_ok = True
for i, (h, n) in enumerate(zip(hf_gen, nv_gen)):
    if h == n:
        print(f"  seq{i}: 全部 {len(h)} 个 token 一致")
    else:
        decode_ok = False
        m = min(len(h), len(n))
        bad = next((j for j in range(m) if h[j] != n[j]), m)
        print(f"  seq{i}: 第 {bad} 个起不一致\n         HF  ={h}\n         nano={n}")

print("\nprefill:", "PASS" if prefill_ok else "FAIL",
      "| decode:", "PASS" if decode_ok else "FAIL")
engine.exit()
sys.exit(0 if (prefill_ok and decode_ok) else 1)
