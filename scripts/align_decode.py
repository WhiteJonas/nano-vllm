"""nano-vllm vs HF：decode 路径逐 token 对齐（greedy）。

    CUDA_VISIBLE_DEVICES=0 <venv>/python scripts/align_decode.py [模型目录]

为什么单独一个脚本：prefill 和 decode 走的是**完全不同的代码路径**。
prefill 对齐只能证明投影/norm/权重对；decode 还额外用到
  - _recurrent_step 的单步递推
  - _causal_conv 的 conv_state 滑窗递推
  - LinearStatePool 的行号查表（prefill acquire 的行，decode 要能查回同一行）
这三处任何一处错，prefill 都照样是对的。

同时测多序列并发：行号错位（读到别人的 state）只在 batch>1 时才暴露。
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
N_NEW = 8
# fp32 跑：bf16 下逐 token greedy 会因累积舍入在某一步翻转 argmax，
# 那是精度问题不是结构问题（prefill 的 fp32 对齐已验证过结构）。
# 要验 decode 的**结构**（递推/conv 递推/行号查表），就得排除精度噪声。
DTYPE = torch.float32

PROMPTS = [
    [10, 20, 30, 40, 50, 60, 7, 8, 9, 11, 12, 13],
    [5, 6, 7, 100, 101, 102],
    [200, 201, 202, 203, 204, 205, 206, 207, 208],
]

# ---------- 1) HF greedy 参考 ----------
from transformers import AutoModelForCausalLM

# ★ from_pretrained 的 dtype 参数会被 config.json 里记录的 dtype 盖掉，
#   必须显式 .to(DTYPE) 并断言确认 —— 否则会出现"HF 跑 bf16、nano 跑 fp32"的
#   假对比，看到的 diff 全是输入被 bf16 量化的误差，白排查一轮。
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to(DEV, DTYPE).eval()
assert next(hf.parameters()).dtype == DTYPE, f"HF 没进 {DTYPE}"
hf_gen = []
for p in PROMPTS:
    ids = torch.tensor([p], device=DEV)
    with torch.no_grad():
        out = hf.generate(ids, max_new_tokens=N_NEW, do_sample=False,
                          use_cache=True, pad_token_id=0)
    hf_gen.append(out[0, len(p):].tolist())
    print(f"HF   prompt(len={len(p)}) -> {hf_gen[-1]}")
del hf
torch.cuda.empty_cache()

# ---------- 2) nano-vllm ----------
from nanovllm.config import Config
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sampling_params import SamplingParams

# eos 设成不可能出现的值，保证跑满 N_NEW 步
engine = LLMEngine(MODEL, device=DEV, max_num_seqs=4, max_model_len=256,
                   gpu_memory_utilization=0.30, block_size=256,
                   max_linear_state_seqs=4, eos=-999, dtype=DTYPE)

# ★ 本项目的 max_tokens 语义是"prompt + 生成的总长"（scheduler.postprocess 里
#   判的是 len(seq.token_ids) >= max_tokens），不是 vLLM 的"只算新增"。
#   所以要生成 N_NEW 个，得传 len(prompt) + N_NEW，每条 prompt 各自算。
sps = [SamplingParams(temperature=0.0, max_tokens=len(p) + N_NEW) for p in PROMPTS]
outs = engine.generate([list(p) for p in PROMPTS], sps)

# generate 返回的 token_ids 含 prompt，切掉
nv_gen = [o["token_ids"][len(p):] for o, p in zip(outs, PROMPTS)]
for p, g in zip(PROMPTS, nv_gen):
    print(f"nano prompt(len={len(p)}) -> {g}")

# ---------- 3) 比对 ----------
print("\n=== 逐 token 比对 ===")
allok = True
for i, (h, n) in enumerate(zip(hf_gen, nv_gen)):
    m = min(len(h), len(n))
    first_bad = next((j for j in range(m) if h[j] != n[j]), None)
    if first_bad is None and len(h) == len(n):
        print(f"  seq{i}: 全部 {len(h)} 个 token 一致")
    else:
        allok = False
        print(f"  seq{i}: 第 {first_bad} 个 token 起不一致")
        print(f"         HF  ={h}")
        print(f"         nano={n}")

print("\n" + ("PASS decode 对齐" if allok else "FAIL decode 不对齐"))
engine.exit()
sys.exit(0 if allok else 1)
