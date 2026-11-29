"""chunked prefill 提速实测：GDN_USE_CHUNK=True vs False，同一进程内切换。

    CUDA_VISIBLE_DEVICES=0 <venv>/python benchmarks/bench_chunked_prefill.py [模型目录]

为什么同进程切换：两次跑分开起进程的话，权重加载、CUDA context、显存碎片都不同，
几十毫秒量级的差异会被这些噪声吃掉。这里只重跑 run_model，其余全部复用。

读数怎么看：tiny 模型只有 4 层（3 线性 + 1 全注意力）、512 词表，**绝对耗时没有参考
价值**。要看的是随 T 增长的斜率 —— 逐 token 版是 O(T) 次 kernel launch，chunk 版是
O(T/64) 次，所以 T 越大差距越大。真实尺寸模型上层数 ×9，差距会同比放大。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import os
import sys
import time

import torch

sys.path.insert(0, str(_PROJECT_ROOT))

MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    str(_PROJECT_ROOT), "tiny_qwen35")
DEV = "cuda"
LENGTHS = [256, 512, 1024, 2048, 4096]
REPEAT = 3
torch.manual_seed(0)

from nanovllm.config import Config
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.layers import gated_deltanet as gdn

MAX_LEN = max(LENGTHS)
cfg = Config(model=MODEL, device=DEV, max_num_seqs=4, max_model_len=MAX_LEN + 16,
             gpu_memory_utilization=0.85, block_size=256,
             max_linear_state_seqs=4)
cfg.eos = 0
runner = ModelRunner(cfg)
Sequence.block_size = cfg.block_size


def timed(T, use_chunk):
    """跑 REPEAT 次 prefill，返回最快一次的毫秒数（取 min 而非 mean：
    min 抗调度抖动，我们要的是"这段代码能多快"，不是"平均排队多久"）。"""
    gdn.GDN_USE_CHUNK = use_chunk
    prompt = [(i * 7 + 3) % 400 + 1 for i in range(T)]
    best = float("inf")
    for _ in range(REPEAT + 1):          # 第一次当 warmup 丢掉
        seq = Sequence(prompt, SamplingParams(temperature=0.0, max_tokens=1))
        nblocks = (T + cfg.block_size - 1) // cfg.block_size
        seq.block_table = list(range(nblocks))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            logits, _ = runner.run_model([seq], True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        if hasattr(runner, "state_pool"):
            runner.state_pool.release(seq.seq_id)
        best = min(best, dt)
    return best, logits[0].float()


print(f"\nmodel={MODEL}  layers={cfg.hf_config.num_hidden_layers}  "
      f"linear={runner.model.linear_layer_ids}  full={runner.model.full_attn_layer_ids}")
print(f"chunk_size={gdn.GDN_CHUNK_SIZE}  repeat={REPEAT}（取最快一次）\n")
print(f"{'T':>6} {'逐token(ms)':>13} {'chunk(ms)':>11} {'加速':>7} {'logits max_diff':>16}")
print("-" * 60)

for T in LENGTHS:
    t_loop, lg_loop = timed(T, False)
    t_chunk, lg_chunk = timed(T, True)
    d = (lg_loop - lg_chunk).abs().max().item()
    print(f"{T:>6} {t_loop:>13.1f} {t_chunk:>11.1f} {t_loop / t_chunk:>6.1f}x {d:>16.3e}")

print("\nlogits max_diff 是两条路径在同一 prompt 上的输出差 —— 它同时充当正确性检查："
      "\n数值该在 bf16 噪声量级（~1e-2），若出现 nan 或明显偏大说明 chunk 路径算错了。")
gdn.GDN_USE_CHUNK = True
