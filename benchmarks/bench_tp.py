"""TP 吞吐 + 每卡 KV 容量对比。用法: MODEL=<模型目录> python benchmarks/bench_tp.py <tp>
- 每卡 KV blocks：KV 按 kv_head 切，tp 越大每卡 KV 越省 -> 单卡能放更多 block（更长上下文/更大批）；
  大模型上还叠加"权重也被分片、省出的显存转入 KV 池"的收益，所以容量随卡数超线性增长。
- 吞吐：小模型下 tp 通信开销可能 > 收益，如实记录。

多卡跑法（每个 run 换端口）：
    MASTER_PORT=29621 MODEL=/path/to/model CUDA_VISIBLE_DEVICES=0,1,2,3 python benchmarks/bench_tp.py 4
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import sys, time, torch, os


def main():
    from nanovllm import LLM, SamplingParams
    tp = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    model = os.environ.get("MODEL", "/path/to/workspace/models/Qwen3-0.6B")
    llm = LLM(model, tensor_parallel_size=tp)
    blocks = llm.config.num_kvcache_blocks
    bs = llm.config.block_size
    print(f"TP={tp} 每卡KV_blocks={blocks} block_size={bs} 每卡可缓存token={blocks*bs}")

    sp = SamplingParams(temperature=0.6, max_tokens=128)
    prompts = ["The capital of France is", "def fibonacci(n):",
               "The three primary colors are", "Water is made of hydrogen and"] * 32
    torch.cuda.synchronize(); t0 = time.time()
    outs = llm.generate(prompts, sp)
    torch.cuda.synchronize(); dt = time.time() - t0
    gen = sum(len(o["token_ids"]) - len(llm.tokenizer.encode(p)) for o, p in zip(outs, prompts))
    print(f"TP={tp} 请求={len(prompts)} 生成token={gen} 耗时={dt:.2f}s 吞吐={gen/dt:.1f}tok/s")
    llm.exit()


if __name__ == "__main__":
    main()
