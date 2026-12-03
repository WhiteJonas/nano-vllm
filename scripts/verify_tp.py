"""TP 正确性验证：greedy 下 tp=1 与 tp=N 的输出 token 必须逐一致。
用法: MODEL=<模型目录> python scripts/verify_tp.py <tp_size>
spawn 启动子进程会 re-import 本模块，所以主逻辑必须放在 __main__ guard 里，
否则子进程 import 时又会执行 LLM(...) 触发再次 spawn。

多卡跑法（每个 run 换端口，避免 TIME_WAIT 撞 29500）：
    MASTER_PORT=29601 MODEL=/path/to/model CUDA_VISIBLE_DEVICES=0,1 python scripts/verify_tp.py 2
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import sys, json, os


def main():
    from nanovllm import LLM, SamplingParams
    tp = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    model_path = os.environ.get("MODEL", "/path/to/workspace/models/Qwen3-0.6B")
    llm = LLM(model_path, tensor_parallel_size=tp)
    sp = SamplingParams(temperature=0.0, max_tokens=32)   # greedy -> 确定性
    prompts = ["The capital of France is", "def fibonacci(n):", "1 + 1 ="]
    outs = llm.generate(prompts, sp)
    result = {i: o["token_ids"] for i, o in enumerate(outs)}
    print("TP_RESULT_JSON:" + json.dumps(result))
    llm.exit()


if __name__ == "__main__":
    main()
