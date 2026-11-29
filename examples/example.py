"""入口示例 —— 加载 Qwen3、提交几个 prompt、批量生成。

v3 单卡用法：LLM(model).generate(prompts, sampling_params)。
没有 tensor_parallel_size、没有 enforce_eager（永远 eager）。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))


from nanovllm import LLM, SamplingParams


def main():
    # 70.204 服务器本地模型路径（已下好，1.5G，Qwen3-0.6B，tie_word_embeddings=true）
    # 运行环境：conda env vllm_exp（torch 2.10 / transformers 4.57 / xxhash）
    model_path = "/path/to/workspace/models/Qwen3-0.6B"

    # 单卡单进程；无 GPU 调试可传 device="cpu"
    llm = LLM(model_path)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=64)
    prompts = [
        "The capital of France is",
        "Once upon a time,",
        "def fibonacci(n):",
    ]

    outputs = llm.generate(prompts, sampling_params)
    for prompt, output in zip(prompts, outputs):
        print("=" * 40)
        print("Prompt :", prompt)
        print("Output :", output["text"])


if __name__ == "__main__":
    main()
