"""入口示例 —— 加载 Qwen3，提交几个 prompt，批量生成。

用法：python example.py <模型目录>
"""

import sys

from nanovllm import LLM, SamplingParams


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"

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
