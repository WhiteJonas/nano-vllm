"""对外入口 LLMEngine —— 单卡单进程：tokenizer + 调度 + 直接调 ModelRunner。

它做的事：
  - 读 Config、建 ModelRunner（触发模型加载 / KV 分配）
  - 加载 tokenizer，提供 add_request / step / generate
  - 主循环：scheduler.schedule -> model_runner.run -> scheduler.postprocess
"""
from __future__ import annotations

from transformers import AutoTokenizer

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.model_runner import ModelRunner

class LLMEngine:
    def __init__(self, model: str, **kwargs):
        self.config = Config(model=model, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
        if self.config.eos == -1:
            self.config.eos = self.tokenizer.eos_token_id

        Sequence.block_size = self.config.block_size

        self.model_runner = ModelRunner(self.config)

        self.block_manager = BlockManager(self.config.num_kvcache_blocks, self.config.block_size, self.config.enable_prefix_cache)
        self.scheduler = Scheduler(self.config, self.block_manager)

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> None:
        """把一个 prompt（文本或 token_ids）变成 Sequence 加入调度器。
        """
        if not isinstance(prompt, str):
            token_ids = prompt
        else:
            token_ids = self.tokenizer.encode(prompt)

        seq = Sequence(token_ids, sampling_params)
        self.scheduler.add(seq)

    def step(self) -> list[Sequence]:
        """推进一步：调度一批 -> 跑模型 -> 写回结果。返回本步结束的序列。"""
        seqs, is_prefill = self.scheduler.schedule()
        if seqs == None:
            return []

        token_ids = self.model_runner.run(seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids)

        return self.scheduler.finished_seqs( seqs )

    def generate(self, prompts: list[str], sampling_params: SamplingParams | list) -> list[dict]:
        """批量生成。对外主接口（example.py 用）。

        """
        finished_seqs = []

        if isinstance(sampling_params, list):
            for i in range(len(prompts)):
                self.add_request(prompts[i], sampling_params[i])
        else:
            for i in range(len(prompts)):
                self.add_request(prompts[i], sampling_params)

        while not self.scheduler.is_finished():
            finished_seqs.extend(self.step())

        responses = []
        finished_seqs.sort(key=lambda seq: seq.seq_id)

        for seq in finished_seqs:
            text = self.tokenizer.decode(seq.token_ids, skip_special_tokens=True)
            responses.append(
                {
                    "text": text,
                    "token_ids": seq.token_ids
                }
            )

        return responses