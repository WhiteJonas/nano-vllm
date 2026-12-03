"""对外入口 LLMEngine —— v3 单卡单进程：tokenizer + 调度 + 直接调 ModelRunner。

v2 这里要起 tensor_parallel_size 个进程、用共享内存编排 worker。v3 砍掉全部多进程，
LLMEngine 直接持有一个 ModelRunner，同进程调用，接线清爽。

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
    def __init__(self, model: str, scheduling_policy=None, **kwargs):
        # 先取出非 Config 字段，避免它们流进 Config(dataclass) 报错。
        self.scheduling_policy = scheduling_policy

        # 1) 配置：Config.__post_init__ 会读 config.json 填 hf_config、校正 max_model_len
        #    （注意：Config.__post_init__ 目前仍是 TODO，填完它这里才能跑通）
        self.config = Config(model=model, **kwargs)

        # 2) tokenizer：用它把 prompt 文本编码成 token_ids，并拿到 eos 用于结束判定
        self.tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
        if self.config.eos == -1:
            # Qwen2.5 的 eos_token_id 一般来自 generation_config / tokenizer
            self.config.eos = self.tokenizer.eos_token_id

        # 3) 把运行时 block_size 同步到 Sequence 类级默认，供其 num_blocks 等属性使用
        Sequence.block_size = self.config.block_size

        # 4) 执行器：建模型 + 加载权重 + 分配 KV。
        #    顺序关键——allocate_kv_cache 会按显存测出 KV 块数并写回 config.num_kvcache_blocks，
        #    所以必须先建 ModelRunner，BlockManager 才能拿到正确的块数。
        self.model_runner = ModelRunner(self.config)

        # 5) 块管理器（PagedAttention + PrefixCache）+ 调度器（连续批 + 抢占）
        self.block_manager = BlockManager(self.config.num_kvcache_blocks, self.config.block_size, self.config.enable_prefix_cache)
        self.scheduler = Scheduler(
            self.config, self.block_manager, policy=self.scheduling_policy,
            # Qwen3.5 才有 state_pool；scheduler 要在序列结束/被抢占时归还行号
            state_pool=getattr(self.model_runner, "state_pool", None),
        )

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> None:
        """把一个 prompt（文本或 token_ids）变成 Sequence 加入调度器。
        TODO：
          - 文本则 tokenizer.encode
          - 建 Sequence(token_ids, sampling_params)，scheduler.add
        """
        if not isinstance(prompt, str):
            token_ids = prompt
        else:
            token_ids = self.tokenizer.encode(prompt)

        seq = Sequence(token_ids, sampling_params)
        self.scheduler.add(seq)

    def step(self) -> list[Sequence]:
        """推进一步：调度一批 -> 跑模型 -> 写回结果。返回本步结束的序列。"""
        # ★ schedule() 在 waiting/running 都空时返回 None，直接解包会 TypeError。
        #   先判 None 再解包（bench_harness 里"请求还没到、队列已空"就会走到这）。
        scheduled = self.scheduler.schedule()
        if scheduled is None:
            return []
        seqs, is_prefill = scheduled

        token_ids = self.model_runner.run(seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids)

        return self.scheduler.finished_seqs( seqs )

    def generate(self, prompts: list[str], sampling_params: SamplingParams | list) -> list[dict]:
        """批量生成。对外主接口（example.py 用）。

        TODO：
          - 对每个 prompt add_request
          - while not scheduler.is_finished(): self.step()，收集 FINISHED 序列
          - 按 seq_id 还原顺序，decode 成文本，返回 [{"text":..., "token_ids":...}, ...]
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

    def exit(self) -> None:
        """收尾：TP 下通知 workers 退出并销毁进程组（单卡时 no-op）。"""
        self.model_runner.exit()
