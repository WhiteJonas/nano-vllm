# nano-vllm

从零实现的精简版 LLM 推理引擎，复现 vLLM 的核心机制，单卡跑通 Qwen3-0.6B。

> 本项目受 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)
> 启发并以其为骨架，聚焦把 **PagedAttention、Prefix Caching、连续批调度** 三大核心
> 机制亲手实现并讲透。相比上游做了单卡化简化（用 PyTorch SDPA 替代 FlashAttention、
> 去掉张量并行与 CUDA Graph），以便专注于内存管理与调度本身。

## 核心机制

- **PagedAttention 分页 KV 管理**：把 KV cache 切成固定大小的物理块，用
  `block_table` 做"逻辑块 → 物理块"映射，按需分配 / 结束回收，消除显存碎片；
  按显存预算自动测算可用 KV 块数。
- **Prefix Caching 前缀复用**：用滚动哈希（串联前缀块 hash）索引相同内容的 KV 块，
  新请求前缀命中时直接复用（引用计数 +1），跳过这部分 prefill 计算。
- **连续批调度 + 抢占**：waiting / running 双队列，prefill / decode 两阶段组批；
  KV 块不足时按 recompute 策略抢占队尾序列。支持变长序列（cu_seqlens）与 GQA。

## 项目结构

```
nanovllm/
  config.py              全局配置（模型 / 内存 / 调度参数）
  sampling_params.py     采样参数
  engine/
    llm_engine.py        对外入口：tokenizer + 调度 + 调 ModelRunner
    sequence.py          请求/序列状态机（token_ids / block_table）
    block_manager.py     ★ PagedAttention + Prefix Caching
    scheduler.py         ★ 连续批调度 + 抢占
    model_runner.py      加载模型 / 分配 KV / 准备输入 / 前向 / 采样
  layers/
    attention.py         ★ SDPA + 分页 KV 读写（store / gather）
    linear.py            合并投影（QKV / gate_up）
    rotary_embedding.py  RoPE
    layernorm.py         RMSNorm
    activation.py        SwiGLU
    embed_head.py        词嵌入 + 输出头
  models/
    qwen3.py             Qwen3 模型组装
  utils/
    context.py           前向上下文（slot_mapping / block_tables / cu_seqlens）
    loader.py            safetensors 权重加载
    memory.py            显存测量
```

## 运行

```bash
pip install -r requirements.txt

# 跑生成示例（传模型目录，或用默认的 HF repo id）
python example.py /path/to/Qwen3-0.6B
```

## Benchmark

```bash
export NANO_VLLM_MODEL=/path/to/Qwen3-0.6B

python benchmark.py correctness          # 与 HuggingFace 逐 token 对齐验证
python benchmark.py throughput           # 吞吐
python benchmark_batching.py             # 逐条 vs 连续批
python benchmark_prefix.py on            # 前缀缓存效果（on/off）
python benchmark_prefix_correctness.py   # 前缀缓存正确性（off/on/cmp）
```

### 实验结果（RTX 4090 / Qwen3-0.6B / bf16）

| 实验 | 结果 |
|---|---|
| 正确性 | greedy 下与 HuggingFace 原生输出逐 token 对齐 |
| 连续批 vs 逐条 | 吞吐 **17.3×** 提升（32.6 → 563.4 tokens/s，64 请求） |
| 前缀缓存 | 8 个共享 768-token 前缀的请求命中并跳过 5376 个 prefill token，开/关缓存输出逐 token 一致 |

详见 [`docs/benchmark-results.md`](docs/benchmark-results.md)。

## 取舍

- 只支持 Qwen3 单一架构、单卡单进程
- 注意力用 torch SDPA，不接 FlashAttention
- 不做张量并行 / CUDA Graph / 量化 / chunked prefill（留作扩展点）

## License

MIT，见 [LICENSE](LICENSE)。基于同为 MIT 协议的 nano-vllm。
