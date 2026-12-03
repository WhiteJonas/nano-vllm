# nano-vllm：轻量级推理引擎与 PD 分离调度

参考 nano-vLLM 架构实现的推理实验项目。底层计算使用 PyTorch，支持分页 KV 管理、前缀缓存、Continuous Batching、张量并行，并扩展投机解码、SpecKV 风格压缩与八卡 4P4D 调度。

## 代码结构

- `nanovllm/engine/`：执行、调度和分页缓存管理。
- `nanovllm/models/`、`nanovllm/layers/`：Qwen 模型、注意力、Gated DeltaNet、MoE 与独立算子。
- `nanovllm/spec/`：独立 Draft / MTP 投机解码、拒绝采样与状态回滚。
- `nanovllm/compression/`：前瞻引导评分、按层/按 KV Head 筛选、分页重打包及静态批量入口。
- `nanovllm/pd/`：共享 Decode 池、KV 交接、资源预留、长度感知路由与队列调度。
- `nanovllm/prediction/`：长度预测、特征池化及异步执行。
- `benchmarks/`、`tests/`：运行入口与测试代码；不随本次更新提供实验结果、权重或数据集。

## 安装与入口

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python benchmarks/bench_pd_4p4d.py --help
python benchmarks/bench_speckv_ruler.py --help
```

在仓库根目录运行。模型权重、Tokenizer、请求 JSONL 和可选预测头权重需自行准备，路径通过相应入口参数提供；`configs/` 中模型路径为占位示例。GPU 实验需要兼容的 NVIDIA CUDA/PyTorch 环境。Triton 仅为独立注意力算子的可选依赖。

## 4P4D

八个 TP=1 实例：两个短请求 P、两个长请求 P、四个同构共享 D。默认以 256 输入 Token 分池；短 P 使用 5 ms / 8 条请求 / 400 ms 到达等待触发，长 P 使用 2048 Token 分块。P/D 独立执行循环，完整 Prefill 后通过 NCCL 点对点通信交接 KV，D 导入确认后回收 P 页；未实现逐层计算与传输重叠。

预测路由由 `--maps-head` 和 `--decode-placement predicted-shortest-queue` 开启，使用历史预测误差校准和有效空闲页账本；支持预测超时 RR、SJF 与等待升级 FIFO。实际物理准入仍按完整输出上限预留。默认路径不等于开启全部实验策略。

## 实现边界

- 默认注意力使用 PyTorch SDPA；自定义 Triton 算子和 INT4/INT8 量化是独立模块。
- SpecKV 是独立近似压缩路径，未与前缀缓存、通用连续批处理及 PD 全面组合。
- 投机解码暂不支持 TP>1；MoE 未实现专家并行；Qwen3.5 仅适配语言塔。
- PD 是研究原型，未实现完整在线故障恢复、迁移或生产 HTTP 服务。预测策略的实现不代表已取得通用性能提升。

## 参考

- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)
- [SpecKV 参考实现](https://github.com/furiosa-ai/draft-based-approx-llm)
- [LAPS](https://github.com/Jianshu-She/LAPS)

保留仓库原 LICENSE 与测试参考实现的独立 LICENSE。既有历史文件保留，实验结果单独存放于私有仓库，不随公开代码发布。

当前预测路由先筛选有效空闲 KV 页足够的 D，再选等待请求数最少者；同长按 rank 决定。旧参数 predicted-best-fit 仅为兼容别名。详见 [路由说明](docs/pd_shortest_queue.md)。
