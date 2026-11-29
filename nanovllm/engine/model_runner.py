"""模型执行器 —— v3 单卡单进程版：加载模型 + 分配 KV + 准备输入 + 前向 + 采样。

★ 这是 v3 相比 v2 砍得最狠的文件，砍掉了两块高复杂度、低收益的东西：
  - Tensor Parallelism：没有多进程、没有 NCCL、没有共享内存命令循环
    （loop / read_shm / write_shm / call 全部删除）。单进程单卡直接调用。
  - CUDA Graph：没有 capture_cudagraph / replay。decode 也走普通 eager 前向。

剩下的就是一个推理执行器的本质：把调度器给的一批序列，组成模型输入张量，
跑前向，采样出下一个 token。配合 block_manager 的分页 KV，这部分足以讲清楚
"连续批 + 分页 KV 在执行层怎么落地"。
"""

from __future__ import annotations

import torch
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.layers.gated_deltanet import GatedDeltaNet
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.models.qwen2 import Qwen2ForCausalLM
from nanovllm.models.qwen3_5 import Qwen35ForCausalLM
from nanovllm.utils.loader import (
    load_model, PACKED_MODULES_MAPPING, PACKED_MODULES_MAPPING_QWEN35,
)
from nanovllm.utils.context import set_context, reset_context
from nanovllm.utils.parallel import (
    init_distributed, destroy_distributed,
    get_rank, get_world_size, is_driver, broadcast_object,
)

class LinearStatePool:
    """线性注意力隐藏状态行号（Row Slot）分配器。
    按 seq_id 绑定显存行号，防止 Decode 阶段因为序列完成/抢占导致 Slot 错位串话。
    """
    def __init__(self, max_num_seqs: int, linear_state: dict[int, dict[str, torch.Tensor]],
                 device: str = "cuda"):
        self.max_num_seqs = max_num_seqs
        self.linear_state = linear_state
        self.device = device
        # 空闲行号池：倒序存放，配 pop() 从小号开始发（pop(0) 是 O(n)，pop() 是 O(1)）
        self.free_rows = list(reversed(range(max_num_seqs)))
        # seq_id -> row_idx 的映射
        self.seq_to_row: dict[int, int] = {}

    def rows_tensor(self, seq_ids: list[int]) -> torch.Tensor:
        """Prefill 用：批量 acquire 并返回行号张量（顺序与 seq_ids 一致）。"""
        rows = [self.acquire(sid) for sid in seq_ids]
        return torch.tensor(rows, dtype=torch.long, device=self.device)

    def acquire(self, seq_id: int) -> int:
        """Prefill 时分配行号，并清空该行在所有线性层的历史状态（幂等）。"""
        if seq_id in self.seq_to_row:
            return self.seq_to_row[seq_id]

        assert len(self.free_rows) > 0, (
            f"LinearStatePool 行号耗尽！max_num_seqs={self.max_num_seqs}。"
            "请检查 Scheduler 的 release() 是否在序列结束/抢占时被正确调用。"
        )

        row = self.free_rows.pop()
        self.seq_to_row[seq_id] = row

        # 💡 核心：新序列 Prefill 必须从零状态开始，清空所有线性层在该行上的历史记忆
        for layer_dict in self.linear_state.values():
            layer_dict["state"][row].zero_()
            layer_dict["conv"][row].zero_()

        return row

    def rows_of(self, seq_ids: list[int]) -> torch.Tensor:
        """Decode 时查回对应序列的行号，查不到直接抛出断言。"""
        rows = []
        for sid in seq_ids:
            assert sid in self.seq_to_row, f"序列 seq_id={sid} 未分配 LinearState 行号，可能被非法提前释放！"
            rows.append(self.seq_to_row[sid])
        # ★ 必须建在 self.device 上：gated_deltanet 用它索引 GPU 上的 state buffer，
        #   CPU 索引张量会触发隐式 H2D 拷贝 + 同步，decode 每层都走一遍。
        return torch.tensor(rows, dtype=torch.long, device=self.device)

    def release(self, seq_id: int) -> None:
        """序列完成/抢占时归还行号（幂等）。"""
        if seq_id in self.seq_to_row:
            row = self.seq_to_row.pop(seq_id)
            self.free_rows.append(row)


class ModelRunner:
    """执行器 —— 单卡时同 v3；TP 时 rank 0 是 driver，rank 1.. 在 worker_loop 里跟随。

    进程模型（单机多卡）：
      - LLMEngine 只在 driver(rank 0) 里持有 ModelRunner，并负责 spawn 出 rank 1..N-1
      - 每个 worker 进程也建一个 ModelRunner(rank=r)，然后进 worker_loop 阻塞等命令
      - driver 每步用 broadcast_object 把 (seqs, is_prefill) 发给 workers，大家一起 run_model
      - 只有 driver 采样、返回 token；workers 只算 forward（logits 各卡一份，driver 采即可）
    """

    def __init__(self, config: Config, rank: int = 0, event=None, process_group=None):
        self.config = config
        self.block_size = config.block_size
        self.device = config.device
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.externally_managed = process_group is not None

        # 1) TP：driver(rank 0) 必须【先】spawn workers，再进 init_distributed。
        #    因为 init_process_group 会阻塞等所有 rank 会合(rendezvous)；若先 init 再 spawn，
        #    rank 0 会永远等一个还没被启动的 rank 1 —— 死锁。
        #    注意用 rank==0 判断而非 is_driver()：此刻 init 还没跑、全局 _RANK 尚未设置。
        self.procs = []
        if self.world_size > 1 and rank == 0 and not self.externally_managed:
            self._spawn_workers()

        # 2) 建进程组 + 绑卡（单卡 world_size==1 时是快路径 no-op）
        init_distributed(rank, self.world_size, self.device, group=process_group)

        # dtype 从 config 取（默认 bf16）。做成可配的原因：对齐 HF 排查时需要
        # 全程 fp32 跑一遍 —— 这是区分"bf16 累积舍入"和"真 bug"的关键判据。
        # 硬编码的话只能改源码，而且 KV 池已经按旧 dtype 建好了，改不干净。
        self.dtype = getattr(config, "dtype", None) or torch.bfloat16
        # 3) 建模型（layers 内部读 get_rank/get_world_size 自动按 rank 切分）+ 加载本 rank 权重
        #    按 hf_config 的 model_type 选 Qwen3 或 Qwen3.5（混合栈/MoE）。
        model_type = getattr(config.hf_config, "model_type", "qwen3")
        is_qwen35 = "qwen3_5" in model_type or "qwen3.5" in model_type
        if is_qwen35:
            # with_mtp：建 MTP 头（投机解码的 draft）。默认关，SpecLLMEngine 会打开。
            with_mtp = getattr(config, "with_mtp", False)
            self.model = Qwen35ForCausalLM(
                config.hf_config, with_mtp=with_mtp).to(self.device, self.dtype)
            load_model(self.model, config.model, mapping=PACKED_MODULES_MAPPING_QWEN35,
                       load_mtp=with_mtp)
            # ★ 前缀缓存与线性注意力不兼容，必须关掉。
            # 分页 KV 按 block 存、可复用；GatedDeltaNet 的 recurrent state 是"按序列存的
            # 一个点"，无法从前缀中间位置恢复。命中前缀时 prepare_prefill 只喂未缓存的尾巴，
            # 全注意力层能从 block 读回历史 KV，但线性层会从零状态起算 —— 它没见过被缓存的
            # 那段前缀，输出静默出错，命中率越高错得越厉害。
            # 时机：llm_engine 在 ModelRunner 之后才建 BlockManager，所以这里改来得及。
            if config.enable_prefix_cache:
                print("[nanovllm] Qwen3.5 混合栈：已自动关闭 enable_prefix_cache"
                      "（线性注意力的 recurrent state 无法从缓存前缀恢复）")
                config.enable_prefix_cache = False

        else:
            model_class = Qwen2ForCausalLM if model_type == "qwen2" else Qwen3ForCausalLM
            self.model = model_class(config.hf_config).to(self.device, self.dtype)
            load_model(self.model, config.model, mapping=PACKED_MODULES_MAPPING)
        self.is_qwen35 = is_qwen35

        # ★ 顺序关键：linear_state 的大小必须【在分 KV 之前】算出来。
        #   allocate_kv_cache 会把 gpu_memory_utilization 允许的显存全部吃成 KV block，
        #   之后再建 9 GiB 的 state buffer 必然 OOM。所以先算出要留多少，
        #   再让 KV 预算扣掉它。这里只算字节数、不分配。
        self.linear_state_bytes = self._plan_linear_state() if is_qwen35 else 0

        self.allocate_kv_cache()
        # Qwen3.5 的线性注意力层需要额外的固定大小 state buffer（与分页 KV 并存）
        if is_qwen35:
            self.allocate_linear_state()

    # ---- 多进程启动（driver 调）----
    def _spawn_workers(self) -> None:
        """rank 0 fork 出 rank 1..N-1，每个跑 _worker_entry -> 建 runner -> worker_loop。"""
        ctx = mp.get_context("spawn")
        for r in range(1, self.world_size):
            p = ctx.Process(target=_worker_entry, args=(self.config, r), daemon=True)
            p.start()
            self.procs.append(p)

    # ---- worker 主循环（rank 1.. 调；阻塞直到收到 exit）----
    def worker_loop(self) -> None:
        """worker 一直等 driver 广播来的命令并执行，直到收到退出信号。

        命令约定（driver 用 broadcast_object 发一个 dict）：
          {"cmd": "run", "seqs": [...], "is_prefill": bool}   -> 一起跑 forward
          {"cmd": "exit"}                                      -> 退出循环
        """
        while True:
            msg = broadcast_object(None)          # 从 rank 0 收命令
            if msg["cmd"] == "exit":
                break
            if msg["cmd"] == "run":
                # worker 也跑同一份 forward（KV/权重是本卡分片），但不采样、不返回
                self.run_model(msg["seqs"], msg["is_prefill"])
        destroy_distributed()

    def exit(self) -> None:
        """driver 收尾：通知 workers 退出、join、销毁进程组。"""
        if getattr(self, "externally_managed", False):
            return
        if self.world_size > 1 and is_driver():
            broadcast_object({"cmd": "exit"})
            # Workers destroy the NCCL group after receiving exit. Rank 0 must
            # participate before joining them, otherwise teardown can deadlock.
            destroy_distributed()
            for p in self.procs:
                p.join()

    # ---- 线性 state 的形状定义（预算和分配的唯一来源）----
    def _linear_state_shapes(self):
        """产出 (layer_idx, {"state": (shape, dtype), "conv": (shape, dtype)})，
        shape 第 0 维是行数。

        ★ 预算(_plan_linear_state)和分配(allocate_linear_state)都从这里取形状和 dtype。
          写成两份的话，改了形状忘改另一处 -> 预算算少 -> 分配时 OOM，
          而且报错点在分配处、病根在预算处，很难查。

        ★ recurrent state 是 **fp32**：官方 torch_recurrent_gated_delta_rule 把
          q/k/v/beta/g 全转 fp32 后递推。递推是 T 步累乘累加，bf16 的 8 位尾数
          会攒出可见误差。buffer 若是 bf16，写回时静默降精度，fp32 递推就白做了。
          conv state 存的是卷积输入窗口（模型 dtype 就够），保持 self.dtype。

        直接读 GatedDeltaNet 上的现成属性，不从 config 重推 ——
        conv_dim 是 q_dim+k_dim+v_dim 算出来的，重推容易错。
        """
        rows = self.max_state_rows
        for module in self.model.modules():
            if not isinstance(module, GatedDeltaNet):
                continue
            # layer_idx 由 qwen3_5.py 组装时赋值；没赋值就是接线漏了，早炸早发现
            assert module.layer_idx is not None, (
                "GatedDeltaNet.layer_idx 未赋值 —— qwen3_5.py 组装该层时漏了 layer_idx"
            )
            yield module.layer_idx, {
                "state": ((rows, module.num_v_heads, module.k_head_dim, module.v_head_dim),
                          torch.float32),
                "conv": ((rows, module.conv_dim, module.conv_kernel - 1), self.dtype),
            }

    # ---- 线性 state 显存预算（在分 KV 之前调，只算不分配）----
    def _plan_linear_state(self) -> int:
        """定下 state 行数上限，并返回这些 buffer 需要的总字节数。

        为什么要单独一步：state buffer 和 KV 池抢同一块显存，而 KV 池是"把剩下的全吃掉"。
        不先把 state 的量算出来从预算里扣掉，就是先吃满再 OOM。

        同时把并发上限夹到行数以内：行池耗尽会在 acquire 里 assert，
        而 scheduler 只认 max_num_seqs —— 两个数必须一致，否则高负载下必炸。
        """
        config = self.config
        rows = config.max_linear_state_seqs or config.max_num_seqs

        # 并发上限不能超过行数：每条 running 序列占一行，超了就没行可发。
        if rows < config.max_num_seqs:
            print(f"[nanovllm] max_num_seqs {config.max_num_seqs} -> {rows}"
                  f"（受 max_linear_state_seqs 限制：每条并发序列要占一行 linear state）")
            config.max_num_seqs = rows
        self.max_state_rows = rows

        per_row = 0
        for _, shapes in self._linear_state_shapes():
            for shape, dtype in shapes.values():
                # shape 的第 0 维是行数，这里要的是"每行"的量，所以从 [1:] 起算
                numel = 1
                for d in shape[1:]:
                    numel *= d
                per_row += numel * dtype.itemsize

        total = per_row * rows
        print(f"[nanovllm] linear state: {rows} 行 × {per_row / 2**20:.1f} MiB/行 "
              f"= {total / 2**30:.2f} GiB（已从 KV 池预算中扣除）")
        return total

    # ---- KV cache 分配（PagedAttention 的物理池）----
    def allocate_kv_cache(self) -> None:
        """按显存预算定 block 数，建每层的 K/V 池，并挂到各 attention 层。

        TODO（核心）：
          - cuda：torch.cuda.mem_get_info 算可用于 KV 的显存；cpu：给个固定 block 数即可
          - 每 block 每层占用 = 2(K/V) * block_size * num_kv_heads * head_dim * dtype
          - 求 num_kvcache_blocks，写回 config
          - 建张量形状约 [num_layers, 2, num_blocks, block_size, num_kv_heads, head_dim]
          - 把每层的 k_cache/v_cache 赋给对应 Attention 模块（供 store_kvcache 用）
        """
        config = self.config
        hf = config.hf_config

        # ★ 只有【全注意力层】占分页 KV（线性层没有 k_cache 属性，下面的循环会跳过它）。
        #   所以"每 block 的每层开销"要按全注意力层数算，否则 3:1 混合栈下 block_bytes
        #   高估 4× → num_blocks 少 4×，把 Qwen3.5 省 KV 显存的卖点直接抵消掉。
        #   取不到时回退总层数（Qwen3 走这条）。
        full_ids = getattr(self.model, "full_attn_layer_ids", None)
        num_layers = len(full_ids) if full_ids else hf.num_hidden_layers
        # ★ TP：每张卡只存自己负责的那份 kv head。
        # TODO(10): num_kv_heads = hf.num_key_value_heads // get_world_size()
        #   为什么能整除、为什么不用通信：attention 在 head 维度独立，
        #   本卡的 q head 只和本卡的 kv head 做注意力，跨卡的 head 互不相关，所以 KV 直接切、不通信。
        #   这也是 TP 省 KV 显存的来源：单卡 KV 池只需 1/tp。
        num_kv_heads = hf.num_key_value_heads // get_world_size()  # TODO: 改成 // get_world_size()
        head_dim = getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads)
        block_size = config.block_size  # nano-vllm 默认 256（per-block token
        block_bytes = 2 * num_layers * block_size * num_kv_heads * head_dim * self.dtype.itemsize

        if self.device == "cuda":
            if config.num_kvcache_blocks > 0:
                # 显式指定块数：跳过按显存比例自动测。
                # ★ 共享卡上必须有这个逃生口 —— 下面的预算公式减的是 used_bytes，
                #   里面【包含别人进程占的显存】。同事起个大任务，
                #   total*util - used 就变成负数，自己的小模型也起不来。
                num_blocks = config.num_kvcache_blocks
            else:
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                used_bytes = total_bytes - free_bytes
                # ★ 扣掉线性 state buffer 要占的显存（Qwen3.5 才非 0）。
                #   不扣的话 KV 池会把预算吃干，紧接着建 state buffer 就 OOM。
                budget_bytes = (total_bytes * config.gpu_memory_utilization
                                - used_bytes - self.linear_state_bytes)
                num_blocks = int(budget_bytes // block_bytes)

        else:
            num_blocks = config.num_kvcache_blocks if config.num_kvcache_blocks > 0 else 256
        config.num_kvcache_blocks = num_blocks

        assert num_blocks > 0, (
            f"KV 池预算不足，算出 {num_blocks} 个 block。\n"
            f"  每 block {block_bytes / 2**20:.1f} MiB（{num_layers} 个全注意力层）\n"
            f"  linear state 已占 {self.linear_state_bytes / 2**30:.2f} GiB\n"
            f"调小 max_linear_state_seqs（当前 {getattr(self, 'max_state_rows', '-')}）"
            f"或调大 gpu_memory_utilization。"
        )

        self.kv_cache = torch.zeros(
            num_layers,
            2,
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            dtype = self.dtype,
            device = self.device,
        )

        # 线性注意力层没有 k_cache 属性，不会挂到这里 —— 天然只有全注意力层占分页 KV，
        # 与上面按 full_attn_layer_ids 算的 num_layers 对齐。
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[layer_id, 0]
                module.v_cache = self.kv_cache[layer_id, 1]
                layer_id += 1

    # ---- 线性注意力 state 分配（Qwen3.5 专用；与分页 KV 并存）----
    def allocate_linear_state(self) -> None:
        """给每个 GatedDeltaNet 层预留固定大小的 recurrent state + conv state buffer。

        与 KV 池的根本区别：大小只和 (max_num_seqs, head 维度, conv kernel) 有关，
        与序列长度【无关】—— 这正是线性注意力省显存的地方，也是你项目里值得写的点。

        形状和行数都来自 _linear_state_shapes（预算与分配的唯一来源），
        本方法只负责真正 torch.zeros 出来。行数已由 _plan_linear_state 定好，
        并且它已经把 config.max_num_seqs 夹到 <= 行数 —— 不要在这里重读 config，
        那样和预算里扣掉的量可能不一致。

        字典 key 是【全局层号】：3:1 栈下形如 0,1,2,4,5,6,8,...（不连续）。
        GatedDeltaNet 用 self.layer_idx 索引，两边必须一致，别重新编号成 0,1,2,...。
        键名必须是 "state"/"conv"：gated_deltanet.py 按这两个名字读写。
        """
        self.linear_state = {
            layer_idx: {
                name: torch.zeros(shape, dtype=dtype, device=self.device)
                for name, (shape, dtype) in shapes.items()
            }
            for layer_idx, shapes in self._linear_state_shapes()
        }

        # 挂载行号分配器（device 要传：rows_of 返回的索引张量必须在 GPU 上）
        self.state_pool = LinearStatePool(self.max_state_rows, self.linear_state, self.device)

    # ---- 输入准备 ----
    def prepare_prefill(self, seqs: list[Sequence]):
        """组 prefill 输入。

        TODO：
          - 拼平所有序列的（未缓存部分）token 成 1D input_ids、positions
          - 建 cu_seqlens_q / cu_seqlens_k（变长序列切分用的前缀和）
          - 建 slot_mapping：每个 token 写到 KV 池的哪个槽（block_id*block_size+offset）
          - 前缀缓存命中的 token 不重复计算，但要计入 context_len / block_tables
          - set_context(is_prefill=True, ...)，返回 input_ids, positions
        """

        input_ids = []
        cu_seqlens_q = [0]
        sum = 0
        slot_mapping = []
        positions = []
        block_size = self.config.block_size
        block_tables = []
        context_lens = []

        for seq in seqs:
            input_ids += seq.token_ids[seq.num_cached_tokens:]
            positions += range(seq.num_cached_tokens, len(seq.token_ids))

            sum += len(seq.token_ids) - seq.num_cached_tokens
            cu_seqlens_q.append(sum)

            block_tables.append(seq.block_table)
            context_lens.append(len(seq.token_ids))

            for i in range( seq.num_cached_tokens, len(seq.token_ids) ):
                block_id = seq.block_table[i // block_size]
                offset = i % block_size
                slot_mapping.append(block_id * block_size + offset)

        cu_seqlens_q = torch.tensor(
            cu_seqlens_q,
            device = self.device
        )

        slot_mapping = torch.tensor(
            slot_mapping,
            device=self.device
        )

        # Qwen3.5：prefill 时线性层从零状态起算。acquire 负责取行 + 清零该行。
        # 顺序必须与 seqs 一致：gated_deltanet 用 seq_state_ids[i] 对应 cu_seqlens_q 第 i 段。
        linear_state = getattr(self, "linear_state", None) if getattr(self, "is_qwen35", False) else None
        seq_state_ids = None
        if linear_state:
            seq_state_ids = self.state_pool.rows_tensor([seq.seq_id for seq in seqs])

        set_context(
            is_prefill=True,
            cu_seqlens_q = cu_seqlens_q,
            slot_mapping = slot_mapping,
            block_tables = block_tables,
            context_lens = context_lens,
            linear_state = linear_state,
            seq_state_ids = seq_state_ids,
        )

        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        """组 decode 输入。

        TODO：
          - 每个序列取最后一个 token 作 input_ids，positions=len-1
          - slot_mapping：每序列最后一个 token 的槽位
          - block_tables：padding 成矩形张量（attention 分页 gather 用）
          - context_lens：各序列当前长度
          - set_context(is_prefill=False, ...)，返回 input_ids, positions
        """
        input_ids = []
        block_tables = []
        context_lens = []
        slot_mapping = []
        positions = []
        block_size = self.config.block_size
        # ★ block_table 里的物理块号会被 gather_kv_for_decode 直接拿去索引 KV 池
        #   （k_cache[block_id]）。表里有失效块号时 CUDA 侧只会报 "device-side assert
        #   triggered" 并且异步、栈顶落在很远的地方（实测报在 sample 里），
        #   极难定位。所以在 Python 层先校验，把它变成一条能直接指出是哪条序列的报错。
        num_blocks = self.kv_cache.shape[2]

        for seq in seqs:
            for bid in seq.block_table:
                assert 0 <= bid < num_blocks, (
                    f"序列 {seq.seq_id} 的 block_table 含非法物理块号 {bid}"
                    f"（合法范围 0..{num_blocks - 1}）；block_table={seq.block_table}"
                )
            input_ids.append(seq.token_ids[-1])
            positions.append(len(seq.token_ids) - 1)
            block_tables.append(seq.block_table)
            context_lens.append(len(seq.token_ids))

            end_pos = len(seq.token_ids) - 1
            block_id = seq.block_table[end_pos // block_size]
            offset = end_pos % block_size
            slot_mapping.append(block_id * block_size + offset)

        slot_mapping = torch.tensor(
            slot_mapping,
            device=self.device
        )

        # Qwen3.5：decode 时按 seq_id 查回 prefill 分配的同一行。
        # ★ 不能用 batch 顺序（arange）：序列会提前撞 eos 退出、也会被抢占，
        #   成员和顺序都在变，一旦错位就读到别人的 state，静默串话。
        linear_state = getattr(self, "linear_state", None) if getattr(self, "is_qwen35", False) else None
        seq_state_ids = None
        if linear_state:
            seq_state_ids = self.state_pool.rows_of([seq.seq_id for seq in seqs])

        set_context(
            is_prefill=False,
            block_tables=block_tables,
            slot_mapping = slot_mapping,
            context_lens=context_lens,
            linear_state = linear_state,
            seq_state_ids = seq_state_ids,
        )

        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]) -> torch.Tensor:
        # TODO: 收集各序列的 temperature 做成张量，供 sample 用
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.sampling_params.temperature)

        temperatures =  torch.tensor(
            temperatures,
            device = self.device
        )
        return temperatures

    # ---- 前向 + 采样 ----
    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        """driver(rank 0) 对外主入口：广播命令给 workers -> 大家一起前向 -> driver 采样返回。

        单卡时（world_size==1）broadcast 是 no-op，退化成原来的直连行为。
        """
        # ★ TP：先把这一步的输入广播给 workers，让它们一起进 run_model
        if getattr(self, "externally_managed", False):
            raise RuntimeError("External PD workers must collectively call run_model, not the driver command loop")
        if self.world_size > 1:
            broadcast_object({"cmd": "run", "seqs": seqs, "is_prefill": is_prefill})

        logits, temperatures = self.run_model(seqs, is_prefill)
        # 只有 driver 采样（logits 每卡都算出完整词表，driver 采即可；workers 丢弃）
        return self.sample(logits, temperatures)

    @torch.inference_mode()
    def run_model(self, seqs: list[Sequence], is_prefill: bool):
        """真正的前向：准备输入 -> model forward -> compute_logits。
        driver 和 workers 都会执行（各自用本卡的权重/KV 分片，中间靠 all_reduce 对齐）。
        返回 (logits, temperatures)；worker 端的返回值在 worker_loop 里被忽略。
        """
        if(is_prefill):
            input_ids, positions = self.prepare_prefill(seqs)
        else:
            input_ids, positions = self.prepare_decode(seqs)

        input_ids = torch.tensor(
            input_ids,
            device=self.device
        )

        positions = torch.tensor(
            positions,
            device=self.device
        )

        temperatures = self.prepare_sample(seqs)
        hidden = self.model(input_ids, positions)
        callback = getattr(self, 'prefill_feature_callback', None)
        if is_prefill and callback is not None:
            offset = 0
            for seq in seqs:
                count = len(seq.token_ids) - seq.num_cached_tokens
                callback(seq, hidden[offset:offset + count], seq.num_cached_tokens,
                         len(seq.token_ids), self.model.lm_head)
                offset += count

        if (is_prefill):
            last_indices = []
            sum = 0
            for seq in seqs:
                sum += len(seq.token_ids) - seq.num_cached_tokens
                last_indices.append(sum - 1)

            last_indices = torch.tensor(
                last_indices,
                device=self.device
            )
            last_hidden = hidden[last_indices]

        else:
            last_hidden = hidden

        logits = self.model.compute_logits(last_hidden)
        return logits, temperatures

    @torch.inference_mode()
    def run_prefill_chunk(self, seq: Sequence, end: int):
        """Advance ONE dense-Qwen3 prompt from its cached cursor up to end.

        Queries and KV writes cover only [start, end); attention sees [0, end).
        Positions stay absolute. Only the final chunk evaluates the LM head.
        The caller owns page reservation and must discard a failed request.
        """
        if self.is_qwen35:
            raise ValueError('Chunked PD prefill supports dense Qwen3 only')
        start = seq.num_cached_tokens
        if (len(seq.token_ids) != seq.num_prompt_tokens or
                not 0 <= start < end <= seq.num_prompt_tokens or
                end > self.config.max_model_len):
            raise ValueError('Invalid prompt-only chunk range or position capacity')
        size = self.config.block_size
        if len(seq.block_table) < (end + size - 1) // size:
            raise ValueError('Chunk KV pages have not been reserved')
        slots = [seq.block_table[pos // size] * size + pos % size
                 for pos in range(start, end)]
        try:
            set_context(
                is_prefill=True,
                cu_seqlens_q=torch.tensor([0, end - start], device=self.device),
                slot_mapping=torch.tensor(slots, device=self.device),
                block_tables=[seq.block_table], context_lens=[end])
            hidden = self.model(
                torch.tensor(seq.token_ids[start:end], device=self.device),
                torch.arange(start, end, device=self.device))
            callback = getattr(self, 'prefill_feature_callback', None)
            if callback is not None:
                callback(seq, hidden, start, end, self.model.lm_head)
            logits = (self.model.compute_logits(hidden[-1:])
                      if end == seq.num_prompt_tokens else None)
            seq.num_cached_tokens = end
            return logits
        finally:
            reset_context()

    @torch.inference_mode()
    def sample(self, logits: torch.Tensor, temperatures: torch.Tensor) -> list[int]:
        # TODO: temperature==0 取 argmax；否则 softmax(logits/temp) 后多项式采样
        temperatures = temperatures.tolist()
        token_ids = []
        for i in range( len(temperatures) ):
            temperature = temperatures[i]
            if(temperature == 0):
                token_ids.append( torch.argmax(logits[i], dim = -1).item())
            else:
                probs = torch.softmax(logits[i] / temperature, dim = -1)
                token_ids.append(torch.multinomial(probs, num_samples=1).item() )

        return token_ids


# ---- worker 进程入口（模块级函数，spawn 需要可 pickle 的顶层可调用）----
def _worker_entry(config: Config, rank: int) -> None:
    """rank 1..N-1 的进程从这里起：建自己的 ModelRunner，然后进 worker_loop 跟随 driver。"""
    runner = ModelRunner(config, rank=rank)
    runner.worker_loop()
