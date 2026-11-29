"""张量并行(TP)通信基础设施 —— v3 重新引入分布式的地基。

v3 主体是单卡;这个模块把"多进程 + NCCL 进程组 + 集合通信"这层地基补回来，
让 layers/ 里的并行层能调 all_reduce / all_gather，让 model_runner 能按 rank 建 KV。

设计约定（单机多卡，最简单的一种）：
  - world_size == tensor_parallel_size（只做 TP，不叠加 PP/DP）
  - 每张卡一个进程，进程的 rank 就是它负责的那片
  - 用 torch.distributed + NCCL backend；主进程是 rank 0

★ 这个文件是 boilerplate（通信管道），已给可用实现，你一般不用改。
   要填的 TP 逻辑（切哪一维、何时 all_reduce）在 linear.py / qwen3.py / model_runner.py。
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


# 进程级全局：当前进程负责第几片、一共几片。init 后填。
_RANK: int = 0
_WORLD_SIZE: int = 1
_GROUP = None  # None preserves the original standalone TP default group.


def init_distributed(rank: int, world_size: int, device: str = "cuda", group=None) -> None:
    """每个进程启动时调一次：绑定 GPU、建进程组。

    - MASTER_ADDR / MASTER_PORT：进程组会合地址（单机用 localhost 即可）
    - backend：GPU 用 "nccl"，纯 CPU 调试用 "gloo"
    - 绑卡：rank r 用 cuda:r（TP 下一进程一卡）
    """
    global _RANK, _WORLD_SIZE, _GROUP
    _RANK, _WORLD_SIZE = rank, world_size
    _GROUP = group
    if group is not None:
        if not dist.is_initialized():
            raise RuntimeError("An externally managed TP group requires distributed initialization")
        if dist.get_rank(group) != rank or dist.get_world_size(group) != world_size:
            raise ValueError("TP-local rank/world size do not match the supplied process group")
        # The external launcher owns GPU placement and group teardown.
        return

    if world_size == 1:
        # 单卡：不建进程组，parallel 的各 helper 会走 world_size==1 的快路径
        if device == "cuda":
            torch.cuda.set_device(0)
        return

    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29500")

    backend = "nccl" if device == "cuda" else "gloo"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    if device == "cuda":
        torch.cuda.set_device(rank)   # rank r -> cuda:r


def destroy_distributed() -> None:
    """收尾：销毁进程组（主进程结束前、workers 退出后调）。"""
    if _GROUP is None and dist.is_initialized():
        dist.destroy_process_group()


def get_rank() -> int:
    return _RANK


def get_world_size() -> int:
    return _WORLD_SIZE


def is_driver() -> bool:
    """rank 0 是 driver（跑 scheduler + 采样），其余是 worker。"""
    return _RANK == 0


# ---- 集合通信封装（layers 里调这两个，别直接调 dist）----

def all_reduce(x: torch.Tensor) -> torch.Tensor:
    """把各卡的 x 求和到每张卡（in-place，返回同一张量）。

    RowParallel 的 forward 末尾用它：每卡只算了"部分和"，all_reduce 得到全和。
    world_size==1 时是 no-op。
    """
    if _WORLD_SIZE == 1:
        return x
    dist.all_reduce(x, op=dist.ReduceOp.SUM, group=_GROUP)
    return x


def all_gather_last_dim(x: torch.Tensor) -> torch.Tensor:
    """沿最后一维把各卡的分片拼成完整张量（vocab 并行的 lm_head 会用；进阶）。

    world_size==1 时直接返回。
    """
    if _WORLD_SIZE == 1:
        return x
    parts = [torch.empty_like(x) for _ in range(_WORLD_SIZE)]
    dist.all_gather(parts, x, group=_GROUP)
    return torch.cat(parts, dim=-1)


def broadcast_object(obj):
    """rank 0 把一个可 pickle 的 Python 对象广播给所有 rank，返回该对象。

    driver 每步用它把"这一步要跑的输入"发给 workers；workers 在 worker_loop 里收。
    （真实 nano-vLLM 用共享内存做这件事以求快；这里用 broadcast_object_list，
      逻辑等价、好调试，作为骨架足够。）
    world_size==1 时直接返回原对象。
    """
    if _WORLD_SIZE == 1:
        return obj
    holder = [obj]
    src = 0 if _GROUP is None else dist.get_global_rank(_GROUP, 0)
    dist.broadcast_object_list(holder, src=src, group=_GROUP)
    return holder[0]
