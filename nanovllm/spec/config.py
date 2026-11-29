"""投机解码配置。

单独一个 dataclass 而不是塞进 Config 的理由：投机解码是可选特性，
关掉时整个 nanovllm.spec 包不该被 import（draft 模型也不该被加载）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class SpecDecodeConfig:
    # ---- 候选来源（二选一）----
    #: "mtp"   —— 用 Qwen3.5 自带的 MTP 头（不需要 draft_model，词表天然一致，
    #:            KV 挂进主池 -> 回滚自动对齐）。生产路线，对齐 vLLM/SGLang。
    #: "draft" —— 外挂小模型（draft_runner.py）。逻辑简单、好调试，
    #:            且可作为"独立 draft vs MTP 头"的对照实验。
    #:
    #: ★ 两条都保留的价值：同样的 verify 机制下比接受率，直接回答
    #:   "为什么独立 draft model 正在被取代"（SPEC_DECODE_TASKS.md §8 的口头题），
    #:   而且是自己测出来的数据。
    method: str = "mtp"

    # ---- draft 模型（method == "draft" 时用）----
    draft_model: str = ""
    #: draft 模型分到的显存比例。draft 小得多，给一小块就够；
    #: 太大会把 target 的 KV 池挤掉 —— 两个池子抢同一张卡的显存。
    draft_gpu_memory_utilization: float = 0.15
    #: draft 的 KV block 数上限（-1 = 按上面的显存比例自动测）。
    draft_num_kvcache_blocks: int = -1

    # ---- 投机参数 ----
    #: 每轮草稿长度 γ。存在最优值：太大时被拒草稿的算力全浪费。
    #: 常用 4-8，最优值随接受率变化（bench_spec_decode.py --sweep gamma 扫它）。
    gamma: int = 5
    #: True = 修正拒绝采样（无损，采样路径）；False = greedy 逐位置比 argmax。
    #: 两条都要能跑：greedy 好调试，采样路径才体现懂那个公式。
    use_rejection_sampling: bool = True

    # ---- 实验开关 ----
    #: 关掉则退化成普通 decode（A/B 对照用的 baseline）。
    enabled: bool = True
    #: 统计接受率/加速比所需的计数器（bench 用；生产可关）。
    collect_stats: bool = True
    #: Qwen3.5 专用：verify 前是否快照线性 state。
    #: ★ 混合栈模型必须开，否则被拒后 state 无法退回 -> 静默算错。
    #: 留这个开关只为量化"快照开销占比"这一项实验（关掉跑出的数是错的，仅用于测开销）。
    snapshot_linear_state: bool = True

    def __post_init__(self):
        if not self.enabled:
            return
        assert self.method in ("mtp", "draft"), (
            f'method 只能是 "mtp" 或 "draft"，当前 {self.method!r}'
        )
        assert self.gamma >= 1, f"gamma 必须 >= 1，当前 {self.gamma}"

        if self.method == "draft":
            assert self.draft_model, 'method="draft" 必须指定 draft_model'
            assert os.path.isdir(self.draft_model), f"draft 模型目录不存在: {self.draft_model}"
            assert 0 < self.draft_gpu_memory_utilization < 1, (
                f"draft_gpu_memory_utilization 应在 (0,1)，当前 {self.draft_gpu_memory_utilization}"
            )
        else:
            # MTP 不需要 draft 模型。传了就是配置搞混了，早报早发现。
            assert not self.draft_model, (
                'method="mtp" 时不该指定 draft_model（MTP 头来自主 checkpoint）。'
                '要用外挂 draft 请设 method="draft"。'
            )


@dataclass
class SpecStats:
    """接受率/加速比统计。bench_spec_decode.py 读它出曲线。"""

    # ★ 口径是【序列-轮】：一批 B 条序列跑一轮 draft-verify 记 B，不是记 1。
    #   必须和 num_drafted / num_emitted 一致（它们也按序列累加），
    #   否则 mean_accepted_len 会被批大小放大 B 倍，和理论值没法比。
    num_rounds: int = 0
    num_drafted: int = 0            # 累计草稿 token 数（= num_rounds * gamma）
    num_accepted: int = 0           # 累计被接受的草稿 token 数（不含 bonus/重采样）
    num_emitted: int = 0            # 累计真正产出的 token 数（含 bonus/重采样）
    #: 累计【真正被验过】的候选位置数。★ 这才是估 α 的正确分母。
    #: 被拒后本轮 break，后面的位置从没参与判定，却仍计入 num_drafted ——
    #: 用 num_drafted 当分母会系统性低估 α，进而把 theoretical_mean_len 算小，
    #: 看上去像是"实测长度远高于理论"（实际是估计量偏了，不是实现错了）。
    #: num_drafted 保留原义（产生了多少草稿），它是衡量浪费算力的正确分母。
    num_evaluated: int = 0
    snapshot_seconds: float = 0.0   # 线性 state 快照+恢复耗时（Qwen3.5 固有开销）
    draft_seconds: float = 0.0
    verify_seconds: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        """单 token 接受率 α。用它对照理论期望长度做自检（见 §2）。

        ★ 分母是 num_evaluated（真正验过的位置），不是 num_drafted。
          理由见 num_evaluated 的注释。老数据没有该字段时回退到 num_drafted。
        """
        denom = self.num_evaluated or self.num_drafted
        return self.num_accepted / denom if denom else 0.0

    @property
    def draft_waste_rate(self) -> float:
        """被浪费的草稿比例 = 1 - 接受数/生成数。分母是 num_drafted（真的算了那么多）。
        这个数才是"投机解码的算力代价"，和 α 是两回事，别混。
        """
        if not self.num_drafted:
            return 0.0
        return 1.0 - self.num_accepted / self.num_drafted

    @property
    def mean_accepted_len(self) -> float:
        """平均每轮产出 token 数。理论值 E = (1-α^(γ+1))/(1-α)。"""
        return self.num_emitted / self.num_rounds if self.num_rounds else 0.0

    def theoretical_mean_len(self, gamma: int) -> float:
        """给定实测 α 的理论期望产出长度 —— 和 mean_accepted_len 对不上说明实现有 bug。"""
        a = self.acceptance_rate
        if a >= 1.0:
            return gamma + 1.0
        return (1.0 - a ** (gamma + 1)) / (1.0 - a)

    def summary(self) -> dict:
        return {
            "rounds": self.num_rounds,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "draft_waste_rate": round(self.draft_waste_rate, 4),
            "mean_accepted_len": round(self.mean_accepted_len, 3),
            "emitted": self.num_emitted,
            "draft_s": round(self.draft_seconds, 3),
            "verify_s": round(self.verify_seconds, 3),
            "snapshot_s": round(self.snapshot_seconds, 3),
        }
