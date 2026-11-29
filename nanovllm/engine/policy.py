"""可插拔调度策略 —— Week 3-4 核心（直接对接"基于输出长度预测的请求调度"研究）。

设计：把"waiting 队列该按什么顺序出队 prefill"这件事，从 Scheduler 里抽出来，
交给一个 SchedulingPolicy。Scheduler 只负责预算/块/抢占等机制，策略只负责排序。
这样换调度算法 = 换一个 Policy 对象，机制代码一行不用动，A/B 实验干净。

三档（收益从"上界"到"可落地"）：
  - FCFS            基线：先到先服务，等价于原始行为。
  - OracleSJF       用"真实输出长度"做最短作业优先（SJF/SRPT），测收益上界——
                    证明"知道输出长度到底值多少"，为预测器定标。
  - PredictedSJF    用一个轻量预测器估输出长度再排序，是研究的最小可运行原型；
                    量"预测误差 -> Goodput 损失"的关系。

接线已给好（见 Scheduler.schedule 里的 policy.order_waiting 调用）。
留给你的核心：每个策略怎么排序、预测器怎么估长度。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from nanovllm.engine.sequence import Sequence


class SchedulingPolicy(ABC):
    """调度策略接口：给定当前 waiting 队列，返回"本次优先考虑的出队顺序"。

    约定：返回的是 waiting 里 Sequence 的一个排列（不增删元素）。Scheduler 会
    按这个顺序尝试 admit（仍受 max_num_seqs / token 预算 / can_allocate 约束）。
    """

    name: str = "base"

    @abstractmethod
    def order_waiting(self, waiting: list[Sequence]) -> list[Sequence]:
        ...

    def on_arrival(self, seq: Sequence) -> None:
        """新请求入队时的钩子（预测器可在这里预先估长度并缓存）。默认无操作。"""
        return None


class FCFS(SchedulingPolicy):
    """先到先服务：保持入队顺序。等价于原始 nano-vllm 行为，作基线。"""

    name = "fcfs"

    def order_waiting(self, waiting: list[Sequence]) -> list[Sequence]:
        return list(waiting)


class OracleSJF(SchedulingPolicy):
    """最短作业优先（用真实输出长度）。测收益上界。

    依赖：Sequence.true_output_len —— 由 benchmark trace 注入的"真实/预设输出长度"。
    真实服务里拿不到，但研究里用它标出"完美预测能带来多少 Goodput"。
    """

    name = "oracle_sjf"

    def order_waiting(self, waiting: list[Sequence]) -> list[Sequence]:
        # ★ 按【剩余输出长度】排序（SRPT：最短剩余处理时间），不是"输出 - 总长度"。
        #   num_tokens = prompt + 已生成，用它减会把 prompt 长度混进排序键——
        #   结果"prompt 长但输出短"的请求被排到前面，SJF 收益被破坏甚至转负（实测
        #   goodput 从 0.34 掉到 0.18）。正确是 num_completion_tokens（已生成数）：
        #   刚到达 = 纯输出长度（SJF），被抢占重排 = 剩余输出（SRPT）。
        waiting.sort(key=lambda x: x.true_output_len - x.num_completion_tokens)
        return waiting


class LengthPredictor(ABC):
    """输出长度预测器接口。喂给 PredictedSJF 用。"""

    @abstractmethod
    def predict(self, seq: Sequence) -> float:
        """给一个（通常刚到达、只有 prompt 的）序列，估计它的输出 token 数。"""
        ...


class PromptLengthPredictor(LengthPredictor):
    """最朴素的 baseline 预测器：用 prompt 长度线性映射到输出长度。
    仅作占位/对照；真正的预测器（小分类器 / 回归头 / 复用你科研里的方法）替换这里。
    """

    def __init__(self, slope: float = 1.0, bias: float = 0.0):
        self.slope = slope
        self.bias = bias

    def predict(self, seq: Sequence) -> float:
        # TODO(核心)：把它换成你的预测逻辑。当前只是 prompt_len 的线性函数占位。
        return self.slope * seq.num_prompt_tokens + self.bias


class PredictedSJF(SchedulingPolicy):
    """用预测器估输出长度做 SJF —— 研究原型。"""

    name = "predicted_sjf"

    def __init__(self, predictor: LengthPredictor):
        self.predictor = predictor
        self._cache: dict[int, float] = {}   # seq_id -> 预测长度，避免重复预测

    def on_arrival(self, seq: Sequence) -> None:
        # 到达即预测一次,还能生成多少个token，并缓存（也便于事后统计预测误差）
        self._cache[seq.seq_id] = self.predictor.predict(seq)

    def order_waiting(self, waiting: list[Sequence]) -> list[Sequence]:
        return sorted(waiting, key=lambda s: self._cache.get(s.seq_id))


def build_policy(name: str, **kwargs) -> SchedulingPolicy:
    """按名字造策略，供 CLI / benchmark 选择。"""
    if name == "fcfs":
        return FCFS()
    if name == "oracle_sjf":
        return OracleSJF()
    if name == "predicted_sjf":
        predictor = kwargs.get("predictor") or PromptLengthPredictor()
        return PredictedSJF(predictor)
    raise ValueError(f"未知调度策略: {name}")
