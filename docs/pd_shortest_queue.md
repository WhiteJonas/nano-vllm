# 容量约束下的最短等待队列路由

启用：`--maps-head <预测头目录> --decode-placement predicted-shortest-queue`。
旧参数 `predicted-best-fit` 为兼容别名，现也执行本策略；输出 placement 记录规范名称，防止与旧实验混淆。默认 `load` 路径不变。

1. 根据预测输出长度和历史误差修正估算所需 KV 页。
2. 候选 D 必须满足 effective_free_blocks >= predicted_pages；有效容量仍扣除在途交接和已路由等待请求的预留。
3. 在候选中选择等待请求数最少的 D。等待队列只计已路由、尚未准入的请求，不含活跃 Decode 或已准入待导入请求。
4. 等长时按 D rank 升序打破平局，不再使用剩余页最小作为选择依据。
5. 每条路由都在同一锁内更新预留和目标，下一条重新计算容量与队列长度。
6. 没有容量可行 D 时仍选有效空闲最多者；预测超时/异常仍回退 RR。

路由记录新增 candidate_waiting_requests，可与 candidate_effective_pages 一起复核决策。SJF/等待升级、实际按完整输出上限准入、固定目标和同步 KV 交接保持原行为。队列短不保证立即准入；此改动没有实现此前讨论的异步交接。

历史 Best-fit 报告保持原数据，不代表新策略性能。本地 CPU broker 回归验证不等于八卡 NCCL 集成或性能验证。
