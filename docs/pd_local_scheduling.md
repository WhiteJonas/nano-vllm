# D 内部 SJF 与等待升级

在 `--decode-placement predicted-shortest-queue` 下，默认启用 `--decode-scheduling sjf-aging --decode-max-wait 1.0`。指定 `--decode-scheduling fcfs` 可作对照。原有load路由仍默认fcfs，保留历史实验路径。

四个D各有独立的逻辑待执行队列，队列元数据存放在CPU broker内，按routing_target隔离；每个D的独立执行循环在token步间拉取自己的下一个请求。请求的待执行队列和已运行active batch分开管理。

## 规则

1. 普通请求按UAC校准后的总输出长度upper升序，即SJF；相同长度按进入D队列顺序FIFO。
2. 从请求完成路由、进入对应D队列开始计时；等待达到decode-max-wait（默认1秒）仍未接纳执行，则优先级升级。
3. 优先请求始终在普通请求前；优先请求按进入D队列顺序FIFO，不再按长度排序。
4. 预测超时/异常的请求没有有效长度，普通队列中按无穷大预算排序，仍能在等待达到阈值后进入优先FIFO。
5. 调度检查时动态计算升级，不额外启动计时线程。计时采用perf_counter；阈值达到后的下一个调度检查生效，不承诺1秒内必然开始。
6. 已导入并开始生成的请求继续continuous batching，不抢占、不在每个token步重新按剩余长度排序；这是非抢占SJF，不是SRPT。
7. 当前队首无法满足实际KV/执行槽位时等待，不绕过它接纳低优先级请求。资源不足可能让优先请求仍等待超过1秒。

等待升级阈值与预测等待beta独立：前者从D入队计时，后者从P完成后等待预测计时；也不同于短P的400ms SLO。

## 实现

- `nanovllm/pd/local_queue.py`：排序键，优先FIFO为(0,入队序号)，普通SJF为(1,校准长度,入队序号)。
- `nanovllm/pd/shared_decode.py`：先为待路由请求确定目标并入对应D队列，再选该D的队首做物理准入；支持local_queue_snapshot查询优先级与等待时长。
- `benchmarks/bench_pd_tp4.py`：一个P批次的逐请求交接全部提交后，通过wait_any_assignment等待任意已接纳请求并发送其KV。不能固定按原P顺序发送，否则D等待短请求而P等待长请求会形成死锁。
- `decode-routing.json`：routing_decisions记录queued_at和queue_order；assignments的local_dispatch记录实际等待时长、是否优先及策略。各D资源快照的local_waiting_requests反映实际逻辑待执行请求数。

物理KV仍按完整输出上限准入。本次只修改队列顺序和交接发送顺序，不声称实现预测预算动态扩容。队列尚未获得物理额度的请求保留在协调器中，KV仍由P持有；路由时立即扣除预测逻辑预留，实际接纳时将其转换为完整输出上限的物理预算，详见pd_waiting_reservations.md。

## 验证

CPU测试及回归31项通过：普通SJF、达到1秒边界升级、优先FIFO、长度相同FIFO、D队列隔离、优先队首容量不足时不被普通请求绕过、乱序交接接纳、已运行请求不被抢占，以及原回退/UAC/资源/共享Decode/闭环路径。

此次新增本地队列与乱序交接尚未完成八卡集成验证；此前八卡UAC结果不代表新调度已验证。
