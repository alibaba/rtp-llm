# 常驻图的会话准入容量

`processing_size` 限制尚未结束的 Navi worker/session 数，不是当前正在执行的 kernel compute 数。`NaviServerStreamQueueItem` 将 `TaskQueueHolder` 交给 `NaviServerStream`，再交给 `NaviStreamSession`；只有 `NaviWorkerBase` 的 item count 归零时才释放准入名额。双向缓存流的两次请求之间也持续占用名额。

原服务端配置为 processing 1024、queue 1024。真实 Navi TaskQueue 单测保持 1500 个不同 holder 时，仅启动 1024 个，余下 476 个排队；释放一个才启动第 1025 个。服务端自身的维护/指标常驻图还占一个名额。H3 探测客户端与模型进程客户端也可能分别创建连接，不能用 GPU worker 数等同 server session 数。

服务端现在默认 processing 8192、queue 8192。线程数仍为 4，不增加线程池或连接管理。环境变量每项只配置一个值：

| 环境变量 | ServerConfig 字段 | 默认值 |
|---|---|---:|
| `NAVI_SCHED_CACHE_SERVER_PROCESSING_SIZE` | `processing_size` | 8192 |
| `NAVI_SCHED_CACHE_SERVER_QUEUE_SIZE` | `queue_size` | 8192 |

两项均要求为 1 到 2147483647 的整数，布尔值不合法。它们不作用于客户端；客户端的 processing/queue 均保持 1024。容量只是准入上限，不预分配 8192 份缓存 payload；实际长期图开销仍需纳入至少 5 GiB 的执行内存预留并实测。

`test/session_queue/SessionQueueCapacityProbe.cpp` 使用 Navi 原生四线程 TaskQueue 和 1500 个独立长期 holder，验证旧上限及新容量；这是队列生命周期测试，不声称完成 1500 个独立 Python 客户端的全链路压力验收。配置测试覆盖环境变量、正数边界、JSON 输出和 dataclass/SDK round trip。

该配置在服务启动时生效。当前接口没有在线修改 task queue 的入口，不能将设置环境变量说成已热更新。内存服务重启会丢该节点缓存；多副本也不能保证每个剩余前缀仍可恢复，不得宣称滚动重启无损。应先保留原节点评估新节点扩容，或选择真实 checkpoint 已排空的窗口再升级。Navi 动态更新能否保留同一个 `StoreR` 尚须另行验证；没有验证前不能据此实施无损升级，也不新增自造迁移、持久化或主节点。
