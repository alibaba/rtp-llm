# 本地调用失败原因

原有 CallClosure::run(index, reply)、Python Runtime.call 的 None 返回、operation/status100 和既有指标维度保持不变。可选 DetailedCallClosure 通过本地 ReplyData 接收失败原因，不进入网络协议，也不携带原生错误消息。

独立指标 `cache.call_failure_qps` 复用原客户端 App/Deployment/Host/role 标签，另附 operation、status100、failure_reason、navi_ec。reason 只有 deadline、stream_closed、unknown；navi_ec 仅为 Navi 原生错误码，正常 EOF 或客户端截止时间为0。没有 key、requestID、错误消息或新面板变量。

`deadline` 表示到本地截止时间仍未由 dispatch 交付该槽位；`stream_closed` 表示会话完成回调已向 dispatch 交付空结果。它们是客户端观察到的结束原因，不能单独定位网络、远端计算或调度层的根因。若 dispatch 回调在截止时间之后才被调度，已返回的结果仍归 deadline。已交付的空回调保留其原生 ec，迟到或重复回调不覆盖已退休的结果。

该指标按未得到回复的单个 RPC 槽位计数，包含 LIST 元数据查询与内部重试；一次上层读写仍可能在其他副本或后续重试成功，因此不能把 call_failure_qps 当作最终业务失败 QPS。缺少错误文本时只能报告观察原因，不能推断为远端拒绝、容量满或数据损坏。
