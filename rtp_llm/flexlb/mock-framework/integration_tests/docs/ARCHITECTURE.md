# Master Python 集成测试架构

`integration_tests/` 用 pytest 启动本地 Master 和 Java Mock Engine，直接验证逐请求的调度、派发和收尾。`python/tests/interface_checks/` 检查 Mock Framework 与各组件的对接约定。两套测试共用组件启停代码。完整负载场景由 Case runner 执行，这里的用例直接由 pytest 编排。[Mock Framework 整体架构](../../docs/architecture.md)

## 整体架构

```mermaid
flowchart LR
    P["Python gRPC 客户端"] -->|Schedule| M["FlexLB Master"]
    F["Java Mock Frontend"] -->|Schedule| M
    M -->|BATCH 直接派发| E["Java Mock Prefill / Decode"]
    M -->|按需观察或拦截 Worker RPC| X["Python gRPC 代理"]
    X -->|转发| E
    P -->|"直连 FetchResponse / Generate"| E
    F -->|"直连 FetchResponse / Generate"| E
    P -.->|"FetchResponse，目标为代理地址"| X
    F -.->|"FetchResponse，目标为代理地址"| X
    classDef integrationTest fill:#FDBA74,stroke:none
    class P,X integrationTest
```

- **Python gRPC 客户端**直接调用 Master 和 Engine，按用例控制请求提交、状态查询和 Fetch 的时机。[RPC 客户端](../support/master_engine_rpc_clients.py)
- **Python gRPC 代理**转发 Worker RPC，记录实际派发的批次，并按用例控制转发或回包时机。[代理实现](../support/engine_rpc_proxy.py)

## 测试流程

```mermaid
flowchart LR
    A["启动集群并等就绪"] --> B["发起测试请求"]
    B --> C["核对请求结果"]
    C --> D["清理测试进程"]
```

1. **启动集群**。pytest 按用例配置启动 Master 和 Mock Engine，等待选主和 Worker 发现。需要控制 RPC 时，接入代理。[夹具入口](../conftest.py) · [集群配置](../support/master_test_cluster.py)
2. **发请求**。Python gRPC 客户端直接发请求。验证 Frontend 行为的用例由 Java Mock Frontend 回放请求。[RPC 客户端](../support/master_engine_rpc_clients.py) · [Frontend 用例](../tests/test_frontend_fetch.py)
3. **核对结果**。按场景检查 Master 返回的路由和请求状态、代理看到的实际派发，以及 Engine 的生成流或 Frontend 的终态。[请求检查](../support/request_checks.py) · [Frontend 日志](../support/frontend_journal.py)
4. **清理进程**。用例结束后，公共运行时关闭组件，即使用例失败也会清理。[公共启停](../../python/tests/support/runtime.py)

## gRPC 代理的作用

代理让测试看到实际发出的 Worker RPC，并控制请求或响应何时放行。[代理实现](../support/engine_rpc_proxy.py)

| 类型 | 用例示例 |
| --- | --- |
| 控制 | [在途批次上限](../tests/test_batch_dispatch.py)扣住前三批 ACK。[Frontend Fetch](../tests/test_frontend_fetch.py)延后转发 Fetch。 |
| 观测 | [凑批窗口](../tests/test_batch_collection_window.py)记录每批包含哪些请求、何时收到派发。[Decode 抢占](../tests/test_preemption.py)核对高优请求和原低优请求的实际派发顺序。 |

## 公共文件说明

`support/` 放公共模块，`tests/` 放场景用例。pytest 从根目录的 `conftest.py` 加载夹具。

```mermaid
flowchart TD
    T["pytest 用例"] --> F["conftest.py"]
    T --> C["master_test_cluster.py"]
    F --> C
    F --> R["master_engine_rpc_clients.py"]
    F --> U["python/tests/support/runtime.py"]
    C --> U
    C -->|按需接入| P["engine_rpc_proxy.py"]
    T --> Q["request_checks.py"]
    T --> J["frontend_journal.py"]
    T --> M["prometheus_checks.py"]
    Q --> U
    M --> U
```

箭头表示夹具或模块的使用关系。

| 文件 | 职责 |
| --- | --- |
| [conftest.py](../conftest.py) | 注册 pytest 夹具，提供 RPC 客户端、集群启动入口和 KVCM 服务。 |
| [master_test_cluster.py](../support/master_test_cluster.py) | 配置测试集群，等待 Master 选主和 Worker 发现，按需接入代理。 |
| [master_engine_rpc_clients.py](../support/master_engine_rpc_clients.py) | 构造测试请求，封装 Master 和 Engine 的 gRPC 调用。 |
| [engine_rpc_proxy.py](../support/engine_rpc_proxy.py) | 转发 Worker RPC，记录派发，并按用例控制放行时机。 |
| [request_checks.py](../support/request_checks.py) | 读取请求状态、在途计数和执行记录，检查生成流是否完整。 |
| [frontend_journal.py](../support/frontend_journal.py) | 读取 Java Mock Frontend 的逐请求日志，提取发出记录和终态。 |
| [prometheus_checks.py](../support/prometheus_checks.py) | 配置 Prometheus，等待用例所需指标出现。 |
| [batch_window_pv.py](../support/batch_window_pv.py) | 从 Master PV 日志单独检查指定请求在凑批窗口内的等待时间。 |
| [python/tests/support/runtime.py](../../python/tests/support/runtime.py) | 供集成测试和接口检查共用，负责启动、清理组件和轮询状态。 |
