# Cache 子模块开发边界

- 本目录是 NaviSched 的视频生成抢占恢复缓存子模块。需求与协议见 docs/navi_cache_design.md。
- 遵循 [Navi 分布式应用开发规范](https://github.com/alibaba/rtp-llm/blob/flexlb_adapt/rtp_llm/flexlb/navi_sched/docs/distributed_application_development.md)。用户最新要求优先。
- 所有 cache 专有逻辑、binding、Python 包、打包、测试和应用文档放在本目录。cache 可以依赖外部公共功能；外部模块不能依赖 cache。双方需要的功能提取到 NaviSched 公共层，禁止隐式反向导入。
- 对外名称沿用 NaviSchedCache 前缀；内部组件用职责简名，Resource 为 XxxR，Kernel 为 XxxKernel。
- 无 master、选举或持久化。VIPServer 发布、GIG 全节点订阅、同 value 分块分散、最长正确连续前缀恢复是已确认约束。
- 允许 miss，禁止交付未经逐块内容 hash 和前后链关系校验的数据。SDK 不解释模型内部状态，SGLang 适配选择完整可恢复的状态边界。
- Resource 管配置、存储及 GIG 等共享能力，Kernel 处理图内操作。不得在 compute 或回调中阻塞等待网络，也不额外增加线程池、后台轮询或服务角色。
- test/VipEndpointFixture.cpp 仅用于隔离协议测试，不能进入生产 wheel 或服务依赖。
- H3 仅通过已有 checkpoint SPI 和后端标识接入；VIP/GIG、分块、副本、发布日志及重试细节封装在 cache 内，其部署配置不进入 H3 的业务配置或源码。
- 测试使用独立进程和开发目录，不改动现有推理压测集群。正式 SGLang 集成等待用户指定分支。
- 认证自主处理：使用 133 home 下最新 match_dashboard.sh 在本机执行并同步回 133，自行排查认证与同步失败；不再向用户提出手动登录、点击认证、TouchID／设备密码或 Token 请求，不输出凭据。

- 新建缓存部署的角色名称使用 `navi_sched_cache`，不得命名为 `master` 或 `master_part`。部署模板、平台角色和 HIPPO_ROLE 标签必须一致。用户允许无法原地改名的旧部署在后续新建时改名；当前 NA61 旧角色仍为 `master_part`，实际状态与历史验收记录不得伪装成已完成改名。

- 生产缓存节点至少预留 5 GiB 运行内存；当前目标为 NA61 的 flink-search-porsche 资源账号、10 台、每台 16 CPU / 120 GiB，缓存预算最多每台 115 GiB。部署环境变量 NAVI_SCHED_CACHE_EXECUTION_RESERVE_BYTES 不得小于 5368709120。小内存隔离测试的显式规格不代表生产配置。

- Navi 应用不自行注册、发布或注销服务；服务发布统一由 Whale/Carbon 等部署平台负责。应用仅启动监听、提供健康检查，客户端通过 GIG 订阅。禁止添加 PublisherR、自注册开关或应用内 VIP 发布凭据。

- KMon 缓存面板复用 NaviSched 大盘已有的 App、Deployment、Host、容器角色变量；不得再增加一套 cache 专用变量。`hippo_role` 必须与平台容器指标使用同一完整角色值；Carbon 部署使用 `C2_GROUP.C2_ROLE`，不能上报只有 `C2_ROLE` 的短角色名。

- 当前线上 H3 验收先跑全量输入、观察真实持续写入。保持 `WM_CHECKPOINT_FAULT_AFTER_STEP=0`，不得主动触发抢占、SIGKILL 或故障演练。`WM_INPUT_LIMIT=0` 表示不限制输入记录数。用户随后明确批准重建任务并要求 1500 个 GPU worker；平台 worker 数和 H3 actor 数均设为 1500。该配置重建已获授权，但不能把目标数量或提交成功表述成 1500 个 worker 已就绪；实际申请、分配、运行、就绪数量须分别核验。

- 大盘全页统一使用既有 `host` 变量；删除 `client_host`，不得在任何缓存或非缓存面板、变量查询、链接里残留其引用。Host 单选、多选、All、`*` 必须通过真实数据源转换及查询验证。读写和回收分开命名，不用“操作 QPS”掩盖业务含义；空闲和从未失败的计数器初始化为零，延迟和大小没有真实样本时不得伪造零值。

- 指标标签、变量筛选、面板分组、单位和验收方式遵循 NaviSched 公共规范 docs/monitoring_configuration.md（相对 NaviSched 根目录）。每次修改须验证实际数据源的 All、*、单选、多选、无匹配值及返回标签，全页只保留一个 Host，并把业务实例地址及 ASI 容器地址绑定到该选择器。

- 缓存大盘生成器只新增或更新具有明确 cache 所有权的行/面板；当前行标记为 `description=navi_sched_cache`。已有公共行、targets、alias、filters、templating、用户 current/options 和 links 必须逐对象原样保留；指标名带 cache 前缀不代表公共行归 cache 所有。不得从 cache 入口调用全盘标准化、重排公共资源/网络行、迁移公共变量或修复公共配置；公共配置由其维护方负责。共享功能仅按 NaviSched 既有接口消费，禁止公共代码反向依赖 cache。
- 缓存服务端和客户端面板共同引用已有 `deployment` 选择器，不创建或引用 `master_deployment` / `client_deployment` 两套选择器。缓存入口缺少必需共享接口时明确报错，不擅自新增变量或修改公共变量语义。
- 缓存 Host targets 沿用原 NaviSched 的原生 `wildcard` / `[[host]]` 接口及共享 `All=None` 哨兵，不另套 `^${host:regex}$` 或改变共享 Host 的 allValue；bare `*`、单选、多选、All 和不存在值按既有机制处理。

- 退出迁移不设置总时限或迁移预算，也不提供对应环境变量。收到 SIGUSR1/offline 停止信号及 SIGTERM、SIGINT、SIGHUP、SIGQUIT 后，通过既有 Navi 图尽快迁移，所有可处理任务收敛即退出。单次 RPC 仍须超时和失败切换；传不完允许丢失，未完成/未校验/未提交 chunk 必须不可见且不能污染已提交数据。并发与在途字节上限保留。平台的优雅退出等待时间可以配置，不把当前 60 秒写成协议硬上限。

- `Action::CAPACITY` 是服务端向常驻通道推送的容量控制事件，ChannelR 会消费它而不派发请求 closure；禁止把它作为同步 Runtime.call() 的探测请求。测试要读取最新容量时，使用独立 key 的 LIST 回复中的 availableBytes，或读取 ChannelR 已维护的容量快照，不新造 RPC。

- 未经用户针对具体修改明确同意，不得修改 Navi/GIG 源码、框架补丁、构建覆盖、共享库或既有行为；临时测试和打包路径同样适用。发现问题先复现并说明影响，普通修复/优化/上线授权不构成框架修改授权。优先在 cache 内使用已有接口适配。
