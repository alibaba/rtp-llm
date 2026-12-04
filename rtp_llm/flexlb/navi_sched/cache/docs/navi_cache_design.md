# NaviSched Cache：视频生成抢占恢复

更新：2026-12-02。目标是独立模块整体跑通；用户指定 H3 分支 codex/h3-checkpoint-step2-preemption-20261201，线上任务为 dt_spot_flow / 15454。

## Whale 部署与监控

CPU 存储进程的 Whale cmd 填 `/opt/navi-cache/whale_start.sh`，args 为空；cmd 不包含 shell 参数。线上数据端口为 `NAVI_SCHED_CACHE_PORT=7001`，HTTP 端口为 `NAVI_SCHED_CACHE_HTTP_PORT=7003`；健康检查使用 HTTP `/health`。`/navi` 是框架状态接口，不作为健康检查。缓存 VIP 发布数据端口。服务注册、发布地址、健康检查和注销统一由 Whale/Carbon 配置，应用不实现 VIP 自注册。

`packaging/build_cpu_image.py` 接收固定摘要的原始 OCI CPU 基础镜像、已验证 wheel 和可迁移 CPython 3.12；发布前验证迁移后的原生导入，发布后核对基础镜像层不变。迁移目录导入不等于容器启动验证。脚本拒绝含 dadi.image.layer.v1.digest 注解的已加速基础镜像；必须先在原始基础镜像上添加完整运行时，再将完整产物转换为 DADI。现场采用已加速基础追加层的产物未通过启动文件可见性检查，不能仅凭 manifest 校验或转换任务成功就发布。构建记录包含源码提交、wheel SHA256 和镜像摘要。上线代码必须已推送至 flexlb_adapt。

H3 驱动和实际 GPU worker 可以使用不同镜像，插件必须进入执行 checkpoint 的 worker。`packaging/build_worker_image.py` 将已验证的 cp312 wheel 安装到固定摘要的原有 worker 原始 OCI 镜像中。构建时用重复的 `--python-site-packages` 明确每个 Python 3.12 运行环境的安装目录；当前 H3 基础使用 `/opt/omega/lib/python3.12/site-packages` 和 `/opt/sglang/lib/python3.12/site-packages`。不依赖 PYTHONPATH 暴露插件，因为 Omega 会将其覆盖为业务源码目录。保留原解释器、推理依赖、基础层、启动命令和其它环境配置。重复的 `--env NAME=VALUE` 接受非秘密 NAVI_SCHED_CACHE_* 部署配置及 SDK 公开选项 VIPCLIENT_SET_SERVERLIST_PATH（仅允许 serverlist 路径和可选 nofix=1）；VIP 订阅域、单写者约束和 KMon 开关由镜像配置，不进入 H3 业务源码。与 CPU 构建相同，拒绝已加速基础，添加插件后再转换完整产物。构建验证配置和层的保留，真实 worker 的原生导入及 checkpoint 读写仍需部署后验证，构建记录明确标为未验证。

客户端新增独立 `NAVI_SCHED_CACHE_WRITE_TIMEOUT_MS`，默认及上限 25s；控制/读取默认 5s、订阅等待默认 15s。旧显式超时、25s 写上限与 quota lease 的兼容规则，以及 H3 SPI 配置映射和测试边界见 [Append 数据阶段预算](append_deadline.md)。

KMonitor 使用已有原生机制；没有额外采集线程池或网络客户端。`NAVI_SCHED_CACHE_KMON_ENABLE=1` 开启，Whale 包装器默认开启；客户端部署需显式设置。`NAVI_SCHED_CACHE_KMON_SINK_ADDRESS` 默认为 HIPPO_SLAVE_IP，`NAVI_SCHED_CACHE_KMON_PORT` 默认 4141，`NAVI_SCHED_CACHE_KMON_TENANT` 默认 default，`NAVI_SCHED_CACHE_KMON_SERVICE` 默认 navi_sched。`NAVI_SCHED_CACHE_DEPLOYMENT_NAME` 可指定部署标签，默认读取 DEPLOYMENT_NAME 或 HIPPO_ROLE。标签仅包含角色、部署和机器信息，不包含 key 或租户请求内容。 缓存两端同时以 STATUS 上报公共 `navi_sched.role.alive`，接入现有 Hippo App 下拉框；空闲时通过 Navi 常驻指标图维持 QPS 序列。缓存面板共用顶部 App、Deployment、Host 和容器角色，全页只有一个 Host 选择器，业务实例地址与 ASI 容器地址都使用它筛选，支持单选、多选和 All。容量指标不带操作/状态标签，操作/状态筛选仅作用于操作类面板。Whale 原生进程没有 Hippo 环境变量时，部署配置注入实际 Carbon App 和角色；容器地址、物理机地址分别使用 KMonitor 原生的主机地址发现与 `/etc/hostinfo` 获取，禁止将物理机当成容器地址。调度执行桶和预测残差桶不属于缓存语义，不伪造该类标签。`packaging/extend_dashboard.py` 仅更新明确标记为 cache 所有的行和面板；公共行、共享变量、已有筛选及用户选择保持原样，统一消费 NaviSched 已有的变量语义。

缓存指标前缀为 `navi_sched.cache.`，图例只引用实际参与分组的标签，不包含 key。

- 服务端／缓存容量：`budget_bytes`、`remaining_bytes`；已用缓存与利用率为 `used_bytes`、`utilization_pct`，包含 chunk、目录、删除标记及 quota 记账，不等于进程 RSS。 容量与回收字节的精确边界、客户端待删字节的对账限制及内存时间桶比较见 [缓存存储记账](storage_accounting.md)；回收字节只计 Entry.bytes.size()，不是全部 charge，quota 回收字节为零。
- 服务端／Chunk 写入 QPS、吞吐、执行延迟：分别筛选 `operation_qps`、`payload_bytes_per_second`、`operation_latency_ms` 的 `operation=0`；成功大小使用 `chunk_write_bytes`。物理写入包含副本和重试，与客户端有效追加字节数分别展示。
- 客户端／写入、拉取端到端延迟：`client_operation_latency_ms`，`operation=0/2`。完整 get 包括全节点目录查询、一次副本读取、必要重试、重组及校验；完整 append 包括初始恢复、quota 申请、写副本及 ACK。底层 `operation_latency_ms` 仍表示一次 RPC 批次等待时间，不能当作完整 API 延迟。
- 客户端／写入调用 QPS、新增写入 Key QPS、单次追加大小：`client_operation_qps`、`client_new_key_qps`、`client_operation_bytes`。首次成功写入一轮 generation 计一次新 key，失败调用不增加成功字节数，同一 pending append 重试成功只更新一次本地大小。
- 客户端／本客户端未删除 Key 数、总大小、写入 Key 累计大小：`client_written_keys`、`client_written_bytes`、`client_written_key_bytes`。前两者是该 SDK 实例观察并成功写入、尚未由本实例删除的本地计数；其他进程删除或远端淘汰不会反向通知，不能把它们当作全局驻留 key 数。大小是不含副本的已确认前缀长度，重启恢复后追加包含已恢复前缀。 新版 inventory STATUS 汇总同进程各 Runtime 的本地贡献，仅这两项增加真实 process_id，仍非全局去重库存；生命周期和旧版本边界见 [客户端库存指标](client_inventory_metrics.md)。
- 客户端／读取成功 QPS、读取成功 Chunk 数、读取成功 Key 总大小：`client_read_success_qps`、`client_read_success_chunks`、`client_read_success_bytes`。对外 get 成功取得经过内容 hash 和链关系校验的非空 payload 前缀时统计，覆盖换机读取及重复读取。append 的内部位置加载和小元数据索引读取使用内部路径，不计入这组指标。chunk 数与字节数是本次交付前缀，不能包含损坏或缺失块之后的尾部。
- 客户端的回收 Key 请求 QPS 和端到端延迟覆盖全部删除结果。服务端的删除 Key 请求 QPS 和处理延迟覆盖实际抵达节点的删除 RPC。两端的请求数可以不同。`client_operation_qps` 的 `operation=3`，`status=0` 表示观察到 generation 并完成删除，`1` 表示未发现 generation，`100` 表示失败。服务端／回收记录与淘汰记录 QPS：`reclaim_qps` 的 `reason=delete/eviction`，`record_type=chunk/metadata`；字节吞吐使用 `reclaimed_bytes_per_second`。记录真正释放时由 autil deleter 通知；重复 erase、幂等写入、元数据替换和进程关闭不计为容量淘汰。`session_failed` 与 `quota_expired` 单独区分未提交 quota 清理。

大盘复用原有变量，共保留 8 个变量，只使用一个 Host，独立的客户端和容器 IP 选择器已删除。Host 的 All 表示通配，内部使用正式 regex 格式，过滤条件以 filters 表达并按 Host 展开，图例只显示一次主机地址。容器网络指标归入容器资源分组。旧版本链接中的裸星号 Host 参数须删除或改为 Grafana 官方链接产生的 All。配置与验收方法见 NaviSched [监控配置约定](../../docs/monitoring_configuration.md)。

App 支持多选。H3 与存储服务的真实 Hippo App 不同，查看两端需要 App All 或同时选择两个 App。空闲 QPS 计数器上报零，没有真实采样的延迟和大小保持缺失。监控上报失败不改变缓存读写结果。旧版本 122 曾使用聚合容量曲线和 9 个变量，其验收记录保留作历史追溯；当前生成器和线上保存配置须重新核验，不能沿用历史绿灯。

当前部署为 HA3 / flink-search-porsche，NA61 单部署、10 台 × 16 CPU / 120 GiB，每台预留至少 5 GiB。服务发布由 Whale/Carbon 管理。

## 场景和约束

一个视频生成请求对应一个结构化 key。生成过程中持续 append 可恢复的临时状态；GPU 客户端被抢占或 core 后，新客户端从缓存取得最长正确前缀，恢复生成进度；最终结果可靠交付后删除缓存。

服务端对等，无 master、leader、选举和磁盘持久化。value 分为不可变 chunk，同一 value 尽量均匀分散到不同节点，支持并行读写及配置化内存副本。允许 miss，但交付的数据必须正确。服务端发布到 VIPServer，客户端通过 GIG 订阅完整拓扑，由 GIG 管理全节点连接；普通路径不使用固定地址。固定节点仅用于显式测试。

## 目录、依赖和 Navi 范式

全部代码、Python binding、打包、测试及应用文档位于 NaviSched 的 cache/ 下。依赖只允许 cache 指向 NaviSched/框架公共能力，现有外部模块不依赖 cache；双方需要的组件提取到外部公共层再分别引用。

遵循已发布的 [Navi 开发规范](https://github.com/alibaba/rtp-llm/blob/flexlb_adapt/rtp_llm/flexlb/navi_sched/docs/distributed_application_development.md)。对外类型加 NaviSchedCache 前缀，内部使用简名、XxxR 和 XxxKernel；注册名为 navi_sched.cache.*。

- common/：结构化 key、规范编码、chunk hash 链、最长前缀重组。
- storage/：复用 autil::CacheBase 的有界内存 LRU，计入 payload 及记录元数据。
- data/：OperationData 与注册的 Type，跨进程版本和字段契约。
- resource/：StoreR 管理 biz 共享存储及本地元数据。
- kernel/：OperationKernel 消费请求并输出结果，不等待网络。
- graph/：Runtime 使用 Navi/GIG 建图，分节点并行执行，故障按子图 EOF 隔离。
- bindings/、python/：独立原生扩展及 Python API/服务端入口。
- packaging/、test/：构建安装产物和开发环境测试。

无新增业务 RPC 服务、线程池或后台轮询器。网络传输复用 Navi 的现有 graph stream；订阅由 navi::GigClientR 管理。独立 runtime 启用 Navi 内置控制服务要求的现有 GIG 传输，不在传输层加入缓存业务协议。

只有客户端通过 GIG 订阅缓存节点。服务注册、发布和注销由 Whale/Carbon 统一负责；cache 服务端只提供监听和 HTTP 健康检查，不读取 VIP 发布凭据，不执行发布或注销操作。

客户端向每个服务端主动建立一张常驻双向 Navi 图，跨 key 复用。客户端通过图发送 quota 申请、数据写入、查询和删除，服务端通过同一张图返回 ACK 并主动推送剩余容量；首次握手不依赖业务请求。容量变化通知合并发送，每次响应也携带最新容量。客户端在本地读取容量快照用于选点，quota 申请结果是实际容量准入依据。断开后由 Navi 异步管道和一次性重试定时器自动重建图，GIG 拓扑变更驱动增删连接，不另设轮询线程。同步 Python API 只在调用线程等待响应，等待时释放 GIL；Kernel 和通信回调不阻塞等待。

本地 CommandData 包含请求和调用方 closure，经 AsyncPipe 进入 SourceKernel；跨网络只发送 OperationData，不序列化 closure。收到回复后按全局单调 requestId 和连接 generation 关联原调用，通过本地 ReplyData 交给 ChannelDispatchKernel 调用 closure。同步 API 的等待属于外层 Runtime::call 创建的调用 closure，Resource 内不放条件变量等待。不同调用即使查询相同 key，也有独立 closure、返回槽位及重组器；超时移除本调用的 tickets，不为取消一次调用中断共享常驻图。迟到或旧连接 generation 的回复不能唤醒其他调用。并发测试用同一 client 的 8 个调用线程完成 64 次同 key/不同 key 加载；测试线程仅模拟调用方，不进入生产实现。

## 结构化 key

C++ 和 Python 都提供 NaviSchedCacheKey：
- version（当前 1）。
- tenantId / Python tenant_id。
- namespaceName / Python namespace_name。
- key。
- attributes：可扩展的有序字符串映射，例如模型/输入版本、分辨率、采样参数和恢复 schema。

调用方不手工拼接或 hash。内部编码绑定域标识和版本，整数固定为大端 uint64，变长字段带长度，attributes 排序；SHA-256 产生 lookup hash。拒绝不支持的版本。每次 API 入口复制 key 成不可变快照，不缓存可变对象的旧 hash。租户字段提供身份隔离，不替代认证。

generation 标识同 key 的一轮缓存生命周期，由 SDK 生成 UUID；恢复沿用原 generation。attemptId 标识写入客户端；新客户端可以明确沿已验证链继续追加。没有全局唯一写入者保证，并发分支按链关系区分，不能按序号随意混拼。

## chunk 与 hash 链

Chunk 保存 version、keyHash、generation、attemptId、index、offset、length、previousHash、contentHash 和 chainHash。

contentHash = SHA256(chunk 原始字节)。
rootHash = H(固定根标识、keyHash、generation)。
chainHash = H(固定块标识、keyHash、generation、attemptId、index、offset、length、previousHash、contentHash)。

第 0 块的 index/offset 必须为 0，previousHash 必须为该 generation 的 rootHash。后续块的 index、offset 必须连续，previousHash 必须等于前块 chainHash。所有字段使用规范编码，绑定长度和顺序，不能直接拼接可歧义文本。

最后一个 chunk 的 chainHash 就是整个前缀的最终校验 key。没有额外的完整 value hash 或全量扫描；复用已经计算的 block hash。读取仍须重新验证实际收到的 block 字节及前后链，不能只信任尾块自报的摘要。链式校验不提供恶意参与者身份认证。

## append、全节点查询与最长前缀

append 将输入切块，优先在所选节点池中轮转放置；副本放不同节点。先对本次 append 的全部块申请 quota，全部预留成功后才发送数据，避免后续申请空间时淘汰本次尚未完成的前缀。quota 绑定 key、generation、块身份和长度，使用有时限的内存预留；重复申请和重复写入幂等。明确返回容量不足时向池外节点申请，网络结果不确定则保留待确认身份供重试。申请和写入均通过常驻图并行发送，分批在途数有上限，共享原请求截止时间。成功表示所要求的内存副本已验证并接收，不表示持久化。

quota 还绑定服务端本地的常驻图会话身份，不由客户端声明。收到完整且 hash 校验通过的 chunk 后才原子发布内容；未收完整的网络缓冲由 Navi/GIG 随图失败回收，不进入 cache。图销毁立即释放该会话所有尚未提交的 quota，并推送回收后的剩余容量，不等待预留 TTL；其他会话的预留和已经完整提交的 chunk 均保留。新连接重新申请 quota，已提交块的相同内容重试仍幂等。故障测试在成功前缀之后预留 3 MiB，强杀客户端，要求五秒内回收全部未用 quota，同时原前缀仍可恢复；旧实现保留同断言失败反例。

服务端先写不可变数据块，再更新同 key 的本地 chunk 目录；目录与数据共享内存预算。数据成功、目录未发布时允许形成孤儿；它只会导致 miss。目录为有界候选集合，TTL/淘汰可能使目录或块消失。

本地目录按 chunk 链 hash 分为 64 个固定桶，每桶最多 256 条候选；避免与 SDK 按序号轮转放置节点产生相关性。一次 append 只更新所属小桶，避免重写整个历史目录。LIST 汇总各桶，DELETE 按 generation 清理各桶。大块内容校验和复制不持有目录锁；发布目录前检查删除标记，处理与删除并发的迟到写入。

get 每次向当前订阅快照的所有服务端查询该 key 的 chunk 信息，按 generation 和 chunk 链 hash 合并副本并去重节点。每轮每个 chunk 只从一个副本读取，优先分配给本轮已分配读取字节数较少的节点；不同 chunk 并行。超时、MISS、身份不符或内容/头部 hash 校验失败，才读取该 chunk 的下一个副本，不重复拉取已经校验成功的块。各轮共享总 deadline，首轮按剩余候选数预留重试时间。PrefixCollector 保存校验后的不可变 C++ 快照，组链时不重复计算内容 hash，也不接收 Python 提供的“已校验”标志。本地重组时：
1. 校验 key 身份、块内容、头部 hash、位置和长度。
2. 按 index 处理候选，按 previousHash 建立连续路径，处理副本重复与乱序。
3. 不跨 generation 混拼；不同 attempt 只有显式链接到前块才能续接。
4. 选择可校验路径中累计长度最大的前缀；平局按链 hash 确定性选择。
5. 缺块或坏块截断其后的路径；没有有效第 0 块则 miss。不能把未验证数据交付上层。

元数据阶段只使用总 deadline 的一部分，给健康副本的数据拉取保留时间。少数节点失败时尽力恢复其余节点上的连续前缀；全部元数据请求失败返回不可用，不能伪装成已校验命中。整体超时可导致 miss 或较短前缀。

失败 append 保留相同操作的块及身份，支持相同数据的幂等重试；原 append 未解决时不接受不同数据覆盖。进程崩溃后的结果未知，通过 get 重新发现已存在的最长链。

待确认 append 存在时，get 只返回校验后的观察结果，不能清除待重试操作或改写其写入位置，否则 ACK 丢失后的“读回再重试”会重复追加。客户端及服务端均在初始化时复制配置，调用方修改原配置对象不影响正在运行的实例。

待确认操作重试时保持块身份不变，但依据最新 GIG 节点快照重新放置副本，不能永久复用已离开集群的旧地址。同 generation 的写入与删除还覆盖了 8 轮双写入者竞态验证。

## 内存与删除

可用预算 = 容器内存规格 - 执行预留。复用 autil::MemUtil::getMachineTotalMem() 读取平台容器视角的 /proc/meminfo（与 free 的总内存来源一致），不自行解析 cgroup 布局。生产部署必须验证 MemTotal 与容器规格一致；未虚拟化该文件的裸机环境不属于此启动契约。读取失败或不大于运行预留时拒绝启动。执行预留用于 Navi/GIG、线程栈、在途收发和分配器等开销。线上用平台 Pod 用量与进程 RSS 核对实际余量。十台实例的 MemAvailable 曾同时接近规格上限，期间实测进程 RSS 为 58.53–61.15 GiB。缓存逐渐使用预算，不在启动时分配全部内存。

复用 autil LRU 的严格容量和引用记账，记录 charge 包含 payload、字符串及 entry 元数据，底层另计 key 和 LRU handle。正在读取的 handle 未释放前不能当作已经回收。目录、块和删除标记共用同一个 cache；没有另建无界 key 索引。

内存不足允许淘汰或拒绝新写入；TTL 懒检查与 LRU 回收均不需要后台扫描线程。目录过期、丢块、副本全部重启均可导致 miss。当前容器预算在初始化时读取；在线缩容与实时容器占用保护尚需独立实现及验证，不宣称已经支持。

delete 操作指定 generation，向所有已订阅节点发送请求，清理该轮已索引数据并保留有界删除标记。旧客户端不能无条件删除新 generation。删除标记可被淘汰，迟到写入可能留下旧 generation 的孤儿；纯内存无主模式不承诺永久的全局删除屏障。

## Python 接口及启动程序

从 navi_sched.cache 导入 NaviSchedCacheKey、NaviSchedCacheClient 和 NaviSchedCacheClientConfig。客户端提供初始化、append(key, bytes)、get(key)、delete(key)、close 和上下文管理。

get 返回最长已验证的 bytes 前缀；miss 返回 None。单实例支持并发读取，每次调用有独立的 collector、请求身份和完成 closure；同一查询的写入仍要求调用方串行化。append 返回追加后的累计字节数。key 的 Python 字段采用 snake_case，类型名沿用 C++ 命名。

独立安装入口为 navi-sched-cache-server，也支持 python -m navi_sched.cache.server。配置逐项读取环境变量。NaviSchedCacheServer 负责配置、容器规格、native runtime 生命周期和健康检查。Whale/Carbon 负责就绪后的 VIPServer 发布及退出时的摘除。Python 不承担块传输与 hash。SIGUSR1、SIGTERM、SIGINT、SIGHUP、SIGQUIT 使用 sigwait 等待，不增加轮询线程。

退出迁移实现位于 cache 内，尚须完成真实多节点及信号测试、打包和部署验收后才能视为上线。节点进入 draining 后拒绝新空间申请，由 Navi 常驻图适度并发迁移已提交且完整校验的 chunk；按剩余容量优先选择没有同一 chunk 的节点，先申请空间再传输。全局和单目标并发数、在途字节均有界，接收端也限制全部迁移发送方合计的申请量。没有迁移总预算；单次 RPC 超时后切换，任务收敛即退出，未完成的数据允许丢失且不可见。

迁移复用服务端已有 GIG 订阅及客户端 ChannelR。出站图由不加载存储 biz 的独立 Navi 客户端实例执行，不另开监听、不自行建连接池；这样使用既有 directLocation 接口时不会被服务端本地同名 biz 截获。不修改 Navi/GIG。关闭时先取消本节点图和出站通道，再通过 StoreR 的已有 AsyncPipe 唤醒入站 StreamKernel，由应用 kernel 中止图并正常释放会话配额，随后按 Navi.stop、GigRpcServer::release 的顺序释放框架。StoreR 关闭标记同时拒绝新会话，避免仍存活的远端客户端阻止快照释放。

服务端逐项配置服务域、监听端口、执行预留和 TTL。客户端通过 VIPServer 域和 jmenv 配置 GIG 订阅。客户端配置含副本数、块大小、超时和批次上限。缺少生产发现配置时明确失败，不自动切换固定 IP。

packaging/build_wheel.py 使用已经验证的原生构建及显式运行依赖生成平台 wheel；不在用户安装时重新编译整套 Navi。原生构建使用 packaging/build_native.py，自动校验和应用通用 KMonitor 退出补丁，并生成相邻的 _native_build.json。wheel 打包强制核对二进制、生产原生源码和 SDK 补丁指纹，缺失或不一致时拒绝打包；strip 后的二进制指纹也随 wheel 保存。运行依赖与 ABI/平台须由安装产物测试验证。

## 视频生成的 value 和后续 SGLang 适配

只读参考了 133 的 /home/zq103303/sglang-alibaba-adapt，分支 navi_sched、提交 e2bb53194d5daf0e1a1b89da4be6d7d008735695；不是用户尚未指定的最终集成分支。

实际代码中 Req 有 generator、latents、audio_latents、timesteps、step_index、scheduler 等状态；普通去噪在 DenoisingStage 中调用 scheduler.step 并更新 latent；causal 路径还持有 KV/cross-attention cache、current_start_frame 和 chunk_idx。

后续适配应在完整生成步骤边界保存必要的 latent、步号/timestep、scheduler 内部历史、随机状态以及模型所需的时序状态；多卡状态还需一致的步号和布局。并非所有模型都需要缓存同一组字段，需在指定分支逐模型核对。

缓存层提供字节前缀；适配层必须对恢复记录做长度/schema/完成边界检查，从最后一个完整状态继续，不能把半个 latent 或只通过字节校验的部分状态直接交给模型。不得把原始像素帧缓存或文本 KV cache 自动等同于完整视频生成恢复状态。正式模型接入和真实 GPU 结果对照尚未完成。

若字节前缀包含未完成的上层状态记录，不能直接在其后追加一个新记录并假装旧记录已经结束。后续适配需明确补齐原记录，或在获得完整恢复状态后删除旧轮并写入新轮；删除与重写之间允许 miss。当前 cache API 不解析模型记录，也不提供隐式 truncate。

## Checkpoint storage SPI 适配核对（2026-12-01）

用户随后指定分支 codex/h3-checkpoint-step2-preemption-20261201，已拉取提交 505ce6879311039efddd931202b1f1c61a6c853a，并在该实际源码上执行适配回归。H3 适配分支为 codex/h3-navisched-cache-20261201，测试故障标记独立放在具备原子条件写能力的 OSS 后端；NaviCache 保持非原子、纯内存能力声明。参考任务 dt_spot_flow / 15454（发布工作流 1209030）保持原定义，验证使用独立 canary 15471（发布工作流 1209698）。

已通过 Git SSH 读取 HO_MiniMax_H3 的 feat/checkpoint-storage-spi 分支，核对提交 85c421eeab26454e15e712647852be177183457d 的 deploy/README.checkpoint-spi.md、spi.py、protocol.py 和 conformance.py。H3 已有两阶段协议，实际临时值为静态 conditioning safetensors、每步 FP32 video_target_rows（约 21–42 MiB）、commit JSON、确定性步指针与 latest 提示；无需将模型状态重新定义为另一套记录格式。

适配代码继续放在 cache 子目录内，通过应用配置的插件入口接入。不得为接入修改 NaviSched 其他模块，使其反向依赖 cache。缓存后端保存序列化状态，模型层仍负责确定完整的恢复状态、序列化格式及多卡一致性。

实现位于 python/navi_sched/cache/checkpoint.py，类型 NaviSchedCacheCheckpointBackend，安装包注册 whitemodel.checkpoint_backends 的 navicache Entry Point。H3 继续使用原有 resolve_checkpoint_backend 和两阶段协议，适配分支仅增加独立故障标记后端配置及运行镜像入口；不引入 cache 实现依赖。仅导入这个可选适配模块时才依赖 H3 和 torch；普通 cache 客户端及服务启动不增加这些依赖。

同一查询的 case/lineage 映射为一个结构化 cache key；静态张量、每步张量、commit 和指针均追加到这一条 hash 链，不为每步或每个 tensor 创建独立 cache key。每次 put/put_tensors 形成一条具有对象名、版本、长度、片序号和总片数的记录。每一片恰好占一个原生 chunk，通过同一批 Navi 图并行追加，避免逐块同步往返。

get 拉取查询的最长有效字节前缀，在本地重组完整记录并建立对象视图，只交付同一版本所有片均完整且长度匹配的对象。head 只验证内部索引和 watermark，不读取文件或旧版整 session payload；缺少可验证元数据时返回 None。core 后留下的未完成记录可以被明确识别；新进程从完整 chunk 边界开始追加新的记录，解析器丢弃上一条未完成记录，不将两次写入的片混拼。这里不依赖补齐旧 tensor 或隐式 truncate。单对象覆盖和部分删除分别表达为新版本记录和删除记录；会话成功后 on_session_complete 删除整个查询的 cache key。存在并发写者或删除标记丢失时仍受纯内存缓存原有保证边界约束。

兼容旧 v2 session 平铺流时，单对象删除先通过 chunk 元数据查询确认旧流是否存在，再向旧流追加该对象的删除记录，避免独立对象索引淘汰后旧对象重新可读；不下载旧流 payload，也不删除同流的其他对象。普通 v3 文件仍独立存储，不为其创建旧流。旧格式对象的物理数据随整个 session 清理或 TTL/LRU 回收，单对象删除记录不等于释放整个旧流；旧流删除记录尾部丢失仍受上述纯内存前缀保证边界约束。

能力声明为 atomic_if_absent=False、supports_list_prefix=False、supports_native_tensor_io=True、zero_copy_host_buffers=False。必须显式设置 NAVI_SCHED_CACHE_SINGLE_WRITER=1，表示部署方已在同一会话上串行化写者，不表示缓存获得了分布式锁；不支持的 IF_ABSENT 明确报永久错误。H3 根据能力使用 OVERWRITE，按确定性步指针恢复，无需 LIST。

Tier 1 的 put/get 用于字节对象及 JSON 控制记录；Tier 2 直接接收连续 CPU/Pinned 张量视图，保存名称、dtype、shape、JSON header 和各 tensor 原始字节，不调用基类 safetensors 打包，也不先构造一份完整 tensor bundle 副本再切分。每片转为传输缓冲时仍有复制，因此不声明端到端零拷贝或 RDMA。恢复的 CPU tensor 持有自己的缓冲，backend 关闭后仍有效，覆盖零长度和标量 tensor。SPI 要求的完整存储表示 SHA-256 以流式方式计算和核对；底层 append 校验仍复用各块内容 hash 与 hash 链，没有替换为整 value 重算。ObjectMeta.sha256 保持可选，不将调用方元数据当作已验证摘要。

本适配使用可丢失的恢复缓存语义，不能将 conformance PASS 解读为严格强一致 KV 的证明。丢失发布日志尾部时，原有最长前缀读取可能观察到较早的完整发布；H3 对旧步/滞后 latest 的回退和不可变 attempt blob 可以复用这一行为，但它不满足任意业务对象在任意故障下的严格最新值保证。若部署要求严格的整对象覆盖新鲜度或永久删除屏障，仍须另外设计发布协议及保留保证；当前无主纯内存实现不宣称具备这些能力。

H3 只配置后端标识和对象命名空间，不导入 cache 类型，也不接触 VIP/GIG、分块、副本、hash、发布或重试逻辑：

```bash
export WM_DENOISE_CHECKPOINT=1
export WM_CHECKPOINT_BACKEND=auto
export WM_CHECKPOINT_URI=navicache://video-tenant/h3/checkpoints
python -m whitemodel.checkpoint.conformance --backend auto --uri "$WM_CHECKPOINT_URI" --reopen
```

cache 配置逐项读取环境变量，不使用 JSON 配置文件或把整包配置放在某个变量中。客户端变量为 NAVI_SCHED_CACHE_VIP_DOMAIN、NAVI_SCHED_CACHE_JMENV_DOMAIN、NAVI_SCHED_CACHE_SERVICE_KEY、NAVI_SCHED_CACHE_DISCOVERY_TIMEOUT_MS、NAVI_SCHED_CACHE_TIMEOUT_MS、NAVI_SCHED_CACHE_BLOCK_BYTES、NAVI_SCHED_CACHE_REPLICAS、NAVI_SCHED_CACHE_MAX_FANOUT、NAVI_SCHED_CACHE_MAX_NODES_PER_KEY。服务端使用 NAVI_SCHED_CACHE_VIP_DOMAIN 作为服务 biz 标识，以及 NAVI_SCHED_CACHE_PORT、NAVI_SCHED_CACHE_HTTP_PORT、NAVI_SCHED_CACHE_EXECUTION_RESERVE_BYTES、NAVI_SCHED_CACHE_TTL_SECONDS；不读取服务发布凭据。这些设置不进入 WM_CHECKPOINT_OPTIONS，也不会随 H3 的 CheckpointConfig.to_payload 传给业务请求。配置在实例初始化时固定；无效数字、命名空间、缺失发现配置或未声明单写均明确失败。

NAVI_SCHED_CACHE_MAX_NODES_PER_KEY 默认 3，仅限制优先写入节点池，不限制连接数；0 表示不限，非零值至少等于副本数。客户端全连接全部服务端，按服务端推送的剩余容量从大到小选择前三台写入；只有容量相同时才优先保留已有节点或随机打散，未知容量排在已知容量之后。池内 chunk 轮转分散。节点 quota 不足时继续尝试池外有空间的节点，直到全部 tensor 块写入成功或本次请求失败。客户端向全部发现节点查询元数据；历史块通过全节点查询发现，不要求整个 key 永远局限在三台服务器。

生产配置保持 VIP/GIG 发现；diagnostic_nodes 只在隔离测试使用。H3 actor、worker 和 janitor 安装同一 Linux/CPython 3.12 cache wheel，使用相同 URI 及对应环境变量。该适配要求 block_bytes 至少 4 KiB，记录头上限 64 KiB。网络错误有限重试，权限和配置错误作为 retryable=False 抛出，不会转成 miss。

集成生命周期验证还覆盖 H3 的 CheckpointConfig 环境变量解析及 worker descriptor 往返、实际 SGLang checkpoint worker hook 的 CPU 恢复/后台续写/排空后关闭客户端，以及实际 AsyncCheckpointJanitor 在独立客户端完成通知和清理。这里使用 H3 真实代码及 Navi 服务，CPU staging 不等于 CUDA D2H、DiT 或视频结果验证。

## Whale 集群验证（2026-12-01）

纯 CPU 部署位于 HA3 / 3413_mainse_default、na61，配置为 3 台、每台 8 CPU / 32 GiB、GPU 0。服务为 NaviSchedCache-H3，部署为 na61_navi_cache；部署页为 https://whale.online.alibaba-inc.com/inference/online/deployment/operate/6b0e80f1cba97b58196ddafe/operation 。VIP 域名为 com.aicheng.whale.prod.navischedcache-h3.master.na61_navi_cache，jmenv 为 jmenv.tbsite.net。该部署显式配置数据端口 7001、Navi HTTP 7003 /navi，与包装器默认值不同。AI Infra 域使用 GIG 连接与 Whale 就绪状态，关闭跨环境 TCP 主动探测；原发布域保留，详见云上 SPI 串通验证。用户指定存储部署角色名称为 `navi_sched_cache`。上述旧部署的 master/master_part 命名需要迁移，模板角色与 HIPPO_ROLE 必须一致；当前会话认证阻塞，尚未完成线上改名。

实际 VIP/GIG 三节点、双副本环境已验证：写入 42 MiB 后 SIGKILL 客户端，新进程逐字节恢复、继续追加并删除；单个存储进程 SIGKILL 后，该节点已提交块从 28 降到 0，其余副本恢复 42 MiB 并继续追加、删除。另一个测试在获得 6 MiB quota、未发送 chunk payload 时强杀客户端，约 2.4 ms 后预留全部释放，先前提交前缀仍可读取。容量依据全节点 LIST 回复核验；普通小幅容量变化会合并推送，不能把观察者尚未收到小幅更新误判为 quota 泄漏。

一次真实集群 42 MiB 恢复读取为 0.363 秒，约 116 MiB/s；这是单次验证结果，不是持续吞吐基准。基础验证为 14 项 C++、36 项安装产物 Python/CLI/VIP、3 项压力测试。SPI 另有 19 项通过及 1 项严格新鲜度缺口刻画，不能把后者计作严格强一致契约通过。

三节点当前运行服务版本 6，镜像摘要为 24bd0ae2502bed9dfc625d03eb827b7be3f6f8fe3ab7457854de12ec48451099，原生源码 834b7a19d6c69f4db0955a90d3d1a41718453b09；Whale 返回三节点 WT_READY / SVT_AVAILABLE。该版本向 Navi ResourceMap 注入原生 MetricsReporterR，解决 StoreR 获取不到 reporter 而不发送服务端指标的问题。真实读写探针完成 10 轮、合计 10 MiB 逐字节校验并清理全部测试 key；服务端、客户端 QPS/吞吐/延迟均有正值，配置预算为 99,857,989,632 字节，即每节点 32 GiB 减去 1 GiB 执行预留。冷启动后立即查询不存在的 key 也正常返回 miss，无需探针预先轮询节点。

容量指标进一步改用 KMonitor STATUS：GAUGE 在没有新请求的采集周期不输出数据，会造成跨节点求和漏算空闲节点；STATUS 持续输出最后一次容量。回归覆盖连续三个无更新采集周期及剩余容量变成零后的连续采集，执行旧逻辑失败、修复通过、恢复旧逻辑失败、最终修复通过。该修复已随版本 6 滚动发布，三节点均为 WT_READY / SVT_AVAILABLE；空闲期间持续收到容量采集点。

H3 最初 canary 使用实际解释器 site-packages 安装插件的 h3_navicache_sites_cp312_20261201 镜像；原始 worker 基础与推理依赖保持不变。运行入口为仓库内相对路径 omega_sglang_h3_odps.py，不能包含仓库名前缀。工作流实例 6239591 / job 6239600 成功执行原输入、完整 4 次模型调用并写入 1 条 ODPS 结果，但记录了 probe_unavailable 降级，只用作不中断成片对照，不能计作缓存恢复通过。早期 133 和云上默认 VIP 引导请求失败；不能把容器内发现成功推广到其他网络环境，也不能用固定数据节点绕过生产发现。后续云上 VIP/GIG 串通及真实 H3 恢复结果见对应章节。

| 待核对的 SPI 契约 | cache 已有行为 | 适配要求 |
| --- | --- | --- |
| checkpoint 身份、模型及输入身份 | 结构化 key 含租户、namespace、业务 key、attributes | 将影响恢复正确性的身份纳入规范 key；不能仅凭同一请求字符串复用不同模型或输入状态 |
| 写入完成与发布 | append 可能部分写入，失败后允许发现有效块前缀 | 定义完整 checkpoint 记录边界；只有全部必要状态及完成标记可校验时才能交付该 checkpoint |
| 恢复及版本选择 | get 按链返回最长正确字节前缀，不理解训练步或生成步 | 解析并选择完整、身份匹配、schema 匹配的恢复状态；字节更长不自动等于业务步骤更新 |
| 多文件或多 rank 状态 | cache 不提供跨 key 原子事务 | 如果 SPI 状态分散在多个对象，需完整集合及一致版本的校验；缺任一必要部分则回退或 miss，不能混拼 |
| core 后继续写入 | get 记录已返回字节末尾；没有 truncate API | 遇到半个上层记录，必须采用明确的补齐或重建策略；不能先忽略残缺尾部，再沿尾部直接追加新记录 |
| 重试、并发及删除 | 同数据 append 重试保留块身份；删除针对 generation；无全局写者仲裁 | 对齐 SPI 重试和写者生命周期；不能声称缓存提供唯一写者、最新版本仲裁或永久删除屏障 |
| 丢失与失败策略 | 纯内存、TTL/LRU、副本同时丢失均允许 miss | 如果 SPI 强制要求持久性或成功写入永不丢失，当前后端不能直接满足，须由上层明确接受可丢失的恢复缓存语义 |

验收必须使用实际 SPI 的调用入口，而不只单独调用 cache client：正常生成与恢复后继续生成的完整状态及最终结果对照；写入每个记录边界前后强杀写者；尾记录不完整时回退；重启后再次保存、再次强杀并恢复；缺块/坏块/乱序/副本差异；多 rank 部分完成与身份不一致；丢 ACK 后重试；TTL/淘汰/节点重启；最终结果成功后删除；错误模型、输入、schema 和租户均不得命中。仅模拟 CPU 状态的已有测试不能充当真实模型集成验收。

## 测试与当前交付范围

已增加结构化 key 编码、hash 链、最长前缀、内存淘汰/缩容、非默认字段编解码的 C++ 测试；以及 Python 容器规格、key 快照、多进程抢占恢复、租户隔离、继续追加、删除、中间块缺失和损坏响应测试。

开发环境已跑通实际 VIP SDK + GIG 订阅 fixture、独立安装入口/信号退出、客户端 core 后恢复、服务端单节点故障及反向校验测试。视频生成状态的 CPU recurrence fixture 仅验证断点状态契约，不能代替真实 SGLang 模型验证。物理千节点规模带宽尚未压测；单机逻辑连接与元数据派发范围见下文，不承诺未测性能。

VIP 测试用独立的本地协议 fixture；test/VipEndpointFixture.cpp 仅把 SDK 固定的测试回环端口映射到非特权临时端口，保留实际 SDK 编解码和 GIG 订阅路径，不修改系统权限、不进入生产 wheel。CLI 测试通过容器规格 fixture 验证已安装程序，不把 133 的无限制开发容器误当作生产内存规格。

## 使用和验证入口

133 的 NVIDIA H20（GPU 1）已通过两项真实 CUDA 测试，使用隔离的 PyTorch 2.8.0+cu129 和已安装的 cache wheel，不改动现有推理服务。test/test_checkpoint_cuda.py 使用 H3 的 LayerwiseSafeAsyncStager 和 AsyncCheckpointCoordinator，将 42 MiB FP32 GPU 状态经两个 pinned CPU 槽位写入三节点 cache；第 3 步保存后 SIGKILL 写者，新进程恢复并保存第 6 步，再重新打开后计算到第 8 步，结果与不中断 GPU 计算逐位相同。它使用合成状态，不是 H3 模型推理。

test/test_public_video_cuda.py 加载公开 hf-internal-testing/tiny-cogvideox-pipe，固定 revision=2b019731f25da96b76c262904d2ccd2f29975053（来源：https://huggingface.co/hf-internal-testing/tiny-cogvideox-pipe）。真实 CogVideoX 去噪网络执行总计 6 步，第 2 步通过原生 Tier 2 保存 latent、prompt embedding、RNG 状态及完整 timestep schedule，然后 SIGKILL。新进程仅执行剩余 4 步，VAE 解码后的 9 帧 16×16 视频与完整运行逐位一致，并导出 MP4。本测试选用一阶 eta=0 的 CogVideoXDDIMScheduler，保留原始完整步长而仅执行 schedule 后缀，不适用于未经验证的多步 scheduler。tiny 权重用于测试链路，不评估画质；这也不等同于私有 H3 权重或正式 SGLang 分支集成。模型路径和固定版本由测试变量 NAVI_CACHE_TEST_VIDEO_MODEL、NAVI_CACHE_TEST_VIDEO_REVISION 提供。两项 GPU 测试明确拒绝将无 CUDA 的 skip 记录当作验收通过；三节点容器内存仍使用隔离测试规格，不是生产受限容器认证。

扩展回归包括 ACK 丢失后读回再重试、配置对象修改、4 个进程并行执行 256 次追加并校验/删除、200 组随机缺块/坏块/重复/乱序组合、同地址节点重启、节点视图缩小及恢复。发现的重复追加和配置漂移问题保留了修复前失败记录；这轮仍不等同于千节点或真实视频模型的生产验收。

test/test_pressure.py 额外覆盖真实服务进程中的容量淘汰、TTL 过期后创建新 generation，以及超容量写入拒绝后继续处理小写入。8 MiB 缓存连续接收 512 MiB 数据，所有读回结果必须为对应数据的正确前缀，并同时出现命中和淘汰 miss；分 16 轮采集进程 RSS，检查后 8 轮波动不超过 16 MiB，但不将 allocator/框架 RSS 等同于缓存记账，也不能替代真实受限容器验证。

容量边界测试发现底层 autil LRU 的空输出 handle 调用可能在立即丢弃记录后仍返回 true。MemoryStore 改为请求写入 handle，使严格容量拒绝显式返回 FULL，成功后释放 handle；独立反例恢复旧实现，保持相同断言，必须复现 AdmissionIncludesMetadataAndRecoversAfterRejection 失败。

在框架源码映射下构建 //aios/navi_sched/cache:python/navi_sched/cache/_navi_sched_cache_core.so；C++ 测试为 cache_protocol_test、cache_storage_test、cache_operation_test，所有 Bazel 命令按仓库规范指定 ABI。开发容器验证使用既有受控 GCC/release/new_abi/py312 配置及共享构建锁，没有发布现有集群。

packaging/build_wheel.py 接收 --native、可重复的 --runtime-lib 和 --output，生成 Linux CPython 3.12 平台 wheel；默认读取原生文件旁的 _native_build.json，也可用 --native-build-info 指定。Python 专项入口为 test/test_python.py、test/test_vip.py、test/test_cli.py；后者从实际安装产物执行命令行和模块入口。test/test_native_provenance.py 覆盖错用旧二进制、遗漏 SDK 补丁和源码变更后复用旧构建的拒绝路径。

安装后设置上述逐项环境变量，用 navi-sched-cache-server 独立运行。客户端可直接 NaviSchedCacheClient() 从环境初始化；程序化配置对象保留给 cache 自己的嵌入与测试。H3 只使用其 SPI、后端名称和命名空间 URI。

Python key 使用 NaviSchedCacheKey，设置 tenant_id、namespace_name、key 及 attributes，再调用 client.get(key)、client.append(key, serialized_bytes)、client.delete(key)。上层只在最终结果可靠交付后删除，不能在客户端退出或 core 路径自动删除。

## VIP 发现失败诊断

GIG 视图为空时，客户端通过现有 VIP SDK 查询注册中心状态，只向 SPI 错误附加白名单内的整数：registry_ok、registry_error、registry_nodes、registry_valid、gig_nodes。若注册中心查询失败，还会读取 SDK 已有日志 vipclient-logs/vip-client 的最后 64 KiB，按当前进程 PID 和配置的 jmenv 精确匹配，将最近一条 bootstrap curl 错误码作为 registry_log_curl_error 附加。日志目录遵循 SDK 的 VIPCLIENT_SET_LOG_PATH，未设置时使用当前目录。

日志字段是历史辅助证据，不代替本次 SDK 状态；日志尚未刷新、文件不存在或没有匹配记录时不输出该字段。读取本地日志最多扫描 64 KiB。额外的注册中心状态来自 SDK 的一次查询，查询时限为 1000 毫秒。test/test_discovery.py 验证读取上限、进程和环境隔离、无效记录和敏感信息屏蔽；SPI 测试还验证只传递整数白名单。

独立部署排查入口为 test/diagnose_discovery.py，使用已安装插件和系统 curl，对 SDK 日志中的引导 URL 分别做 1 秒、5 秒 HTTP 检查。GET_TEMP_DATA_PATH 指定独立工作目录，SDK 元数据和临时响应写入该目录。报告只输出状态码、地址、计数和摘要；URL 经 stdin 传给 curl，不输出 URL、响应正文或原始 SDK 日志。该入口和配套脱敏测试都不进入生产 wheel；诊断任务完成不等于 SPI 预检或 H3 抢占恢复通过。

HTTP 对照还包括去除 labels、固定同一引导 IP 的“原始／编码／原始／编码”四次请求，以及 Whale 现有 na61 云环境的引导路径。报告中的响应特征、服务端类型和正文词汇都来自固定白名单，不返回响应正文或 Cookie。每次请求独立使用临时文件，连接失败时不复用之前的响应。

## 云上 SPI 串通验证（2026-12-02）

当前十节点集群由 Whale/Carbon 向原有 VIP 环境发布一次。H3 镜像通过 SDK 的 `VIPCLIENT_SET_SERVERLIST_PATH=/vipserver/serverlist-sh?nofix=1` 选择可访问同一注册数据的引导入口。客户端从 GIG 获取数据节点和端口。默认引导入口在部分 H3 worker 上返回过 HTTP 400 和空地址列表，单纯延长请求时限无法修复这种响应。

引导路径覆盖必须按运行环境验证，不能把 `serverlist-sh` 无条件硬编码到所有客户端。优先沿用 SDK 默认或该环境已验证的配置，并由原生 GIG 订阅存储节点，不增加自行联网的备用发现路径。2026-12-04 的 133 独立诊断中，`serverlist-sh` 返回 HTTP 400，SDK 默认入口返回 HTTP 200 和 9 个注册服务引导地址，但后续 VIP 查询仍返回 HTTP 400、GIG 节点数为 0；这不构成存储连通或 CUDA 恢复验收。引导 seed 数与存储节点数不同，必须核对实际 GIG 节点集合。CPU 存储容器中已验证可用的 `serverlist-sh` 配置不因此改动。

早期三节点环境使用 AI Infra 引导并同时向对应环境发布，实例 6244345 / job 6244358 从 SDK 和 GIG 均看到了三台节点。本次十节点试验中，额外发布的十个地址全部未通过该环境的 TCP 检查，已撤回额外发布。现网验收核对注册中心有效节点数、GIG 快照节点数、跨客户端读写和冷客户端删除。

H3 适配提交 `9623c73077c49bf8fe58489b4d4b6a008d76d78b` 只更新缓存 worker 基础镜像引用，业务侧仍只使用 checkpoint SPI。Omega 运行镜像 `h3_navicache_cloud_sdk_20261202` 的实例 6244574 / job 6244585 已成功完成字节和张量 SPI 预检：跨客户端读取并校验 25,600 字节、两个张量，再验证删除。独立 CPU 探测实例 6244547 / job 6244560 还通过三个节点的原生元数据请求、两次 append、跨客户端精确读取 50,176 字节和删除。后者显式使用测试地址，不能代替前者的真实服务发现验证；上述结果均不能代替真实 H3 推理被杀后的恢复验收。

服务发布和注销仅由 Whale/Carbon 负责。当前集群使用标准线上 VIP 环境，VIPServer 对容器地址的 7001 数据端口进行 TCP 主动探测；不得用宿主机地址代替容器地址，不通过强制置绿或关闭健康检查掩盖发布问题。应用通过 Navi 原生 RPC 图提供 `/health`：检查存储初始化、内存预算及容量状态，成功返回 `accepted=true`；缓存满仍属健康，不依赖其他节点或客户端连接。`/navi` 是框架状态接口，不作为业务健康检查。

`test/test_vip.py` 增加原生 SDK 的“原路径失败／修正成功／恢复原路径失败／再次修正成功”隔离验证。每阶段使用独立进程和空的 SDK 元数据目录，保持三节点发现、两次 append、跨客户端读取和删除的同一组断言；失败阶段必须得到 `registry_error=-30002, gig_nodes=0`。该测试和原发布／撤回测试、H3 官方 SPI 一致性测试均在 133 的 Linux CPython 3.12 环境通过。`test/diagnose_discovery.py` 的可选 `NAVI_SCHED_CACHE_PROBE_NODES` 仅接受显式的一到三个测试 IP／端口对，用于独立检查数据连接，不进入生产配置或自动降级路径。


## 空闲期间的 QPS 指标

KMonitor 会回收连续超过 20 个采样周期未更新的 QPS 序列。启用 KMon 时，每个缓存运行时启动一张本地常驻图，每 5 秒由 Navi 定时 pipe 向已定义的 QPS 和字节速率累加零。业务事件仍正常累加。延迟、chunk 大小和成功读取的字节数只在实际发生相应操作时上报。运行时关闭时取消该图，关闭 KMon 时不创建该图。

大盘的 Host 变量由客户端和服务端共用。线上数据源的变量建议最多返回 100 台。两个缓存分组的“活跃主机”表从最近 5 分钟的心跳按主机查询最多 2,000 台，点选主机会保留时间范围、应用和其他筛选条件。

## 客户端首次发现节点与查询时限

线上订阅域的名称保留了旧部署的机房标识。核对订阅目标时要比较 GIG 端点与当前 Whale 容器的地址集合。十节点实测中两者完全相同，物理部署在 NA61。开发机使用同一镜像客户端和引导路径时也可能收到 HTTP 400（无可用引导主机）。这一错误发生在数据 RPC 开始之前。

缓存操作先从 GIG 快照取服务节点。目标服务暂无可用节点时，调用线程通过 GIG 的快照变更通知等待，直到出现带有效 gRPC 端口的节点，或达到 `NAVI_SCHED_CACHE_DISCOVERY_TIMEOUT_MS`。默认 15000 毫秒，设为 0 可立即返回发现错误。已有节点的快照直接使用。等待结束后仍无节点会上报发现错误，调用方可以据此与正常缓存未命中区分。注册和移除临时监听器仅发生在空快照路径。

`NAVI_SCHED_CACHE_TIMEOUT_MS` 默认 5000 毫秒。单次读取在获取非空快照后开始计 RPC 预算，向所有节点查询元数据最多使用总预算的三分之一。数据阶段每块先读一个副本，失败时使用本次预算剩余时间换副本。客户端等待、哈希校验和 H3 SPI 的多次访问共同决定上层观察到的墙钟耗时。冷客户端整键删除要求所有当前节点完成元数据查询与删除，两步共享一次 RPC 预算。临时不可达会返回可重试的清理失败。

H3 的查询需要区分两层计时。在线上实例 6259751 对应的 H3 源码和 2104 客户端包上，使用三个独立测试服务写入四步 checkpoint，再分别用冷客户端运行 H3 的探测和加载入口。对于这个完整命中的样例，`probe_latest_manifest()` 和 `load_latest_state()` 各调用了 10 次底层整键 GET。探测会检查最新指针、各步指针、manifest 和对象是否存在。当前插件的 `head`、JSON 读取和张量读取均从同一条已校验前缀解析对象。单次前缀为 4,224,900 字节，两阶段合计向插件交付 84,498,000 字节。这个计数覆盖固定四步、首选提交完整的路径，重复读取同一前缀会放大流量。RPC 时限不覆盖这两个阶段的合计耗时。

`NAVI_SCHED_CACHE_TIMEOUT_MS` 同时控制读、写和删除。现网 NA61 的 32 个非空 key 逐个向十台并行 LIST，单轮耗时 2.74–6.09 毫秒。跨机房样本出现过 5.00–5.77 秒的失败 append。默认 5 秒与同机房的元数据及读测试相符，跨机房大写入的尾延迟仍需要在相同来源和并发下单独比较。无回复状态 100 同时涵盖等待到期和连接中断。相关压力、恢复和清理数据见[集群验收记录](cache_cluster_acceptance_20261202.json)。

四个隔离的真实存储进程验证了 LIST 与 GET 之间的故障窗口。一个 key 含两个 256 KiB 块，每块两个副本，两个块的放置节点互不重叠。四台都完成 LIST 后，暂停第二块首选节点，客户端约 2.50 秒后从另一副本补齐整键。第一块只读一次。暂停第二块全部副本时，5 秒后只交付第一块。暂停第一块全部副本时，即使第二块已收到，结果也是 miss。进程恢复后，相同 key 再次完整读回。由此可区分“某个 GET 无回复”“key 命中较短前缀”和“H3 成功恢复到完整步骤”，三者的监控含义不同。

VIP 成员变化期间，查询覆盖调用时 GIG 已发现的服务端。隔离测试中，24 个进程同时冷启动并发现 10 台服务端，随后撤回全部节点，待所有客户端看到空快照才发起读。8 秒后重新发布，所有读在发起后 10.01 秒内完成。数据请求只耗费其中最多 2.03 毫秒。

删除应答覆盖当时 GIG 可见的节点。旧版本在三台存储、双副本下可复现旧值重新出现：持有副本的进程临时撤回，冷客户端在剩余节点删除成功，原进程带着内存重新发布。新版本在 LIST 应答中返回本节点最近删除的 generation。客户端合并各节点目录时，先排除已删除的 generation。对于同一 key 的其他 generation，仅向报告过删除的节点核对精确标记，使用剩余元数据预算。确认超时则丢弃该候选。普通首次写入的 key 沿用一轮 LIST，每个块仍只选一个副本读取。

新客户端和新服务端共同启用这项检查。删除标记受缓存容量和 TTL 管理。如果冷删除时所有副本都已撤回，客户端无法获知其 generation。如果读取时所有持有相关标记的节点都不可见或标记已被淘汰，客户端也无法验证那次删除。撤回节点上的物理数据可由重新发布后的整键删除、淘汰或过期清理。H3 的持久完成标记继续决定任务是否已交付。

冷客户端首次 append 会先读取已有前缀，再申请空间和写入。一次 H3 恢复可能通过 SPI 多次查询同一会话。衡量恢复时间应从上层开始读取计到可用张量交付。

十节点 NA61 实测中，50,000 个独立的 256 KiB value 全部通过二次增量写、独立读取逐字节对比和删除后未命中检查，32 并发读取 P99 为 74.35 毫秒。单个 key 按 16 MiB 增量写入、1 MiB 分块、双副本，默认 5 秒预算下，512 MiB 读回耗时 3.91–3.95 秒，1 GiB 为 7.26–7.96 秒。这组样本均完整，通过独立 SHA-256 比对。另一次 1 GiB 分段计时中，元数据和分块请求合计 1.38 秒，校验并保存 chunk 用时 4.61 秒，前缀重组用时 0.77 秒，Python 调用共 7.84 秒。RPC 批次计时含客户端派发、等待、服务端处理及传输。

同样的测试把预算缩至 1 秒时，512 MiB 的一次读取只交付了校验成功的 6 MiB 连续前缀，1 GiB 的一次读取未命中。上层须从最近完整提交的 checkpoint 恢复。以上为同机房顺序大 key 测试，跨机房、多客户端同时恢复的长尾须单独测量。

## 全节点元数据查询的超时隔离

读取 key 的 LIST 元数据请求在原生 Navi 常驻图上向本次节点快照全部提交，然后在同一个元数据截止时间内等待。`NAVI_SCHED_CACHE_MAX_FANOUT` 继续限制数据读写批次，不分割 LIST 派发。原实现把 LIST 也按该参数串行分批；首批任一节点停顿即可耗尽元数据预算，使后续健康节点根本没有收到请求，最终误报全部元数据请求失败。此前默认 64、测试集群三到五台，未跨越批次边界，因而没有触发这一条件。

回归在三个独立 Navi 测试服务上将批次上限设为 1，写入双副本后暂停快照中的首个服务，要求查询全部三台并从其余副本精确恢复完整 value。相同断言及测试文件完成“旧逻辑失败／修复通过／恢复旧逻辑失败／最终修复通过”；负例只暂停独立测试进程，不操作 Whale 节点。修改不增加线程池、网络连接或后台任务；元数据等待及每块只读一个副本的回退策略保持原有总截止时间。这验证批次边界下的故障隔离，不代表千节点吞吐或连接规模验收。

该修改还通过 Linux CPython 3.12 的六项受影响测试文件，共 66 个测试方法（客户端 36、SPI 20、VIP 2、H3 VIP SPI 1、安装入口 1、发现诊断 6）。其中 SPI 仍含一项严格覆盖新鲜度缺口的刻画测试，不能计作强一致契约验收。仅修改 Python 控制层，复用已验证的原生扩展，未重新构建 C++。


## 冷客户端删除及不完整前缀清理

冷客户端没有本地 generation 时，删除先从全部已发现节点读取 LIST 元数据，收集属于该 key 的 generation，再发送原有 DELETE_GENERATION 请求；不读取 value payload。已有本地位置或未确认写入身份时，继续删除对应的已知 generation。元数据请求失败、key 不匹配或 generation 无效时明确失败，允许调用方重试；不会将元数据不完整解释为删除成功。新 generation 仍由现有协议识别，此修改不增加永久删除屏障。

旧实现先调用 get 获取 generation。首块丢失而后面的块仍存在时，get 正确返回 miss，却也丢失了删除所需的身份，随后 delete 直接返回，留下尾部分块；健康 value 的冷删除则会多传输整份 payload。此前多数删除检查发生在读取之后，或只检查删除结果，未覆盖冷客户端缺失首块及禁止下载 payload 的条件。

两个独立三节点 Navi 回归分别验证：健康 value 冷删除不发送 GET 且不影响另一租户；删除首块所在节点的该 generation 后，新客户端读到 miss，但仍能删除其余四个尾块。原断言完成旧逻辑失败、修复通过、恢复旧逻辑失败、最终修复通过。六项受影响 Python 测试文件共 68 个方法通过，包含客户端 38、SPI 20、VIP 2、H3 VIP SPI 1、安装入口 1、发现诊断 6；SPI 仍包含一项严格覆盖新鲜度缺口的刻画，不能计为强一致保证。生产 C++ 与 Navi 常驻图机制保持复用。


## 真实 H3 恢复及完成清理验证（2026-12-02）

H3 适配分支为 `codex/h3-navisched-cache-20261201`。缓存客户端源码 `24f05d98aa0b60c6fbea10cea80733ba606803ed` 的 cp312 wheel SHA256 为 `bc75709fcf270b00bb3154e5400cad5c9557beed9d0fdc0e33e392779ca88440`，复用已验证的原生扩展 `c7ff5509d3877f0a1d6a3b54870de0082f821ea3`。worker 原始 OCI 摘要为 `52cec99dcd0fcb723f5479e553450c9039245f0240eb532e7d26b04a0c776c73`，保留原推理基础 `d0246140976cf0799fbddfad40d3bb152b53c142fedb2196df935adea965a7e0`；Omega 转换镜像为 `h3_navicache_cleanup_20261202`（ImageCenter 2094）。H3 业务代码仍仅使用通用 SPI，发现和分块配置封装在插件镜像内。

真实私有 H3 权重的同步诊断实例 6245610 / job 6245628 已成功：第 2 步注入一次 SIGKILL，actor PID 从 318 变为 3365，native PID 从 876 变为 3593；新进程实际恢复 step 2，只执行剩余 2 次模型调用。故障标记记录触发时 saved step 1、后台上传尚未结束，后台可能在标记上传期间推进；恢复步以新进程日志及最终 receipt 为准。该注入杀死测试推理进程，不等同于整 Pod 或物理节点被调度器回收。

最终 MP4 为 10,359,175 字节，SHA256 为 `f8c37ac85c338034c29a0616a22b8c71d0620138bd0f15b0b0cbad01e4d517ad`，与不中断基线 job 6239600 逐字节一致；ODPS 完成写入 1 条、pending 为 0。双方 receipt 未提供 adapter_sha256，不能据此声称完整权重摘要认证。此轮显式设置 CUDA_LAUNCH_BLOCKING=1、清理宽限期 86400 秒，只证明该诊断模式下的真实恢复和交付，不能替代正常异步执行及成功后及时清理验收。

H3 提交 `45029ae08f4264db90f889488af1977f39d2b1f5` 将 ODPS 清理队列持有者移到 driver；成功结果写入持久交付记录后，按实际 source version、seed、lineage ID 和总步数核对身份，再由既有异步 janitor 排队。原 actor 内的 daemon 队列可能在宽限期到期前随 actor 退出丢失；此前测试让 janitor 一直存活至清理结束，未覆盖该生命周期。相同 driver 清理断言完成原逻辑失败、修复通过、恢复原逻辑失败、最终通过。关闭时最多等待 60 秒，不提前越过宽限期；超时或清理异常不改写视频成功结果。GC 配置仍要求至少 30 秒；默认 300 秒超过退出等待时可能延迟至后端 TTL 或显式 reaper。

受影响的 H3 CPU 协议、清理和 SPI 预检共 33 项及 6 个子用例通过。实际 Omega 镜像运行实例 6246996 / job 6247007 的 28 项 unittest 全部通过，失败、错误、跳过均为 0，解释器 Python 3.12.16、Ray 2.58.0.4。实际 VIP/GIG SPI 预检实例 6246992 / job 6247004 跨客户端校验 25,600 字节及两个张量，并让第三个全新客户端对仍存在的对象发送整会话完成通知，确认删除，输出 cold_session_cleanup_verified=true；不是先读完整 payload 或先逐对象删除再声称冷清理成功。

正常异步验收实例 6247177 / job 6247184 已正式 SUCCESS。使用同一模型、输入、精度及资源配置、H3 提交 45029ae 和上述镜像，不设置 CUDA_LAUNCH_BLOCKING，GC 宽限期 30 秒；提交前由实际 CheckpointConfig.from_env 校验配置。第 2 步 SIGKILL 的 actor/native PID 分别为 313/886；新进程为 3549/3805，实际恢复 step 1，只执行剩余 3 次模型调用并继续保存 step 2、3、4。Ray 记录该 actor 重启 1 次。此轮恢复步不是 2，不能把故障触发步或前一轮同步诊断结果当作本轮恢复步。

只读读取最终视频、receipt、完成标记及 ODPS 交付记录后，确认 MP4 仍为上述 10,359,175 字节及相同 SHA256，与不中断基线逐字节一致；ODPS 新写入 1 条，already_present 和 pending 均为 0。UTC 22:01:01.704 记录 driver 完成清理，比完成标记的 committed_at 晚约 31.169 秒，遵守 30 秒宽限期。独立只读核验实例 6247751 / job 6247768 正式 SUCCESS，经 VIP/GIG 从全部三个节点获得成功且 key hash 匹配的 LIST 回复，目标 key 块数为 [0, 0, 0]；payload GET 和数据修改均为 0。核验 key hash 已与实际 SPI 的结构化 key 工厂独立比对一致。

初始“应有数据”观察实例 6247488 / job 6247499 在清理完成约 204 秒后才执行，原断言因此失败；保留失败记录并显式停止该过时探针，不计为通过。随后使用同一已推送工具、同一 key 身份做上述独立“应为空”核验，未修改原断言或业务数据。较早 GC=0 的尝试 6246367 / job 6246374 在模型执行前被配置检查拒绝并停止，也不计为恢复验收。完整非秘密验收记录见 [h3_acceptance_20261202.json](h3_acceptance_20261202.json)。

同步诊断中，缓存客户端／操作 QPS → QPS、缓存客户端／传输吞吐 → 有效载荷、缓存客户端／RPC 批次完成延迟 → 延迟，以及缓存服务端／传输吞吐 → 有效载荷、缓存服务端／缓存容量 → 可用预算和剩余容量均取得实际数据。吞吐包含副本，KMon 采集桶峰值不作为持续带宽基准。物理千节点吞吐、多 GPU H3 恢复尚未进行真实规模验收；允许缓存 miss、严格覆盖新鲜度及永久删除屏障等边界保持前文能力声明。


只读核验入口 `test/inspect_key.py` 在 GET_TEMP_DATA_PATH 下建立独立运行目录，SDK 日志和元数据不写入源码树；使用已安装客户端和 VIP/GIG 全节点视图，仅发送 LIST，不读取 payload、不写入或删除 key。逐项设置 `NAVI_SCHED_CACHE_INSPECT_TENANT_ID`、`NAVI_SCHED_CACHE_INSPECT_NAMESPACE`、`NAVI_SCHED_CACHE_INSPECT_KEY`；需要 root 属性时设置 `NAVI_SCHED_CACHE_INSPECT_ATTRIBUTE_ROOT`。`NAVI_SCHED_CACHE_INSPECT_EXPECTED_NODES` 指定完整节点数，`NAVI_SCHED_CACHE_INSPECT_EXPECT` 为 `present` 或 `empty`。完整节点视图、成功响应及 key hash 均必须匹配；存在孤立尾块、丢失响应或错误 key 均不能报告清空。输出只包含 key hash、各节点块数及操作计数，不输出原始 key 和属性。该工具和六项专项测试不进入生产 wheel。其中一项启动三个真实 Navi 服务进程，验证写入后元数据存在、只读检查不改变 payload、冷客户端删除后各节点块数为零，并保留两种错误状态断言失败。


`test/test_fanout_scale.py` 已在 Linux CPython 3.12 原生产物上通过：一个隔离 Navi 服务进程监听回环地址，客户端通过 1,000 个不同端点建立原生 GIG 常驻连接；将 max_fanout 设为 1 后，实际 client.get 对不存在的 key 仍在同一批中向全部 1,000 个端点派发 LIST，收到全部成功且 key hash 匹配的回复，再返回 miss。建立客户端及查询合计约 0.63 秒，关闭连接后回收测试进程。没有 Python 网络池或模拟 RPC 响应。该结果覆盖逻辑连接和派发规模，不代表 VIPServer 千节点发布发现、物理千机故障隔离或数据吞吐验收；物理服务进程数明确为 1。


正常异步恢复窗口内，客户端和服务端的有效载荷、QPS、延迟均取得正值，服务端预算持续为 99,857,989,632 字节。最终回读大盘版本 117，原有 226 张指标图的查询、标题和类型与发布前一致，新增 9 张缓存图仍在。Whale 最终回读三节点均为 WT_READY / SVT_AVAILABLE、ready_for_cur_version=true、offline=false，运行服务版本 6；资源模板为每节点 8 CPU / 32 GiB、无 GPU，maxInstancePerHost=1。

当前生产目标：在与 H3 相同的 NA61 机房，仅保留 `na61_navi_cache` 一个部署，资源账号为 `flink-search-porsche`（Themis 节点 4694）。标准规格为 10 台 × 16 CPU / 120 GiB，每台至少预留 5 GiB 运行内存，`NAVI_SCHED_CACHE_EXECUTION_RESERVE_BYTES=5368709120`，缓存预算上限单台 115 GiB、总计 1150 GiB。内存读取仍使用 autil 的容器规格，无需在应用内硬编码 120 GiB。EA119、EA120 部署已删除；其历史 96 GiB 压测记录不能作为当前 NA61 标准规格验收。平台配置、实际容器内存、VIP/GIG 连接及本机房恢复与压测均须逐项核验。

## H3 对象 head 与内部元数据索引

对外仍由一个结构化 key 表示一个视频请求的 payload append 流。SPI 为这个逻辑请求维护一条内部对象元数据流，沿用现有 key 结构，以 attributes.internal_stream=object_metadata_v1 与 payload 区分，tenant、namespace 和 root 保持相同。内部索引不计入客户端“本客户端未删除 Key 数”和业务写入 Key 大小，原生网络吞吐与服务端实际占用仍包含索引字节。

每次 put 或 put_tensors 先等待 payload append 成功，再向小索引追加对象名、版本、大小及业务元数据，并在同一追加内写入 payload generation、末块 hash、块数和长度的 watermark。head 读取这个小索引，通过全节点 LIST 验证 watermark 对应当前目录前缀，然后返回对象元数据。索引和 watermark 不完整、损坏、历史客户端写入使其落后或索引被淘汰时，head 返回 None；即使 payload 仍存在，也不读取它来补齐元数据。存储/网络异常仍按原有 retryable 错误传播，不当作不存在。显式 get/get_tensors 保持旧版兼容读取；因此旧缓存可能 head miss 但显式 get 仍可读取，依赖 head 探测的恢复流程可以安全 miss。写入仍按原逻辑重建缺失索引，此变更不调整写入与 get 回退语义。

head 只对已校验的完整索引条目返回 ObjectMeta，不猜测对象大小，也不伪造 sha256/etag。空对象的有效条目返回 size_bytes=0；没有有效条目仍是 None。head 的元数据不代替 get 的内容校验。get 仍读取 payload 流，并验证原生块内容 hash、前后链及 SPI 记录完整性。partial delete 会追加 payload 删除记录并更新内部索引。整会话回收同时尝试 payload 和内部索引，任一失败均可重试。数据先完成而索引应答失败的 put 会报告失败，已经写入的数据可由后续读取或幂等重试发现。

同一次仓库 probe 或 load 使用 read_snapshot 复用前缀，作用域退出、异常退出或 backend.close 都释放已缓存的会话数据。独立的下次 probe/load 重新读取，能够观察新的 append。显式创建的跨会话作用域会暂存所访问的会话，调用方应按单次仓库操作使用该作用域。

133 的三个原生存储进程上，四步合成 checkpoint 的原实现探测与加载共读取 20 次 payload 前缀，实际 payload GET 回复合计 47,055,880 字节。修复后读取 2 次，共 4,705,588 payload 字节及 20,871 元数据字节，恢复 tensor 和 conditioning 与预期逐字节一致。独立冷 head 只读取 20,871 元数据字节，payload GET 次数为 0。该样本耗时分别为 1,222.43、133.48 和 9.95 毫秒，属于隔离合成状态的单次测量。

## 正常写入与恢复的读取触发点

H3 调用 get/get_json 时指定的是单个对象路径。payload 存储仍是一条会话 append 流，普通大对象 get 会取得并解码该会话的完整正确前缀，再返回指定对象。当前改动尚未实现按大对象所在 chunk 区间选择性下载。

原来的正常 commit_step 在写入 tensor、commit 和 step pointer 后，会 get_json(latest.json) 检查步数单调性。旧 provider 的 get_json 也会下载整个会话前缀。因此即使 GPU 完全没有故障，四步正常生成也会发生四次大前缀回读。

新索引对不超过 64 KiB、content_type 为 application/json 的控制对象保存完整原始字节及 SHA-256，并绑定对象版本和 payload watermark。get/get_json 通过同样的目录水位检查后返回这些字节，验证其长度和摘要。大对象或旧索引没有内联字节时继续使用原有 payload 解析。索引写入不确定、部分写入、旧客户端覆盖和索引淘汰均不能让旧控制对象被当作新版本返回。

三个原生存储进程上的调用栈跟踪覆盖了以下路径。

| 触发路径 | 新实现的非空 payload 前缀读取 | 原因 |
| --- | --- | --- |
| 新请求正常 commit_base 和四次 commit_step | 0 | latest 等控制 JSON 从小索引读取 |
| 请求启动 probe_latest_manifest | 0 | 控制 JSON 与对象 head 使用元数据索引 |
| worker load_latest_state | 1 | 读取并校验 tensor 所在会话前缀，scope 内复用 |
| 冷客户端续写已有会话 | 1 | 恢复现有 generation、末块 hash、块数和长度 |
| 旧客户端混写后的冷续写与完整索引重建 | 2 | 一次获取续写位置，一次解析对象以重建索引 |
| 正常完成通知成功后再 purge_session | 0 | 两条流已删除，后续只有未命中的目录查询 |
| 没有成功完成通知的普通 purge_session | 1 | 根据当前对象集合保留未要求删除的对象 |

原控制读取方式的同一组正常四步写入，实测下载 5,887,553 payload 字节；新实现为 0 payload 字节和 375,072 元数据字节。四步恢复的原实现为 20 次完整前缀、47,061,640 payload 字节，新实现为 1 次完整前缀、2,353,082 payload 字节加 67,334 元数据字节。恢复 tensor 的 SHA-256 及 conditioning 字节均相同。以上是隔离合成状态的真实原生传输测量，未声称代表生产模型或 1,500 worker 并发性能。

## 当前两级 Key 与文件接口（替代上文单会话 payload 流布局）

一次请求对应结构化 root Key，所有请求字段仍由原生 canonical 编码参与 root hash。Key.file_path 默认空，旧 root hash 不变；非空文件名通过独立域、长度前缀、root hash 和相对文件路径计算 leaf hash。tenant、namespace、root attributes 因此同时隔离文件。公开 flat append/get/delete 拒绝非空 file_path，防止绕过父目录所有权登记；文件应使用 append_file/get_file/head_file/list_files/delete_files。get_files(root) 返回文件名到已校验字节前缀的映射，任何目录中已观察文件不可用或读取期间变代都报可重试错误，不默默交付残缺的请求集合。接口要求调用方串行操作；目录读取不提供并发写事务快照。

每个文件单独编号、连续 offset 和 hash 链，append_file 返回该文件追加后的长度。head_file 返回从 chunk 0 开始经元数据链验证的连续前缀大小和块数，chunk 0 缺失返回 None；原生所有权目录中的最大 offset 仅是跨度上界，不能当作完整大小。get_file 对该文件的副本逐块读取并校验内容，坏副本重试其他副本，只返回正确连续前缀，不拉取同请求其他文件。root 级优先节点集合跨文件复用，容量不足时仍可扩展；业务未删除 Key 计数和大小在 root 聚合，内部小索引不增加业务 Key 数。

每个文件使用独立 generation，因此删除一个文件后可用新代重建同名文件，其他文件继续追加。读取不固定在本地缓存的旧代；长驻 reader 能重新发现同名新代。整 root 删除在所有节点查询所有权目录，并合并客户端尚未完整发布的 generation，一次向每节点发送批量 DELETE_FILES，清理各代目录、payload 与 quota，设置父代墓碑拦截迟到写。单文件删除只设置对应叶代墓碑。目录采用 payload 所有权索引，目录 catalog 淘汰不应让孤块逃过 root 清理。

H3 SPI 的完整对象路径映射为 root=case/lineage、file=完整规范化 SPI 对象路径。file 中重复 root 路径以保持映射单射，短路径 raw/name 与嵌套路径 raw/name/name 共享 root 但使用不同 leaf，互不覆盖或清理。每个 file 内仍以 NSC2 完整版本帧追加实现 OVERWRITE；普通 get 仅解析该文件。小对象索引保存每文件 watermark，并继续内联不超过 64 KiB 的 JSON，head 不为检查存在性下载 tensor。head(root 目录) 不返回目录伪造 ObjectMeta，目录使用 list_files。ObjectMeta 保留 SPI 的六个字段，etag=None；内部 record.version、generation、内容 hash 和 hash 链用于正确性，不作为对象存储 ETag 暴露。已经 ACK 的新版本尾块缺失时，已提交 watermark 阻止将较旧完整版本当作当前对象命中，get miss、head None；缓存允许 miss，不允许错误 hit。

旧 v2 整会话流在新文件缺失时只读 fallback，legacy raw 字节在一次 read_snapshot 内复用。新增写入使用 v3 文件流；同一请求不支持旧版 writer 和新版 writer 交错修改同名对象，遵守已有外部 single-writer 及同版本约束。成功整会话清理同时尝试 v3 files、旧 flat payload 和内部索引，任一失败均报告并允许重试。索引丢失后仅重建正在写的文件索引，不为重建元数据下载其他 tensor；其他旧索引缺失文件按需 fallback 校验自身。

正常新请求 commit_base/commit_step 不产生 tensor payload GET。启动 probe 从小索引读取 JSON 和对象元数据；实际恢复读取 conditioning 与选中步的 state 两个文件，不读取其他 step 的 tensor。冷客户端续写已有文件需要读取该文件已验证前缀以重建末端链；首次 miss 只有目录 LIST。上文按整 session 读取的历史基准不可作为当前文件布局的读流量口径。

只读清理验收工具 test/inspect_key.py 对新布局必须加 --files，直接检查所有节点的 root 所有权目录，包括不完整文件尾部；只有全部预期节点成功返回且目录均为空，才报告 empty。默认 flat 模式仅用于历史 v2 数据，不能据此宣称 v3 root 已清空。

Append 冷定位及 payload 校验边界见 [append_metadata.md](append_metadata.md)。
