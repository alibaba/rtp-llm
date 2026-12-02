# BlockTreeCache

RTP-LLM 与 vLLM 调用同一个原生 `BlockTreeCache`。它拥有 `BlockTree` 和每个缓存组的资源记录，并调用原有的 loader、storer、evictor 和 transfer dispatcher。模型请求的块表和设备内存由各引擎管理。

RTP 工厂创建实例后由 coordinator 直接调用 C++。vLLM 通过绑定调同一份 C++。下图中的路径相对于本目录。

```text
RTP  → integration/rtp_llm/BlockTreeCacheFactory.cc → BlockTreeCache.cc
vLLM → integration/vllm/btc_vllm/ → bindings/python/ → BlockTreeCacheC*.cc → BlockTreeCache.cc

BlockTreeCache.cc
├── load/BlockTreeLoader.cc     匹配前缀，安排加载
├── store/BlockTreeStorer.cc    发布计算完成的页
└── evict/BlockTreeEvictor.cc   按组选择副本降层或回收
    三条路径共享 BlockTree.cc、group_set/ 和 block_pool/ 的资源记录。
    本地搬运走 transfer/，远端查询和读写走 storage_backend/。
```

## 从入口看代码

| 路径 | 职责 |
|---|---|
| `BlockTreeCache.h/.cc`、`BlockTree.h/.cc`、`TreeNode.h` | 两端共有的 C++ 对象、前缀树、快照和生命周期。原生 RTP 的整数键和 vLLM 的完整块哈希分别保留原始身份。|
| `group_set/`、`block_pool/` | FULL、LINEAR、SWA 的命中规则、每组物理页和引用。设备、Host 与可选 Disk 节点在原生组资源中记录。|
| `load/`、`store/`、`evict/` | 匹配、等待目标块分配、加入在途加载、发布、写回以及按池回收。|
| `transfer/MultiRankBlockTransferEngine.cc` | 按一次操作预期的参与者合并逐页结果。RTP 在 `integration/rtp_llm/RtpRankBroadcast.cc` 收取 gRPC 结果，vLLM 在 `transfer/PolledTransfer.cc` 交付调度回执。|
| `transfer/PerRankBlockTransferEngine.cc`、`transfer/TransferWorkLoop.cc` | 两种 worker 实际运行的分批、排队、到期检查、完成和关停代码。RTP 接本地设备拷贝和 CRC。TPU 扩展通过 `include/block_tree_cache_worker.h` 调同一库，由 PJRT 的设备事件报告批次完成。|
| `storage_backend/kvcm/` | 两端共享 `SdkClient.cc` 的 SDK 注册、载入和存储，以及 `SdkWriteSession.h` 的写入会话与分片完成判定。RTP 提供本地块池，TPU 提供已注册的 Host 共享内存。TPU 对旧版 SDK 的校验和查询及提交适配也在这个目录。|
| `integration/rtp_llm/` | 将 RTP 的工厂、coordinator、真实块池、搬运与监控装配到原生对象。|
| `BlockTreeCacheC.cc`、`BlockTreeCacheCMatch.cc`、`bindings/python/`、`integration/vllm/` | C 句柄持有原生对象。Python 通过同一套 C 接口驱动它；vLLM 适配器把匹配返回的位置绑定到请求块表，TorchTPU 提供 PJRT 页搬运。|

### 一次请求准入怎样完成匹配

RTP 和 vLLM 都调用一次原生 `BlockTreeCache::match`，取得 `BlockTreeMatchResult`。结果给出当前可复用的前缀和设备页，需要等待时还带有 `LoadAsyncContext`。RTP 在远端结果回调里继续分配设备块。vLLM 的 C 适配层按准入编号保留同一个上下文，后续轮次通过 `planReady()` 判断能否领取分配计划。`onDone()` 报告搬运结束，`deviceReadyBlocks()` 给出实际可以开始计算的位置。默认配置下，vLLM 按以下步骤完成准入。

1. `match` 在树锁内选出本地 Device、Host 页并持有引用。本地结果足够时立即交给调用者。需要访问 KVCM 时，在释放树锁后发起目录查询，C 接口返回 `PENDING`。有加载 token 上限的请求在首次匹配时就传入上限，已就绪的设备前缀仍可全部复用。
2. 调度器在后续轮次调 `btc_poll_match(request_id)`。KVCM 确认命中、BTC 预留好接收数据的 Host 槽后，vLLM 就可以领取计划。多个请求可共用一笔远端读取，各自绑定自己的设备目标。
3. vLLM 安装请求块表，为缺失位置分配设备页，然后调 `btc_bind`。BTC 归还已由请求接管的设备引用。各 worker 通过 PerRank、WorkLoop 和 PJRT 执行拷贝，安全回执决定何时归还搬运引用。设备池分配失败或请求取消时，适配器撤销本次准入，后续重试会创建新的准入编号。

### 让本地加载与远端读取重叠

接入 KVCM（`btc_pace`）后，vLLM 的 BTC connector 自动让本地加载与远端读取并行。仅使用本地缓存时，BTC 按本地命中结果分配设备页。请求指定 `max_load_tokens=0` 时，只复用已就绪的设备页。

例如，Device 上的状态能从第 16 个 token 继续计算，加上本地 Host 页可恢复到 32，KVCM 再命中一些页后可恢复到 64。第一次匹配持有原始页。远端目录确认、目标 Host 槽全部预留后，同一个编号即可领取长计划，同时得到 16、32 和 64 三个边界各自需要的页。

- vLLM 一次分配并绑定目标。长计划和回退计划共有的位置只占一个目标块。只在回退时需要的检查点或窗口页由适配器单独持有。分配预算不足时可在绑定前选择同一准入的短计划。
- 绑定后，TPU 可以立即将已有 Host 页搬到 Device，同时 KVCM 继续读远端页。KVCM 确认数据已安全写入 Host 后，TPU 再搬这些新页。调度器只收到一次最终结果。
- 全部必需页成功时从 64 继续。远端失败时，等本地 32 所需页就绪，改装短块表，从 32 继续。本地搬运也失败时，先验证 16 所需的真实设备页，无法证明时交给已有的重算流程。超时而尚未停止访问的缓冲区继续由搬运任务持有。

[公开 C 接口](include/block_tree_cache.h) · [搬运结算和设备页身份校验](BlockTreeCacheCOverlap.cc) · [vLLM 块表交接](integration/vllm/btc_vllm/cache_integration.py)

## vLLM 的分层迁移

vLLM 发布新算出的 KV 时，BTC 只在树上登记设备页。每个前缀节点的每个缓存组独立迁移。设备池达到 90% 后，公共淘汰器选冷页搬到 Host，目标是把设备占用降到 82%。容量取自 vLLM 的真实设备块池，并扣除保留块。只有 BTC 单独持有、当前步骤和其他请求均未占用的页才参与。请求分配设备块已经遇到短缺时，仍可直接回收符合条件的设备页，该页以后再用时可能需要重算。

Host 水位按实际的 `HostBlockPool` 计算，共用一个池的各组一起参与。Host 达到 94% 时向 90% 回落。有 KVCM 时，旧页写入远端、提交成功且缓冲区安全后才归还槽位。设备和 Host 之间则要等全部参与 worker 报告成功且缓冲区安全，并重新确认页仍有效，才把树中的位置换到目标层。搬运期间两端同时占用是正常的。直接调用 C 接口的客户端仍可用 `btc_demote(..., remove_device=0)` 显式保留两份。RTP 原有的 Device 发布写 KVCM 路径由其配置决定。

冷请求先查询 KVCM。若要读回 4 页而 Host 只空 1 槽，BTC 会优先为这批读安排 3 个槽的回收。已经在写回的页可以抵扣要新发的工作。真实空槽凑齐后，KVCM 可以开始读，调度器也可以绑定设备目标。搬运任务会持有用到的页，直到相应缓冲区可以安全归还。设备目标失效时仍可从 Host 恢复。需求超过池容量时按所需缓存组共同允许的边界缩短前缀。

调度端使用 C ABI 2 和 `block-tree-cache` 2.2.0。从 TPU 适配包 `btc-tpu-transfer` 0.7.1 起，接入 KVCM 即可自动并行回载。vLLM 通过 `tiered_eviction=True` 启用两层水位，并调用 `btc_balance_device` 提交设备池快照。ABI 1 调用方需要随绑定一起升级。逐 rank worker 接口仍为版本 1。

## Host 槽位与 KV 数据

RTP 和 vLLM 都用 `HostBlockPool::initDelegated()` 创建逻辑池。BTC 维护空闲槽、引用计数和分配代次，worker 负责把块号换成本机地址。RTP 的每个 rank 用锁页内存保存 KV，加载和淘汰线程共用这份内存。物理第 0 行保留，原生块 1 对应第 1 行。vLLM 的 C 接口将原生块 1 导出为该池的第一个公开槽，全局池从槽 0 开始。

两种入口都直接创建 `HostBlockPool`。`BlockTreeCacheC.cc` 记录各组公开槽号的起点。启用 `release_local_pages` 时，最后一个树引用结束后，C 接口把该页放入 `RELEASE` 工作队列；执行端成功确认缓冲区安全后，池校验代际并回收。默认配置直接按原生引用计数回收。可选的本地磁盘文件由 `block_pool/DiskBlockIO.cc` 中的 `DiskFiles` 管理。

普通 TPU 的各个 TP worker 打开同一片共享内存。全部就绪后，rank 0 解绑文件名。调度器核对每个 rank 报告的文件身份、容量和布局，随后按槽号派发任务。开启 PACE 时，rank 0 通过本机 RPC 执行整行 KVCM 事务，包括原有的 F/L 对象、自定义切片和每个 rank 的校验。设备拷贝仍由各 worker 搬运自己的字节段。请求超时后，只要已派发的操作还可能接触槽位，BTC 就保留对应引用。[调度器](integration/vllm/btc_vllm/scheduler.py) · [整行 PACE 执行端](integration/vllm/btc_vllm/torchtpu/remote.py)

独立 C 客户端仍可用 `btc_open_with_host_region` 显式借用自己持有的映射，再通过 `btc_host_slot_buffer` 取得行地址。[C 接口](include/block_tree_cache.h)

分片部署中，调度器的同一个 `HostBlockPool` 管全局槽位，每个 rank 的 worker 和 KVCM 用该进程现有的内存文件保存自己的分片。跨进程消息携带槽号。各 rank 按本地布局解析这一槽对应的数据范围，某个组在该 rank 上可以是零字节。[普通 TPU worker](integration/vllm/btc_vllm/torchtpu/worker.py) · [分片 worker](integration/vllm/btc_vllm/torchtpu/sharded_worker.py)

## 构建

在本目录或解压后的源码发行包中执行以下命令。CMake 和 RTP 的 Bazel 目标用同一份 `native_sources.bzl` 选择公共源文件。源码发行包附带原生头文件依赖的轻量值类型和计时工具。核心构建需要 C++17 与线程库；各引擎构建自己的设备适配与可选 SDK 后端。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/build/install"
python -m pip wheel --no-deps --wheel-dir dist .
```

C 调用方通过 `#include <block_tree_cache.h>` 使用公开 ABI，C++ 提供 `<block_tree_cache.hpp>` 轻量封装。Python wheel 携带同源构建的 `libblock_tree_cache`。[公共接口](include/block_tree_cache.h) · [RTP 适配](integration/rtp_llm/) · [vLLM 适配](integration/vllm/)

### CUDA device adapter

Build the matching core from this checkout, then install the vLLM adapter with
`python -m pip install ./integration/vllm`. The existing TorchTPU distribution
already supplies the adapter for TPU installations. The core and its C++ RTP
consumer have no dependency on these Python packages.

On vLLM builds with the BTC joint-prefix and allocation hooks, configure
`kv_connector_module_path="btc_vllm.connector"`, `kv_connector="BtcCudaConnector"`,
`kv_role="kv_both"`, prefix caching, and a `cpu_bytes_to_use` Host budget.
Set `scheduler_cls` to `btc_vllm.cuda_scheduler.BtcCudaScheduler` for synchronous
scheduling or `btc_vllm.cuda_scheduler.BtcCudaAsyncScheduler` for asynchronous
scheduling. The GPU runner's `handle_preemptions` hook finishes stores before
block zeroing or copy-on-write. Its `start_load_kv` hook finishes loads before forward.

The CUDA implementation handles node-local TP and named layers exposing one CUDA
tensor or a sequence of tensors. Set `btc_cuda_block_axis` to the block dimension
of those tensors (default 0, or 1 for `[K/V, blocks, ...]`). Each group's
logical pages must fit its configured per-layer byte sizes. For remote storage,
set `btc_cuda_layout_id` to a stable identifier for the deployed KV representation
and change it when its tensor layout changes. CUDA PACE deployments derive a
separate instance group for that wire format. The storage operator must provision
it and isolate custom providers' keys for incompatible formats.

To add a device, set `btc_device_platform="my_device:open_platform"` in
`kv_connector_extra_config`. The factory receives the vLLM and KV cache
configurations and returns a `btc_vllm.device_platform.DevicePlatform` with
Host geometry, a worker constructor, and a Host mapping factory. All ranks must
describe the same backing and wire layout. Workers receive logical
`(group, device_block, host_slot)` pages and report success and buffer safety
separately. BTC owns Host slot allocation; vLLM owns device block allocation.

On this branch, whole-row providers can be selected with
`btc_storage={"factory": "module:factory", "options": {...}}`. The factory
takes the options and returns a provider. On rank zero, `open_worker(rank,
rows, region)` registers the backing and returns an endpoint owner whose
`close()` proves whether the region can be unmapped. On the scheduler,
`open_scheduler(geometry, checkpoints, step, endpoint)` returns the storage
driver owner with `capacity`, `bind_driver(options)`, `driver`, and `close()`.
`btc_pace` selects the built-in provider. The scheduler receives only the
worker's geometry, backing identity and endpoint.
