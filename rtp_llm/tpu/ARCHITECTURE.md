# RTP-LLM TPU 架构与开发规范

本文档是 RTP-LLM 开源仓库 TPU 后端的架构设计与工程规范参考，涵盖：

1. 双运行时分层架构与 L0/L1/L2/L3 隔离边界；
2. 六大标准接入点（Integration Seams）的接口签名、I/O Schema 与故障语义；
3. 新 TPU 模型的最小接入清单与测试金字塔；
4. 工程开发原则与 PR Review Checklist。

> 所有模块路径、签名与不变量均严格对应当前代码（`rtp_llm/cpp/`、`rtp_llm/models_py/`、`rtp_llm/multimodal/multimodal_mixins/qwen4_exp_mixin.py`、`rtp_llm/tpu/`、`rtp_llm/test/smoke/{suites_tpu.bzl,tpu_support.py}`、`tools/tpu_device_env.sh`、`deps/requirements_tpu.txt`、`arch_config/arch_select.bzl`）。

---

## 1. 总体架构与四层边界（Architecture & Plane Isolation）

### 1.1 端到端双运行时拓扑

RTP-LLM 在 TPU 上采用 **Host 控制面（Python 3.10 + C++17 + PyTorch CPU）** 与 **TPU Worker 执行面（Python 3.12 + JAX / libtpu / torchax + Pallas/Tokamax）** 双进程分离架构：

- **Host 控制与服务面（L2）**：复用完整 HTTP/OpenAI Frontend、C++ `NormalEngine`、`FIFOScheduler`、`KVCacheManager`（含 `reuse_cache`、本地 Memory+Disk 分级前缀缓存经 `external_kv_import` / `external_kv_export` 对称异步 FIFO 导入导出与原生 `CacheGroupType::LINEAR` / `OPAQUE_STATE` 混合态页管理）、TCP CacheStore、`MtpExecutor`/`PPExecutor` 与 `PyWrappedModel`，仅在 Host CPU 持有最小词表权重（`W.embedding` / `W.lm_head`）与 Paged KV 元数据视图，**零 `numpy`、零 `jax` 依赖**；多模态经零-`numpy` 桥接 `engine/proxy/vit_tpu_bridge.py` 对接独立 TPU ViT Worker；原 `engine/pd/` 已收敛为薄模块 `engine/proxy/kv_sync.py`。
- **TPU Worker 执行面（L1/L3）**：独立 `python3.12` 进程管理 TPU 设备锁与单机/跨机 SPMD 芯片网格（`worker/runtime/distributed.py` + `worker/multi_node_spmd.py` + `worker/spmd_async_proxy.py`），围绕静态 `RunnerBase`（`TpuRunnerBase`）能力契约与与 CUDA `models_py/` 对称的分层目录 `worker/{runtime,quant,weights,kernels,modules,models,vit}/` 承载全部 8 个模型家族、独立 TPU ViT 编码器（`worker/vit/`）、NVFP4 MoE 与 MXFP 算子、按层/混合周期多发射静态编译（`layer_compile.py`）、严格原地零拷贝 KV（`donate_argnums` + `mode="drop"`）、全编译采样/投机（`sampling.py`/`mtp.py`/`dspark.py`/Qwen3.8 MTP P5 NVFP4）与零主机同步流水线异步 Decode（`depth >= 2`、`DeviceSpecStateCache`、`async_token_subst=True`）；**无 Redis、无 `RPS1`/`recurrent_wire`、远端缓存（`enable_remote_cache`）严格 fail-closed**。
- 两面间仅通过 **L0 纯标准库长度前缀 TCP 帧协议与解析契约（`rtp_llm/tpu/protocol.py`、`_spmd_parse.py`）** 通信，支持 Single（`PDFUSION`）、单机/跨机 PD 分离、跨机 Multi-Host SPMD、跨机 2-Stage PP 与 E/P/D TPU ViT 分离。

```mermaid
flowchart LR
    subgraph Client["Client & Frontend"]
        HTTP["OpenAI / HTTP Client"] --> FE["FastAPI Frontend (Py3.10)"]
    end

    subgraph HostPlane["Host Plane L2 (Py3.10 + C++17 + PyTorch CPU, Zero NumPy)"]
        FE --> ENG["NormalEngine / FIFOScheduler / KVCacheManager (FULL + LINEAR + OPAQUE_STATE)"]
        ENG --> PYW["PyWrappedModel + ExecOpsCpuStubs"]
        PYW --> PROXY["engine/proxy (tpu_proxy_model / async_forward / kv_sync / multimodal / vit_tpu_bridge)"]
        ENG -. "ExternalKvImportWorker (Async FIFO Import & Export + Ref Pin)" .-> PROXY
        PROXY --> MODELS["engine/models (base / registry / weights)"]
        ENG --> SPAWN["engine/runtime/spawn.py (local_rank=0)"]
        PROXY <--> CS["C++ CacheStore (TCP P2P, Native KV + LINEAR/OPAQUE_STATE)"]
    end

    subgraph Proto["Protocol & I/O Plane L0 (Pure Stdlib, Py3.10 / Py3.12)"]
        RPC["protocol.py + _spmd_parse.py (PROTOCOL_VERSION=2, 21 RPCs, MAX_CLIENT_WINDOW=4)"]
    end

    subgraph WorkerPlane["Worker Plane L1/L3 (Py3.12 + JAX / libtpu / Pallas)"]
        SRV["L1: worker/{server,server_helpers}.py & multi_node_spmd / spmd_async_proxy / multi_node_pipeline"]
        SRV --> RT["worker/runtime (distributed / async_chain / layer_compile / spmd_runner / pd_wire)"]
        RT --> WM["worker/models (8 families: kimi/ qwen35/ qwen38/ dsv41/ glm53/ + 3 flat)"]
        SRV --> VITW["worker/vit (Qwen4VitRunner / qwen4_vit_jax)"]
        WM --> MOD["worker/modules (base+sampling / attention / moe / hybrid / speculative+mtp_mixin)"]
        MOD --> KERN["worker/kernels (_whl_loader -> tokamax & tpu-inference + _pallas_gmm_common + nvfp4_moe)"]
        WM --> WT["worker/weights & worker/quant (ple_device+ple_mmap / peer_clone / fp8 / mxfp)"]
    end

    subgraph Peers["Multi-Node / Disaggregated Peers"]
        SPMD["SPMD Peer Workers (jax.distributed + SpmdCoordinatorRunner)"]
        PP1["PP Stage-1 Worker (HTTP/File Rendezvous, forward_stage)"]
        PD2["Remote P/D Peer (Native CacheStore TCP)"]
        VIT["Remote ViT Role (VIT_SEPARATION_ROLE -> mm_features)"]
    end

    PROXY <--> RPC
    RPC <--> SRV
    SPAWN -. "spawn & health/init" .-> SRV
    SRV <--> SPMD
    SRV <--> PP1
    CS <--> PD2
    VIT -. "mm_features / mrope_positions" .-> FE
```

### 1.2 四层依赖边界（L0 / L1 / L2 / L3）

| 层级 | 目录与核心文件 | 运行时 | 允许依赖与隔离约束 |
|---|---|---|---|
| **L0（纯标准库契约）** | `rtp_llm/tpu/protocol.py`<br>`rtp_llm/tpu/mamba_budget.py`<br>`rtp_llm/tpu/_oss_io.py`<br>`rtp_llm/tpu/_spmd_parse.py` | Py3.10 & Py3.12 | **仅 Python 标准库**（顶层及函数内均禁止任何第三方包、`rtp_llm.ops`、`engine/*` 或 `worker/*`）。`_spmd_parse.py` 统一承载 `parse_host_port`/`parse_peer_addrs`/`parse_local_device_ids`/`parse_bool_flag`；`_oss_io.py` 统一承载 OSS V1 签名、范围下载与缓存 GC。 |
| **L1（Worker 传输与进程壳）** | 强制 L1 门禁：`worker/server.py`、`worker/server_helpers.py`<br>零重依赖协调壳：`worker/{multi_node_spmd,spmd_async_proxy,multi_node_pipeline,multi_node_rendezvous,multi_port_server}.py`、`worker/runtime/distributed.py` | Py3.12（顶层可由 Py3.10 导入） | L1 顶层仅标准库 + L0（`protocol`/`_spmd_parse`）+ 同层轻量模块，**零顶层 `jax`/`torch`/`torchax`/`libtpu`/`numpy`**；`distributed.py`、`multi_node_spmd.py`、`spmd_async_proxy.py`、`multi_node_pipeline.py` 严禁顶层重依赖及静态导入 `worker/models/*`；零 Redis、零 `recurrent_wire`；严禁导入 `engine/*` 或 C++ 绑定。 |
| **L2（Host 引擎）** | `rtp_llm/tpu/__init__.py`、`engine/{config,runtime,proxy,models}/`（含 `engine/proxy/vit_tpu_bridge.py`）、`tests/engine/`、外部入口 `tools/tpu_device_env.sh` | Py3.10 + C++ + PyTorch CPU | 标准库、L0、Host `rtp_llm.{config,models,models_py,ops,utils}`、`torch`（CPU）。**零 `L2_L3_IMPORT_EXCEPTIONS`**（严禁导入任何 `worker/*`）；`engine/` 强制**零 `numpy`、`jax`、`jaxlib`、`torchax`、`libtpu`、`tokamax`、`tpu_inference`**。冒烟回归统一并入原生 `rtp_llm/test/smoke/`。 |
| **L3（Worker 执行与算子）** | `worker/{runtime,quant,weights,kernels,modules,models,vit}/`、`tests/worker/`、`tests/_lane_main.py` | Py3.12（控制面兼容 Py3.10 单测） | 与 CUDA `models_py/` 对称的扁平分层结构；**0 个 Py3.12 语法豁免文件**；严禁导入 `engine/*`、`rtp_llm.ops`、`rtp_llm.models`；子层严格隔离：**`worker/kernels/**`（含 `nvfp4_moe/`）与 `worker/vit/**` 严禁向上导入 `worker/models/*`**，`worker/vit/**` 顶层禁止 `jax`/`jaxlib`/`torch`/`torchax`/`libtpu`。 |

### 1.3 双运行时隔离与六种部署拓扑

- **双运行时隔离**：Host 锁定 Py3.10 + C++17 + `torch==2.11.0+cpu`（`arch_config/arch_select.bzl`），Worker 独立运行于 Py3.12（`deps/requirements_tpu.txt`：`jax==0.11.2`、`jaxlib==0.11.2`、`libtpu==0.0.48`、`torchax==0.0.13`、`torch==2.10.0+cpu`、`tokamax==0.0.18.dev20261116`、`tpu-inference==0.34.0`），彻底隔离 C++ ABI、PyTorch 版本与 `libtpu` 全局设备锁（`/tmp/libtpu_lockfile`）。
- **六种部署拓扑**：
  1. **Single（`PDFUSION`）**：单引擎 + 单 `WorkerServer`（SPMD 多核 mesh），本地 loopback TCP RPC，支持 Mixed P+D。
  2. **单机 PD**：独立 P/D 引擎 + `worker/multi_port_server.py` 单进程双端口按 `device_indices` 划片；通过 `worker/weights/peer_clone.py` 走 TPU ICI D2D 克隆权重，全部 KV 与混合线性/不透明状态统一走原生 C++ TCP CacheStore 传输。
  3. **跨机 PD（2-Node PD）**：独立 P/D 主机与 Worker；全量 KV、线性递推态（`CacheGroupType::LINEAR`）与不透明状态（`OPAQUE_STATE`，含 Qwen3.8 `indexer_rope_positions`）均通过原生 C++ TCP CacheStore 传输（零 `recurrent_export` / `RPS1`）。
  4. **跨机 Multi-Host SPMD**：Rank-0 引擎与 `SpmdCoordinatorRunner`（`worker/multi_node_spmd.py` + `worker/spmd_async_proxy.py`）通过 `engine/config/parallel_config.py` 传入 `jax_coordinator_address` 与 `spmd_peer_addrs`；Rank-0 延迟至 `SpmdCoordinatorRunner.init()` 并发执行 `ensure_jax_distributed_initialized()`（`worker/runtime/distributed.py`）与各 peer `init()` RPC，采用两阶段非阻塞 `probe_ready` + 锁步集体物化避免跨机死锁，失败时 `FIRST_EXCEPTION` 快速染毒。
  5. **跨机 2-Stage PP（PP2）**：Pod-0 运行 `PipelineCoordinatorRunner`（Stage 0 本地 + Stage 1 远程 `WorkerClient`），通过 HTTP PUT/GET 或原子文件 rendezvous（`worker/multi_node_rendezvous.py`，**零 Redis**）交换坐标，前向走 `forward_stage`，退出走 `gang_shutdown`。
  6. **E/P/D 多模态 TPU ViT 分离**：ViT（`--vit_separation 1 --model_type qwen4_vit`）经 `qwen4_exp_mixin.py` + `engine/proxy/vit_tpu_bridge.py` 驱动独立 `worker/vit/`（`Qwen4VitRunner`）在 TPU 上完成视觉编码，输出 `mm_features` 与 3D mRoPE 位置交由下游 LLM / Prefill-Decode（`--vit_separation 2`）执行。

---

## 2. TPU 接入 RTP-LLM 的六大标准接入点与 I/O 契约

### 2.1 C++ 引擎核心与设备无关化抽象

TPU 节点在 `!USING_CUDA && !USING_ROCM` 下编译，不侵入 CUDA/ROCm 路径：

- **设备抽象与 CPU Stub**：
  - `rtp_llm/cpp/utils/DeviceTensorUtils.h`：`kHasDeviceBackend`、`inline constexpr torch::DeviceType kPreferredDevice`、`preferredDeviceOptions` / `maybePinnedHostOptions`、`maybePinHost`、`tensorOnPreferredDevice`、`toPreferredInt32`、`toPreferredDevice`、`synchronizeTorchEvent(const torch::Event&)`。
  - `rtp_llm/models_py/bindings/core/ExecOpsCpuStubs.cc` & `ExecOpsPackedMask.{h,cc}`：提供确定性查询、同步/warmup 标志 stub、CPU 回退算子（`execNoBlockCopy`、`execSampleGreedy`/`FromProbs`/`RejectionSampling`、`execMappingDraft2Target`、`runtimeApplyPackedMaskLogits`），对 GPU 专有算子（`runtimeMaskLogits`、`execBatchCopy`、`execMultiMergeCopy`、`execSampleBeamSearch`）经 `failCpuOnly` fail-closed 抛异常。
- **能力探测、调度与多 Rank**：
  - `resolveModelSupportsMixedPrefillDecode(py_model)`（`PyWrappedModel.h`）：缺失返回 `false`，非 `py::bool_` 经 `RTP_LLM_CHECK_WITH_INFO` fail-fast。`FIFOScheduler` 仅在 `model_supports_mixed_prefill_decode && pdfusion_scheduler_mode == MIXED && role_type == PDFUSION && prefill_chunk_size <= 0` 时启用混合步。
  - `NormalEngine::validateStreamForScheduling`：fail-closed 拒绝非 GPU beam search、PP compact logprobs、非 PP 多 batch 投机采样与 DECODE 侧 `prefill_only`。
  - `start_backend_server.py`：无 CUDA 且 `world_size > 1 and supports_host_multi_rank(model_type)` 时走 `multi_rank_start`；`_get_local_world_size(py_env_configs)` 强制校验启动进程数一致。
- **对称异步 FIFO 外部 KV 导入/导出（P2P + 本地 Memory/Disk 分级缓存）与原生 `LINEAR`/`OPAQUE_STATE`**：
  - `ResourceContext::external_kv_import` 与对称 `external_kv_export`（`ResourceContext.h` / `NormalEngine.cc`）：共享同一 `NormalEngine::ExternalKvImportWorker` 单线程 FIFO 队列，在背景线程持 GIL 分别调用 `py_model.on_kv_cache_loaded(request_id, blocks_dict, timeout_ms)` 与 `py_model.on_kv_cache_export(request_id, blocks_dict, timeout_ms)`（CUDA 侧方法不存在，零开销）。
  - **本地 Memory+Disk 分级前缀缓存精确回灌与引用计数保护（`rtp_llm/cpp/engine_base/stream/StreamCacheResource.cc`）**：
    - **导出（写前落 Host 暂存）**：`tryReleaseKVBlock()` 在启用 `reuseCache()` 且 `enableMemoryCache() || enableDiskCache()` 时深拷贝 `BatchKVCacheResource`（`cloneBatchKVCacheResourceForExport()`），通过 `pinExternalKvBlocks()` 获取真实 `KVCacheManager::incrKVCacheRef` 引用计数，经异步 FIFO `external_kv_export` 将 TPU HBM 块读回 Host 暂存区；**仅在导出成功后**于无 GIL 状态执行 `cache_manager->insertIntoCache(...)`（失败则 fail-closed 放弃入缓存），杜绝零值/脏块污染。
    - **导入（`loadDescs()` 精确映射 + 防 UAF Pin + 防并发 P2P）**：`collectRestoredLocalTierBlocks(load_context, tree_cache)` 在 `finalizeAllocatorLoad()` 前直接解析 `load_context->loadDescs()`（筛选 `Tier::HOST`/`Tier::DISK -> Tier::DEVICE`，经 `BlockTreeCache::groupSets()` 准确映射 `prefill_cp_size > 1` 与非单调混合组并过滤 `-1`/`0` 哨兵），调用 `pinExternalKvBlocks()` 锁定物理块直至 `ExternalKvImportWorker` 完成（即使期间发生 `releaseResource()` 亦无 UAF）；`asyncLoadCache()` 在本地导入未完成前严格延后 P2P。
  - **统一页组管理（`CacheGroupType::LINEAR` + `OPAQUE_STATE`）**：全注意力页（`FULL`/`SWA`）、线性递推页（`LINEAR`）与 PLE/Indexer/Draft 不透明状态页（`OPAQUE_STATE`）均由 C++ `KVCacheManager` 统一分配并经 CacheStore 传输，`P2PConnectorAsyncReadContext::noTransfer()` 为真时短路跳过 P2P 导入。
- **`on_kv_cache_copy` 与 `ModelRequestError`**：
  - `PyWrappedModel::forward` 在 `kv_cache_update_mapping` 非空时先调 `on_kv_cache_copy(mapping, group_tags)`；仅匹配 `recoverable_forward_error_type`（`WorkerRequestError`）的 Python 异常转译为 `ModelRequestError`（其余为致命 `std::runtime_error`）。`NormalExecutor`、`MtpExecutor` 与 `PPExecutor`（`PPIntermediateTensors.request_error` 可选 `0xEE` 尾标记透传）仅失败当前请求而不崩溃引擎。

### 2.2 扁平模型注册、配置投影与启动握手

- **Backend Hooks（`engine/__init__.py`）**：挂接 `"server_args"`（`--tpu_worker_init_config` / `--tpu_engine_config`）、`"post_setup_args"`（Qwen3.5 `PDFUSION` 混合步默认与 `set_active_tpu_config`）与 `"lazy_models"`（注册 **18** 个 `model_type`、8 个模型家族及 host multi-rank）。
- **配置与并行投影（`engine/config/{tpu_config,engine_config,parallel_config}.py`）**：
  - 复用 L0 `_spmd_parse.py`；`resolve_tpu_parallel_config` + `validate_parallelism_topology` 校验 rank 边界、DECODE 禁 CP、PD 禁 `world_size==1 && tp_size>1`、合法 `world_size` 因式组合，并承载跨机 SPMD 坐标 `jax_coordinator_address` 与 `spmd_peer_addrs`。
  - `project_host_config_to_fragment`：按需投影并行度、CUDA Graph/JIT 桶（`prefill_token_buckets` **仅**来自 `generation_prefill_capture_token_buckets`）及默认 `async_max_in_flight=2`。
- **扁平模型门面与握手（`engine/models/{base,registry,weights}.py`、`engine/runtime/spawn.py`）**：
  - `engine/models/` 扁平化为 3 个核心文件：`base.py`（`TpuEngineFaceBase`、`TpuMtpDraftModelBase`，在 `PDFUSION` 启用本地 Memory/Disk 缓存时亦完整填充 `native_pd_tags`/`tag_map`）、`registry.py`（8 个模型家族声明式规格与门面类；`TpuQwen38Model` 开启 `supports_pd_prefix_cache=True` 允许单 rank `reuse_cache` + Memory/Disk 分级缓存）、`weights.py`（`TpuMinimalEngineWeightInfo` 仅在 Host 载入 `W.embedding`/`W.lm_head`）。
  - `engine/runtime/spawn.py`（`DEFAULT_RUNNER = "rtp_llm.tpu.worker.models.qwen3:Qwen3Runner"`）：仅 `local_rank == 0` 拉起 `python3.12 -m rtp_llm.tpu.worker.server`，清理 `_RETIRED_CHILD_ENV_KEYS`，通过 `fcntl.flock` 与 `health["pid"] == proc.pid` 确认归属后再允许退出清理 `/tmp/libtpu_lockfile`。
  - **三方几何校验**：强制 `seq_size_per_block == kernel_seq_size_per_block == worker.page_size`、`engine.test_block_num - 1 < worker.num_blocks` 以及模型特有层数/hidden/多池 `block_bytes` 校验。

### 2.3 Host Proxy ↔ TPU Worker RPC 协议、静态 `RunnerBase` 与零同步流水线

- **帧协议（`rtp_llm/tpu/protocol.py`，`PROTOCOL_VERSION = 2`）**：`[4B uint32 len][pickle(dict, protocol=4)]`，帧上限 `256 MiB`，权重块上限 `64 MiB`，`MAX_CLIENT_WINDOW = 4`；`TensorPayload = (bytes, dtype_str, shape)` 由 `DTYPE_ITEMSIZE` 强校验字节长度；支持线程安全 `_sock_lock`/`abort()`、响应 ID 失配锁内重建连接、`omit_outputs`、`probe_only` 及多模态/ViT 载荷键（`INPUT_MM_EXTRA_INPUT`、`INPUT_VIT_PIXELS`、`INPUT_VIT_GRID_THW`、`OUTPUT_VIT_FEATURES`、`OUTPUT_VIT_POSITIONS`）。
- **静态 `RunnerBase`（`TpuRunnerBase`）契约（`worker/server.py` + `worker/server_helpers.py`）**：统一声明全部静态能力标志（`supports_async_forward`、`supports_mixed_pd_step`、`supports_kv_wire`、`accepts_kv_tag`、`forwards_wait_for_completion`、`supports_mtp`、`has_fused_mtp`、`has_mtp_pair`、`has_mtp_round_dispatch`、`has_async_reset_hook`）与默认方法（`close`/`on_async_reset`/`kv_*`/`mtp_*`），`server_helpers.py` 经 `pkgutil.resolve_name` 加载 Runner，全链路消除 `_opt`/`callable`/`except AttributeError`/`inspect.signature` 动态探测。
- **21 个标准注册 RPC 方法**（全部 `BUILTIN_METHODS`，`OPTIONAL_METHODS = ()`，零 `prefix_*` / 零 `recurrent_*`；`WorkerServer` 持 `_dispatch_lock` 串行化，仅 **5** 个方法位于 `_LOCK_FREE_METHODS`）：

| 方法名 | 超时 (s) | 锁 | 输入 / 输出核心契约 |
|---|---|---|---|
| `health` | 10 | **免锁** | `{}` → `{"pid", "jax_version", "devices", "distributed_pending", "protocol_version": 2, "runner", "kv_pool"?}` |
| `init` / `state` | 300 / 10 | 持锁 | `{"config"}`（默认开启 `async_token_subst=True`；多机协调器在 `SpmdCoordinatorRunner.init()` 并发初始化分布式）/ `{}` → `{"runner", "state", ...}` |
| `load_weight_{meta,chunk,finish}` | 30/60/300 | 持锁 | 流式元数据、分片张量与完成确认（`{"status": "ok"}`） |
| `forward` / `forward_stage` | 600 | 持锁 | 仅允许 `prefill`（含 `Qwen4VitRunner` ViT 编码；`decode`/`mixed` 及带 `async_chain` 的 DSpARK 强拒 `REQUEST_REJECTED`）；`forward_stage` 透传 PP2 `stage_carry` |
| `forward_submit` / `forward_fetch` | 600 / 120 | 持锁 / **免锁** | 流水线异步提交（`client_window` ∈ `[1, 4]`，`skip_wire_hidden` 支持零 D2H 缓存句柄）与严格 FIFO 取回（支持 `probe_only=True` 无集体就绪探测） |
| `forward_reset` / `async_stats` | 30 / 10 | 持锁 / **免锁** | 丢弃待决并调用 `on_async_reset` / 只读队列、`in_flight_depth`、`host_sync_count`、`device_hidden_hits/misses` |
| `kv_read` / `kv_write` / `kv_copy` | 120 | 持锁 | 分块读写全量 TPU HBM 池（覆盖 `full`/`linear`/`ple_conv_state`/`ple_ngram_ctx`/`indexer_kv`/`indexer_state`/`indexer_rope_positions`/draft tags，显式 `tag`/`timeout` 含帧长预检与 `wait_for_completion=True` 同步屏障） |
| `mtp_propose` / `mtp_commit` / `mtp_commit_and_propose` | 120 | 持锁 | 编译期静态图投机草案生成、提交与单图融合 `commit+propose`（支持 `paired_hiddens_handle`/`seed_hiddens_handle` 设备句柄复用） |
| `mtp_round_submit` / `mtp_round_fetch` | 120 | 持锁 / **免锁** | 异步投机轮提交与免锁取回（`skip_wire_hiddens=True`、`defer_round_ids=True`、`seed_tokens_from_future_map`、`probe_only=True` 实现 0 主机同步连续发射） |
| `gang_shutdown` | 30 | **免锁** | 跨机 PP / SPMD 从节点受控退出（`{"shutting_down": True}`） |

- **零主机同步流水线异步链（`engine/proxy/async_forward.py`、`worker/runtime/{async_chain,async_spec_pipeline}.py`）**：
  - Host `AsyncForwardConsumer` 提供两段式 `submit_async` / `fetch_async` / `submit_and_collect_prev` / `drain`（`depth >= 2` 重叠）；Worker `async_chain.py`（静态 `DeviceFuture` 基类）+ `async_spec_pipeline.py` 提供 `DeviceSpecStateCache` + `AsyncSpecPipeline` + `probe_ready`，默认 `async_token_subst=True`，实现连续 Decode 与投机轮提交阶段 **0 次主机同步（`host_sync_count == 0`）**。
  - **错误分界**：仅入队前参数校验失败（`PreEnqueueError`）返回 `REQUEST_REJECTED` → `WorkerRequestError` → C++ `ModelRequestError`；入队后失败一律降级为 `EXECUTION_ERROR`（`WorkerRemoteError`）并毒化链直至 `forward_reset()`。

```mermaid
stateDiagram-v2
    [*] --> Healthy
    Healthy --> Healthy : PreEnqueueError -> REQUEST_REJECTED (No Mutation)
    Healthy --> Poisoned : PostEnqueueError / ChainExecutionError -> EXECUTION_ERROR
    Poisoned --> Poisoned : submit or fetch -> ChainPoisonedError
    Poisoned --> RecoveryGate : forward_reset() -> drop pending and clear handle cache
    RecoveryGate --> Healthy : runner.on_async_reset(dropped) succeeded
    RecoveryGate --> RebuildRequired : on_async_reset failed -> ChainRecoveryRequiredError
```

- **Proxy 传输与广播（`engine/proxy/{tpu_proxy_model,parallel,mixed_pd,multimodal}.py`）**：首次前向锁定传输模式；Prefill 门控启用 `last_token_only=True`；Host `TP > 1` 经 `Group.TP`（不可用时 fail-fast）广播状态码与张量；Mixed P+D 根据 `supports_mixed_pd_step` 走原生单图或 P-then-D 拆分并精确切片多模态载荷。

### 2.4 原生 PD KV 同步与本地 Memory+Disk 分级缓存回灌

原 `engine/pd/` 目录已解散，由单一薄模块 `engine/proxy/kv_sync.py` 对接原生 C++ `CacheStore`、`StreamCacheResource.cc` 与 Worker `worker/runtime/pd_wire.py`（`PdKvWireAdapter` / `GenericPdKvWireMixin` / `LayerReadyGroup` / 缓存的 `donate_argnums=(0,)` 原地写回散射核）：

- **零 `numpy` 编解码与缓存门禁**：`kv_sync.py` 使用 `torch` + `ctypes.string_at` 零 `numpy` 编解码 MHA/MLA 与 `base[@tp=r/s][@scale=bytes]`，校验 P/D Worker 地址互异与每 tag `block_bytes` 一致；分块上限 `pd_native_chunk_mib <= 128`（默认 16），并发流 `pd_native_streams <= 16`。`engine/proxy/parallel.py` 对 `PREFILL`/`DECODE`/`PDFUSION` 统一校验：仅在 `supports_pd_prefix_cache=True && tp_size == 1` 时放行本地 `reuse_cache`、`enable_memory_cache`、`enable_disk_cache`（`import_loaded` 与 `export_local_cache` 双向对称支持全部三种角色），**`enable_remote_cache` 始终 fail-closed 拒绝**。
- **全池统一传输（零 `RPS1` / 零 `recurrent_wire`）**：`full` / `swa_kv` / `global_kv_{1,2}`、线性递推态 `linear`（`CacheGroupType::LINEAR`）以及 `ple_conv_state` / `ple_ngram_ctx` / `indexer_kv` / `indexer_state` / **`indexer_rope_positions`**（`(2*c, 3)` `int32` 不透明载荷，`_MROPE_TAG_MAGIC = 0x4D525031`，与零值/旧版载荷兼容）/ `csa_state` / draft tags（`OPAQUE_STATE`）全部经原生 `kv_read` → C++ CacheStore TCP → `kv_write(..., wait_for_completion=True)` 同步，消除独立旁路协议。

```mermaid
sequenceDiagram
    participant PEng as Prefill / PDFusion Engine (Host)
    participant PWork as TPU Worker (HBM)
    participant CS as C++ CacheStore (TCP / Local Tier)
    participant DEng as Decode Engine (Host)
    participant DWork as Decode Worker (TPU)

    opt Local Memory/Disk Prefix Restore (loadDescs + Ref Pin)
        PEng->>PWork: kv_write(restored local-tier blocks, wait_for_completion=True)
        PWork-->>PEng: {written, completed: True}
    end
    PEng->>PWork: forward(MODE_PREFILL)
    PWork-->>PEng: hidden_states
    PEng->>PWork: kv_read(blocks, layers, tag) [FULL + LINEAR + OPAQUE_STATE + indexer_rope_positions]
    PWork-->>PEng: paged bytes -> Host kv_cache_base
    Note over PEng: Async FIFO export admits to Memory/Disk ONLY after kv_read succeeds
    PEng->>CS: cache_store_writer.write(inputs, layer_kv) / insertIntoCache()
    CS-->>DEng: TCP P2P -> Decode Host kv_cache_base
    alt noTransfer() == true
        Note over DEng: Short-circuit - skip P2P kv_write import
    else blocks_by_tag non-empty
        DEng->>DWork: kv_write(..., wait_for_completion=True)
        DWork-->>DEng: {written, bytes, completed: True} [LayerReadyGroup barrier]
    end
```

### 2.5 编译期投机采样（MTP / DSpARK）与多模态 TPU ViT 分离

- **前缀缓存与块边界检查点**：物理块复用、本地 Memory+Disk 淘汰/恢复与 `noTransfer` 短路统一由 Host C++ `KVCacheManager` 与 `StreamCacheResource.cc` 权威管理；Qwen3.8 在混合线性-全注意力块边界提供宿主检查点保护（`worker/models/qwen38/prefix_ckpt.py` `Qwen38PrefixCkptStore` / `run_boundary_split_forward`，并在 `kv_write` 时同步失效覆盖块），Worker 侧无独立 `prefix_*` RPC。
- **全编译静态图采样与投机（0 eager JAX 算子）**：
  - **`worker/modules/base/sampling.py`**：`compiled_greedy_sample_chunked`（`lax.fori_loop` 分块投影）、`compiled_sample_tokens`（温度/top-k/top-p/categorical + 显式 PRNG 传递）、`compiled_spec_verify_accept`（贪婪与随机拒绝采样）。
  - **MTP（`worker/modules/speculative/{mtp,mtp_mixin}.py` + `worker/models/qwen38/mtp_exec.py`）**：`MtpRunnerMixin` 拆出至 `mtp_mixin.py`，`compiled_mtp_fuse_hidden_embed`/`compiled_mtp_propose_steps`/`compiled_mtp_commit_and_propose` 单静态图带原地 KV `donate_argnums`；Qwen3.8 `Qwen38MtpFace` 支持 NVFP4 P5 投机（`--sp_quantization nvfp4 --gen_num_per_cycle 5`、`MTP_SEGMENT_JIT_CONFIG_KEY`）；Target 置 `capture_aux_hidden=True`，`reserve_step = gen_num_per_circle + 1`，移位写后满足 `draft_kv_len_new == target_seq_len_new - 1`。
  - **DSpARK（`worker/modules/speculative/dspark.py`）**：`DsparkJaxProposer` 每阶段编译单层静态图 + 可追踪非因果注意力 + 编译采样；Target verify 置 `is_target_verify=True`，`reserve_step = 3 * gen_num_per_circle`；PD 角色仅在 `pd_spec_draft=True` 时启用。
- **多模态 3D mRoPE 与独立 TPU ViT 分离**：
  - `engine/proxy/multimodal.py` + `worker/modules/base/multimodal.py`（共享 `rebase_mm_features_for_slices`/`scatter_mm_slices_np`）门控 `VIT_SEPARATION_ROLE (1)` 与 `VIT_SEPARATION_REMOTE (2)`，前向零 `numpy` 传输并在 Mixed P+D 拆分时精确切片。
  - **TPU ViT 桥接（`engine/proxy/vit_tpu_bridge.py` + `worker/vit/`）**：`rtp_llm/multimodal/multimodal_mixins/qwen4_exp_mixin.py` 通过 `try_create_vit_client()` 启用零-`numpy` `TpuVitRunnerClient`（`QWEN4_VIT_RUNNER_ALIAS = "qwen4_vit"`，按片固定与 `weakref.finalize` 生命周期管理），将像素块与 `grid_thw` 经 `INPUT_VIT_PIXELS`/`INPUT_VIT_GRID_THW` 发往独立 L3 `Qwen4VitRunner`（`worker/vit/qwen4_vit_{runner,jax,weights}.py`）在 TPU 上编译执行，返回 `OUTPUT_VIT_FEATURES`/`OUTPUT_VIT_POSITIONS` 支撑 3D 交错 mRoPE 与多模态嵌入散射。

### 2.6 Worker 分层架构、按层静态编译、零拷贝 KV 与算子库直引

全仓 `rtp_llm/tpu/` 单文件严格保持 `< 1,000 LOC`、零分号堆叠、零动态编程伪装与零死代码：

| 目录 | 规模 | 核心职责与关键模块 |
|---|---|---|
| `worker/runtime/` + 顶层壳 | 14 + 8 文件 | L1 `worker/{server,server_helpers}.py`（静态 `RunnerBase` + `_RUNNER_ALIAS_MAP`）、顶层 **`multi_node_spmd.py`** + **`spmd_async_proxy.py`** + `runtime/distributed.py`（跨机 SPMD 并发初始化与无死锁两阶段取回）、**`layer_compile.py`**（`CompiledLayerExecutor`，可执行体数恒为 `O(unique_sigs)`）、`spmd_runner.py`、`async_chain.py` + `async_spec_pipeline.py`、`pd_wire.py`（缓存 `donate_argnums=(0,)` 原地写回）、`bf16_wire.py`、`compile_cache.py`、`aot_compile.py`、`spmd_mesh.py`（`place_replicated`）、`batch_meta.py`、`kv_pools.py`、`runner_base.py` |
| `worker/vit/` | 4 文件 | 独立 TPU JAX 视觉编码器：`qwen4_vit_runner.py`（`Qwen4VitRunner`）、`qwen4_vit_jax.py`、`qwen4_vit_weights.py`（顶层零 `jax`/`torch`/`libtpu`，禁止导入 `worker/models/*`） |
| `worker/quant/` | 5 文件 | `fp8.py`、`mxfp.py`、`kv_fp8.py`、`tuned_v7.py` |
| `worker/weights/` | 9 文件 | `safetensors_io.py`、`remote_cache.py`、`spec_bind.py`、`quant_bind.py`（统一 `stack_expert_layer_nvfp4`/`stack_expert_layer_fp8`）、`pp_stage_slice.py`、`peer_clone.py`（单机 PD ICI D2D 克隆）、`ple_device.py` + **`ple_mmap.py`**（CPU mmap/slab 拆分；支持 `ple_placement`: `cpu`/`tpu`/`auto` 与 BF16 `ple_dtype`） |
| `worker/modules/` | 21 文件 | `base/{norms,rope,linear,multimodal,ple,sampling}`、`attention/{gqa_rpa,mla_dsa,gdn_kda}`（`gqa_rpa.py` 共享 `splash_gqa_block_sparse_chunked`）、`moe/{router,ep_moe}`、`hybrid/hyper_conn.py`、`speculative/{mtp,mtp_mixin,dspark}`。**硬性不变量**：(1) `rms_norm` 必须用 `lax.rsqrt`；(2) RoPE/3D mRoPE 统一经 `rope.py` 精确除法 `positions / timescale`；(3) **严格原地零拷贝 KV**：每组可执行体携带 `donate_argnums` + XLA `input_output_alias` + `.at[flat_slot].set(..., mode="drop")` |
| `worker/models/` | 8 家族（47 文件） | 全静态清晰拆包且每文件 `< 1,000L`：单文件 `qwen3.py`、`dsv32.py`、`glm5.py`，以及 5 个模型包：**`kimi/`**（7f：`config`/`weights`/`ops`/`exec_spmd`/`mtp`/`runner`）、**`qwen35/`**（9f：`config`/`weights`/`pools`/`batching`/`exec_prefill`/`exec_decode`/`state_mtp`/`runner`）、**`qwen38/`**（15f：`config`/`batch_types`/`weight_patterns`/`weights_pools`/`pools_store`/`qsa_ops`/`prefill_spmd`/`rs_layout`/`decode_rs`/`rs_rollback`/`prefix_ckpt`/`mtp_exec`/`pd_kv_wire`/`runner`，原 `exec_core.py` 已退役）、`dsv41/`（6f）、`glm53/`（6f） |
| `worker/kernels/` | 51 文件 | `_whl_loader.py` 零 `vllm` 引导直引 `tokamax==0.0.18.dev20261116` 与 `tpu-inference==0.34.0`；共享 Pallas GMM 构建器 **`gmm/_pallas_gmm_common.py`** 统一驱动 **`nvfp4_moe/`**（4f：ModelOpt `NVFP4_GROUP_SIZE=16` 双层缩放、`pallas_nvfp4_g16_gmm`/`ep_nvfp4_moe_{prefill,decode}`）与 `mxfp_moe/`（OCP MXFP4×MXFP8）；其余保留核为 `kda/mega/`、`moe_decode/lowtok_*`、`glm53/mla/sparse/` 与 `glm53/deepseek_v4/streamindex_topk/`（严禁向上导入 `worker/models/*`） |

---

## 3. 新模型接入指南与测试金字塔

### 3.1 最小接入闭环

1. **Host Engine（L2，Py3.10，零 `jax`/零 `numpy`）**：
   - 在 `engine/models/registry.py`（继承 `engine/models/base.py` 的 `TpuEngineFaceBase` / `TpuMtpDraftModelBase`）添加模型规格与几何握手校验；
   - 在 `engine/__init__.py` 与 `engine/runtime/spawn.py`（`MODEL_TYPE_TO_RUNNER`）登记。
2. **TPU Worker（L3，Py3.12）**：
   - 在 `worker/models/<family>/` 实现单一生产路径 Runner（继承静态 `RunnerBase` / `TpuSpmdRunner`，声明静态能力标志，接入 `layer_compile.CompiledLayerExecutor`、`donate_argnums` 原地 KV 与 `sampling.py` 编译采样，通过 `pd_wire` 暴露原生 `kv_read`/`kv_write`/`kv_layers`）；
   - 在 `worker/server_helpers.py`（`_RUNNER_ALIAS_MAP`）登记短别名（如 `spmd`、`qwen4_vit` 及各模型别名）。
3. **测试与原生冒烟**：
   - Engine 契约补 `tests/engine/`；Worker 单测补 `tests/worker/` 并**必须**在 `tests/worker/catalog.py` 登记（`test_catalog.py` 强制 1:1 双射；辅助模块禁以 `test_` 开头）。
   - E2E 冒烟统一走原生框架 `rtp_llm/test/smoke/{suites_tpu.bzl,tpu_support.py}` 的标准 `smoke_test()` 宏（复用 `MagaServerManager`、`PortManager`、`ServiceRoute`、`build_epd_service_route_json`、`build_vit_server_cmd` 与 `//tools:tpu_device_env` + L0 `_oss_io.py`），golden JSON 置于 `rtp_llm/test/smoke/data/model/<family>/`。

### 3.2 测试金字塔

- **`//rtp_llm/tpu/tests:tpu_ut_suite`（6 目标）**：
  - Host/冒烟辅助与 CPU-JAX SPMD：`//rtp_llm/test/smoke:tpu_support_test`、`//rtp_llm/tpu/tests/engine:engine_cpu_test`（`0 env_skipped`）、`//rtp_llm/tpu/tests/worker:worker_cpu_test`（16 shards，8-dev CPU-JAX，覆盖 NVFP4 MoE、TPU ViT、Multi-Host SPMD、1M YaRN QSA、BF16 PLE、MTP P5 NVFP4 与 Memory+Disk 本地 KV 导入导出）；
  - 真实 TPU 设备单测（统一由 `tests/worker/lane_main.py` 驱动）：`//rtp_llm/tpu/tests/worker:worker_device_remote_test`（2 shards）、`worker_fp8_kv_pool_remote_test`、`worker_mxfp_moe_remote_test`。
- **`//rtp_llm/test/smoke:tpu_e2e_smoke_suite`（3 个 CI 门禁目标）** 与 **`//rtp_llm/test/smoke:smoke_tpu`（4 目标）**：
  - 门禁集合：`qwen35_35b_vit_sep_e2e_remote_test`、`qwen35_35b_pd_e2e_remote_test`、`qwen38_pd_trio_e2e_remote_test`；
  - `smoke_tpu` 扩展包含 `qwen38_epd_trio`（E/P/D 三角色：`qwen4_vit` + `PREFILL` + `DECODE`，专用多模态图文查询 `rtp_llm/test/smoke/data/model/qwen_4_exp_tpu/cpep_dpep_epd.json`，`--reuse_cache 1 --sp_quantization fp8 --gen_num_per_cycle 5`）。
- **C++ 接入点单测**：改动 `rtp_llm/cpp/` 或 `ExecOps*` 时同步运行 `stream_cache_resource_test`（含 8 项 `*ExternalKvImport*` 用例覆盖 `loadDescs()`、refcount pin、P2P 延后与异步 `external_kv_export`）、`engine_test`、`pywrapped_model_mixed_pd_test`、`mtp_executor_test`、`pp_{serialization,executor}_test`、`packed_mask_logits_cpu_{stubs,fallback}_test`、`generic_sampler_batch_fallback_test` 与 `start_server_failure_test`。

---

## 4. 开发原则与 PR Review Checklist

### 4.1 核心工程纪律

- **真正静态确定性 Python（AST 永久门禁）**：全仓 `rtp_llm/tpu/**/*.py` 禁止 `isinstance`/`issubclass`/`hasattr`/`getattr`/`setattr`/`delattr`/`vars`/`callable`/`eval`/`exec`/`global`/`.__dict__`/`.__setattr__`/`def _opt`/`_opt(...)`/`except AttributeError:`，禁止多语句分号 `;`，单文件严格 `< 1,000` 行；使用静态 `RunnerBase`/基类默认属性与方法、冻结 `@dataclass` 或受控 L0 边界解析；全部文件须通过 Py3.10 与 Py3.12 `py_compile -W error::SyntaxWarning`。
- **严格平面与子层隔离**：保持 L0（含 `_spmd_parse.py`）纯 stdlib、L1（`server.py`/`server_helpers.py`）与 SPMD/PP 壳顶层零重依赖、**零 `L2_L3_IMPORT_EXCEPTIONS`**、`engine/` 零 `numpy`/`jax`/`libtpu`/`torchax`/`tokamax`/`tpu_inference`、`worker/kernels/**` 与 `worker/vit/**` 严禁导入 `worker/models/*`、零 `engine/pd/`、零 `recurrent_wire`/`RPS1`、零 Redis、零源码 vendoring；严禁绕过 `_whl_loader.py` 直接 `import tpu_inference`。
- **按层编译、零拷贝 KV 与零主机同步**：主干与投机层走 `layer_compile.py` 按层/混合周期多发射（可执行体数 `O(unique_sigs)`）；KV 写入强制 `donate_argnums` + XLA `input_output_alias` + `mode="drop"` 原地更新；热路径采样与投机 0 eager JAX 算子；流水线异步 Decode/投机保持 `depth >= 2` 与提交期 0 次主机同步。
- **Fail-Closed、配置单源与测试纪律**：入队前校验走 `WorkerRequestError`（→ `ModelRequestError`），执行期/D 侧写入失败毒化链或 bridge；`enable_remote_cache` 严格 fail-closed；禁止新增裸 `os.environ.get`；`tests/_lane_main.py` 仅允许 `"ENV-SKIP: "` 跳过，伪 `sys.modules` 须完整恢复；任何 Smoke 失败先定位根因再决定是否更新 golden。

### 4.2 PR Review Checklist

| 维度 | 核查项 | Pass 标准 |
|---|---|---|
| **架构与分层** | 四层与子层隔离 | L0（含 `_spmd_parse.py`）纯 stdlib；L1（`server.py`/`server_helpers.py`）与 SPMD/PP 壳顶层零重依赖；**零 `L2_L3_IMPORT_EXCEPTIONS`**；`engine/`（含 `vit_tpu_bridge.py`）零 `numpy`/JAX/TPU 库；`worker/kernels/**`（含 `nvfp4_moe/`）与 `worker/vit/**` 零 `worker/models/*` 导入；无 `engine/pd/` / `recurrent_wire` / Redis |
| **编译与零拷贝** | 多发射、原地 KV 与零同步 | `CompiledLayerExecutor` 可执行体数 `O(unique_sigs)`；KV/Draft 缓冲与 `pd_wire.py` 写回通过 `donate_argnums` + XLA `input_output_alias` + `mode="drop"` 原地更新；采样/MTP/DSpARK 0 eager JAX；`depth >= 2` 异步提交 0 主机同步 |
| **契约与数值** | 协议、静态基类与数值不变量 | 21 个 RPC（含 ViT/MM 载荷键与 `probe_only`）与 `protocol.py` 同步；静态 `RunnerBase` 能力标志完备；`rms_norm` 用 `lax.rsqrt`、RoPE/3D mRoPE 用 `positions / timescale`；NVFP4 与 MXFP 共享 `gmm/_pallas_gmm_common.py` |
| **PD、本地缓存与算子** | 原生 CacheStore、对称异步导入导出与零 Vendoring | `FULL`/`LINEAR`/`OPAQUE_STATE`（含 `indexer_rope_positions`）经 `kv_sync.py` + 原生 C++ CacheStore 统一同步；本地 Memory+Disk 经 `StreamCacheResource.cc` `loadDescs()` + `pinExternalKvBlocks()` + 异步 FIFO `external_kv_import`/`external_kv_export` 闭环，`enable_remote_cache` 保持 fail-closed；算子经 `_whl_loader` 直引 `tokamax`/`tpu-inference` |
| **静态风格与测试** | AST 永久门禁、原生冒烟与 Hygiene | **0** 禁用动态调用/属性/`_opt`/`except AttributeError`/`global`/分号，每文件 `< 1,000L`；`catalog.py` 1:1 双射；`tpu_ut_suite` 6/6（`engine_cpu_test` 0 `env_skipped`）+ `tpu_e2e_smoke_suite` 3/3 绿；零内部路径/主机名/桶名/凭据 |
