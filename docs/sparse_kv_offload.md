# Sparse KV Offload 使用与设计指南

在已跑通的 CUDA P/D 服务上，为 D 侧增加 pinned Host KV 容量。首次启用直接看[第 2 节：部署与配置](#2-部署与配置)和[第 3 节：回归验证与验收口径](#3-回归验证与验收口径)；架构原理见[第 4 节](#4-架构与核心实现)，新模型接入见[第 5 节](#5-新模型接入指南)。

Sparse KV offload 的核心分工是：**cache group 描述 KV 怎么存，模型决定本步读写哪些 KV，offload runtime 负责把选中行准备到 GPU。**

请求继续使用原 block table 和 block ID。一个 offload group 的正式 KV 可以同时位于 HBM 和 pinned Host；GPU 热缓存只保存最近被稀疏 attention 访问到的 Host 行，不参与请求 block 分配或 P/D 传输。

---

## 1. 概述与适用范围

- 只对 decode 阶段稀疏访问的正式 KV 做 offload；prefill、prefix reuse 和 decode reuse 保持原路径。
- `indexer_kv`、HCA、SWA 和 compressor state 不由本机制迁移，保持各自原有的存放配置和读写路径。
- 不引入第二套对外 KV 地址。Host 行在 attention 前被映射到热缓存槽，原 sparse attention kernel 继续消费 GPU tensor。
- 当前接入 GLM/DSA sparse MLA 和 DeepSeek V4 FP8 CSA。MHA 尚未实现 `entryLayout()` 存储布局与模型 attention 适配。

**关键约束与边界：**

- **Decode prefix reuse**：生产 decode 使用 `--reuse_cache 0`（关闭 decode prefix reuse）；P 侧仍可单独启用 prefill prefix reuse。
- **Prefill / Speculative 边界**：开启 offload 的 D 侧不支持普通 context prefill，也不支持 `multi_task_prompt`；配置和运行时会提前拒绝这些路径。Target verify 和 MTP draft extend 使用独立的轮次标志，仍可运行；异步 prepare 在 hidden states 尚未生成时也使用同一标志。
- **单序列限制**：真实请求只支持单序列：`num_return_sequences=1`、`num_beams=1`，且 `variable_num_beams` 为空。多返回序列和 beam search 会在调度、D 侧 KV 分配前返回请求级 `INVALID_PARAMS`（D 侧 RPC 为 `INVALID_ARGUMENT`），不会占用热缓存或进入 attention。内部 batch warmup 不受此限制影响。
- **默认 Warmup**：支持默认的 `--warm_up 1`。预热使用最小的真实 tiered cache（2 个 HBM block 和 1 个 Host block），selection 上限和写入 staging 仍按部署配置分配，并执行 offload attention 路径。预热完成后释放临时 cache、plan 和 staging，再根据峰值显存建立生产 cache、重新绑定并捕获 graph。临时 KV backing 不计入运行期峰值；由容量公式单独预留的 offload buffer 也从测量值中扣除，避免重复计费。
- **P 侧 Warmup**：P 侧不启用 offload；P 侧 sparse MLA prefill warmup 使用最小的普通 GPU KV cache，使 indexer 和 sparse attention 都参与预热，预热完成后解除临时绑定再创建生产 cache。

---

## 2. 部署与配置

首次部署按以下顺序操作，先用默认的 **`rr`** 驱逐策略，保留 **`warm_up=1`**：

1. 先关闭 offload，确认相同模型、量化和并行配置的 P/D 服务能正常返回结果。
2. 按[第 2.1 节](#21-开启位置与-cache-group-选择)确认模型和 cache group 已适配。
3. 只修改 D 侧配置：开启 offload、设置正的 Host 预算、关闭 decode reuse 和 prefix connectors；配置示例见[第 2.3 节](#23-d-侧配置示例与预算估算)。
4. 重启 D 服务，等待默认 warmup 和生产 cache 初始化完成，核对实际 tag、HBM/Host 容量及策略。
5. 向 P/D 的 P 侧入口发请求，按[第 2.5 节](#25-启动后确认)检查返回结果，再做同配置精度和性能对照。

本节是在现有 P/D 部署上启用该功能，不替代模型安装、P/D 服务发现或机器配置。P/D 的背景和配置入口见 [PD Disaggregation](backend/pd_disaggregation.ipynb)。

### 2.1 开启位置与 cache group 选择

这是**引擎级启动配置**，只在 P/D 分离的 D 侧开启；同一 D 引擎上的请求使用相同配置，没有 request-level offload 或 policy 开关。修改这些参数后需要重启 D 服务。

- P 侧保持 `--enable_sparse_kv_offload 0`；D 侧设为 `1`，并使用 `--role_type DECODE`。普通 prompt 先在 P 侧 prefill，不要直接向 D 提交普通 context 请求。
- 使用 CUDA；D 侧要求 `PP=1`，不执行 CP attention（V4 的 TP1 decoder 可以从 CP prefill workers 导入 KV，这不代表 D 侧开启了 CP attention）。
- Speculative 路径支持 GLM-5 + GLM MTP、V4 + DSpark；P/D 两端保持一致的模型和 speculative 配置。不开 speculative 也可使用 offload。
- D 侧关闭 decode prefix reuse 和 memory/disk/remote prefix connectors；只支持单序列请求，不支持 beam search 或 `multi_task_prompt`。

**cache group 选择**：当前由模型适配代码声明，没有任意填写 group 列表的 CLI 或请求参数；`hot_rows` 与 `rr|lru` 都不会改变选中的 group。

| 模型路径 | 开启后 offload 的 group | 不进入 sparse offload 的 group | 选择依据 |
|---|---|---|---|
| GLM/DSA sparse MLA | `default`：attention 的压缩 KV | `indexer_kv` | 正式 KV 随上下文增长，attention 每步按 top-K 选择；indexer KV 保持原路径 |
| DeepSeek V4 FP8 | `csa_kv`：4 倍压缩的 CSA KV，原生 584 B/entry | `indexer_kv`、`hca_kv`、`swa_kv`、`indexer_state`、`csa_state`、`hca_state` | CSA 按 top-K 访问；HCA 对其压缩历史做 dense 访问，SWA 和 compressor state 是有界窗口或状态池 |
| 普通 MHA 或其他未适配模型 | 尚未支持完整模型接入 | 保持原路径 | 需先完成[第 5 节](#5-新模型接入指南)的适配 |

部署已有模型时无需修改 descriptor。GLM/DSA 应在日志看到 `tag=default`，V4 FP8 应看到 `tag=csa_kv`。新增 group 时必须同步适配 descriptor 声明、selection 翻译、KV 写入和 attention 读取，不能仅改为 `memory_placement=HOST`。

### 2.2 参数与默认值

| 参数 | 环境变量 | 默认值 | 用法 |
|---|---|---|---|
| `--enable_sparse_kv_offload` | `ENABLE_SPARSE_KV_OFFLOAD` | `0` | D 侧设为 `1` 开启 |
| `--sparse_kv_offload_host_mb_per_rank` | `SPARSE_KV_OFFLOAD_HOST_MB_PER_RANK` | `0` | 每 rank 的 Host cache 预算（MiB）；要使用 Host backing 需显式设置正预算 |
| `--sparse_kv_offload_hot_rows` | `SPARSE_KV_OFFLOAD_HOT_ROWS` | `2048` | 每请求、每 query 的热行数，必须不小于模型 `indexer_topk`；不改变模型 top-K |
| `--sparse_kv_offload_policy` | `SPARSE_KV_OFFLOAD_POLICY` | `rr` | 请求内驱逐策略，可选 `rr` 或 `lru` |

显式 CLI 参数优先于环境变量。`sparse_kv_offload_host_mb_per_rank=0` 表示零 Host 预算，不会自动选择 Host 容量；offload 是否开启由 `enable_sparse_kv_offload` 决定。

### 2.3 D 侧配置示例与预算估算

以下示例使用并发 32、Host 预算 **52 GiB/rank**（示例值，非通用默认值；同一主机启动 4 个 rank 时合计 208 GiB，还需留出模型加载与其他进程内存）：

**方式一：CLI**（保留现有 D 侧模型、并行和路由参数，加入或替换以下参数）：

```text
--role_type DECODE
--concurrency_limit 32
--enable_sparse_kv_offload 1
--sparse_kv_offload_host_mb_per_rank 53248
--sparse_kv_offload_hot_rows 2048
--sparse_kv_offload_policy rr
--kv_cache_mem_mb 0
--reuse_cache 0
--enable_memory_cache 0
--enable_disk_cache 0
--enable_remote_cache 0
```

**方式二：环境变量**（仅用于 D 侧专用启动环境；显式 CLI 参数优先，命令中已有同名参数时需同步修改）：

```bash
export ROLE_TYPE=DECODE
export CONCURRENCY_LIMIT=32
export ENABLE_SPARSE_KV_OFFLOAD=1
export SPARSE_KV_OFFLOAD_HOST_MB_PER_RANK=53248
export SPARSE_KV_OFFLOAD_HOT_ROWS=2048
export SPARSE_KV_OFFLOAD_POLICY=rr
export KV_CACHE_MEM_MB=0
export REUSE_CACHE=0
export ENABLE_MEMORY_CACHE=0
export ENABLE_DISK_CACHE=0
export ENABLE_REMOTE_CACHE=0
```

**预算与部署注意事项：**

- **GPU 预算**：`--kv_cache_mem_mb` 是每 rank 的 GPU cache 总预算，包含正式 HBM KV、热缓存及相关管理开销与其他 GPU cache pool。设为 `0` 时按可用显存和 warmup/runtime 预留自动估算，**不是关闭 GPU KV cache**。
- **Host 预算与 NUMA**：`--sparse_kv_offload_host_mb_per_rank` 包含 offload backing 和其他放在 Host 上的 cache pool。启用 sparse offload 时，`KV_CACHE_POOL_BLOCK_WEIGHTS` 中的权重需为 `1`。多路 CPU 机器上建议按各 Decode rank 对应 GPU 的本地 PCIe NUMA 节点做 `numactl --cpunodebind/--membind` 绑定，避免锁页 Host KV 落在远端 NUMA 导致跨 Socket PCIe UVA 带宽下降。
- **热行显存估算**（完整显存还需计入层数、每行字节数、draft、metadata、scratch 和页对齐）：

```text
每请求热行配额 = hot_rows × max(1, gen_num_per_cycle + 1)
总热行上限     = concurrency_limit × 每请求热行配额
```

  例如并发 32、每轮 draft 3 token、`hot_rows=2048`，每个物理 KV storage 的热行上限为 `32 × 4 × 2048 = 262144`。V4 Flash（top-K=512）显存受限时可显式配置 `--sparse_kv_offload_hot_rows 512`（以并发 192、gamma=3、21 个 CSA 层为例，热缓存 plane 较 2048 可省约 `13.47 GiB/rank`，不含 draft 与 scratch）；GLM/DSA（top-K=2048）不能降到 512。
- **MegaMoE 分层搬运开关**：`GenericMoeModel` 使用整卡协同 `MegaMoE`（`mega_moe` / `mega_moe_se`）时默认自动启用 `paced_fetch`（16-CTA High-MLP + 分层延迟 `prefetch` + MoE 前 `quiesce`）；调试或压测对照时可通过环境变量 `RTP_LLM_SPARSE_KV_OFFLOAD_PACED_FETCH=0/1` 显式覆盖。
- **测试参数与 BatchDecodeScheduler**：`RTP_LLM_SPARSE_KV_OFFLOAD_TEST_HBM_BLOCKS` 和 `--test_block_num` 仅用于测试定容，生产保留默认 `0`。启用 `--use_batch_decode_scheduler` 时，`--batch_decode_scheduler_batch_size` 必须在 `1..concurrency_limit` 范围内（启动与运行时 `UpdateSchedulerInfo` 均会校验，超限返回 `INVALID_ARGUMENT`）。

### 2.4 驱逐策略切换

| 选择 | D 侧参数 | 含义 |
|---|---|---|
| 默认 | `--sparse_kv_offload_policy rr` | 请求分区内环形驱逐（RR） |
| 试用 LRU | `--sparse_kv_offload_policy lru` | 请求分区内按最近访问轮次驱逐（LRU）；有额外维护成本，需实测 TPOT |

RR/LRU 均按请求配额驱逐，并保留本轮 backing-row 全局 IO 去重，不需要另开去重开关。

### 2.5 启动后确认

**1. 核对初始化日志：**

```bash
grep -E 'sparse KV offload tag=|offload backing pool=|sparse KV offload bytes:' decode.log
```

- 确认 D 侧 `enable_sparse_kv_offload=1`、`sparse_kv_offload_policy` 与预期一致，P 侧为 `0`。
- 在**生产 cache 初始化**日志中确认 tag 正确（GLM/DSA 为 `default`，V4 FP8 为 `csa_kv`），且 `sparse KV offload tag=` 中 `P>0`（`H` 为正式 HBM block 数，`P` 为 Host block 数；不要把 warmup 临时池的 `H=2, P=1` 当作生产容量）。
- 查看 `offload backing pool=` 和 `sparse KV offload bytes:`，确认 GPU/Host 预算满足 target、draft 及其他 cache pool 需求。

**2. 发送 P/D 冒烟请求（发往 P 侧入口，不要直接发给 D 侧）：**

```bash
PREFILL_URL="http://127.0.0.1:8090"
curl --fail-with-body --silent --show-error "${PREFILL_URL}/" \
  -H 'Content-Type: application/json' \
  --data-binary '{
    "prompt": "请用一句话解释什么是 KV cache。",
    "generate_config": {
      "max_new_tokens": 64,
      "top_k": 1,
      "num_return_sequences": 1,
      "num_beams": 1,
      "reuse_cache": false,
      "can_use_pd_separation": true,
      "return_output_ids": true,
      "aux_info": true
    }
  }'
```

非流式响应应正常结束、无 `error_code`、`aux_info.pd_sep` 为 `true`。短请求只验证 P/D 链路；验收真实 Host fetch 需使用长上下文/高并发负载或运行第 3 节 smoke。

### 2.6 常见问题与关闭方式

| 现象 | 检查与处理 |
|---|---|
| 开启后没有 Host backing | 查看生产池的 `P`，确认 `sparse_kv_offload_host_mb_per_rank>0`、未被 CLI 覆盖、模型 group 已适配；warmup 的临时 Host block 不代表生产容量 |
| 想指定其他 cache group | 当前无 group 列表参数。先查第 2.1 节的模型映射；新增 tag 必须完成第 5 节的读写适配 |
| 容量求解失败或 OOM | 分别核算每 rank 的 GPU/Host 预算、target/draft、固定池和热行上限；多 rank Host 预算在主机上求和。降低 `hot_rows` 时须满足 `hot_rows >= indexer_topk` |
| 请求报普通 context prefill 不支持 | 从 P 侧入口提交 prompt，检查 D 侧角色和路由；target verify / draft extend 需要正确的轮次标志 |
| 模型不支持 offload 或报 declaration/storage mismatch | 检查模型适配、选中 tag 是否一致、warmup 切换生产池后是否重新绑定；见第 5 节 |
| CUDA Graph 初始化失败 | 先用相同模型、量化、页大小和 MoE 后端验证无 offload 配置；attention 和 MoE 后端都必须支持 graph |
| LRU 的 cache miss 降低，TPOT 却上升 | 比较策略维护耗时、Host fetch 与计算重叠及最终等待时间；cache miss 降低不保证关键路径缩短，保留默认 RR 作为对照 |

**关闭方式**：在 D 侧启动命令显式设置 `--enable_sparse_kv_offload 0` 并重启（仅清环境变量不会覆盖已有 CLI 参数），同时将并发和长度容量配置回调至无 offload 预算可容纳的范围。

---

## 3. 回归验证与验收口径

### 3.1 回归测试入口

**C++ 与 Python 单元回归**（覆盖 SWA reserve 单位、容量求解、pickle 兼容、storage/version、coordinator、Host fetch/write、graph replay、compressor 写回和多 token verify）：

```bash
bazel test --config=cuda13 \
  //rtp_llm/cpp/cache/test:hybrid_pool_kv_cache_allocator_test \
  //rtp_llm/cpp/cache/test:tiered_cache_config_test \
  //rtp_llm/config/test:kv_cache_config_pickle_test \
  //rtp_llm/config/test:server_config_setup_test \
  //rtp_llm/cpp/cache/block_tree_cache/test:device_swa_cache_manager_test

bazel test --config=cuda13 \
  //rtp_llm/models_py/modules/offload/test:dsv4_offload_gpu_test \
  //rtp_llm/models_py/modules/offload/test:dsv4_offload_mega_gpu_test_x86 \
  //rtp_llm/models_py/modules/offload/test:sparse_kv_offload_gpu_test
```

全部核心单测也可通过聚合套件 `//rtp_llm/models_py/modules/offload/test:sparse_kv_offload_unit_tests` 一键运行。

**真实模型 P/D Smoke**（使用默认 warmup，覆盖 offload 开关、eager/CUDA graph、长输入与 block 复用，启动日志校验 warmup 峰值记录）：

```bash
# 基础 P/D smoke（GLM-5 FP8/BF16 四层 + DeepSeek V3.2 四层）与 GLM MTP smoke
bazel test --config=cuda13 \
  //rtp_llm/test/smoke:sparse_kv_offload_model_test \
  //rtp_llm/test/smoke:glm5_mtp_offload_model_test

# GLM-5.3 IndexShare P/D smoke
bazel test --config=cuda13 \
  //rtp_llm/test/smoke:glm53_sparse_kv_offload_model_test

# GLM / DeepSeek V3.2 精度 smoke（greedy token 序列 + 全词表 logits rtol=atol=1e-5）
bazel test --config=cuda13 \
  //rtp_llm/test/smoke:sparse_kv_offload_accuracy_model_test

# DeepSeek V4 全模型 DSpark P/D 精度 smoke（需本地 checkpoint，开启 CP overlap）
bazel test --config=cuda13 \
  --test_env=RTP_DSV4_TEST_CHECKPOINT=/local/models/DeepSeek-V4-Flash-0731 \
  //rtp_llm/test/smoke:dsv4_sparse_kv_offload_accuracy_model_test
```

MTP smoke 默认以 `GLM-5-FP8-4layer` 作 target、`GLM-5-BF16-4layer` 中的真实 NextN 权重作 draft，按 `FP8_PER_BLOCK` 量化 draft 以复用单卡 graph 的 FP8 MoE backend；可通过 `RTP_GLM_MTP_CHECKPOINT` 和 `RTP_GLM_MTP_DRAFT_CHECKPOINT` 指定本地路径。

### 3.2 精度口径与已知边界

- **同配置对照**：精度比较保持相同的模型、MTP、batch 和采样配置；先校验无 offload 基线自身可重复，避免将基线波动误判为 offload 误差。
- **GLM / DSA 精度 smoke**：同时比较完整 greedy token 序列和最后一步全词表 logits（`rtol=atol=1e-5`），覆盖 >2048 token 输入、block 复用、强制 2 个 HBM block 之外的 Host KV 及 eager/graph。该入口按 runtime group 末层自动 `drain()`，不注入稳定 top-k 测试 hook。
- **MTP 与跨 batch 口径**：MTP smoke 以同一 MTP 配置的无 offload 结果为严格参考，串行请求还严格对照非 MTP 控制组；并发的 MTP/非 MTP 差异单独记录为 `non_mtp_mismatches`。FlashMLA 会按 query batch 形状改变 split-K（独立回放显示 32 vs 11 splits 在相同输入下输出最多差 `6.1035e-5`），因此不承诺跨 batch 逐 token 一致。MTP 的 host 状态路径在 rejection 后压缩 draft extend 行数，异步 prepare 使用压缩后的输入。
- **确定性 `fast_topk` 说明**：原生 fast top-k 的边界同分候选按较小索引优先选择并按索引排序输出；粗筛候选超 shared-memory 容量时自动走完整行 radix refinement，全同分输入走快捷路径。L20D（SM103，CUDA Graph 10 次调用中位数）单 kernel 实测耗时参考：

| 行数 | 候选数 | K | 修复前 | 修复后 |
|---:|---:|---:|---:|---:|
| 1 | 526 | 512 | 5.34 µs | 6.36 µs |
| 1 | 4096 | 2048 | 3.30 µs | 9.43 µs |
| 1 | 131072 | 2048 | 51.82 µs | 61.76 µs |
| 128 | 131072 | 2048 | 55.36 µs | 65.58 µs |
| 1052 | 4096 | 2048 | 32.68 µs | 71.24 µs |

  稳定选择与排序对大量短行 prefill 会引入额外计算开销，整模型部署吞吐需在空闲设备上按同负载实测评估。
- **已知运行时边界**：
  - 一个 runtime 同时只支持一份活动 selection，依赖引擎串行 forward 和 backing block 生命周期管理。
  - 已观察到 P/D load 取消后的在途回调问题，本分支未修复。
  - Runtime 的 decode 热路径全程使用 GPU admission 与 CUDA event 依赖，无逐步 `.cpu()`/`.item()` 或 CPU synchronize；默认保留跨层 prefetch overlap。

---

## 4. 架构与核心实现

### 4.1 分层与稳定接口

```mermaid
flowchart TD
    M["模型层<br/>KVCacheSpecDesc / top-K or CSA selection"] --> C["存储配置<br/>CacheConfigCreator"]
    C --> P["DeviceBlockPoolConfigHelper<br/>DeviceBlockPool"]
    P --> S["OffloadStorage<br/>pinned Host + HBM resident planes"]
    S --> K["KVCacheManager / pybind KVCache"]
    M --> B["build_offload_plans"]
    K --> B
    B --> R["SparseOffloadRuntime<br/>mapping / admission / prefetch"]
    R --> A["MLA / V4 attention<br/>write / acquire"]
```

| 层 | 职责 | 主要代码入口 |
|---|---|---|
| 存储层 | 把模型声明转成每个 tag/layer 的 Host/HBM block、native planes、热缓存容量和 generation | [KVCacheSpecDesc.h](../rtp_llm/cpp/cache/KVCacheSpecDesc.h)、[CacheConfigCreator.cc](../rtp_llm/cpp/cache/CacheConfigCreator.cc)、[DeviceBlockPool.cc](../rtp_llm/cpp/cache/block_tree_cache/block_pool/DeviceBlockPool.cc)、[BufferTypes.h](../rtp_llm/cpp/cache/BufferTypes.h) |
| runtime 层 | 把 backing ID 转成 resident 索引，完成去重、热槽替换、异步 fetch、写回和版本检查 | [plan.py](../rtp_llm/models_py/modules/offload/plan.py)、[policy.py](../rtp_llm/models_py/modules/offload/policy.py)、[layout.py](../rtp_llm/models_py/modules/offload/layout.py)、[runtime.py](../rtp_llm/models_py/modules/offload/runtime.py) |
| 模型层 | 声明可 offload 的 group，产生选择结果，调用 `begin/write/acquire/drain` 后进入原 attention kernel | [deepseek_v2.py](../rtp_llm/models/deepseek_v2.py)、[deepseek_v4.py](../rtp_llm/models/deepseek_v4.py)、[mla_attention.py](../rtp_llm/models_py/modules/hybrid/mla_attention.py)、[V4 attention](../rtp_llm/models_py/modules/dsv4/fp8/attention.py) |
| 生命周期 | block 分配或被引擎覆盖时更新 generation，使旧热副本失效 | [DeviceBlockPool.cc](../rtp_llm/cpp/cache/block_tree_cache/block_pool/DeviceBlockPool.cc)、[NormalExecutor.cc](../rtp_llm/cpp/normal_engine/NormalExecutor.cc)、[MtpExecutor.cc](../rtp_llm/cpp/normal_engine/speculative/MtpExecutor.cc) |

层间交接有四个稳定接口：

| 接口 | 交接内容 |
|---|---|
| `KVCacheSpecDesc.offload` | 是否开启 offload、行数上限 `max_selected_rows`、请求上限 `max_requests`、驱逐策略 `eviction_policy` 及共享组 `runtime_group` |
| `KVCacheSpec.entryLayout()` | 每个 native page 的 entry 数 `rows_per_page` 和各 plane 的 `dtype`、`offset_bytes`、`width` |
| `OffloadStorage` | 仅保存物理真值：`hbm_blocks`、`rows_per_block`、`host_planes`、`resident_planes` 和所有层共享的 `generations` |
| `LayerOffloadPlan` | 某层对应哪个 runtime/storage，以及该层是否负责组首 `begin` 和组末 `drain` |

### 4.2 存储布局、容量与版本

**Block 与 Plane 布局**：一个 offload group 有 `N = H + P` 个正式 block：`[0, H)` 位于 HBM，`[H, N)` 位于 pinned Host；GPU 热缓存占用 `resident_planes` 尾部空间，不改变正式 block 编号。`PagedRowLayout` 直接利用 tensor shape/stride 计算页内偏移，保留原生布局和页 padding：

| 布局 | 一个 entry | plane |
|---|---|---|
| MLA | 一个 token 的压缩 KV | packed KV |
| V4 CSA | 一个压缩 KV entry | 576 B packed KV、8 B scale |

`PagedRowLayout` 的 Host→GPU fetch kernel（`_fetch_tiled` / `_fetch_fp8_tiled`）采用高内存级并行（High-MLP）tile 切分（`_select_fetch_tile`，典型 32 行/CTA、16 warps）并带 `eviction_policy="evict_first"` 以避免 Host 搬运污染 GPU L2；CTA 上限按是否启用 `paced_fetch` 自动分流：非重叠/单层独占场景（`paced_fetch=False`，如 V4 Pro）使用 `DEFAULT_MAX_FETCH_CTAS = 128` 跑满 PCIe Gen5 带宽，与计算重叠的 `paced_fetch=True` 场景（如 GLM-5.3 + MegaMoE）使用 `PACED_MAX_FETCH_CTAS = 16` 为 Attention/Shared Expert 保留 SM 余量。

**配置与分配链路：**

```text
模型 KVCacheSpecDesc
  -> CacheConfigCreator：按 tag 计算容量、布局与 runtime 组配置
  -> DeviceBlockPoolConfigHelper：生成 pool 配置和 native page geometry
  -> DeviceBlockPool::initializeOffloadStorage()：创建 pinned Host 和 resident CUDA planes
  -> OffloadStorage：暴露给 CacheManager、pybind 和 Python runtime
```

模型只声明策略，不直接分配 buffer（例如 sparse MLA 对 `default` group 设置 `CacheOffloadPolicy`）：

```python
from rtp_llm.ops import CacheOffloadPolicy

policy = CacheOffloadPolicy()
policy.enabled = True
policy.max_selected_rows = BaseModel._sparse_kv_offload_max_selected_rows(
    hot_rows, model_topk, concurrency, gen_num_per_cycle
)
policy.max_requests = concurrency
policy.eviction_policy = self.kv_cache_config.sparse_kv_offload_policy
policy.runtime_group = runtime_groups[layer_id]
desc.offload = policy
```

热缓存按 page 向上取整：`resident_rows = ceil(max_selected_rows / rows_per_page) * rows_per_page`，启动时按最大并发静态预分配并按 `max_requests` 划分为等大请求分区：

- `rr`：每分区维护环形游标，跳过本轮受保护的行。
- `lru`：按最近一次 selection 轮次驱逐最久未使用的行，同轮访问按槽位索引打破平局。
- 请求身份为首个物理 cache page 与所属 block 的 generation；batch 重排沿用身份，MTP 多个 query 通过 `request_ids` 共享同一分区，graph padding 不占用配额。
- 全局 `mapping/owners/miss list` 仍以 backing row 为键：本轮重复选中的同一 Host 行只 fetch 一次，分区换主时清理旧映射。同一 tag 的各层共享 `generations`，但各自独立持有正式 KV 和 `OffloadStorage`。

**数据版本与 P/D 传输：**

```text
block allocation / overwrite
  -> DeviceBlockPool::onAllocatedNoLock()
  -> takeOffloadVersionUpdates()
  -> NormalExecutor / MtpExecutor 做 TP broadcast
  -> publishOffloadVersions()
  -> OffloadStorage.generations
```

- Decode 分配 block 时确定 HBM 或 pinned Host 地址；P2P 接收端直接写入对应地址（传输失败时 P2P 持有接收块直到写入停止，释放后才能再次分配）。
- 开启 D→P 回传时，发送端按 block ID 从正式 HBM/Host KV 读取数据；GPU 热槽只用于 decode attention。

### 4.3 Runtime 执行流

`SparseOffloadRuntime` 按 `(tag, policy.runtime_group)` 创建，校验组内所有 storage 的几何、plane 形状和 `generations` 地址一致，持有 `mapping`、`owners/tags/versions/protected`、selection/miss/write scratch 以及独立 `transfer_stream` 与逐层 ready event：

| 接口 | 调用位置 | 行为 |
|---|---|---|
| `begin(backing_ids, request_keys=..., request_ids=...)` | MLA top-K 转成 `default` backing ID 后；V4 CSA 压缩 ID 转成全局 slot 后 | 检查 flat 行数，去重 HBM/Host 行，保护当前热槽，安排 miss 行从 Host 搬到每层 resident plane |
| `write(storage_index, KVWrite)` | MLA RoPE/pack 后；V4 compressor 写完 striped staging 后 | 等待本层 fetch，写入正式 HBM/Host backing，并同步仍有效的热副本 |
| `acquire(storage_index)` | 进入原 sparse attention kernel 前 | 让当前计算流等待该层 fetch，返回 resident planes 和重映射后的索引 |
| `prefetch(storage_index)` | `paced_fetch=True` 时，组首层 `acquire(0)` 后、后续层 `fused_qkv_a_proj` 后 | 在 `transfer_stream` 上延迟发起下一层（`storage_index`）的 miss fetch，避开前置 GEMM 争用 |
| `quiesce()` | `paced_fetch=True` 时，`GenericMoeLayer` 路由后、`fused_moe` 启动前 | 将在途的 `transfer_stream` 搬运汇合到计算流，避免与整卡 `MegaMoE` 的 `grid_sync` 发生自旋争用 |
| `drain()` | 共享组末层、下一次 `begin` 前、graph 生命周期边界 | 等待组内剩余已发起搬运完成 |
| `reset()` | `reset_sparse_kv_offload()`，graph capture 外 | 清空 mapping/热槽/事件状态，保留正式 KV 和 block generation |

```mermaid
sequenceDiagram
    participant M as 模型 attention
    participant R as SparseOffloadRuntime
    participant T as Transfer Stream
    participant A as Attention Kernel
    M->>M: top-K / CSA selection，翻译为 backing IDs
    M->>R: begin(backing_ids)
    R->>T: 各组层安排 miss rows 的 Host -> GPU fetch
    loop 组内各层
        M->>M: Q/KV 计算、RoPE、pack
        M->>R: write(storage_index, KVWrite)
        M->>R: acquire(storage_index)
        R-->>M: KVReadView(resident_planes, indices)
        M->>A: 原 sparse attention kernel
    end
    M->>R: drain()
```

`acquire` 是 CUDA stream event 依赖而非锁。默认（`paced_fetch=False`）下 `begin` 先调用 `drain()` 并一次安排整组各层的 `128-CTA` fetch，使后续层搬运与当前层计算重叠；当开启 `paced_fetch=True`（如 `GenericMoeModel` + `MegaMoE`）时，`begin` 仅发起组首层（`storage_index=0`），后续各层通过 `prefetch(i+1)` 按层以 `16-CTA High-MLP` 延迟触发（未调用 `prefetch` 时由 `acquire` 自动兜底发起），并在进入 `MegaMoE` 前通过 `quiesce()` 汇合在途搬运，全程兼容 CUDA Graph 捕获与回放。

### 4.4 模型适配与生命周期（含 SWA 单位约束）

| 模型路径 | runtime 分组 | 调用方式 |
|---|---|---|
| GLM IndexShare / 共享选择结果的 sparse MLA | 同 tag、同 `policy.runtime_group` 的层共用一个 runtime | 组首层 `begin`，各层独立 `write/acquire`，组末层 `drain` |
| 不共享选择结果的 DSA MLA | 每层独立 runtime | 每层产生自己的 top-K，再执行 `begin/write/acquire/drain` |
| DeepSeek V4 FP8 CSA | 每层独立 runtime，只 offload `csa_kv` | 压缩 ID 经 block table 翻译后 `begin`，compressor staging 经 `write` 写入，attention 用 `acquire` 返回的新索引读取 |

- **MLA 桥接点**：`MlaAttention.configure_offload()` 装配 `LayerOffloadPlan` 与 `MlaKVCacheWriteOp`；offload 开启时在 `q_b_proj` 前执行 `_begin_sparse_offload()` 以重叠搬运与计算，`SparseMlaImpl._forward_offload()` 缓存步级 `write_ids` 并依次执行 `rope` → `pack` → `_apply_input_bmm` → `write` → `acquire` → `forward_resident` → `drain`。
- **MegaMoE 桥接点**：`GenericMoeModel._uses_paced_offload_fetch()` 检测 `MEGA_MOE_STRATEGIES` 并传给 `offload_plan_signature` / `build_offload_plans`；`GenericMoeDecoderLayer` 与 `Glm5MoeDecoderLayer` 通过 `GenericMoeLayer` 的 `before_routed_moe` 回调在 `_route()` 后、`fused_moe()` 前调用 `quiesce()`。
- **V4 桥接点**：`DeepSeekV4Model._initialize_sparse_offload()`、`AttentionFP8.configure_sparse_offload()` 与 `CompressorFP8.write_offloaded_kv()`（MegaCSA 路径同样经私有 staging 写回）。
- **单步生命周期**：C++ 分配/覆盖 block 并递增 generation → Executor TP 广播并发布到 `generations` → 模型 `begin/write/acquire` → 组末 `drain` → `check_sparse_kv_offload_errors()` 在 GPU 侧异步校验设备错误标志。
- **SWA 单位约束**：`active_tail_blocks` 单位为 block，`reserve_step` 单位为 token，保留区须按 `reserve_blocks = ceil(reserve_step / seq_size_per_block)` 换算。`SWACacheManager::removeSkippedBlocks()` 只释放 active tail 与 reserve blocks 之前的历史 block（由 `CompleteTokenIdsReserveStepReclaimsSwaRollingWindow` 端到端回归守护）。

---

## 5. 新模型接入指南

### 5.1 先确定复用范围

| 新模型的情况 | 接入方式 | 参考实现 |
|---|---|---|
| 复用现有 sparse MLA KV 布局、indexer 和 attention | 复用 `DeepSeekV2._configure_sparse_kv_offload()` 与 `GenericMoeModel` 的 plan 绑定；校验模型配置、indexer 层映射和能力限制 | [deepseek_v2.py](../rtp_llm/models/deepseek_v2.py)、[generic_moe.py](../rtp_llm/models_py/model_desc/generic_moe.py) |
| 有自己的稀疏 selection、压缩 entry 或 attention kernel | 声明可 offload 的 group，接入原生 layout、selection 翻译、writer 和 resident attention，再绑定生命周期 | [V4 model](../rtp_llm/models_py/model_desc/deepseek_v4_model.py)、[V4 attention](../rtp_llm/models_py/modules/dsv4/fp8/attention.py) |
| 稀疏 MHA | 需先为 `MHAKVCacheSpec` 实现 `entryLayout()` 存储布局，再补齐模型 attention 适配；不能仅开启参数就视为支持 | [KVCacheSpecBase.h](../rtp_llm/cpp/cache/KVCacheSpecBase.h)、[layout.py](../rtp_llm/models_py/modules/offload/layout.py) |

先确认关闭 offload 时该模型能正常完成 P/D 推理。普通 dense attention、HCA 和环形状态池不在当前接入范围内。

### 5.2 声明 group、布局和容量

| group 特征 | 处理方式 |
|---|---|
| 随上下文增长、每步只读 top-K 行的正式历史 KV | 优先评估 offload（如 MLA `default`、V4 `csa_kv`） |
| 每步扫描完整历史或压缩历史的 KV | 当前不接入（如 V4 `hca_kv`） |
| 滑动窗口、环形 buffer、compressor state 或固定容量状态 | 保持原有路径（不满足分页 `FULL` 接入约束） |
| 用于生成 selection 的 indexer KV | 保持原路径 |

1. 在模型类实现 `_configure_sparse_kv_offload()`（`BaseModel` 仅在全局开关开启时调用，未适配模型默认报错），校验 attention、量化和布局后给选中 `KVCacheSpecDesc` 设置 `offload`。
2. 可 offload 的 group 必须是分页 `FULL` group、原始 `memory_placement=DEVICE`、无 `explicit_block_num` 固定容量；由容量求解器拆分为 HBM/Host backing。
3. 使用 `BaseModel._sparse_kv_offload_max_selected_rows()` 计算 `max_selected_rows`，填写 `max_requests=self.max_generate_batch_size` 和 `eviction_policy`。仅当同 tag 多层严格复用同一份 selection、query 顺序及请求映射时设置相同 `policy.runtime_group`。
4. 复用已有 `KVCacheSpec.entryLayout()`；有新格式时补齐 `rows_per_page` 与每个 plane 的 `dtype`、`offset_bytes`、`width`，验证页 padding 与原 KV 一致，并同步更新容量核算。

### 5.3 接上 selection、写入与 attention

模型必须将逻辑 token / 压缩 entry ID 经物理 kernel-page block table 翻译为**物理 backing row ID**：

```text
backing row ID = physical kernel page ID × rows_per_page + 页内 entry 偏移
```

| 输入 | 约定 |
|---|---|
| `backing_ids` | 连续 CUDA int32，形如 `[Q, ...]`，首维为 query；`-1` 表示 padding，其余落在正式 backing 范围内 |
| `request_keys` | CUDA int32 一维向量，每个请求的首个物理 kernel page ID |
| `request_ids` | 连续 CUDA int32 `[Q]`，将每个 query 映射到 `request_keys` 中的请求（MTP 多 query 指向同一请求） |
| `KVWrite` | `backing_ids` 为一维 CUDA int32 `[W]`；各 plane 为 `[W, *native_plane.shape[2:]]` 的 CUDA tensor，dtype 与正式 KV 一致 |

调用顺序模板：

```python
if plan.begin:
    plan.runtime.begin(
        backing_ids, request_keys=request_keys, request_ids=request_ids
    )

# 在计算流上生成 Q 及完成 RoPE/量化/压缩的原生 KV 行（native_planes 为 tuple）。
plan.runtime.write(plan.storage_index, KVWrite(write_ids, native_planes))
view = plan.runtime.acquire(plan.storage_index)
output = attention_kernel(q, view.planes, view.indices)
if plan.drain:
    plan.runtime.drain()
```

### 5.4 绑定初始化和生命周期

在 `initialize()` 收到实际 `kv_cache` 后调用 `build_offload_plans(kv_cache, layer_descs)`，将 `(layer, tag)` 对应的 `LayerOffloadPlan` 装到各层 attention/writer，并参考 [GptModelBase](../rtp_llm/models_py/model_desc/module_base.py) 处理：

- **重复初始化与 warmup 切换**：通过 `offload_plan_signature()` 和 writer 容量判断复用；warmup 切换生产池时先解除旧 plan/writer/staging 引用再重建。
- **释放与失败清理**：实现 `release_model_offload_resources()`（及必要的 `release_model_kv_cache_resources()`）。继承 `GptModelBase` 的模型会自动通过 `__init_subclass__` 为 `forward()` 挂载异常清理（`cleanup_sparse_kv_offload_after_forward_error()`）：在非 graph capture 状态下先 `reset()` 并等待计算流，再允许引擎释放 backing；自定义 forward 入口同样不能仅清空 Python 引用。
- **CUDA Graph 与 block 版本**：捕获前完成 plan/staging 初始化，`reset()` 在 capture 外执行，保留 replay 后错误检查；复用现有 allocator、P/D load 和 speculative cache swap 的 generation 发布链路，新加覆盖/copy 路径也须使旧热副本失效。

### 5.5 接入完成的验收

先补布局/runtime 单元测试，再补真实模型 P/D smoke（第 3 节的 GLM/V4 命令不能代替新模型验收）：

| 验收项 | 必须检查的行为 |
|---|---|
| 默认关闭 | 同模型、MTP、batch、backend 下输出与资源无回归 |
| Host 真实读写 | 强制定容到少量 HBM block，确认生产 `P>0`、Host 行被读取，新 KV 与 scales 写回正确 |
| 精度 | 同 MTP/batch 下对照 offload 开关，严格比较 greedy token IDs 与 logits/attention tensor |
| 请求隔离与 IO 去重 | 覆盖重复 selection、MTP 多 query、batch 重排与分区换主；保留本轮去重且不跨请求驱逐 |
| 生命周期 | 覆盖 block 复用、P/D 覆盖、speculative cache swap、异常清理、warmup 切换生产池与 graph replay |
| 容量与性能 | 核算 target/draft、请求配额、layout padding 与 staging；在空闲 GPU 同分布下测 miss、IO 等待与 TPOT |

完成上述验收后，再将新模型加入第 2.1 节支持列表。

---

## 6. 典型性能与线上压测参考

> 以下为开发期间采集的阶段性压测参考（各实验硬件、预算、请求分布和代码修订各不相同，不可直接跨表对比或外推至当前修订的稳定加速比；当前修订的部署性能需在独占设备上按目标负载复测）。

### 6.1 DeepSeek V4 Flash 线下容量对照与 128K 功能回归

环境：DeepSeek-V4-Flash-0731、4×L20D（按 L20A 有效 HBM 预算 `189470 MiB/GPU` 校准），P 为 `CP2/EP2`、D 为 `TP1/DP2/EP2`，DSpark `gen_num_per_cycle=3`、`reserve_step=9`，D 侧开启 CUDA Graph、关闭 decode reuse，`hot_rows=512`，权重 `82.105 GiB/D`。输入为固定 `131072`-token synthetic 文档，采样 `top_k=1` 至自然 EOS；聚合 decode TPS 为两个 D rank 合计（不含 prefill 与 KV load）。

| 设置 | 并发/D | KV/state HBM pool | Host KV/D | 成功请求 | 聚合 decode TPS | TPOT P50 | TPOT P99 | CSA 读放大 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **不开 offload（baseline）** | 113 | 67.70 GiB | 0 GiB | 226/226 | **8680.3** | **21.699 ms** | **23.410 ms** | 0 KB/token |
| Offload-113 | 113 | 66.69 GiB | 12 GiB | 226/226 | 8801.4 | 22.221 ms | 24.125 ms | 12.67 KB/token |
| Offload-128 | 128 | 66.61 GiB | 20 GiB | 256/256 | 9213.8 | 23.939 ms | 26.936 ms | 24.79 KB/token |
| Offload-150（首轮 / 复测） | 150 | 66.48 / 66.38 GiB | 32 GiB | 300/300 | 9968.4 / 9789.4 | 26.506 / 27.995 ms | 29.215 / 30.841 ms | 52.26 / 51.91 KB/token |
| Offload-192（复测） | 192 | 66.17 GiB | 52 GiB | 384/384 | **10377.4** | 34.965 ms | 39.130 ms | 129.01 KB/token |

- 同为 113 并发/D 时，TPOT P50 增加 `0.522 ms`（+2.41%）；扩至 192 并发/D 时聚合 decode TPS 较 baseline 提升 +19.55%（同时 TPOT P50 增至 `34.965 ms`，体现容量换吞吐的延迟权衡）。
- 同配置 128K 端到端功能回归（Host KV 32 GiB，同时提交 4 个 128K 请求，验证 SWA rolling-window 修复）：4/4 自然 EOS（输出 1344–1765 token），聚合 decode `587.70 token/s`，TPOT P50/P99 `5.962/6.022 ms`。

### 6.2 Whale DeepSeek V4 Flash 线上流量对照

2026-11-22 使用 Whale 流量复制对 DeepSeek-V4-Flash-0731 做 P/D 压测（均 4 个 Decode rank；Prefill 关闭 offload，开启组仅 D 侧对 `csa_kv` 开启 offload）。4P 开关组选取入口 QPS 与平均长度相近的 15 分钟窗口（平均输入 ~8.55k token，平均输出 ~425–429 token）：

| 指标 | 2P 关 offload | 3P 关 offload | 4P 关 offload | 4P 开 offload |
|---|---:|---:|---:|---:|
| **Decode CSA KV 使用率（%）** | 86.7 | 86.9 | 86.6 | 86.4 |
| **Decode 平均运行请求数（4 rank 合计）** | 27.6 | 32.1 | 29.2 | **40.7** |
| **Decode TPS（token/s）** | 3,913 | 4,393 | 4,115 | **4,989** |
| **Decode 引擎 KV 分配失败 QPS（4 rank 合计）** | 0.358 | 0.216 | 0.370 | **0.096** |
| Decode CSA KV 可用块（block/rank） | 757 | 757 | 757 | 1,919 |
| Prefill TPS（千 token/s） | 33.2 | 39.7 | 40.3 | 55.6 |
| 入口 QPS / 成功 QPS | 19.54 / 8.58 | 22.79 / 11.79 | 22.67 / 10.95 | 22.76 / 12.19 |
| TPOT（ms） | 7.14 | 7.40 | 7.21 | 8.18 |
| Prefill 向 Decode 申请资源 RPC 耗时（s） | 24.72 | 13.44 | 5.94 | 1.45 |
| 平均输入 / 输出长度（token） | 13,149 / 516 | 13,973 / 383 | 8,553 / 425 | 8,562 / 429 |

同一 4P 集群开启 offload 后，Decode 平均并发 **+39.1%**（29.2 → 40.7），Decode TPS **+21.2%**（4,115 → 4,989），KV 分配失败 QPS **−74.2%**（0.370 → 0.096），TPOT 增加 13.4%（7.21 → 8.18 ms）。

### 6.3 历史实验参考（GLM-5.3 FP4 / 早期 V4 Pro 原型）

**GLM-5.3 FP4 128K RDMA 4P2D**（6×L20D，P：`TP1/DP4/EP4`，D：`TP1/DP2/EP2`，GPU KV 40 GiB/rank，Host KV 192 GiB/rank，RR `hot_rows=4096`，输入 131072 / 输出 128 token，关闭 MTP 与 reuse；实验期曾使用现已移除的 `RTP_LLM_SPARSE_KV_OFFLOAD_HBM_SHARE_DENOMINATOR=3`）：

| Batch / D rank | 关闭 offload TPOT（ms） | 开启 offload TPOT（ms） | 关闭 offload Decode TPS | 开启 offload Decode TPS |
|---:|---:|---:|---:|---:|
| 1 | 20.22 | 20.09 | 98.46 | 99.46 |
| 4 | 25.98 | 27.81 | 307.28 | 287.38 |
| 5（关闭组容量上限） | 26.38 | — | 378.67 | — |
| 8 / 16 / 32（开启组扩容） | 超出容量 | 29.35 / 35.29 / 52.24 | — | 544.29 / 903.74 / 1216.65 |

**早期 DeepSeek V4 Pro 128K 独立原型**（4×L20D `TP4/EP4`，12 GiB/GPU KV 预算，仅作早期容量趋势参考，并非当前通用 runtime 的 Pro P/D 验收）：关闭 offload 在固定批次下最高容纳 B16（TPOT 29.32 ms、545.18 token/s）；开启 CSA offload（68.6 GiB/rank Host backing）后同预算可扩至 B32（TPOT 38.53 ms、829.36 token/s，TPS +52.1% / TPOT +31.4%）。

### 6.4 128K Decode 热缓存调优（DeepSeek V4 Pro 和 GLM-5.3）

每个请求输入 131,072 token，普通 Decode，关闭 Decode 前缀复用。可卸载组保留 2 个 HBM backing block。Pro 使用 4P/4D，Decode 为 DP4/EP4，KV 预算 32 GiB/rank。GLM-5.3 FP4MoE 使用 2P/2D，Decode 为 DP2/EP2，KV 预算 43 GiB/rank。倍数以模型的 indexer top-k 为单位，Pro 为 1,024，GLM 为 2,048。各档显式设置热行数。

HBM 是 Decode 整卡实占，包含权重、KV、CUDA Graph 和工作区。TPS 是所有 Decode rank 合计的输出 token/s，TPOT 是无探针稳态窗口内的平均每 token 时间。IO 来自同配置的独立采样。miss 的分母为每步去重后有效的 Host 行，搬运量以十进制 MB 计。GLM 在共享 indexer 组内计一次 miss，再按组内各层实际行宽累计字节。

| 模型 | 并发/rank | 热行/请求 | 驱逐 | HBM GiB/卡 | Host miss | MB/步/卡 | 总 TPS | TPOT ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| V4 Pro | 32 | 1,024（1×） | RR | 241.99 | 37.17% | 213.25 | 3,364.45 | 38.05 |
| V4 Pro | 32 | 2,048（2×） | RR | 242.49 | 22.56% | 129.42 | 3,558.02 | 35.98 |
| V4 Pro | 32 | 2,048（2×） | LRU | 242.49 | 19.45% | 111.54 | 3,587.68 | 35.68 |
| V4 Pro | 32 | 4,096（4×） | RR | 243.66 | 9.48% | 54.40 | 3,710.28 | 34.50 |
| GLM-5.3 | 16 | 2,048（1×） | RR | 234.56 | 32.56% | 546.66 | 704.22 | 45.44 |
| GLM-5.3 | 16 | 4,096（2×） | RR | 239.25 | 18.14% | 310.88 | 861.75 | 37.13 |
| GLM-5.3 | 16 | 8,192（4×） | RR | 248.54 | 6.71% | 115.42 | 948.91 | 33.72 |
| GLM-5.3 | 32 | 2,048（1×） | RR | 234.56 | 33.17% | 1,115.07 | 1,082.36 | 59.13 |
| GLM-5.3 | 32 | 4,096（2×） | RR | 239.25 | 19.14% | 658.32 | 1,304.02 | 49.08 |
| GLM-5.3 | 32 | 8,192（4×） | RR | 248.54 | 6.70% | 229.60 | 1,532.07 | 41.77 |
| GLM-5.3 | 48 | 2,048（1×） | RR | 234.58 | 33.50% | 1,693.25 | 1,222.87 | 78.50 |
| GLM-5.3 | 48 | 4,096（2×） | RR | 239.26 | 19.29% | 992.67 | 1,526.29 | 62.90 |
| GLM-5.3 | 48 | 8,192（4×） | RR | 248.56 | 6.89% | 355.00 | 1,897.11 | 50.60 |

Pro 在 32 请求/rank 时，RR 从 1× 增到 4× 多用 1.67 GiB/卡，总 TPS 提升 10.3%，TPOT 缩短 3.55 ms。固定 2× 从 RR 切换到 LRU，miss 下降 3.11 个百分点，单轮总 TPS 高 0.8%。

GLM 在 48 请求/rank 时，RR 从 1× 增到 2× 多用 4.68 GiB/卡，TPOT 缩短 15.60 ms。从 1× 增到 4× 多用 13.98 GiB/卡，每步搬运量减少 79.0%，总 TPS 提升 55.1%，TPOT 缩短 27.90 ms。三个热缓存档都跑通了总并发 96，更高并发尚待验证。

在相似长上下文负载下，可先按目标并发测 1× 和 2× 的 Host miss、TPOT 与整卡显存余量，再决定是否给 4× 留出空间。改变最大并发或 MTP 每步 query 数后，应重新核算热缓存容量。

### 6.5 MegaMoE 感知的 Paced Fetch / Quiesce 与 High-MLP 搬运

在 SM100（B200）上，`MegaMoE`（`mega_moe` / `mega_moe_se`）以全卡 `grid_sync<148>` 协同运行且满占单 SM 寄存器，无法与并发 fetch CTA 共存：若在 `MegaMoE` 期间仍有 fetch 在途，其余等待屏障的 SM 会自旋争用 L2（例如此前验证的 CUDA Green Context 方案在 GLM-5.3 B48 下反而退化 28.4%，已弃用）；同时 `fused_qkv_a_proj` 与全卡 fetch 重叠也会被显著拖慢。

因此运行时采用两项协同优化（`paced_fetch=True` 时对 `GenericMoeModel` + `MegaMoE` 默认开启，支持 `RTP_LLM_SPARSE_KV_OFFLOAD_PACED_FETCH=0/1` 覆盖）：

1. **按场景分流的 High-MLP + `evict_first` fetch**：`paced_fetch=True`（多组层与计算重叠）采用 `16-CTA`（`rows=32, warps=16, evict_first`）为 Attention/Shared Expert 保留 132/148 SM；`paced_fetch=False`（如 V4 Pro 单层独占搬运）保持 `128-CTA` + `High-MLP` + `evict_first` 以跑满 PCIe Gen5 带宽。
2. **分层延迟 `prefetch` + `MegaMoE` 前 `quiesce()`**：仅在组首层 `acquire(0)` 后、后续层 `fused_qkv_a_proj` 后发起下一层搬运，并在 `_route()` 后、`fused_moe()` 前汇合在途搬运，使搬运精准落在 Attention / Shared Expert 窗口内。

**GLM-5.3 128K 实测对照**（同 §6.4 配置：2P/2D，DP2/EP2，1× `2,048` 热行 RR，trace 实测 `mega_moe` 与 fetch 重叠率降至 `0/300`，`fused_qkv_a_proj` 由 `141.6 us` 降至 `9.2 us`）：

| 并发/rank | §6.4 基线（128-CTA）总 TPS / TPOT | Paced Fetch + 16-CTA High-MLP 总 TPS / TPOT | 提升 |
|---:|---:|---:|---:|
| 16 | 704.22 / 45.44 ms | **798.77 / 40.06 ms** | **+13.4% TPS（-5.38 ms）** |
| 32 | 1,082.36 / 59.13 ms | **1,120.96 / 57.09 ms** | **+3.6% TPS（-2.04 ms）** |
| 48 | 1,222.87 / 78.50 ms | **1,223.19 / 78.49 ms** | **+0.03%（匹配 PCIe 线速上限）** |

**DeepSeek V4 Pro `_fetch_fp8_tiled` 单层独占带宽验证**（B200 GPU 0，V4 Pro 128K B32 精确 shape：`32,768` pages × `128` × `(576+8)` B，bit-exact 通过）：保持 `128-CTA` + `High-MLP` + `evict_first` 在 1×/2×/4×/小批量 miss 下分别达到 **`175.0 / 107.1 / 47.5 / 30.6 us`**（旧版 128-CTA `r=4 w=4` 为 `202.0 / 123.9 / 54.6 / 45.2 us`，提速 **13.0%~32.3%**，最高 `40.6 GB/s`），同时避免了无差别压到 `16-CTA` 导致的单层带宽回落（`237.9 us` / `29.9 GB/s`）。
