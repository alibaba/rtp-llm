# Batch invariant 第二轮性能对照

本轮基线是上一轮优化完成后的实现。所有服务的两侧均设置 `RTP_BATCH_INVARIANT=1`、开启纯 decode CUDA Graph、关闭前缀复用。使用同一开发容器中的 SM103 L20D、同一原生 wheel（`915aecf2e1`）、checkpoint、卡组和服务配置。表中的吞吐增幅均相对于这次重新实测的基线。[上一轮测量](performance.md)

## 真实模型服务

同一行的两个版本依次使用同一组 GPU。客户端使用种子 911，同时发送一批独立的 gRPC 请求，每条固定生成 256 个 token，逐请求核对输入和输出 token ID 的 SHA-256。吞吐按全部输出 token 除以整批墙钟时间计算，包含 prefill。TTFT、TPOT 为客户端请求中位数，TPOT 包含同批其他请求 prefill 引起的等待。最大实际 decode batch 来自调度日志，剔除 CUDA Graph 的填充行。各组在同一原生 wheel 上加载各自模型所调用的工作区改动。合并全部改动后，另外运行了 20 项 attention、MoE、FP4 和稀疏 MLA 回归、FP8 量化专项测试，以及 15 组 BF16 专家几何与路由对照。

### 2048 / 4096 输入

每侧先预热，再测三轮，表中取三轮中位数。所有模型的 prefill 都在 eager 下运行。

| 模型 | TP/EP | 并发 × 输入 / 输出 | 最大实际 decode batch 前 / 后 | 输出 tok/s 前 → 后 | 吞吐增益 | TTFT P50，ms 前 → 后 | TPOT P50，ms 前 → 后 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V4-Flash | 2/2 | 16 × 4096 / 256 | 15 / 15 | 37.31 → 58.26 | +56.16% | 51013 → 33836 | 218.35 → 138.64 |
| DeepSeek-V4.1-Flash | 4/4 | 16 × 4096 / 256 | 13 / 15 | 29.89 → 48.00 | +60.57% | 67925 → 41516 | 223.69 → 164.82 |
| GLM-5.3 | 4/4 | 16 × 4096 / 256 | 15 / 15 | 58.02 → 88.38 | +52.32% | 33066 → 21889 | 141.68 → 80.26 |
| Qwen3-8B | 1/1 | 128 × 2048 / 256 | 127 / 127 | 2149.01 → 2865.57 | +33.34% | 5962 → 4634 | 35.96 → 26.41 |
| Qwen3-30B-A3B | 1/1 | 32 × 2048 / 256 | 31 / 31 | 1068.03 → 1201.10 | +12.46% | 3489 → 3058 | 16.05 → 14.51 |
| Qwen3.6-35B-A3B BF16 | 1/1 | 32 × 2048 / 256 | 31 / 31 | 1074.72 → 1077.76 | +0.28% | 3208 → 3184 | 17.00 → 16.99 |
| Qwen3.6-35B-A3B BF16 | 1/1 | 128 × 2048 / 256 | 35 / 35 | 1158.46 → 1188.95 | +2.63% | 11492 → 11316 | 20.94 → 20.15 |
| Qwen3.5-397B-A17B | 4/4 | 16 × 4096 / 256 | 10 / 10 | 138.72 → 157.07 | +13.23% | 11885 → 9745 | 29.93 → 30.43 |
| Qwen3.6-35B-A3B block-FP8 | 1/1 | 32 × 2048 / 256 | 31 / 31 | 1054.88 → 1150.76 | +9.09% | 3030 → 2961 | 18.30 → 15.92 |

Qwen3-8B 只应用 GQA 优化时测得 2160.51 tok/s，加入 dense MLP 调优后达到 2865.57 tok/s。Qwen3.6 BF16 的 32 并发短负载前后分别为 1072.82–1076.66 和 1069.77–1077.94 tok/s，三轮区间重叠。128 并发档按 16∶1 配置 full / linear KV 池，两侧实际 decode 峰值均为 35，三轮吞吐区间也有重叠。397B 的首 token 延迟降低 18.01%，TPOT 中位数从 29.93 升至 30.43 ms（+1.68%），两侧实际最大 decode batch 均为 10。Qwen 的 FP8 行在同一 35B checkpoint 上显式启用 `FP8_PER_BLOCK`。GLM 使用官方 block-FP8 权重，DeepSeek 使用原生 FP4 路由专家。GLM 与两款 DeepSeek 均设置 `--fp8_kv_cache 1`。V4.1 两侧使用相同的私有 216 GiB 共享内存加载 Engram。

### 64K / 128K 输入

| 模型 | TP/EP | 并发 × 输入 / 输出 | 最大实际 decode batch 前 / 后 | 输出 tok/s 前 → 后 | 吞吐增益 | TTFT P50，ms 前 → 后 | TPOT P50，ms 前 → 后 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V4-Flash | 2/2 | 16 × 65536 / 256 | 15 / 15 | 4.60 → 9.98 | +117.13% | 466457 → 214190 | 1462.94 → 682.28 |
| DeepSeek-V4.1-Flash | 4/4 | 16 × 65536 / 256 | 14 / 15 | 2.96 → 5.39 | +82.38% | 730028 → 398025 | 1929.38 → 1248.28 |
| GLM-5.3 | 4/4 | 16 × 65536 / 256 | 15 / 15 | 6.62 → 7.13 | +7.71% | 324647 → 300102 | 1012.88 → 938.93 |
| Qwen3.6-35B-A3B BF16 | 1/1 | 16 × 65536 / 256 | 8 / 8 | 52.51 → 62.87 | +19.74% | 36881 → 30521 | 70.11 → 56.48 |
| Qwen3.6-35B-A3B BF16 | 1/1 | 16 × 131072 / 256 | 8 / 8 | 21.73 → 29.32 | +34.94% | 92514 → 67781 | 160.25 → 121.11 |

DeepSeek 和 GLM 各长档每侧测一个完整请求波次。V4 两侧真实 decode 均为 1 条和 15 条各 255 步。V4.1 基线为 2 条和 14 条，优化后为 1 条和 15 条，各执行 255 步。Qwen3.6 BF16 每侧测两轮，使用旧、新和新、旧的配对顺序，prefill chunk 为 2048。64K 输入的两次候选值为 63.48、62.26 tok/s，128K 为 29.21、29.43 tok/s。两组长度在四次正式服务测量中的逐请求输入和输出哈希均匹配。GLM 两侧处理了全部 1,048,576 个输入 token，调度日志均记录到 512 个 prefill 步，实际 decode 为 1 条和 15 条各 255 步。两款 DeepSeek 和 GLM 本轮整模最长测至 65,536，131,072 的整模数据来自 Qwen3.6-35B。按 GLM 的实测页布局，保留 16 条 131,072 输入并各生成 256 token，单卡 KV 需要 105.56 GiB，超出本次 TP4 加载权重和捕获 graph 后的剩余显存。

## 算子测量

基线和候选在同一卡使用相同输入交替重放 CUDA Graph。耗时取多轮中位数。以下为本卡算子耗时，TP/EP 服务的实际吞吐见上表。

### DeepSeek V4 / V4.1 Flash 的 MXFP4 专家

性能分析显示，V4.1 在 16 行输入下，专家的两次投影合计约 856 µs。原实现为两个相邻的 K 元素分别读取、展开同一个字节。新实现沿连续的 K 维每次读取一个字节，用一条原生转换指令得到两个 FP16 值，再按原来的每 32 个 K 元素做点积、缩放和 FP32 累加。算子表按两份 checkpoint 的实际本地分片形状构造随机 packed 权重和路由，计时包含完整本地专家路径，取 9 轮中位数，每轮重放 8 次 graph。14 组几何与路由比较均逐位一致，另覆盖相同请求单独运行和混批的情况。[NVIDIA PTX 成对 FP4 转换](https://docs.nvidia.com/cuda/archive/12.8.2/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)

| 本地专家分片 | 16 行，µs 前 → 后 | 加速倍数 | 512 行，µs 前 → 后 | 加速倍数 |
| --- | ---: | ---: | ---: | ---: |
| V4-Flash，TP2/EP2 | 1447.44 → 425.18 | 3.40× | 6835.99 → 1755.92 | 3.89× |
| V4.1-Flash，TP4/EP4 | 1264.80 → 327.66 | 3.86× | 11847.16 → 2470.04 | 4.80× |

### GLM-5.3 稀疏 MLA

当 query 和本地头数较少时，每个 CTA 串行遍历 2048 个入选位置，GPU 中有大量 SM 空闲。本轮把固定顺序的 QK 打分分给更多 CTA，再按原顺序做 softmax 和 PV。较大 batch 使用单次内核以节省中间流量。分阶段路径最多使用 8 MiB 的临时 FP32 分数。这里有两处影响逐位一致的细节，即同一批 key 的 FP32 求和树，以及概率转为 BF16 后参与 PV 的舍入。原始页表转换计入下表。两种长度均实际寻址分散在 64K 或 128K 范围内的 2048 个位置。[FlashMLA 的 FP8 稀疏注意力实现说明](https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20250929-hopper-fp8-sparse-deep-dive.md)

| TP4 每卡 16 头，FP8 KV | 64K，µs 前 → 后 | 加速倍数 | 128K，µs 前 → 后 | 加速倍数 |
| --- | ---: | ---: | ---: | ---: |
| Decode，16 个请求 | 665.41 → 122.96 | 5.41× | 666.39 → 124.37 | 5.36× |
| Decode，64 个请求 | 757.16 → 361.45 | 2.09× | 758.02 → 361.69 | 2.10× |
| Decode，128 个请求 | 763.11 → 711.73 | 1.07× | 764.35 → 712.50 | 1.07× |

同一容器中的原生 FlashMLA 稀疏 FP8 接口在 TP4 的每卡 16 个 Q 头下返回 `Unsupported h_q: 16`。改用 64 头后能执行，标准 FP8 量化输入上的 BF16 输出与旧 BI 有逐位差异，因此本轮保留原 BI 的归约顺序。

36 组 FP8/BF16、固定/混合长度和分发边界的输出均与基线逐位相同。生产 FP8 KV 的 18 组固定长度用例均提速。补充的未压缩 BF16 KV 混批用例中，个别耗时增加 2.7%–4.1%。

### Qwen3-8B 的 dense MLP

8B 的 gate/up 和 down 投影分别是 4096 → 24576 和 12288 → 4096。按行数和投影宽度选择 persistent GEMM 的 M/N 分块、warp 数及流水线级数。每个输出仍以相同顺序累加 64 元素的 K 分块。128 行时，两次投影分别从 144.86 降到 44.82 µs、从 98.44 降到 63.94 µs。2048 行时分别为 663.62 → 309.43 µs、388.53 → 162.76 µs。三个随机种子的完整 FP32 和 BF16 输出均逐位相同，覆盖 1–2049 行、偏置、单行与混批以及 CUDA Graph 更新输入。[Triton persistent matmul](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)

### Qwen 的 paged GQA

大块 prefill 将共享一个 KV 头的相邻 Q 头打包，每次加载 K/V 后供两个头复用。128 维头显式保留原来先对两个连续 32-key 分片分别求和、再相加的 FP32 顺序。256 维头的小批量 decode 把互不重叠的 V 输出通道分给多个 CTA，保持每个输出通道遍历 KV 的顺序。计时为 7 轮，每轮 4 次重放。12 组测试均在更换页映射和上下文长度后逐位相同。[FlashAttention 的 PackGQA](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/pack_gqa.h) · [Triton fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)

| 本卡几何与阶段 | 64K，ms 前 → 后 | 128K，ms 前 → 后 |
| --- | ---: | ---: |
| Qwen3-8B，TP1，2048 行 prefill | 5.65 → 3.33 | 11.42 → 6.71 |
| Qwen3-30B-A3B，TP1，2048 行 prefill | 5.46 → 3.30 | 11.35 → 6.64 |
| Qwen3.6-35B-A3B，TP1，2048 行 prefill | 7.30 → 4.03 | 14.82 → 8.16 |
| Qwen3.5-397B-A17B，TP4，2048 行 prefill | 3.65 → 2.02 | 7.43 → 4.10 |
| Qwen3.6-35B-A3B，TP1，16 请求 decode | 1.98 → 1.64 | 3.95 → 3.27 |
| Qwen3.5-397B-A17B，TP4，16 请求 decode | 1.96 → 1.64 | 3.91 → 3.26 |

Qwen3-8B、30B 两份 checkpoint 的原始上下文上限均为 40,960。这两行按实际头数构造长 KV 缓存，用于测量算子本身。实际服务负载见整模表。用同目录的 `qwen_attention_benchmark.py --baseline <旧 batch_invariant.py> --candidate <新 batch_invariant.py>` 可复现此表。`attention_test.py` 另外覆盖 1024 行 prefill 与短分块，以及 1、16、17 请求 decode 分发边界的逐位对照。

### Qwen BF16 MoE 的 prefill

对于大型 prefill，根据当前分块的路由数和本地专家数选择 M=64 的专家 GEMM，每个装入的权重分块供更多 token 使用。两次投影的 K 分块都保持 64，路由槽仍依序做 FP32 累加。每块平均不足 32 个路由的情况使用原分块，避免为稀疏的 decode 计算填充行。计时覆盖路由对齐、两次投影、激活和归约。改变路由并重放后，同时检查完整输出和批内固定请求。

| 专家分片，2048 个输入 token | 本卡 ms 前 → 后 | 加速倍数 |
| --- | ---: | ---: |
| Qwen3-30B，TP1/EP1 | 1.348 → 0.788 | 1.71× |
| Qwen3.6-35B，TP1/EP1 | 1.112 → 0.821 | 1.35× |
| Qwen3.6-35B，DP4/EP4 | 0.953 → 0.520 | 1.83× |
| Qwen3.5-397B，TP4/EP4 | 4.335 → 2.674 | 1.62× |

397B 的 TP4/EP1 分片继续使用原分块，测得 2.104 → 2.113 ms。表中为本地专家性能，跨卡通信计入整模表。

### Qwen3.6-35B 的 block-FP8 专家

在 16–32 行、支持的 SM103 专家几何和 CUDA Graph 路径上使用 DeepGEMM 的 masked grouped GEMM，按各专家实际获分配的行数计算。融合激活和后量化时，保留 contiguous 路径的 BF16 舍入点。最终测量包括 router 输入量化、两次专家投影和聚合。32 行随机路由从 214.49 降到 162.58 µs（−24.2%），集中路由从 168.37 降到 101.42 µs（−39.8%）。16 行随机路由为 141.99 → 132.26 µs（−6.9%）。小批量有代价，1 行为 43.78 → 44.06 µs（+0.6%），8 行为 89.49 → 94.44 µs（+5.5%）。计时为 9 轮，每轮 12 次重放。逐位对照包含两次专家投影、量化值、打包的 scale 和聚合输出。额外修正了极小输入在旧版两种输入量化内核中使用不同缩放下限的问题。对同一组量级约为 2⁻³⁵ 的输入，旧版在 1 行和 2048 行之间有 2048 个 FP8 字节和 4 个打包 scale 不同，修复后两项差异均为零。[DeepGEMM masked grouped GEMM](https://github.com/deepseek-ai/DeepGEMM#grouped-gemms-masked-layout)

## 复现算子对照

在同一 CUDA 环境中保留上一轮完成后的两个 Python 模块，`OLD_GQA` 指向上一轮的 `determinism/batch_invariant.py`，`OLD_MLA` 指向上一轮的 `cuda_mla_impl/batch_invariant_sparse_mla.py`。从仓库根目录运行以下命令。DeepSeek FP4 和 Qwen FP8 专家基准分别在同一执行器上选择软件解包或连续布局作为对照。

```bash
tests=rtp_llm/test/batch_invariant
python -m rtp_llm.test.batch_invariant.qwen_linear_benchmark --baseline "$OLD_GQA" --mlp-only
python -m rtp_llm.test.batch_invariant.qwen_moe_benchmark --prefill
python "$tests/qwen_attention_benchmark.py" --baseline "$OLD_GQA" --candidate rtp_llm/models_py/determinism/batch_invariant.py
python "$tests/glm_sparse_mla_benchmark.py" --baseline "$OLD_MLA"
python "$tests/deepseek_mxfp4_experts_benchmark.py" --models deepseek_v41 deepseek_v4 --rows 1 4 13 16 64 512 2048 --rounds 9 --replays 8
python -m rtp_llm.test.batch_invariant.qwen_fp8_moe_benchmark --profile
```
