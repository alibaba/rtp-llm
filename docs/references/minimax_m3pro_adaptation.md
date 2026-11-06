# MiniMax-M3Pro adaptation design, progress, and execution plan

Last updated: 2026-11-06

Status: operator-level adaptation in progress. The configuration, checkpoint
mapping, cache codecs, sparse attention pipeline, native per-head Top-128, and
NVFP4 MoE execution slices exist. A registered RTP-LLM model, full-checkpoint
forward, CP4/DP deployment, DSpark, and serving/performance acceptance do not
yet exist. This document deliberately separates implemented code, measured
component evidence, design proposals, and unverified production gates.

## 1. Scope and source identity

The adaptation uses the live checkpoint as the architecture and quantization
authority:

```text
/mnt/hf3fs/3fs/liukan.lk/models/MiniMax-M3-Pro-NVFP4-private/
```

The checkpoint tensors and `config.json` take precedence over the checkpoint
directory name, the M3 Pro design PDF, and historical MiniMax-M3.1 source. The
PDF and M3.1 implementation remain useful for shape and algorithm candidates,
but they cannot override a conflicting tensor layout or quantization field.

The current source identity is:

| Role | Repository | Branch | Baseline |
| --- | --- | --- | --- |
| Open-source implementation | `foundation_models/rtp-llm-github` | `feature/minimax_m3pro` | `main@f81f777a18bf9b1013f4126f547b62bfad7aec3b` |
| Internal integration, not yet ported | `foundation_models/RTP-LLM` | `feature/minimax_m3pro` | `main-internal@29f7f01fcb50310bfa2c35a945a50354e433d398` |
| Historical functional reference | RuixuanZhang06 RTP-LLM | `feature/minimax_m31_main` | reference only |
| Historical test-shape reference | internal RTP-LLM | `feature/minimax_m31_main` | reference only |

Development and component validation use the user-selected
`ruixuan.zrx_M3PRO` container. The current Python runtime is 3.10.9. Runtime
package and native-library identity must be captured again before model-level
validation because the working environment is not yet identical to the final
dependency lock.

## 2. Model passport

### 2.1 Checkpoint inventory

The checkpoint index contains 144 complete safetensors shards, 297,227 tensors,
and 1,574,933,911,042 serialized tensor bytes. Header inspection found no
missing indexed tensor. The serialized checkpoint is approximately 1.432 TiB;
the expert tensors dominate storage.

The checkpoint contains language, vision, multimodal projector, and DSpark
weights. The current code in this change concentrates on the language-model
target path. Vision/projector integration is not yet implemented or validated.

### 2.2 Text model structure

| Property | Checkpoint value |
| --- | --- |
| Decoder layers | 68 |
| Hidden width | 7,168 |
| Vocabulary | from live `text_config.vocab_size` |
| Attention | 128 query heads, 1 shared KV head |
| Query/key head width | 256 |
| Value width | 192, aliased from the non-RoPE portion of shared K |
| RoPE | tail-position YaRN, 64 rotary dimensions |
| Sparse attention | every layer |
| Sparse page | 16 tokens |
| Sparse selection | Top-128 blocks independently for each of 16 index heads |
| Index dimension | 128 |
| Dense layers | layers 0-3 |
| Dense intermediate width | 20,480 |
| MoE layers | layers 4-67 |
| Routed experts | 384 per MoE layer |
| Active routed experts | Top-4 per token |
| Shared experts | 1 |
| Expert intermediate width | 5,120 |
| Router | sigmoid score, correction bias, normalized Top-4 |
| DSpark target layers | `[5, 20, 36, 52, 68]` |
| DSpark block size | 7 |

There is no independent language-model `v_proj`. The first 192 non-RoPE
channels of the shared K representation provide V. Introducing a separate V
projection or V cache would change the model and double part of the persistent
cache traffic, so the loader rejects a checkpoint that unexpectedly contains
`self_attn.v_proj.weight`.

### 2.3 Quantization contract

Quantization is mixed by tensor role and must not be represented by one global
"FP8" or "NVFP4" label:

| Tensor role | Persistent format | Scale/layout | Compute target |
| --- | --- | --- | --- |
| Ordinary projections | E4M3 | UE8M0/U8, one scale per 32 K elements | MXFP8 x MXFP8 GEMM, BF16 output |
| Routed MoE weights | packed NVFP4 | E4M3 group scales plus FP32 global/input scales, group 16 | DeepGEMM NVFP4 MegaMoE |
| Main K/V cache | opaque U8 page containing E4M3 payload | one FP32 token scale | sparse attention dequantizes inline |
| Index-K cache | packed E2M1/NVFP4 payload | one E4M3 scale per 16 values | index score reads packed cache directly |
| Index query | runtime Q4/E2M1 | one E4M3 scale per 16 values | block-score kernel |
| Activations and output | BF16 unless explicitly quantized at an operator boundary | operator-owned | BF16 accumulation/output contract |

The source dependency is updated to the DeepGEMM 2.8.2 build that exposes the
required MXFP8 and NVFP4 MegaMoE interfaces. Before E2E acceptance, the imported
wheel path and version must match the lock; a compatible-looking function in a
different local DeepGEMM build is component evidence only.

## 3. Intended model execution

### 3.1 Layer data flow

For token rows `T`, a target decoder layer is designed to execute as follows:

1. Apply the checkpoint RMSNorm to hidden states `[T, 7168]`.
2. Produce the main Q/K and index Q/K projections using checkpoint MXFP8
   weights and 1x32 scales. Main Q is `[T, 128, 256]`; shared K is
   `[T, 1, 256]`; index Q is `[T, 16, 128]`; index K is `[T, 1, 128]`.
3. Apply Q/K normalization and tail-position YaRN RoPE to the exact dimensions
   declared by the checkpoint. The indexer lookahead source is
   `pre_ffn_norm`, starts at layer 2, and spans two layers.
4. Quantize and write main K and index K into separate 16-token opaque cache
   pools. Main K owns the value channels; there is no separate V write.
5. Quantize each index-query head, score its visible logical KV blocks, preserve
   forced initial/local blocks, and select 128 block IDs independently for each
   of the 16 index heads.
6. Map each group of eight Q heads to one index head, read the selected physical
   pages through the request block table, compute FP8 sparse attention, and
   return BF16 `[T, 128, 192]`.
7. Flatten the attention result to `[T, 24576]`, apply the MXFP8 output
   projection `[7168, 24576]`, and add the residual.
8. Layers 0-3 execute the dense SwiGLU-OAI path. Layers 4-67 route each row to
   four of 384 packed NVFP4 experts, execute the shared expert, combine the
   outputs, and add the second residual.

The exact residual/norm order, indexer lookahead state, router normalization,
and SwiGLU-OAI constants still require a reference-aligned eager forward. The
component code enforces the known checkpoint shapes but does not itself prove
the full layer ordering.

### 3.2 Main GEMM shapes

The important unsharded language-model shapes are:

| Operation | Weight shape `[N,K]` | Typical activation shape |
| --- | --- | --- |
| Fused main/index projection candidate | `[35200,7168]` | `[M,7168]` |
| Attention output projection | `[7168,24576]` | `[M,24576]` |
| Dense gate/up | `[40960,7168]` | `[M,7168]` |
| Dense down | `[7168,20480]` | `[M,20480]` |
| One expert gate/up | `[10240,7168]` | routed `[Me,7168]` |
| One expert down | `[7168,5120]` | routed `[Me,5120]` |

The present implementation keeps checkpoint tensors attributable instead of
introducing a fused serialization format prematurely. Fusion is a later
candidate only after the full model trace shows exposed launch, conversion, or
memory cost and a producer-to-consumer benchmark proves a gain.

## 4. Cache, Prefill, Decode, and PD ownership

### 4.1 Physical cache representation

Each layer owns two opaque cache groups:

| Cache tag | Bytes per token | Contents |
| --- | ---: | --- |
| `m3pro_kv` | 260 | 256 E4M3 K bytes and one FP32 token scale |
| `m3pro_index_k` | 72 | 64 packed E2M1 bytes and eight E4M3 group scales |

Across 68 layers this is 22,576 bytes per token before allocator metadata. An
80K-token request therefore needs approximately 1.682 GiB of physical main and
index cache. At Decode batch 32, cache payload alone is approximately 53.83 GiB
per request-owning DP rank. Admission must budget persistent weights, cache,
Graph pools, MoE buffers, attention workspaces, and runtime reserve together.

The cache writer publishes both tagged groups for every layer. A one-sided
store plan is rejected because transferring main K without index K, or the
reverse, makes Decode selection and attention observe different token state.

### 4.2 Prefill design

The functional target is CP4 Prefill:

- one prompt is partitioned over four context-parallel ranks;
- every rank owns its token segment and the cache pages produced for it;
- per-head selection retains logical request block IDs and is translated through
  the physical block table;
- sparse attention produces rank-local partial output and normalization state,
  followed by a mathematically correct cross-CP merge;
- empty shards, 16-token page tails, forced blocks, and changing prompt lengths
  use the same collective order on every rank;
- P-to-D transfer sends both opaque page groups plus page-table/sequence
  metadata without first gathering the entire cache through CPU or rank 0.

The current sparse operator is a single-rank paged implementation. CP4 partial
softmax/LSE merge and CP-aware page ownership remain design work.

### 4.3 Decode design

Decode is request/data parallel first. Each Decode DP rank owns complete cache
and DSpark state for its assigned requests. The hot step should be captured in a
CUDA Graph with stable buffers and changing device-side inputs:

1. obtain the next live rows and positions;
2. run index-Q quantization, index score, and per-head Top-128;
3. run sparse attention against local opaque cache pages;
4. execute dense/MoE blocks;
5. run DSpark proposal and target verification when enabled;
6. commit accepted target/draft state and cache writes;
7. sample and publish committed tokens.

Graph capture must distinguish capacity from live rows. Padded rows must neither
write cache nor change router, sampling, or DSpark state. Workspace ownership
must support concurrent requests and Graph replay without per-step allocation or
host scalar reads.

### 4.4 PD-fusion and separated PD

The first four-GPU component validation uses PD fusion: each rank owns both
Prefill and Decode phases and reuses the same local cache. This is useful for
cache lifetime, operator composition, four-rank participation/synchronization,
and Graph replay, but it does not exercise model collectives, cross-role
transport, or the serving scheduler.

The next transport slice is local P2+D2: ranks 0-1 create both opaque page pools,
send them to ranks 2-3, and the Decode ranks verify cache checksums before
replaying the sparse operator. Production PD must replace this diagnostic NCCL slice with
the selected RTP-LLM cache-transfer protocol, explicit request ownership,
readiness, timeout/retry behavior, and actual frontend/backend routing.

## 5. Parallelism and deployment recommendation

The checkpoint is too large for a useful four- or eight-card full-model plan if
expert weights, KV capacity, Graph pools, and operator workspaces are considered
together. Context parallelism does not shard expert weights, and Decode TP adds
latency and duplicates request cache unless required by capacity.

With no card-count restriction, the recommended first full-scale baseline is:

| Pool | Logical topology | Cards | Reason |
| --- | --- | ---: | --- |
| Prefill | `TP2 x CP4 x DP2`, group-wide `EP16` | 16 | CP4 reduces long-context work per prompt, DP2 admits two prompts, TP2 shares non-expert projections, EP16 provides weight headroom |
| Decode | `TP1 x DP16`, group-wide `EP16` | 16 | maximizes request parallelism and avoids per-token TP collectives while keeping expert storage manageable |
| First full PD baseline | one P16 plus one D16 | 32 | simplest attributable P/D functional and capacity baseline |
| P-heavy throughput unit | two P16 plus one D16 | 48 | typical 80K-input/256-output workloads expose more Prefill work; final ratio must be measured |

If an external serving contract requires exactly eight Decode data-parallel
lanes, use `TP2 x DP8` over 16 cards as the compatibility topology. It is not
the preferred latency topology because every Decode token pays TP communication
and KV may be replicated across the TP pair.

For extreme TTFT rather than throughput, a P32 pool using `TP4 x CP8 x DP1`
and `EP32` is a later candidate. Pipeline parallelism is not the first choice:
68 sequential layers, Decode bubbles, DSpark state, and CUDA Graph boundaries
make PP scheduling more complex than expert sharding plus modest TP/CP.

Length-aware Prefill pools are a production optimization candidate, not a
current setting. Candidate buckets are CP1 for short prompts, CP2 for medium,
CP4 for long, and CP8/CP16 for very long prompts. Boundaries must come from
matched Prefill measurements and capacity, not fixed assumptions.

## 6. Implemented code map

### 6.1 Configuration and loading

- `rtp_llm/models/minimax_m3pro_config.py` validates the live architecture,
  sparse geometry, YaRN RoPE, mixed quantization, router, and DSpark fields.
- `rtp_llm/models/minimax_m3pro_kv_cache.py` defines the two opaque cache groups.
- `rtp_llm/models/minimax_m3pro_weights.py` maps attention, indexer, dense,
  shared-expert, and routed-expert checkpoint tensors without inventing V.
- `rtp_llm/config/quant_config.py` adds a distinct MXFP8 1x32 configuration so
  packed NVFP4 expert tensors are not accidentally passed through the ordinary
  FP8 blockwise loader.

### 6.2 Operators

- `mxfp8_linear.py` consumes serialized E4M3 weights and U8 scales, with a CPU
  oracle path and a FlashInfer/DeepGEMM CUDA path.
- `dense_mlp.py` implements dense/shared SwiGLU-OAI using the MXFP8 projection.
- `cache_codec.py` writes and reads the main and index cache formats directly.
- `indexer.py` quantizes 16 index-query heads, scores paged index K, and writes
  allocation-free Top-128 outputs for Graph replay.
- `attention.py` implements the paged sparse attention reference, direct path,
  and split/reduce path with caller-owned workspaces.
- `moe_pack.py` packs BF16 rows and router outputs for NVFP4 MegaMoE.
- `moe.py` adapts prepacked checkpoint experts to DeepGEMM, splits the 5,120
  intermediate dimension into supported parts, reuses persistent buffers, and
  adds Prefill chunking for rows above the kernel capacity.
- `topk_v3_k128` extends the native CUDA TopK path to fixed K=128, INT32 block
  IDs, returned values, current-stream execution, overlap validation, and
  unaligned score strides.

### 6.3 Narrow shared-framework extensions

`GenericMoeLayer` now exposes protected construction and execution hooks so the
model-local M3Pro layer can select its shared expert, routed expert executor,
activation, and arguments without forking the generic decoder implementation.
`GenericMoeModel.decoder_layer_cls` similarly permits a model-owned decoder
layer. Existing models retain the original default classes and calls.

## 7. Current progress and evidence

Evidence states use the optimization campaign vocabulary:

| Workstream | State | Evidence | Missing gate |
| --- | --- | --- | --- |
| Checkpoint passport | component-proven | all 144 shard headers and index inspected; model geometry/quantization recorded | shard checksums and loaded-runtime manifest |
| Config and cache descriptors | component-proven | CPU/native config probes produce 68 layers, 16-token pages, and `[260,72]` entries | registered model startup |
| Weight mapping | implemented | full required-key and dtype/shape mapping exists | full 144-shard load and destination coverage report |
| MXFP8 dense/shared path | component-proven on CPU | scale/shape tests and finite checkpoint projection slice | target CUDA wheel, numerical oracle, Graph and real shapes |
| Main/index cache codec | component-proven | CUDA round-trip, invalid-slot, page-planar, and changed-input Graph tests | integration with RTP cache allocation/PD lifecycle |
| Per-head index selection | component-proven | 16-head score semantics, forced-block tests, native K128 parity, non-default stream, Graph replay | reference-model intermediate comparison |
| Sparse attention | component-proven | FP32 oracle comparison, Top-128 Graph replay, 80K split path | real layer Q/K tensors, CP merge, model-level comparison |
| NVFP4 MoE | component-proven | input pack oracle and EP4 Graph execution | real checkpoint expert output oracle, load balance, full layer integration |
| PD fusion four-GPU slice | component-proven | local Prefill cache write followed by BS32/80K Decode Graph on four ranks | full model, scheduler, transport, request output |
| P2+D2 transport slice | implemented | diagnostic code sends both opaque cache pools and verifies checksums | recorded run artifact and production transport integration |
| Model registration/forward | not started | no production caller currently reaches the M3Pro modules | registered class, layer wiring, eager forward |
| CP4 Prefill | design | topology and ownership contract documented | numerical single-rank equivalence and collective tests |
| DP Decode service | design | DP-first ownership and Graph contract documented | service launch, routing, changing batches, health |
| DSpark | design/config only | checkpoint IDs and rank parsed | proposer/target state, accept/reject, commit/rollback |
| Quality and E2E performance | not started | no valid full-model runtime | deterministic generation, dataset score, matched perf test |

### 7.1 Four-GPU component measurements

The current four-GPU PDFusion sparse pipeline uses 80,000 cached tokens and 32
Decode queries per rank. Its captured boundary includes index-query quantization,
16-head block scoring, native Top-128, and sparse attention. Three recorded
replays were approximately 623.0-624.5 microseconds per rank. This is not model
Decode latency because projection, all 68 layers, MoE, DSpark, sampling, and
serving are outside the boundary.

The EP4 NVFP4 MoE slice uses 32 rows per rank and one local shard of 96 experts.
Its captured executor boundary measured approximately 110.4-110.9 microseconds.
The diagnostic uses zero packed weights and verifies finite zero output, so it
proves the EP4 layout, DeepGEMM call, and Graph lifecycle but not checkpoint
numerical accuracy or a production performance baseline.

Raw host artifacts are currently under:

```text
/data0/ruixuan.zrx/rtp_llm_dev/rtp_llm_m3pro/artifacts/pdfusion4_20261106/
```

The stable final rounds are `pdfusion4_sparse_attention_round3.log` and
`pdfusion4_nvfp4_moe_round3.log`. Earlier retry logs record bring-up failures and
must not be combined with the final measurements.

### 7.2 Current validation boundary

CPU-only revalidation on 2026-11-06 ran 27 focused tests: 13 CPU tests passed
and 14 CUDA tests were deliberately skipped with CUDA hidden. Existing GPU
artifacts cover the CUDA operator slices above. A prior Bazel build completed
`//:th_transformer_config`, and the native Top-128 symbol executed in the GPU
slice. The current Python import also showed a stale/partial native-library
symbol mismatch, so the source, rebuilt binary, installed package, and runtime
must be synchronized before the next model-level claim.

No current evidence proves:

- a registered M3Pro server can start;
- all checkpoint tensors load to the intended owner rank;
- one eager layer or full target forward matches the model reference;
- autoregressive cache progression produces correct tokens;
- CP4 or separated PD is numerically correct;
- DSpark acceptance, quality, TTFT, TPOT, or throughput;
- the M3.1 performance test has been ported and run against M3Pro.

## 8. Deferred SA2 integration

The `cuda_extension/main` SA2 kernel is intentionally not integrated in this
phase. Its current public contract has one selected-block vector per query,
whereas M3Pro requires 16 independent Top-128 selections per query. It also
expects contiguous KV and request-local offsets rather than RTP-LLM's opaque
paged main/index cache groups, and its wrapper/workspace lifecycle is not yet a
Decode Graph-safe production interface.

SA2 can be reconsidered only after it supports or is adapted for:

1. a `[query, 16, 128]` selection ABI;
2. paged-cache/page-table ownership or a measured quantized gather adapter;
3. CP partial output/LSE merge;
4. no hot-path device-to-host validation or dynamic workspace allocation;
5. one consistent JIT/wheel dtype and layout ABI;
6. checkpoint intermediate-tensor numerical validation.

Until then, the current Triton paged attention plus native Top-128 is the
functional bring-up path, not a final performance decision.

## 9. Next execution plan

### Phase A: faithful single-model path

1. Add the model class and registry entry for the exact checkpoint architecture.
2. Wire `configure_m3pro_model`, cache descriptors, `MiniMaxM3ProWeight`, the
   M3Pro decoder layer, cache writer, sparse attention, Dense MLP, and MoE layer
   into one production call chain.
3. Run a full tensor-manifest dry run and report missing, unexpected, duplicate,
   shape, dtype, destination owner, and shard transformations.
4. Establish an eager reference comparison for one dense layer, one MoE layer,
   Prefill, and multiple Decode steps. Compare norm, projection, index score,
   selected blocks, attention output, router, expert output, residual, logits,
   and cache state rather than relying only on the final token.

Acceptance: deterministic eager Prefill and multi-step Decode match the agreed
reference within dtype-specific tolerances, cache positions advance correctly,
and unsupported checkpoint variants fail explicitly.

### Phase B: target precision and full checkpoint load

1. Freeze the exact DeepGEMM, FlashInfer, Triton, CUDA, compiler, Python, and
   native RTP-LLM binary identity.
2. Load the complete checkpoint on a topology with sufficient EP/TP capacity.
3. Validate MXFP8 ordinary projections, real NVFP4 expert outputs, main/index
   cache quantization, tails, empty rows, and large-stride addressing against
   independent oracles.
4. Record persistent, peak, Graph, cache, MoE buffer, and workspace memory.

Acceptance: all tensors have one explained destination; real-weight outputs are
finite and reference-aligned; no silent precision/backend fallback occurs; the
memory ledger leaves the configured runtime reserve.

The module-local tests are currently exercised by direct `unittest` invocation;
only the cache descriptor test is enrolled in a Bazel target. Adding correctly
routed CUDA13/SM103 Bazel targets for the operator tests is pending and the
current component tests must not be described as CI-backed.

### Phase C: capacity-sufficient PD-fusion functional integration

1. Keep four GPUs for component and partial-chain validation only. Run the
   complete model in PD fusion on at least the capacity-sufficient 16-card
   topology described above, not on four cards and not only as isolated
   sparse/MoE operators.
2. Exercise short prompt, 16-token boundary/tail, long prompt, multi-step
   Decode, changing batch, EOS, and CUDA Graph changed-input replay.
3. Validate actual dispatch logs for the M3Pro cache, native Top-128, sparse
   attention, MXFP8, and NVFP4 paths.

Acceptance: complete requests return deterministic valid tokens, all ranks
finish without collective mismatch, cache checks pass, and the service drains
to healthy idle state.

### Phase D: CP4 Prefill

1. Implement CP page ownership and the partial sparse-attention merge.
2. Cover empty shards, uneven lengths, tails, forced blocks, and local/remote
   selected pages.
3. Compare CP1 and CP4 outputs using identical weights, prompt, precision, and
   cache representation.
4. Trace communication and compute overlap only after numerical equivalence.

Acceptance: CP4 logits/cache match CP1 within tolerance for the shape matrix;
collective order is stable; communication bytes and exposed wait are recorded.

### Phase E: Decode DP and DSpark

1. Bring up ordinary DP Decode before speculation.
2. Add stable CUDA Graph buckets and verify changing live rows/positions/cache.
3. Integrate DSpark target-layer hidden states, proposal, target verification,
   natural accept/reject, and state/cache commit/rollback.
4. Validate TP1xDP16 as the preferred topology and TP2xDP8 only when required
   by the serving contract or capacity.

Acceptance: per-rank request ownership is correct, padded rows are inert,
natural DSpark behavior is stable, output quality passes the agreed datasets,
and time per committed token is reported separately from proposal/verify cost.

### Phase F: separated PD serving

1. Preselect a D owner at Prefill admission.
2. Transfer both opaque cache groups and metadata directly to that owner.
3. Gate Decode on GPU-visible transfer completion; cover timeout, retry,
   cancellation, and partial failure without request migration races.
4. Run P16+D16 first, then measure whether the target workload needs one or two
   P16 pools per D16 pool.

Acceptance: all formal requests use separated PD routing, bytes/checksums and
request ownership match, no CPU/rank-0 full-cache gather is introduced, and
complete-request latency plus role health are recorded.

### Phase G: performance optimization

Port the M3.1 perf-test method to the M3Pro checkpoint. The initial typical
shape is 80K input, batch 32 per Decode rank, and 256 output tokens with CUDA
Graph and DSpark where applicable. Define every compared arm by source/runtime,
topology, precision, Graph buckets, sampling, cache policy, and request success.

Build a phase ledger for admission, Prefill, P-to-D transfer, Decode attention,
MoE, DSpark proposal/verify, sampling, and publication. Rank candidates by
exposed full-call saving times frequency. Initial candidates, subject to trace
evidence, are:

1. remove full score materialization or fuse score/Top-128 without losing
   per-head semantics;
2. tune sparse-attention split count and workspace for actual Decode batches;
3. fuse cache write/quantization and remove redundant payload/scale conversions;
4. tune MXFP8 projection shapes and activation quantization;
5. tune NVFP4 MegaMoE chunking, routing balance, and communication overlap;
6. eliminate Graph gaps, allocations, device-to-host reads, and metadata copies;
7. overlap CP/PD communication only where the dependency graph permits it.

Each candidate needs an independent oracle, real-shape operator/full-chain
measurement, explicit dispatch, fallback and Graph tests, a paired profiler-off
model/service A/B, and a separate trace showing the intended work disappeared.
A removed kernel or faster microbenchmark is not by itself an E2E win.

## 10. Submission and release boundaries

This change is an adaptation foundation, not a runnable-model or production
release claim. Submission requires focused tests, formatting/diff checks, and
independent RTP-LLM review of the scoped patch. Full model, quality, CP4, DP,
DSpark, separated PD, and performance gates remain explicitly pending after
this commit and will advance through the phases above.

The internal repository has not yet received a corresponding source pointer,
CI, perf-test target, launcher, or deployment configuration. Those changes
should follow only after the open-source model path has a reproducible full
checkpoint runtime and the required internal integration contract is known.
