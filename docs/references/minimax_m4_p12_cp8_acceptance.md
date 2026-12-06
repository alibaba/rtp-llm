# MiniMax M4 P1.2 CP8 acceptance

Acceptance run date: 2026-12-04.

## Deployment settings

| Role | Setting |
| --- | --- |
| 110 Prefill | CP8 / TP8 / PP1, `PREFILL_CP_KV_CACHE_SHARDED=1` |
| 113 Decode | DP8 / EP8 / TP1, `CACHE_STORE_TCP_WORKER_QUEUE_SIZE=4096` |

Set `CACHE_STORE_TCP_WORKER_QUEUE_SIZE=4096` in the 113 Decode process
environment before launch. This setting increases the existing receiver ARPC
work-item queue. The receiver still uses 32 workers and the source default
remains 500. At 500, the receiver reported a full queue and rejected work before
the RDMA transfer handler, returning ARPC code 12. With 4096, the acceptance
runs observed zero ingress rejects. This result applies to the tested workload
and receiver queue.

The Host Main KV acceptance used pinned DRAM and eager Decode with
`RTP_LLM_M3PRO_HOST_MAIN_BLOCKS=68000` on 113 Decode. The 1M run used
target-only decoding with speculative decoding disabled. A PP1 launch that
configures Host Main KV with CUDA Graph fails before loading weights. The W5
run used HBM Main KV, CUDA Graph, draft 7, and verify 5.

## Results

| Check | Result |
| --- | --- |
| Host Main KV with CUDA Graph startup protection | All 8 PP1 ranks rejected the configuration before weight loading. All 4 guard tests passed. |
| 1M separated Prefill/Decode | Correct retrieval at 1,048,511 input tokens. TTFT 82.94 s, TPOT 286.07 ms. |
| Post-token cancellation and same-rank recovery | 24/24 cancellations after two tokens and 24/24 immediate follow-up requests succeeded. All 8 controls succeeded. |
| W5 precision | 260/260 requests succeeded on the first attempt, and all output token arrays matched the prior P1.2 candidate. On the same samples, GSM8K changed from 193/200 to 189/200 and LongBench-E Passage Retrieval from 33.85% to 42.06% relative to `a6fc3817`. |
| W5 request latency at 16-way concurrency | After restarting Decode, 16/16 requests on the same rank completed with 4,093–7,948 input tokens and 24 output tokens each. Median end-to-end request duration was 2.215 s. |
| W5 Graph bucket 16 | A separate profile with 4,096 input tokens and 256 output tokens per request captured 16 active rows in Graph bucket 16. |

The original acceptance matrix exercised cancellation after token emission.
The follow-up below also exercised cancellation during the first KV load.

## CP8 Prefill with batch 24, 80K inputs, and 95.04% reuse

The isolated Prefill benchmark used the acceptance wheel on 110 with CP8,
sharded KV, `--reuse_cache 1`, `CP_FORCE_SINGLE_PREFILL=0`,
`--prefill_chunk_size 98304`, `SWA_POOL_BLOCKS=12500`, and a 13,760 MiB
runtime memory reserve. The 24 requests in each wave shared one cached prefix
and used distinct suffixes. Every request hit 76,032 of 80,000 input tokens
and computed 3,968 new tokens.

| Measurement | Result |
| --- | --- |
| Warm runs without profiling | 72/72 successful across three waves, with 95.04% reuse on every request |
| TTFT p50 across the three waves | 2.286–2.306 s |
| Wave duration | 2.301–2.321 s |
| Throughput of newly computed tokens | 41.0–41.4k tokens/s |
| First cold batch-24 run | TTFT p50 was 24.71 s. The first batch triggered a new FMHA JIT specialization. |

A separate warm profile confirmed that one CP8 Prefill forward processed all
24 requests and 95,232 new tokens. The rank-0 Prefill scope lasted 2.245 s,
with 98.3% GPU activity in the sampled GPU window. Compressed Index Score
(814 ms) and sparse FMHA (484 ms) accounted for the largest GPU kernel totals,
followed by MegaMoE (339 ms), AllGather (40 ms), and FP16 Index TopK (37 ms).
Kernel durations are cumulative for this rank and can overlap.

In the separate 80K single-request trace, the longest AllGather took
237.95 ms on rank 0. Rank 7 entered the matching collective 237.90 ms later,
and the two ranks completed within 1 microsecond of each other. This trace
shows that the long collective interval was dominated by waiting for rank
arrival.

## Review follow-up

The follow-up wheel SHA-256 is
`f2e7049e0b326351b4175efb7705256d35927e2a9ca9ec69090129f2335b50ea`.
Both 110 and 113 used this wheel. The production code change replaces the
speculative sampler's full DEBUG logits dump with tensor metadata.
The Indexer, Index Cache, and VL routing tests now have Bazel targets.

- **Targeted tests.** All 16 Python cases passed against the installed wheel,
  covering FP16 TopK including tied-score membership and padding, Index K
  rollback, VL routing, and Host Main KV. At the cutoff, the TopK test checks
  valid, unique membership among equally scored pages. It does not assert
  a specific tie ordering across implementations. Five native RDMA
  cancellation tests passed. The new controlled test cancels after issuing the first READ, verifies
  that the task stays in flight until its completion callback, then successfully
  reuses the same destination for the next transfer.
- **W5 cold-process rerun.** The original wheel completed all 16 requests in
  0.67–4.01 s on a fresh process. The follow-up wheel passed all 6 boundary
  requests at 4K and 80K and completed the 16-way wave in 0.75–3.99 s
  (median 2.234 s). The rare first-run slowdown did not recur in either run.
- **DEBUG transfer regression.** A 4,096-input, 256-output profile on the
  follow-up wheel confirmed live batch 16 and completed all 16 requests. The
  prior DEBUG profile copied about 64 MB of logits to pageable host memory per
  step. The follow-up trace recorded zero device-to-host copies larger than
  100 KB. The DEBUG sampler still spent about 1.05 s in input gathering across
  four profiled steps.
- **Frozen W5 precision.** All 260 requests completed without transport
  errors. All 260 output token arrays matched the original acceptance
  wheel. GSM8K scored 189/200 and LongBench-E Passage Retrieval scored 42.06%.
- **Live READ cancellation spot check.** One of three 80K attempts captured a
  successful physical READ callback 0.968 ms after the client accepted
  cancellation. The next same-rank 4K P/D request completed in 1.667 s.
  The other two attempts captured no READ before the probe timed out.
  The first immediate follow-up timed out at the client after 47.36 s,
  and the second completed in 8.42 s. This spot check establishes one
  observed recovery and leaves long-tail recovery under repeated
  production traffic unverified.

## Draft window follow-up candidate

Candidate wheel SHA-256
`3a8e9664505983c8a661e07edb786cc77f126088d72f0c9b7a31141b1ada4bcc`
was verified on 110 and 113. With the window pool configured on both roles,
CP8 Prefill publishes rank-owned BF16 draft pages under
`m3pro_dspark_window`. Decode allocates a private SWA pool and requests only
the final logical window. The planner selects this suffix before assigning
pages by CP ownership. Target cache hits leave the draft transfer eligible.

The native transfer planner ran 64 tests, including exact coverage of the
short, 80,000-token and partial-page cases with eight source ranks. The
installed model's five KV configuration tests passed. The live 110 peer
reported TP8 and CP8, with one draft layer on the 16-token, round-robin FULL
group. At a 2,048-token draft window, an 80,000-token request plans 129 draft
pages across eight owners out of the original 5,000 pages. The wheel also replaces the per-stream DEBUG dump of the full batched sampler history
with one metadata record per step. The previous DEBUG trace spent 252–270 ms
per step formatting those duplicate dumps on batch 16. The original
first-wave incident used INFO and requires independent evidence.

The 113 Decode candidate failed twice while materializing weights. Other
processes occupied device memory on the failing GPUs. One competing workload
used 157,386 MiB on GPU 3. The same candidate and matching target/draft config
hashes were verified on the alternate L20D node 112, paired with CP8 Prefill
on 110. These numbers describe 112 only.

| W5 Graph run on 112 | Result |
| --- | --- |
| 4K and 80K boundary requests, plus six warm requests | 12/12 completed, no Decode reuse, actual draft rounds |
| Three 16-request INFO waves | 48/48 completed |
| Whole-request wall time by wave, min/median/max | 0.607/7.032/7.172 s, 0.650/4.964/5.085 s, 0.645/2.503/2.677 s |
| INFO cancel and immediate same-rank 4K follower | 6/6 caller cancellations handled, all followers completed in 1.822–2.061 s |
| DEBUG READ-triggered cancel and same-rank follower | 6/6 followers completed in 1.121–1.442 s. Each canceled request had a matching READ whose posting log and successful callback bracketed the cancellation. |
| Cancel after first output and immediately follow on the same rank | Three pairs passed. The three followers completed in 0.553–0.592 s. |

The posting and completion timestamps bracket the READ submission, whose
exact acceptance timestamp is unavailable. All six DEBUG followers also
recorded successful P2P READ completion. The rare historical INFO stall did
not recur. Repeated recovery and the DEBUG formatter improvement do not
establish the root cause of the historical INFO stall.

The same wheel completed all 260 frozen W5 precision requests on 110→112 in
eager Host Main KV mode without a transport failure. GSM8K was 189/200 and
LongBench-E Passage Retrieval was 42.06%, matching the earlier scores. All
60 LongBench outputs and 197/200 GSM8K outputs were token-identical. The
other three GSM8K outputs retained their reference scores. The historical
wide and synthetic 80K token comparisons changed both the node and Prefill
batching/chunk configuration, so those comparisons combine several effects.

The single-rank capacity test uses eager Decode and Host Main KV. The original
HBM budget cannot hold target Main KV and compressed Index K for 16 independent
80K histories, even with the draft window enabled. The Host Main KV startup
guard still rejects CUDA Graph. W5 Graph validation uses HBM separately.
On 112, the idle rank reported 554,240 logical KV tokens in Graph mode and
1,407,984 in eager mode with 88,000 Host Main KV blocks. The first synchronized
80K wave allocated the target KV for all 16 streams. Four completed 1,024
output tokens with zero Decode reuse. Twelve failed during Prefill sender RPC
submission with `ARPC_ERROR_POST_PACKET` on Main KV or Index routes. This
run establishes admission capacity and exposes a handoff failure at the load
burst. Two subsequent waves staggered request arrivals by 1.5 seconds to
reduce the number of concurrent handoffs. Both waves completed 16×80K with
512 output tokens per stream, actual W5 drafting and zero Decode reuse. In
the first wave, four Prefill requests hit 79,872 cached tokens from the
preceding wave and the other twelve hit 76,032. The second wave used new
suffixes, and all sixteen requests hit 76,032 tokens (95.04%).

| Confirmed uniform Prefill-reuse wave on rank 0 of 112 | Result |
| --- | --- |
| Server-observed peak RUNNING requests with 80,000 input tokens | 16 |
| Overlap between the first and last output across all 16 streams | 10.205 s |
| TTFT p50 and TPOT p50 | 1.437 s and 61.95 ms |
| Whole wave, including staggered arrival | 53.325 s |
| Output throughput during the overlap | 263.70 tokens/s |

The tested window configuration uses CP8 sharded Prefill, unsharded Decode,
and reverse P2P writeback disabled. The independent review confirmed the
forward CP8 ownership and partial-page alignment. It found unsupported
combinations with unsharded Prefill draft windows under target tree reuse and
with Decode-to-Prefill writeback enabled.

The original 1,048,511-token cold retrieval prompt also passed on the same
wheel, with 110 CP8 Prefill and 112 eager Decode. Decode initially rejected
the input because the rank-wide KV capacity was 996,400 tokens at 16,000 MiB
runtime reserve. Reducing the eager Decode reserve to 14,000 MiB raised the
agreed capacity to 1,087,984 tokens. The retry returned `318507`, with 112.72 s
TTFT and 276.97 ms TPOT. Each CP rank recorded two FMHA forward
specializations, one page pack/plan specialization and one map specialization
over the full request. The tracked compilation events spanned 27.39 s.
This was the original target-only 1M configuration.

The same wheel passed the four media checks on 110→112 VL P/D. Both single
images, the ordered image pair, and the video returned HTTP 200 and the
expected answers, with zero reuse and P/D confirmed. Token accounting
reported 146 tokens per single image, 292 for the pair, and 462 for the
video. The pure-text VL control returned the same answer as the earlier
baseline and still failed its instruction-following assertion.

## Open items

- **Open — Synchronized single-rank 16×80K handoff.** The original W5 HBM/Graph
  setup reported 297,488 KV tokens per rank. The tuned test setup reported
  487,920. The follow-up test reached 584,368 tokens per rank with
  `--max_generate_batch_size 16`, `SWA_POOL_BLOCKS=1024`, and 13,760 MiB
  of runtime reserve. Its KV budget was 13,661 MiB. The target's Main KV and
  compressed Index K alone require about 23,076 MiB for 1,280,000 independent
  input tokens before draft, tail, alignment, or generation headroom. There is
  no valid single-rank result on the original HBM deployment. Eager Host Main
  KV on 112 supports 16 concurrently generating 80K streams with staggered
  admission. Synchronized handoff is still open because the first burst
  returned 12 Prefill sender errors.
  An eight-rank comparison with two requests per rank hit Prefill Index-tail
  admission pressure on cold inputs. With a cached Prefill prefix, the
  comparison encountered a connection failure before RDMA READ dispatch.
- **Open — First W5 wide-run tail latency.** The initial 16-request wave took
  122.58–487.37 s without receiver ingress rejects. A clean-process reproduction
  of the same workload completed in 0.62–4.15 s. The original slow trace showed
  about 66 ms of GPU activity across 106.8 s, with long host-side gaps in draft
  sampling and proposal forward. The exact cause and its effect on production
  tail latency remain unresolved.

The original acceptance wheel ran on both roles. Its SHA-256 is
`ddcdac08bee9a77aa14a2c0a16049cf200a7a8b51d6d4ea9904dbb6cb5750d75`.
It was built from the M4 changes on `a6fc3817`. The published branch also
contains three pre-existing FlexLB commits. The tested wheel predates the
combined branch commit.

## Upgrade and rollback for the draft-window transfer protocol

The draft-window protocol v1 is a P/D group contract. Drain traffic before
switching either role and restart both roles with the same version. Roll back
by restoring the previous P and D wheels together and rebuilding their caches
before routing traffic. A v1 worker rejects a peer whose protocol version
differs.

M4 uses 16-token KV pages by default. Rebuild the KV caches when changing
page size or binary version. The model configuration comes from the 68-layer
checkpoint. Remove the obsolete `M3PRO_NUM_LAYERS_OVERRIDE` deployment value.

The RDMA listener is assigned at worker base port plus 4. The launcher
validates that this port is within the worker's reserved port interval and
within 1 to 65535. Use a worker stride that reserves the listener for each rank.

The default DSpARK verify mode uses the static width. Optional confidence
budgets require CUDA Decode with PP1, TP1, and the full target sampling
stride. An explicit budget of 0 verifies only the anchor. The maximum budget
uses the static full width. Intermediate values allocate proposal rows by
confidence.
