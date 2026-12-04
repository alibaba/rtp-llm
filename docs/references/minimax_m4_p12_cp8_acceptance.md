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

The Host Main KV acceptance used pinned DRAM and eager Decode. A PP1 launch
that configures Host Main KV with CUDA Graph fails before loading weights.
The W5 run used HBM Main KV, CUDA Graph, draft 7, and verify 5.

## Results

| Check | Result |
| --- | --- |
| Host Main KV with CUDA Graph startup protection | All 8 PP1 ranks rejected the configuration before weight loading. All 4 guard tests passed. |
| 1M separated Prefill/Decode | Correct retrieval at 1,048,511 input tokens. TTFT 82.94 s, TPOT 286.07 ms. |
| Post-token cancellation and same-rank recovery | 24/24 cancellations after two tokens and 24/24 immediate follow-up requests succeeded. All 8 controls succeeded. |
| W5 precision | 260/260 requests succeeded on the first attempt. All output token arrays matched the prior P1.2 candidate. GSM8K scored 189/200 and LongBench-E Passage Retrieval scored 42.06%. |
| W5 wide batch | After restarting Decode, all 16 concurrent requests succeeded. Median request duration on the repeated workload was 2.215 s. A separate longer trace captured live batch 16 on Graph bucket 16. |

The first W5 wide run showed severe tail latency without receiver ingress
rejects. The repeat recovered after a Decode restart. The cause of the
first-run slowdown and production tail latency remain open. Cancellation while
the first RDMA transfer is in flight was outside this test matrix.

The same wheel ran on both roles. Its SHA-256 is
`ddcdac08bee9a77aa14a2c0a16049cf200a7a8b51d6d4ea9904dbb6cb5750d75`.
It was built from the M4 changes on `a6fc3817`. The published branch also
contains three pre-existing FlexLB commits. The tested wheel predates the
combined branch commit.
