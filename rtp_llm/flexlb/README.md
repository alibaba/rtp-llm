# FlexLB - Intelligent Load Balancer for AI Model Inference

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Java](https://img.shields.io/badge/Java-8+-red.svg)](https://www.oracle.com/java/)
[![Spring Boot](https://img.shields.io/badge/Spring%20Boot-2.7.1-brightgreen.svg)](https://spring.io/projects/spring-boot)

FlexLB is a high-performance, intelligent load balancer specifically designed for AI model inference workloads. It provides advanced load balancing strategies, request batching, caching mechanisms, and automatic failover to optimize the performance and reliability of AI service deployments.

## Features

- **Smart Load Balancing**: Multiple strategies including cost-based routing, shortest TTFT, and cache affinity
- **Request Batching**: Intelligent batching of inference requests to improve throughput
- **Advanced Caching**: KV cache management for improved performance
- **Health Monitoring**: Real-time worker health checking and automatic failover
- **Reactive Architecture**: Built on Spring WebFlux for high concurrency
- **gRPC Support**: Native gRPC client implementation for backend services
- **Metrics & Monitoring**: Prometheus metrics integration
- **Master Election**: ZooKeeper-based master election for high availability

### KVCM cache matching

In `FLEXLB_CONFIG`, the following `cacheMatching` section enables KVCM and selects both remote cache sources.

```json
{
  "cacheMatching": {
    "type": "KVCM",
    "topKHostCount": 3,
    "backendTypes": ["ST_TAIRMEMPOOL", "ST_EVENT_REPORT_L2"]
  }
}
```

KVCM ranks hosts by local prefix hits. For the first `topKHostCount` hosts, it also counts prefix blocks available from the selected remote sources. `ST_TAIRMEMPOOL` selects the shared Tair memory pool. `ST_EVENT_REPORT_L2` selects L2 cache on other nodes reachable via P2P. Either source can be selected independently. An empty list or a count of zero requests local matches only.

The defaults are three hosts and `["ST_TAIRMEMPOOL"]`. When upgrading, rename `globalKvsHostCount` to `topKHostCount`. Replace `enableP2p: true` with both sources as shown above. For `enableP2p: false`, use the default list. The previous field names are rejected.

## Architecture

FlexLB consists of four main modules:

- **flexlb-api**: Web layer providing HTTP endpoints and reactive web services
- **flexlb-common**: Shared utilities, data models, exception handling, and common configurations
- **flexlb-grpc**: gRPC client implementation for model service communication
- **flexlb-sync**: Core load balancing logic, scheduling strategies, and worker status synchronization

## Quick Start

### Prerequisites

- Java 8 or higher
- Maven 3.6+ (optional, project includes Maven Wrapper)
- ZooKeeper (optional, for master election)

### Build

This project includes Maven Wrapper, so you don't need to install Maven separately.

#### Using Maven Wrapper (Recommended)

**Unix/Linux/macOS:**
```bash
./mvnw clean package -DskipTests
```

**Windows:**
```bash
mvnw.cmd clean package -DskipTests
```

#### Using System Maven
```bash
mvn clean package -DskipTests
```

#### Maven Wrapper Benefits
- **Environment Consistency**: Ensures all developers use the same Maven version
- **Simplified CI/CD**: No need to pre-install Maven in build environments
- **Version Lock**: Project specifies the exact Maven version, avoiding compatibility issues

#### Maven Wrapper Files
The following Maven Wrapper files are included in the project (do not delete):
```
├── mvnw              # Unix/Linux/macOS script
├── mvnw.cmd          # Windows script
└── .mvn/
    └── wrapper/
        ├── maven-wrapper.jar        # Core Maven Wrapper JAR
        └── maven-wrapper.properties # Configuration file
```

### Configuration

`FLEXLB_CONFIG` is a required JSON environment variable. It configures scheduling,
delivery, routing, worker synchronization, and observability; file paths are not accepted.
The online loader accepts schema 3 only. Duplicate keys, unknown or inactive fields,
`null`, scalar coercion, numeric enums, and trailing JSON fail startup.

Executor and event-loop sizes take effect at process startup; changing them requires a restart.

| Setting | Schema 3 behavior |
| --- | --- |
| `dispatcher.maxInflightPerPrefillWorker` | Positive integer, default 2 in every mode. BATCH counts batches; NON_BATCH / DIRECT count requests reserved for delivery or still in flight. QUEUE waiting requests do not consume this limit; full workers remain eligible for cache-affinity selection. |
| `dispatcher.maxWaitingSizePrefillWorker` | Positive integer or `-1` (default, disabled). Pause delivery when Engine `waiting_query_len` plus locally reserved requests awaiting Engine acknowledgement reaches the limit. A matching Engine task report, terminal event or rollback releases the local charge. QUEUE placement remains available. Existing configurations may use `maxRunningSizePrefillWorker` as an alias. |
| `dispatcher.smoothPrefillDispatch` | With QUEUE and NON_BATCH, bound each Prefill worker's waiting queue (including other Masters' waiting tasks) to one forward batch (`max_batch_tokens_size`, inclusive crossing) and smoothly pace refills over the current running batch's conservative remaining execution time so the next batch lands before forward completion. Defaults to false. |
| `dispatcher.fetchAttachTimeoutMs` | Positive integer, default 3000 ms. BATCH sends this as Engine `fetch_attach_timeout_ms`, limiting the wait for `FetchResponse` attachment. Engine caps it by the remaining request timeout when present. Once attached, this timer does not limit generation duration. |
| Prefill ownership | Work remains tracked until authoritative completion, safe rollback or retirement. PDFUSION has no distinct Prefill-completion signal, so its ownership lasts through request termination. |
| `requestLifecycle.request.timeoutMs` | Required positive integer; maximum request inactivity in milliseconds, renewed by matching Engine request status. No default. |
| `workerRegistry.health.cleanupIntervalMs` | Positive integer, default 3000 ms; interval for completing confirmed worker retirements. |
| `workerRegistry.health.statusStaleAfterMs` | Optional positive integer, default unset; when set, must be at least twice `statusRpcTimeoutMs`. Retires a worker whose last successful status poll is older than this threshold. Unset keeps elapsed time from ever evicting a worker. |
| `workerRegistry.executors.cacheStatusThreads` | Positive integer, default 32; Cache response processing. |
| `workerRegistry.executors.cacheDiffParallelism` | Integer 1–32767, default 8; Cache diff ForkJoin parallelism, capped by available processors. |
| `engineGrpc.executorThreads` / `executorQueueCapacity` / `eventLoopThreads` | Positive integers, defaults 32 / 10000 / 8; Engine gRPC callbacks, callback queue capacity, and client I/O threads. |
| Worker health | Three valid not-alive responses mark a worker unavailable. RPC failures preserve established health and neither increment nor reset the count; a valid healthy response resets it before retirement. Confirmed discovery removal retires the worker immediately. Status age does not determine health unless `workerRegistry.health.statusStaleAfterMs` is explicitly configured. Exceptions alone cannot confirm a crashed worker while discovery still lists it; no engine-specific error metadata is required. |
| Worker status polling | Each worker generation has at most one RPC in flight and one response queued or applying locally. RPC polling continues during local application; scheduling uses the last committed state. |
| Discovery failures | Timeout, query failure or executor rejection preserves existing workers and continues status polling. Only a successful discovery result confirms removed addresses. |
| `requestLifecycle.decision.lifetime` | Finite number ≥ 1, default 2.0. At delivery, remaining Prefill time (including waiting) × lifetime + 10000 ms sets the deadline. Only observed running predecessors consume elapsed time; unstarted work keeps its full estimate. Independent of request age. |
| `scheduler.queueTimeoutMs` | QUEUE only, positive, default 3600000 ms; actual queue TTL. DIRECT has no queue timer and rejects this field. |
| Removed capacity controls | `scheduler.capacity` and delivered-not-accepted count limits are removed. Per-Prefill concurrency uses the single dispatcher limit; lifetimes bound waiting. The old `maxUncachedTokens` field is rejected. |
| Removed routing controls | Prefill candidate randomization/LRU and outlier filters, legacy Decode decay controls/outlier filters, and output-estimate truncation are rejected. |
| `router.roles.decode.costEstimator.expression` | Default `kvcache_used_ratio`; smallest cost wins within the same availability tier. Using `max_running_size` requires a positive engine-request or running-stream limit. |
| Transport timeout | `flexlb.engine-grpc.enqueue-timeout-ms`, default 5000; outside the scheduling JSON. |
| KV cache response limit | `engineGrpc.kvCacheMaxInboundMessageBytes` in `FLEXLB_CONFIG`, positive integer, default 134217728 (128 MiB); applies to Engine KV cache status channels. Read at startup; restart Master after changing it. This is a per-message ceiling, not a preallocated buffer; actual large responses and concurrent polls can increase peak direct and heap memory. |
| Engine channel keepalive | `flexlb.engine-grpc.keep-alive-time-ms`, positive, default 2000 (grpc-java raises anything below 10000 to 10000); `flexlb.engine-grpc.keep-alive-without-calls`, default `true`. Outside the scheduling JSON. rtp-llm's gRPC server tolerates idle pings. An engine whose gRPC server keeps grpc's default keepalive rules (the dashllm worker-status server today) answers the third ping on a connection with no running call with `GOAWAY too_many_pings` and closes it, failing any call still running on that channel; set `keep-alive-without-calls=false` for such engines. |
| `scheduler.ordering.preemption.timeoutMs` | Default 1000 ms, positive; Engine-owned Decode preemption only. Starts after the Cancel ACK phase and bounds the wait for the Engine terminal. ACK timeout stays internal, 50 ms. |
| `scheduler.ordering.preemption.allowedVictimStages` | PRIORITY defaults to all three stages: `PREFILL_QUEUED`, `DECODE_RESERVED`, `DECODE_ENGINE_OWNED`, including when `preemption` is omitted. An explicit non-empty list replaces the defaults. |

The request timeout below is an explicit workload value; decision lifetime 2.0 is the default:

```bash
export FLEXLB_CONFIG='{
  "schemaVersion": 3,
  "scheduler": {
    "type": "QUEUE",
    "queueTimeoutMs": 3600000,
    "ordering": {"type": "FIFO"},
    "decision": {"type": "FIXED_WINDOW", "maxRequests": 8, "maxCollectionWaitMs": 300}
  },
  "dispatcher": {"type": "BATCH", "maxInflightPerPrefillWorker": 2, "fetchAttachTimeoutMs": 3000},
  "requestLifecycle": {
    "request": {"timeoutMs": 60000},
    "decision": {"lifetime": 2.0}
  },
  "router": {
    "roles": {
      "prefill": {},
      "decode": {
        "costEstimator": {"expression": "kvcache_used_ratio"},
        "availability": {"maxKvUsagePercent": 90, "maxEngineRequests": 128}
      }
    }
  }
}'
```

Omit `router.roles.decode.costEstimator` to balance by KV usage ratio. Set its
`expression` to `running_size` to balance by request load, or use a formula to combine metrics:

```json
{
  "schemaVersion": 3,
  "requestLifecycle": {"request": {"timeoutMs": 60000}},
  "router": {
    "roles": {
      "decode": {
        "costEstimator": {
          "expression": "0.3 * running_size / max_running_size + 0.7 * kvcache_used_ratio"
        },
        "availability": {"maxEngineRequests": 128}
      }
    }
  }
}
```

`workerRegistry`, `observability.cacheHit`, and `router.groupSelector` remain available.

Allocator diagnostics are configured under `scheduler.nettyMemoryReporter` in the same
`FLEXLB_CONFIG` document, for both QUEUE and DIRECT. Both switches default to **false**:

```json
{
  "scheduler": {
    "nettyMemoryReporter": {
      "enabled": false,
      "intervalMs": 10000,
      "autoCapture": {
        "enabled": false,
        "thresholdBytes": 5368709120,
        "cooldownMs": 300000
      }
    }
  }
}
```

Merge this fragment into the existing configuration; it is not a complete workload config.
Changes take effect at process startup. With sampling disabled there is no allocator
discovery, scan, meter registration, or diagnostic thread. Enabled sampling runs on one
daemon thread with fixed delay (at least 1000 ms), never on RPC or scrape threads. Netty's
reserved/pinned getters acquire arena locks and traverse chunks; start at 10 seconds
and measure impact before increasing the frequency. No message-size traversal is added.

The reporter reads the existing Netty default pool and gRPC 1.65.1's allocator singleton
without replacing either allocator. Shared instances are counted once. Labels identify
allocator instances (`netty_default` / `grpc_default`), not exclusive traffic ownership;
HTTP or forwarding may share these pools. If the gRPC allocator cannot be read or is
unpooled, startup emits `event=netty_memory_allocator_unavailable`; its memory is not
silently reported as zero.

Metrics are `app.netty.direct.reserved.bytes`, `app.netty.direct.pinned.bytes`
(tag `allocator`), `app.netty.memory.sample.duration.ms`, and
`app.netty.memory.sample.timestamp.ms` (last completed scan, Unix milliseconds).
Prometheus deployments must
append `flexlb_app_netty_` to their existing `flexlb.monitor.metric-whitelist` prefixes;
KMonitor uses the existing FlexMonitor registration path.

`autoCapture.enabled=true` requires sampling to be enabled. When JVM direct memory or
the sum of monitored allocator reservations reaches `thresholdBytes`, the existing scan
is written to application logs as `event=netty_memory_capture`, at most once per
`cooldownMs` (at least 1000 ms). Capture adds no allocator scan and does not start GC,
thread dumps, JFR, heap dumps, or external commands. It preserves memory-accounting
evidence, not a buffer ownership graph. The default threshold is 5 GiB; adjust it to
the deployment's direct-memory limit.

Status failures are counted by `app.status.failure.detail`, with fixed labels
`role`, `operation`, `stage`, `reason`, `origin`, and `grpc_code`.
Only confirmed local memory, executor, or socket-binding failures use `origin=MASTER`; other failures
remain `UNCONFIRMED`. `grpc_code=NONE` means an unsuccessful application result
without a gRPC exception. Existing health counters and generation cleanup remain
independent of these diagnostics. Prometheus deployments must append
`flexlb_app_status_failure_detail` to their existing metric-whitelist prefixes.

Master reports `app.flexlb.prefill.queued.compute.tokens` per `role` and
`engineIp` on the scheduler metrics interval (default 2 s). It estimates how
many uncached input tokens are waiting to start Prefill on each worker. A
request enters the gauge when assigned work is accepted locally and stays in
it through handoff and worker queueing. A running or finished request leaves
the gauge. Requests waiting for their first assignment in the global queue
have no worker to charge. Endpoints sharing a role and IP contribute to one
host total. Worker phases come from the latest successful status observation
and can lag during a polling outage. A known empty queue reports zero. An
incomplete worker observation that prevents estimating the backlog reports
`NaN`.
To expose this gauge in Prometheus, include
`flexlb_app_flexlb_prefill_queued_compute_tokens` in
`flexlb.monitor.metric-whitelist`. Compare workers within the same Master.

The companion `app.flexlb.prefill.queued.compute.tokens.by.stage` gauge
reports `MASTER_QUEUED` (local unsent queue), `DISPATCHED_UNOBSERVED`
(Master dispatch committed, Worker has not reported the request), and
`WORKER_WAITING` (Worker reports the request waiting). A stage with missing
information reports `NaN`. Use the active Master and keep each stage separate.

On the same local queue snapshot, `app.flexlb.prefill.local.queue.requests`
reports the unsent request count. `app.flexlb.prefill.queue.flow.requests`
and `app.flexlb.prefill.queue.flow.compute.tokens` report request and estimated
uncached-token deltas by `event`. For each endpoint, stock increases at
`ENQUEUE`, `MIGRATION_IN`, and `MIGRATION_RESTORED`. Stock decreases at
`DISPATCH_COMMITTED`, `EXPIRED`, `CANCELLED`, `MIGRATION_OUT`, or another
recorded removal. A failed move that restores the source has both
`MIGRATION_OUT` and `MIGRATION_RESTORED`. Compare consecutive stock samples
with the changes since the previous sample. Use the stock sample values
for reconciliation. A time-bucket maximum is useful for locating peaks.
KMonitor reports the flow as rates. Prometheus exposes the flow as
counters with a `_total` suffix. Add
`flexlb_app_flexlb_prefill_local_queue_requests` and
`flexlb_app_flexlb_prefill_queue_flow` to the Prometheus whitelist.

Outbound `EngineGrpcClient` failures are counted once per logical RPC by
`app.grpc.call.failure` (QPS, PRECISE), only after the final failure. A successful
read-only retry reports success only; its first failure produces no failure metric
or exception log. If the retry also fails, the first cause is preserved as a suppressed
exception on the final failure. Fixed labels are `service` (the channel's service
suffix), `retry` (whether a retry was attempted), `phase`, `reason`, `origin`,
`grpc_code`, `transport_stage`, `transport_event`, and `transport_cause`.
Phases identify local boundaries: `CHANNEL_SETUP`, `CALL_START`,
`CALLBACK_REGISTRATION`, or asynchronous `CALL_RESULT`; they do not prove that the
worker received the request. This metric and final status-failure metrics overlap and
must not be added together. Add `flexlb_app_grpc_call_failure` to the Prometheus
metric whitelist.

Typed causes distinguish connection timeout/failure, no route, EOF, channel already
closed, local interrupt, and asynchronous local close. With the current NIO transport,
refused/reset/broken-pipe observations additionally require exact known text on the
matching socket exception; unknown text stays generic. These are transport observations,
not proof of worker failure. `CONNECT_REFUSED` establishes that the target endpoint did
not accept the connection, rather than a response timeout. It does not distinguish an
absent listener from a stale endpoint or an active network rejection.
Bare gRPC status descriptions are never parsed as evidence.

The NIO observer retains the first event on the exact physical connection used by a
stream. `PEER_EOF` means a socket read returned EOF without local input shutdown;
`READ_RESET`, `WRITE_RESET`, and `WRITE_BROKEN_PIPE` identify the failing operation.
A later broken pipe/channel-close error can therefore be correlated with an earlier
peer EOF. A bare `EOFException` is not sufficient to assert TCP peer closure.
Read-allocation failures before the socket read are also observed: a local OOM followed
by a generic channel-close error reports `origin=MASTER` and
`transport_cause=LOCAL_MEMORY_EXHAUSTED`, and does not trigger a channel retry.
Events after response trailers or stream termination cannot change that call's attribution.

`transport_stage` records progress at termination: `WAITING_TRANSPORT`,
`WAITING_HEADERS_WRITE`, `WAITING_RESPONSE`, `RECEIVING_RESPONSE`, or
`RESPONSE_TRAILERS_RECEIVED`. Headers written do not prove the entire request reached
the worker. `WAITING_RESPONSE` alone cannot separate network delay, worker queue/execution,
and Master event-loop delay; that requires correlated worker-side receive/handler/send
evidence. No message size calculation or payload traversal is performed.

`app.grpc.delivery.delay_ms` (GAUGE, PRECISE) reports `STREAM_CLOSED_TO_CALLBACK`
and `TRAILERS_TO_CALLBACK` under the `stage` label, plus `service` and `retry`.
These measure local delivery/processing delay, not just executor queue wait; unknown
intervals are omitted. Delayed successful callbacks remain successful. Add
`flexlb_app_grpc_delivery_delay_ms` to the Prometheus metric whitelist.
Local channel closes log `event=engine_grpc_channel_close` with `DISCOVERY_REMOVED`,
`REPLACED`, `CLIENT_SHUTDOWN`, or `DUPLICATE_DISCARDED`; final-failure debug logs use
the same channel key and creation time, transport timings and `localCloseForced` for
correlation. A graceful close request does not cancel existing RPCs. A local close may follow a
remote failure and does not by itself change attribution. `app.grpc.channel.pool.size`
counts pooled objects, not live TCP connections; remote disconnects do not remove entries.

Only schema 3 is accepted. Write the configuration directly with explicit values for
`requestLifecycle.request.timeoutMs`, which has no default. A matching Engine request
status renews this deadline. Once it expires, FlexLB releases the exact local
request and its reservations even if delivery acknowledgement or Engine request status is missing.
Only priority preemption may send an Engine Cancel RPC. Delivery uncertainty,
request inactivity expiry, and client-cancellation bookkeeping remain local to the Master.
`requestLifecycle.decision.lifetime` defaults to 2.0. There is no legacy-schema conversion layer.

`MODEL_SERVICE_CONFIG` still describes service discovery and endpoint topology; it is
not a second FlexLB behavior configuration:

```bash
export MODEL_SERVICE_CONFIG='{
    "service_id": "aigc.text-generation.generation.engine_service",
    "load_balance": true,
    "role_endpoints": [
        {
            "group": "blue-group",
            "prefill_endpoint": {
                "path": "/",
                "protocol": "http",
                "address": "com.blue.prefill"
            },
            "decode_endpoint": {
                "path": "/",
                "protocol": "http",
                "address": "com.blue.decode"
            }
        },
        {
            "group": "green-group",
            "prefill_endpoint": {
                "path": "/",
                "protocol": "http",
                "address": "com.green.prefill"
            },
            "decode_endpoint": {
                "path": "/",
                "protocol": "http",
                "address": "com.green.decode"
            }
        }
    ]
}'
```

Static IP lists use `MODEL_SERVICE_CONFIG.hosts`:

```json
"hosts": {
  "com.blue.prefill": ["10.0.0.1:8000", "10.0.0.2:8000"],
  "com.blue.decode": ["10.0.0.3:9000"]
}
```

The key matches the endpoint's `address`; ports follow its `protocol`.
Use `hosts` or `discovery_file`, not both.

Local file discovery uses `MODEL_SERVICE_CONFIG.discovery_file`, pointing to a
JSON mapping of service domains to HTTP host:port lists. Production discovery
providers continue to resolve their service domains.

Master configuration uses `FLEXLB_CONFIG`, `MODEL_SERVICE_CONFIG`,
`FLEXLB_SYNC_CONSISTENCY_CONFIG`, and `LOG_LEVEL`. Spring does not bind environment
variables. Configure ports, RPC transport and logging with their standard
command-line properties, such as `--server.port` and
`--flexlb.engine-grpc.enqueue-timeout-ms`.
HA currently retains `HIPPO_ROLE` as its existing election group identifier.

The gRPC server executor, shutdown quiet period and HTTP/2 keepalive policy are configured in `FLEXLB_CONFIG`:

```json
"grpcServer": {
  "executorCoreSize": 1000,
  "executorMaxSize": 1000,
  "executorQueueSize": 1000,
  "maxReceivingRequests": 1024,
  "maxReceivingControlRequests": 128,
  "receiveBudgetBytes": 0,
  "receiveTimeoutMs": 30000,
  "shutdownQuietPeriodMs": 5000,
  "permitKeepAliveTimeMs": 10000,
  "permitKeepAliveWithoutCalls": true
}
```

All three executor settings default to 1000. Core size may be 0; maximum size and queue size
must be positive, and maximum size must be at least core size.
`maxReceivingRequests` limits concurrent calls from HEADERS to decoded half-close;
accepted scheduler/inference time does not consume this limit. Cancel has its own
`maxReceivingControlRequests` limit. These counts are configured directly and do not
reserve a fixed number of bytes per call. `receiveBudgetBytes=0` uses one quarter of
the JVM Direct limit for received body bytes. The body watchdog defaults to 30 seconds.
See [receiving limits](docs/grpc-receiving-guard.md) for byte accounting and cleanup.
`shutdownQuietPeriodMs` (静默时间) defaults to 5000 ms and must be positive.
The quiet period starts when shutting down; each Schedule arrival restarts it.
After it elapses, gRPC waits for accepted RPCs to finish before serving resources
are destroyed. Normal idle serving does not start an exit timer.

`permitKeepAliveTimeMs` is the shortest HTTP/2 PING interval the server accepts from a client
(default 10000 ms, non-negative). grpc-java's own default is 5 minutes: a client that pings more often
gets `GOAWAY too_many_pings` and its connection is closed on the third PING that arrives with no
response written in between, which fails every in-flight Schedule on that connection at once
(a stalled master, e.g. one with every prefill slot occupied, writes nothing for as long as it is stalled).
`permitKeepAliveWithoutCalls` (default true) makes PINGs on a connection with no running call count as
valid; when false each one is a strike. Keep `permitKeepAliveTimeMs` at or below the smallest PING
interval any client uses (grpc-java clients never ping more often than every 10 s).

### Scheduler, ordering, decision, and dispatcher

Under `QUEUE`, ordering, decision formation, and delivery are three independent
axes:

| Scheduler | Queue ordering | Decision | Dispatcher | Behavior |
| --- | --- | --- | --- | --- |
| `DIRECT` | not applicable | not applicable | `NON_BATCH` | Route immediately; the frontend sends the request |
| `QUEUE` | `FIFO` | `SINGLE` | `NON_BATCH` | Form singleton decisions; frontend sends |
| `QUEUE` | `FIFO` | `SINGLE` | `BATCH` | Master sends singleton `EnqueueBatch` calls |
| `QUEUE` | `FIFO` | `FIXED_WINDOW` | `NON_BATCH` | Form bounded groups; frontend sends each routed request |
| `QUEUE` | `FIFO` | `FIXED_WINDOW` | `BATCH` | Form bounded groups; Master sends `EnqueueBatch` |

`PRIORITY` can replace `FIFO` in all four QUEUE combinations. `DIRECT + BATCH`
is invalid and DIRECT cannot configure `decision`. `FIFO`/`PRIORITY` choose which
request is considered first, `SINGLE`/`FIXED_WINDOW` choose how many requests form
one decision group, and `NON_BATCH`/`BATCH` choose whether the frontend or Master
sends them.

`FIXED_WINDOW` uses `maxRequests` (positive integer, default 8),
`maxCollectionWaitMs` (default 300 ms), and optional `maxPredictedExecutionMs`.
Reaching the predicted-time cap dispatches the group; an indivisible singleton may
exceed it. A zero collection window can still group already-waiting requests.
`SINGLE` has no collection parameters. Omitting `scheduler.decision` selects
`FIXED_WINDOW`.

Configuration examples:

- [QUEUE + PRIORITY + NON_BATCH](docs/config-examples/flexlb-queue-priority-non-batch.json)
- [QUEUE + PRIORITY + BATCH](docs/config-examples/flexlb-queue-priority-batch.json)

DIRECT uses `dispatcher.maxInflightPerPrefillWorker` as its per-worker request limit. Example:

```bash
export FLEXLB_CONFIG='{
  "schemaVersion": 3,
  "scheduler": {"type": "DIRECT"},
  "dispatcher": {"type": "NON_BATCH", "maxInflightPerPrefillWorker": 2},
  "requestLifecycle": {
    "request": {"timeoutMs": 60000},
    "decision": {"lifetime": 2.0}
  }
}'
```

PREFILL and PDFUSION use fixed BEST_ONLY selection. With `cacheAffinity` configured,
a cache leader is preferred when its reusable prefix meets `minPrefixHitPercent`
and projected TTFT stays within `maxExtraTtftMs` of the best candidate; otherwise
the best projected TTFT wins. Equal cache hits preserve the best-TTFT candidate.
The prefix percentage uses predictor-effective reusable tokens; the final cache block
remains compute work. Omit `cacheAffinity` to disable that preference.
The projection uses a frozen snapshot of current work and cannot predict future arrivals.

ViT routes to the worker with the lowest inflight media count by default. With
`router.roles.vit.cacheAffinityEnabled` enabled, `maxExtraInflightInputs` under
the same object sets how many more inflight inputs the cache leader may have
than the least-loaded eligible worker. A gap equal to the limit is allowed.
Above the limit, the least-loaded worker wins, with cache affinity breaking
load ties. The default limit is 32 inflight inputs. Zero permits affinity on
load ties only.

On ViT-only routes, `flexlb_app_vit_cache_affinity_images_total{kind="total"}`
counts every input key occurrence, including when cache affinity is disabled or no worker
is available. With affinity enabled, `kind="hit"` counts each image whose key appears
in the selected worker's hash or embedding directory, or has a live pending placement
on that worker from an earlier route. Each input counts at most once toward hits.

DIRECT requires an immediately available Decode worker. With separate Prefill and
Decode under QUEUE, Master places each request on its chosen Prefill queue and
records the permitted Decode group and KV demand. Collection and Prefill
capacity waits consume zero Decode requests and zero Decode KV. When Prefill
can dispatch the ranked request, Master checks available Decode workers in
that group and claims a permit on one worker. If another request wins the
claim, Master tries the remaining eligible workers. When the group is full,
Master releases temporary Prefill resources and waits for a change in Decode
capacity. With `DECODE_ENGINE_OWNED` preemption enabled, Master may issue
Cancel on a Decode worker when its eligible, strictly lower-priority victims
can release enough request slots and KV for the waiting request.

Queued Decode admission counts Engine-confirmed requests, dispatched requests
awaiting confirmation, and active dispatch permits. For KV, Master checks both
physical prompt capacity and the configured prompt-plus-output budget. It
includes unconfirmed dispatches, active permits and KV held during victim
cancellation. Requests awaiting a Prefill decision contribute zero to these
checks.

Among eligible workers Decode minimizes `router.roles.decode.costEstimator.expression`,
which defaults to `kvcache_used_ratio`. Formulas support `+`, `-`, `*`, `/`, `^`,
parentheses and `sqrt`, `log`, `exp`, `abs`, `max`, `min`, `pow`, and `param(name, initialValue)` functions.
Decode formulas do not use `sum`. Available variables are:

| Variable | Meaning |
| --- | --- |
| `running_size` | For queued dispatch, Engine-confirmed requests plus unconfirmed dispatches and active dispatch permits |
| `max_running_size` | Positive `maxEngineRequests` when enabled, otherwise the positive `maxRunningStreamSize` |
| `kvcache_used` | For queued dispatch, used KV tokens including Engine-facing reservations |
| `kvcache_capacity` | Total KV token capacity |
| `kvcache_used_ratio` | `kvcache_used / kvcache_capacity`; zero for unknown capacity of zero, without capping ratios above one |

Equal costs rotate. Workers with a non-finite formula result are excluded from the preferred
availability tier; if that tier has no finite result, routing fails with a formula error.
Reservation and delivery always recheck current
inventory under the selected generation's lock. Decode dispatch requires every enabled
`router.roles.decode.availability` limit to pass. Set an individual limit to `-1` to disable it.

| Field | Default | Dispatch check |
|---|---:|---|
| `maxKvUsagePercent` | 90 | Protects available prompt KV and limits expected KV usage to 1–100% of capacity. |
| `maxEngineRequests` | 64 | Counts Engine-facing requests, including outstanding dispatch permits. |
| `maxRunningStreamSize` | -1 | Requires the latest Worker-reported running stream count to be below the configured limit. Dispatches between Worker status polls can use the same observation. |

See [FlexLB scheduling and configuration](docs/priority-scheduler-delivery-modes.md)
for lifecycle behavior, capacity accounting, configuration defaults, and the mode matrix.

### Run

```bash
java -jar flexlb-api/target/flexlb-api-1.0.0-SNAPSHOT.jar \
--server.port=7002 \
--management.server.port=8804 \
--spring.profiles.active=test
```

The service will start on port 7002 with management endpoints on port 8804.

## API Documentation

### Health Check
```
GET /actuator/health
```

### Load Balance Status Sync
```
POST /load-balance/prefill/consistency/syncStatus
Content-Type: application/json
Authorization: Bearer <token>

{
    "roleId": "model_service_id"
}
```

### Master Notification
```
POST /load-balance/prefill/consistency/notifyMaster
Content-Type: application/json
Authorization: Bearer <token>

{
    "reqIp": "client.ip.address",
    "roleId": "model_service_id"
}
```

### Follower recovery after one forward

Schedule forwards at most once. If the receiver is also a follower, it returns
`NOT_MASTER` (8517) before admission; the sender may run the existing local route.
No-master and connection-establishment failures also allow local routing.
This includes `UnknownHostException` and `UnresolvedAddressException` causes
on an `UNAVAILABLE` result; error message text alone does not permit replay.

Other `UNAVAILABLE` or `DEADLINE_EXCEEDED` failures can happen after admission.
These failures are returned directly without cancellation or local replay.
Business errors and cancelled or expired callers also do not trigger local
execution. Unresolved forwards that may already be owned by the Master retain
`BATCH_SLO_EXPIRED` (8511) as a terminal response to prevent frontend replay;
this code does not prove that the failure was a timeout. Local scheduling
exceptions use 8511 for typed timeouts and `DISPATCH_FAILED` (8510) otherwise;
caller cancellation uses `REQUEST_CANCELLED` (8504).

Local recovery keeps the request id and caller Context. State queries and cancel
requests first check local ownership, so a recovering follower can manage its
own request. This does not provide cross-node deduplication for frontend retries.

## Configuration reference

- **FlexLB behavior**: one strict JSON document in `FLEXLB_CONFIG`.
- **Prefill execution formula**:
  `router.roles.prefill.executionTimeEstimator.expression` when estimator type is
  `FORMULA`. The default expression is
  `sum(computeTokens) + 0.3*sum(hitCacheTokens)`, returning predicted milliseconds.
- **Prefill concurrency**: `dispatcher.maxInflightPerPrefillWorker`.
- **Routing parameters**: Prefill execution-time estimation/cache affinity and Decode
  cost formulas/admission thresholds under `router.roles`.
- **Traffic group selection**: `router.groupSelector` inside the same document.
- **Backend topology**: `MODEL_SERVICE_CONFIG`.
- **ZooKeeper consistency**: `FLEXLB_SYNC_CONSISTENCY_CONFIG`.

## Monitoring

FlexLB provides comprehensive monitoring through:

- Prometheus metrics endpoint: `/actuator/prometheus`
- Health checks: `/actuator/health`
- Application info: `/actuator/info`

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for details on how to contribute to this project.

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
