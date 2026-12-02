# Large SID codebooks: packed disk scan and chunked CSR publication

The KKV source reader can keep its memory bounded while scanning hundreds of millions of SIDs. It validates each SID against the Worker-owned tokenizer mapping, encodes it losslessly, writes sorted runs, and performs an exact external merge. The existing in-memory build API and variable-length numeric SID inputs remain available.

## Configuration

Set these on the **Master role**, together with the existing iGraph table, domain, cluster, bucket and field settings:

```text
CONSTRAINT_TREE_IGRAPH_STORAGE_MODE=PACKED_DISK
CONSTRAINT_TREE_WORK_DIR=/home/admin/ai-whale/data/constraint-tree
CONSTRAINT_TREE_IGRAPH_BUFFER_ENTRIES=2000000
CONSTRAINT_TREE_IGRAPH_CHECKPOINT_BUCKETS=1024
CONSTRAINT_TREE_IGRAPH_QUERY_TIMEOUT_MS=30000
CONSTRAINT_TREE_IGRAPH_RETRIES=2
CONSTRAINT_TREE_IGRAPH_ROUND_TIMEOUT_SECONDS=3600
CONSTRAINT_TREE_IGRAPH_DRY_RUN=true
```

`MEMORY` is the default and retains the previous reader and publication protocol, allowing Master and Workers to upgrade independently. After upgrading both, explicitly set `PACKED_DISK` (fails if packing is unsupported) or `AUTO` (selects disk storage for compatible fixed-depth KKV codebooks). Packing uses `ceil(log2(vocab_size))` bits per actual tokenizer ID and requires a positive fixed level count with at most 63 bits in total; it never replaces a SID with a potentially colliding hash. A three-level codebook with token IDs below 262144 needs 54 bits. KV ID-file reads and incompatible/variable-depth codebooks retain their previous path in AUTO mode.

The buffer default is 16 MB of primitive longs, independent of total SID count. The merge opens at most 32 runs at once. File and CSR construction use small I/O buffers instead of `String` sets, per-SID `int[]` objects or full serialized `byte[]` payloads.

Set this on **every inference role** using the new engine:

```text
CONSTRAINT_TREE_CACHE_DIR=/home/admin/ai-whale/data/constraint-tree-cache
```

Use writable local disk volumes, not a small `/tmp` or memory-backed filesystem. A surviving Master work volume is necessary to resume after a process/container replacement. Provision roughly 64 GB of Master work disk per four-hundred-million-SID model for runs, merge files, candidate and current/backup artifacts; measure the actual prefix counts and leave space for logs. Worker staging needs space for one complete candidate file. This does not reduce the immutable CSR arrays required in Worker host/GPU memory, or the memory needed by old snapshots pinned by in-flight requests.

Both Master and engine must be upgraded before enabling disk publication. The Master uploads 8 MiB chunks by default; `CONSTRAINT_TREE_UPLOAD_CHUNK_BYTES` may reduce that size, up to a hard maximum of 16 MiB. An old Worker without the chunk endpoint fails publication rather than silently bypassing validation. Existing small binary updates remain supported.

## Checkpoints and status

The source identity includes model, table/routing/field/keyspace settings and the tokenizer mapping fingerprint. Checkpoints commit only complete bucket windows, sorted-run checksums and counters using atomic replacement and fsync. A failed read resumes at the last durable checkpoint; up to one checkpoint interval of buckets may be reread. Uncommitted run files are discarded on recovery. Corrupt/missing committed files fail closed.

Query timeout/retry or concurrency changes can resume the same source identity. Change `CONSTRAINT_TREE_IGRAPH_SOURCE_EPOCH` when the upstream dataset is replaced or when deliberately requesting a fresh scan after an interrupted run. The source is still read non-atomically: resumption and complete bucket coverage do not prove upstream snapshot consistency or that an iGraph row cap did not truncate data.

`/rtp_llm/constraint_tree/source/status` reports:

- `READING`: bucket/item counts are current; **`uniqueSids=-1` means exact global deduplication is pending**.
- `MERGING`: bucket traversal finished, exact external merge is running.
- `VALIDATED_NO_PUBLISH`: DRY_RUN completed, `uniqueSids` is exact for the records read; nothing was built or published.
- `SUBMITTED`: a disk CSR build was accepted. Use `/rtp_llm/constraint_tree/status` and each Worker's `/constraint_tree_status` to verify actual build/activation.
- `FAILED`: retains diagnostics and the last checkpoint; the existing Worker tree is retained.

A successful dry run clears the completed scan checkpoint. A publishing run durably hands off an immutable sorted input before clearing the checkpoint and starts the next refresh from bucket zero. A single committed run remains recoverable during this handoff. The builder verifies the packed content fingerprint again during its existing first pass. Failed builds retain their input for the existing retry endpoint. Completed artifacts retain current and backup files; the third retired artifact is deleted after accepted downloads release it. Download completion/error/cancellation releases the lease; a response discarded before body subscription releases it when garbage collected. Do not remove work files while a scan/build/publication is running.

Checkpoint recovery covers interrupted source scans. Master artifact-slot metadata remains in memory: a restarted Master does not automatically index previously retained CSR files. Current/backup files are preserved on shutdown for inspection/recovery. Include files from prior process lifetimes in disk monitoring and manage their retention explicitly after confirming they are no longer in use.

## Wire format and activation

The disk builder emits the existing CSR v2 format using breadth-first state numbering, with int32 state/edge indices and int64 file offsets. State/edge count overflow is rejected. Files may exceed 2 GiB without allocating an equivalent Java array.

`POST /update_constraint_tree_chunk` accepts a 176-byte little-endian envelope followed by at most 16 MiB:

| Offset | Field |
| --- | --- |
| 0 | 8-byte magic `RTPCSC01` |
| 8, 12 | uint32 envelope version 1, header length 176 |
| 16, 24, 32 | uint64 tree version, total CSR file size, chunk offset |
| 40, 44 | uint32 payload length, IEEE CRC32 of payload |
| 48, 112 | 64-byte lowercase hex mapping fingerprint, content identity |

The Worker acknowledges `received_bytes`; identical retransmissions are idempotent, conflicting bytes/identity and bad checksums are rejected. A retry starts at offset zero and can skip already acknowledged bytes. Linux Workers immediately unlink staging files and retain their descriptors through background loading, reopening through `/proc/self/fd`. Even SIGKILL releases their disk space. A Worker restart discards its partial upload; Master reconciliation resends it. Once the file is complete, its length/header/identity are checked and background loading streams directly into CSR vectors. Full CSR structural checks and GPU upload must succeed before atomic activation. A failed load leaves the active snapshot intact. CRC32 detects transfer corruption; it is not authentication.

## Regression commands

Run only in the authorized remote development container, using JDK21 and a private writable `java.io.tmpdir`. Parent POM JVM arguments can override `-DargLine`; use a process-scoped `JAVA_TOOL_OPTIONS` to establish the intended heap budget. Never change the system JDK or clear shared temporary directories for these tests.

- `PackedSidPipelineTest`: lossless encoding, unknown/malformed SID rejection, resume/dedup, checkpoint corruption, multi-pass merge, CSR language equivalence, >2 GiB offsets and DRY_RUN.
- `ConstraintTreeMappedE2ETest`: real Java publisher and C++ Worker, chunk retransmission/checksums, failed replacement retention, disk artifacts and HTTP download.
- `//rtp_llm/cpp/api_server/test:constraint_tree_chunk_test`: mandatory small native HTTP protocol regression in the normal Bazel unit-test target traversal. Builds its Worker as a data dependency, never skips for a missing binary, and covers partial upload/SIGKILL/restart, CRC/retransmission and failed replacement retention. Maven-only runs still need `CONSTRAINT_TREE_CPP_WORKER_BINARY` for Java-to-C++ E2E coverage.
- `PackedSidCapacityTest`: opt in with `CONSTRAINT_TREE_RUN_PACKED_SCALE_TEST=1`; default 400000000 synthetic packed SIDs, bounded Java heap, exact external merge and >2 GiB CSR construction. Set `CONSTRAINT_TREE_CPP_WORKER_BINARY` to additionally verify full chunk upload and native host activation. This is a synthetic storage/build/CPU-loading test, not a live iGraph traversal or GPU-capacity certification.
