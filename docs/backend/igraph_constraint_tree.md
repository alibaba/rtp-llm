# iGraph bucket input for the CSR constraint-tree Master

## SDK connection-pool correction (2026-09-09)

Live Master logs at 14:06/14:16 showed `failed reading bucket 4`, rooted in
`java.io.IOException: Too many connections 4`. The adapter incorrectly used the
bucket query concurrency as the HTTP global/per-route connection capacity.
The pool also retains idle connections to previously queried proxies, so limiting
it to four connections can reject a new proxy even with four in-flight queries.

The adapter now leaves SDK 2.1.7's pool defaults intact (global 1024, per-host 200).
These are connection ceilings, not preallocation or query-concurrency settings.
`CONSTRAINT_TREE_IGRAPH_CONCURRENCY=4` continues to bound actual bucket queries.
No new queue, discovery layer, reconnect/retry workaround or pool setting is added.
Read failures expose a bounded root-cause summary in source status, while retaining
the full cause in logs and omitting the SDK request context from the summary.

Local container acceptance passed 74 tests, zero failures/errors/skips:
`build_logs/igraph_pool_acceptance_v2_20260909.log`. The new test uses the real
SDK requester/HTTP pool against eight local HTTP servers: old cap reproduces the
failure on the fifth distinct address; production defaults pass 128 requests in
two bounded rounds, plus an HTTP error/recovery sequence. This transport test
does not simulate VIP discovery or iGraph's storage/query engine. Existing native
Master-to-Worker E2Es and synthetic scale cases also passed. A first compilation
attempt used `var` in the Java-8-targeted internal test module; it was corrected
to explicit types without changing the compiler/CI configuration.

Online checks sampled one Worker per IDC from the actual Master container:
both mapping HTTP endpoints responded with the same fingerprint. A separate
Worker gRPC status-check timeout remains to investigate; this change does not
alter gRPC timeouts or claim all Workers have passed publication acceptance.
Complete live 4000-bucket validation and actual tree publication remain required.

## Empty SID policy (2026-09-09)

Local acceptance: 72 tests passed, zero failures/errors/skips, in the non-root
CUDA 12.9 development container. Includes mixed empty/valid input across 4000
buckets -> Java CSR build -> native C++ HTTP Worker activation, failed/all-empty
round retention and next-version backup. Logs:
`build_logs/igraph_empty_sid_acceptance_20260909.log`,
`build_logs/igraph_empty_sid_package_20260909.log`,
`build_logs/igraph_empty_sid_smoke_20260909.log`.
The source is stubbed in these E2Es; they are NOT live iGraph or GPU model-load
acceptance. Runtime previously received iGraph rows but rejected empty SID;
complete live traversal with this policy remains to be verified after deployment.

Business confirmed that an explicit empty SID (`""`) means an item has no SID
mapping and may be excluded. Set this **Master** startup property and redeploy:

```text
CONSTRAINT_TREE_IGRAPH_EMPTY_SID_POLICY=SKIP
```

The default `REJECT` preserves strict behavior. Unknown policy names fail startup.
`SKIP` filters on the client after validating response pkey, nonblank item ID
and duplicate items. Bucket assignment is diagnostic only. It does not change the Gremlin
query or permit arbitrary query templates. Null/missing fields, whitespace-only
and malformed non-empty SIDs still fail the round. No default SID is invented.
An all-empty/all-skipped round fails and retains the old tree; deny-all empty
tree publication remains unsupported, so BE filtering and freshness monitoring
are still required.

Start with the existing `DRY_RUN=true`. Source status must reach
`VALIDATED_NO_PUBLISH` with `buckets=4000`. Successful source status now includes:

- `items`: all validated item rows, before filtering/deduplication;
- `skippedEmptySids`: item rows with explicit empty SID excluded by SKIP;
- `eligibleItems`: `items - skippedEmptySids` (not unique SID count);
- `uniqueSids`: distinct non-empty SIDs used as tree input;
- `maxBucketRows`: raw maximum bucket occupancy, including empty-SID rows.

These counters describe a completed read, not a consistent source snapshot.
On failure they reset; zero does not mean the source table is empty. All-empty
failures include item/skip counts in `message`. Check source totals separately.
After validating source completeness and accepting non-atomic reads, set
`DRY_RUN=false`, `SOURCE_READY=true`, `ALLOW_NON_ATOMIC_READ=true`. `SUBMITTED`
means input accepted, not Worker activation; check tree status and Worker versions.

Prefer upstream filtering before launch; keep this fallback for unmapped items.
Upstream full rebuild must remove existing empty-SID rows. Incremental handling
must **delete an existing `(pkey,item_id)` when its SID changes from non-empty to
empty**; simply dropping that update leaves the previous SID in iGraph. Newly
mapped items must be inserted and offline/ineligible items must still be deleted.

Update (2026-09-09): `ITEM_ID_MOD` now accepts an omitted `KEY_PREFIX`, defaulting
to plain numeric keys. Local regression passed 67 tests with no failures/errors/skips;
see `build_logs/igraph_omitted_prefix_acceptance_20260908.log` (executed September 9).

Status (2026-09-08, numeric-bucket update): Local acceptance passed: 66 tests,
zero failures/errors/skips, with numeric 4000-bucket E2E and a 2.5-million-item
synthetic merge. See `build_logs/igraph_numeric_acceptance_20260908.log`.
The earlier acceptance passed 60 tests,
including three native C++ Worker HTTP E2E cases and synthetic 2-million-item
input. The local Master Java package and packaged class-loading/CSR smoke check
also passed. See `build_logs/igraph_local_acceptance_20260908.md` for evidence.
The native tokenizer fix has additionally passed real-model startup and full
C-coded SID publication with fixed 1024/1500-beam replay; see
`build_logs/csr_saro_release_validation_20260908.md`. No live iGraph request or
current-production-workload acceptance has been performed. Do not treat the
local results as production acceptance. A subsequent packaged Java SDK single-key
probe failed at service discovery (`no host to srv`) in the local container,
whose jmenv reports `daily`; no table response or live completeness was obtained.

## Scope and data contract

SARO maintains eligible items in a dedicated KKV table. Master reads a known
finite set of pkeys through bounded asynchronous point queries and merges the
results itself. This is not iGraph scan, server-side aggregation or a snapshot
API. No Table Service, DFS or new multi-Master coordination is introduced.
The existing SID mapping -> CSR -> HTTP Worker publication path is reused.

Writer/reader agreement for this implementation:

- `BUCKET_ALGORITHM=CRC32` (legacy default):
  `bucket = unsigned_crc32(UTF8(item_id)) % bucket_count`.
- `BUCKET_ALGORITHM=ITEM_ID_MOD`: unsigned decimal numeric `item_id % bucket_count`.
  Arithmetic is exact even beyond 64 bits; signs, whitespace, non-ASCII digits
  and floating-point notation are rejected. Leading zeros do not change the
  numeric bucket, but the original item ID remains the skey.
- `pkey = key_prefix + decimal(bucket)`; no zero padding. Defaults: 4096 buckets,
  e.g. prefix `gul_item_bucket_` gives keys `gul_item_bucket_0` ... `_4095`.
- `ITEM_ID_MOD` defaults to no prefix when `KEY_PREFIX` is omitted, for platforms
  that reject empty environment values. Explicit empty or non-empty prefixes
  remain supported. Legacy `CRC32` still requires an explicit prefix setting.
  `ITEM_ID_MOD`, count `4000`, no prefix yields `"0"` ... `"3999"`.
- `skey = item_id`; value field `sid` contains the C-coded SID, not token IDs.
- Hash the exact canonical item ID string; do not use Java/Python's built-in
  string hash, signed CRC conversion, whitespace or inconsistent leading zeros.
  Test vector: CRC32(`123456789`) = `0xcbf43926`, bucket 2342 for 4096 buckets.
- Bucket algorithm/count/prefix remain fixed while incremental writes are active. Changing
  either requires a freshly initialized table/keyspace and a coordinated switch.
- The table contains **only eligible items**. Downstream-ineligible items must
  be deleted by `(pkey, item_id)`, or expire through a verified source TTL policy.
  This adapter does not interpret arbitrary business status/expiry fields.
- SID changes overwrite the same item record. Master deduplicates SID after
  reading items; deleting one of several items sharing a SID does not remove
  that SID as long as another eligible item still has it.
- The active Master verifies Worker mappings before reading the source and validates
  each SID against the tokenizer's codebook descriptor. Legacy mappings accept exactly
  two C-symbols. Configured codebooks support other symbol templates and level counts.
  Unknown tokens, malformed SIDs and inconsistent Worker mappings fail the round.

4096 buckets give an average of about 488 rows for 2 million items; this is
not a per-bucket bound. The default row warning threshold is 2000, with a query
for 2001 rows. All returned rows (including the extra row) are processed.
Tune using actual distribution and measured RT.
Set `SOURCE_ROW_LIMIT` to the known server/index cap (e.g. `2000`): reaching
that number, including exact equality, emits a warning but does not reject the round.
Default `0` disables this extra warning threshold for legacy sources.
Wrong bucket assignments also warn without discarding usable SIDs. One bounded
summary per completed read reports capped buckets (up to five sample keys),
misplaced items and SID counts. This is best-effort input: SID deduplication
neither removes distinct stale SIDs nor recovers truncated data.
Fewer rows do NOT prove completeness after
historical index truncation and deletes; reconcile against an authoritative source.

## Completeness and freshness limits (deployment prerequisites)

1. Verify initialization is complete **and visible to query replicas** before
   setting `SOURCE_READY=true`. This operator acknowledgement is not an automatic
   SARO watermark protocol or an authoritative count check.
2. Confirm with iGraph that table construction does not truncate retained skeys
   and query/seek/response limits allow the configured maximum **plus one**.
   The sentinel detects our requested limit, NOT hidden lower server-side caps.
3. All configured buckets must succeed. One error, timeout, malformed row,
   response pkey mismatch, duplicate item, reported hot-key/degradation, or a response
   larger than the requested row count aborts the round. The failure is logged at
   ERROR and source status becomes FAILED; the existing tree remains active.
   Bucket assignment mismatch and row thresholds are warnings only, so a successful
   read does not certify source completeness. Empty individual buckets
   are legitimate; an all-empty round retains the old tree and reports failure.
   A valid empty pool cannot currently be published as a deny-all tree.
4. Reads happen at different times, so this is eventually consistent input,
   not a fixed-version source snapshot. Deletes/updates during a round can be
   reflected only in the next round. Explicitly acknowledge this with
   `ALLOW_NON_ATOMIC_READ=true`; retain BE's live eligibility filtering.
   This flag does not create a snapshot or prove the business accepts stale items.
5. Normal freshness includes source propagation + up to one polling interval +
   read/build/publication time; failures may extend staleness further. Monitor
   refresh failures and the actual active tree age. Do not claim a strict
   10-minute bound or strict current-pool enforcement from this input path.

## Master configuration

### Worker startup and model rollout

With `CONSTRAINT_TREE_REQUIRED=true`, native Worker `/health` and its legacy
health aliases return HTTP 503 until a CSR snapshot is active (with GPU buffers
on CUDA). The frontend preserves this not-ready result instead of wrapping it
in HTTP 200. Existing active snapshots keep readiness during background updates
and failed replacements. This does not remove in-request fail-closed checks.

`GET /live` is process liveness, independent of tree readiness. The launcher uses
backend liveness to start the frontend before the first tree arrives. If the
deployment has a restart-on-failure liveness probe, point that probe at `/live`;
keep traffic admission/readiness on `/health`. Do not use `/live` for traffic.

Deploy the matching Master **before** the Worker change. Tree publication uses
registered instances including unready ones (`VIPClient.getAllHosts`), while
normal inference discovery continues using `srvHosts`. Instances must be
registered during initialization and reachable on the tree management port;
if the platform only registers healthy instances, readiness cannot bootstrap
through this discovery path alone. Worker bootstrap therefore registers its native
HTTP port directly with Master before readiness, renewing until both native health
and ordinary discovery are ready. Existing reconciliation pushes the current tree
to restarted instances without rebuilding it manually.

For colocated inference that does **not** use FlexLB scheduling, configure the
Worker with only a tree Master VIP and the existing required-tree setting:

```text
CONSTRAINT_TREE_MASTER_ENDPOINT=com.aicheng.whale.prod.<biz>.master.<deployment>
CONSTRAINT_TREE_REQUIRED=true
```

`CONSTRAINT_TREE_MASTER_ENDPOINT` is a VIPServer domain, not a URL. It is resolved
by the background bootstrap thread and never enables inference routing. The
registration endpoint already redirects to the active Master. With no explicit
service identity, Master selects its sole configured service. No service configured
yet returns HTTP 503 for retry; multiple services return HTTP 400 requiring an
explicit `MODEL_SERVICE_CONFIG.service_id`. Unknown explicit identities and roles
without configured endpoints remain rejected. An identity-only configuration is
still supported, but is unnecessary for a dedicated single-service Master.

Remove the old `MODEL_SERVICE_CONFIG` override used only for tree registration
(check template/base/zone inheritance so an older route is not exposed). Do not add a
`master_endpoint` to `MODEL_SERVICE_CONFIG` just for tree delivery: that field
enables `/rtp_llm/schedule` calls on the inference request path. Also do not retain
role endpoints unless remote inference is intended. Bootstrap never edits or disables
an explicitly configured inference route on your behalf.

Actual FlexLB/PD deployments must keep their existing inference route configuration.
They may use a separate tree VIP; without it, bootstrap remains backward-compatible
with `MODEL_SERVICE_CONFIG.master_endpoint`. Upgrade Master first: older Masters
require explicit `service_id` on registration; the new Master still accepts old
Workers. Then install the supporting Worker image with the simplified configuration.
Changing only the environment on an old Worker image would prevent cold-start
bootstrap. Stage the Worker image and configuration
together, verify one canary's tree/readiness and request errors, then expand.

This fixes the missing-tree startup window, not all rollout errors. Tokenizer
mapping changes still require a coordinated rollout: old-tree fingerprints
must not be bypassed to make a new Worker healthy.

The feature is disabled unless `CONSTRAINT_TREE_IGRAPH_ENABLED=true`. Environment
variables map to Spring properties `constraint.tree.igraph.*`.

```text
CONSTRAINT_TREE_IGRAPH_ENABLED=true
CONSTRAINT_TREE_IGRAPH_MODEL=gul_item
CONSTRAINT_TREE_IGRAPH_TABLE=<eligible-item-table>
CONSTRAINT_TREE_IGRAPH_SEARCH_DOMAIN=<query VIP domain>
CONSTRAINT_TREE_IGRAPH_UPDATE_DOMAIN=<update VIP domain required by SDK initialization>
CONSTRAINT_TREE_IGRAPH_CLUSTER=DEFAULT
CONSTRAINT_TREE_IGRAPH_SRC=whale_constraint_tree
CONSTRAINT_TREE_IGRAPH_PKEY_FIELD=pkey
CONSTRAINT_TREE_IGRAPH_ITEM_FIELD=item_id
CONSTRAINT_TREE_IGRAPH_SID_FIELD=sid
CONSTRAINT_TREE_IGRAPH_QUERY_ENTITY=EDGE
CONSTRAINT_TREE_IGRAPH_KEY_PREFIX=gul_item_bucket_
CONSTRAINT_TREE_IGRAPH_BUCKET_ALGORITHM=CRC32
CONSTRAINT_TREE_IGRAPH_BUCKET_COUNT=4096
CONSTRAINT_TREE_IGRAPH_CONCURRENCY=16
CONSTRAINT_TREE_IGRAPH_MAX_ROWS_PER_BUCKET=2000
CONSTRAINT_TREE_IGRAPH_SOURCE_ROW_LIMIT=2000
CONSTRAINT_TREE_IGRAPH_QUERY_TIMEOUT_MS=5000
CONSTRAINT_TREE_IGRAPH_ROUND_TIMEOUT_SECONDS=300
CONSTRAINT_TREE_IGRAPH_RETRIES=1
CONSTRAINT_TREE_IGRAPH_INTERVAL_SECONDS=600
CONSTRAINT_TREE_IGRAPH_SOURCE_READY=false
CONSTRAINT_TREE_IGRAPH_ALLOW_NON_ATOMIC_READ=false
CONSTRAINT_TREE_IGRAPH_DRY_RUN=true
```

Replace table/domain placeholders and field names. Enable the final two flags
only after the prerequisites above are met. The update domain is an SDK builder
requirement; our adapter never calls a write API. Do not embed personal credentials.

`QUERY_ENTITY` selects the bucket query entry point independently of the storage
type: `EDGE` (default) uses `g.E()` and Edge results; `VERTEX` uses `g.V()` and
Vertex results. A KKV bucket queried through `VERTEX` can still return multiple
items for one pkey. It remains a bucket traversal, not a KV key-manifest read.
Verify the entry point against the deployed SDK and its configured query route
before enabling it. Unexpected result types and wrong pkeys fail the round.

Start with `DRY_RUN=true`: the active Master traverses and validates all buckets,
reports item/SID counts, maximum bucket occupancy and read duration, but NEVER
submits a CSR build. The two readiness acknowledgements are not required in this
mode. Successful source status is `VALIDATED_NO_PUBLISH`, not proof of source
completeness. Failed reads/cap checks report `FAILED` without partial publication.
After source reconciliation and accepting non-atomic reads, configure
`DRY_RUN=false`, `SOURCE_READY=true`, `ALLOW_NON_ATOMIC_READ=true` and restart
through the normal deployment process. These are startup properties, not HTTP
switches. Dry run does not disable manual builds or existing tree reconciliation.

### Model codebook configuration

Set `CONSTRAINT_TREE_CODEBOOK_CONFIG` on every inference Worker of the model. For
a three-level doc vocabulary, a configuration has the following shape (the start
token must be selected from the real request template before deployment):

```json
{
  "format": "symbol_template",
  "symbol_template": "<doc_{level}_{value}>",
  "levels": 3,
  "level_base": 0,
  "start_token": "<actual-business-start-token>"
}
```

`{value}` is an unsigned decimal string; leading zeros are significant. Optional
`{level}` must appear in order, starting at `level_base`. Templates are ASCII,
with one value placeholder and at most one level placeholder; `levels` is 1–64.
For example, `C{value}` with `levels=4` describes a four-symbol C codebook.
`start_token_id` can replace `start_token`. End defaults to the wrapper's effective
EOS; `end_token` or `end_token_id` can explicitly select a different model boundary.
Supplying both a symbol and ID requires agreement. Start/end IDs must differ and
must not alias any SID symbol. New profiles require an explicit start boundary;
they never infer the start ID from business SID numbers or default BOS.

Without this variable, the existing C vocabulary, start ID 1699, effective EOS,
two-symbol conversion and v1 fingerprint are preserved. Configured profiles use
a v2 fingerprint that covers the descriptor, boundaries and sorted real vocabulary
IDs. Master obtains this manifest from Workers; do not configure a second grammar
on Master. All Workers must finish a consistent rollout before new tree publication.
Mapping mismatch, aliases, unknown symbols or a symbol split into multiple tokenizer
tokens fail closed. Numeric token-ID build requests retain their existing API.

`CONSTRAINT_TREE_IGRAPH_INITIAL_DELAY_SECONDS` controls the first scheduled scan
independently from `CONSTRAINT_TREE_IGRAPH_INTERVAL_SECONDS`. It defaults to the
interval for compatibility; set it to `0` to attempt a scan immediately after
startup. Only the active Master scans. The manual refresh endpoint remains available.
Source status includes live `progress` (completed/total buckets, partial item/SID
counts, elapsed milliseconds, capped buckets and misplaced items), `failedBucket`,
`mappingVerified` and `codebook`. Failed rounds retain progress instead of resetting
all counts to zero. `VALIDATED_NO_PUBLISH` validates mapping and source traversal;
it does not build a CSR, establish source snapshot completeness, or activate Workers.

For a numeric-source deployment override:

```text
CONSTRAINT_TREE_IGRAPH_BUCKET_ALGORITHM=ITEM_ID_MOD
CONSTRAINT_TREE_IGRAPH_BUCKET_COUNT=4000
CONSTRAINT_TREE_IGRAPH_PKEY_FIELD=item_bucket_id
CONSTRAINT_TREE_IGRAPH_CONCURRENCY=4
CONSTRAINT_TREE_IGRAPH_RETRIES=0
```

For this numeric-source override, remove `CONSTRAINT_TREE_IGRAPH_KEY_PREFIX`
entirely from zone JSON (do not retain an old prefix, or fill a space/`null`).
Explicit empty still works on platforms that support it.
MODEL must be the actual Worker discovery model key, not an inferred project name.

Only the active Master polls. An additional round is skipped while a read is
running, or while a build/publication runs in publishing mode. New artifact versions use at least wall-clock
milliseconds and exceed the local latest accepted version; this is an artifact
version, not an iGraph data version. Keep a single active Master and avoid
concurrent manual full-input submissions from a different versioning scheme.

```bash
# Read status of source fetching (SUBMITTED does NOT mean Workers activated).
curl http://MASTER/rtp_llm/constraint_tree/source/status
# Manually enqueue a refresh; 202 means queued, 409 means busy/not ready.
curl -X POST http://MASTER/rtp_llm/constraint_tree/source/refresh
# Existing build/publication status remains authoritative for Worker activation.
curl http://MASTER/rtp_llm/constraint_tree/status
```

The first automatic read starts after one configured interval. Manual refresh
can start it earlier. Protect these management routes with existing deployment
network/access controls; no new authentication mechanism is added here.

To test one numeric bucket without starting Master, use the packaged classpath
and the same `CONSTRAINT_TREE_IGRAPH_*` endpoint/table/field environment:

```bash
timeout 30s "$JAVA_HOME/bin/java" --class-path 'rtp_llm/flexlb/flexlb-api/target/FlexLB/BOOT-INF/classes:rtp_llm/flexlb/flexlb-api/target/FlexLB/BOOT-INF/lib/*' rtp_llm/flexlb/scripts/IgraphReadProbe.java 0
```

The probe only queries one key and prints counts, never SIDs or tree publication.
Successful zero rows show an empty response, not a populated/correct table. Keep
an outer timeout because SDK discovery initialization can precede query timeouts.

## Unbucketed KV tables

Set `CONSTRAINT_TREE_IGRAPH_TABLE_TYPE=KV` for an unbucketed table. The default
`KKV` retains the existing bucket reader. KV mode uses batched
`g.V("key1;key2;...").by("table")` queries and parses vertices. Projection fields
are deduplicated, so the primary-key and item fields may both be `itemid`.

KV point queries cannot enumerate a table. Supply a complete UTF-8 primary-key
file, one key per line, and mount it read-only into every Master container:

```text
CONSTRAINT_TREE_IGRAPH_TABLE_TYPE=KV
CONSTRAINT_TREE_IGRAPH_KEYS_FILE=/data/constraint-tree/item_ids.txt
CONSTRAINT_TREE_IGRAPH_KV_BATCH_SIZE=256
CONSTRAINT_TREE_IGRAPH_PKEY_FIELD=itemid
CONSTRAINT_TREE_IGRAPH_ITEM_FIELD=itemid
CONSTRAINT_TREE_IGRAPH_SID_FIELD=alignerid
CONSTRAINT_TREE_IGRAPH_DRY_RUN=true
```

Keep the existing table/domain/model, timeout, concurrency, source-readiness and
empty-SID policy settings. Bucket algorithm/count/prefix/row-limit settings are
unused in KV mode. A batch contains 1..4096 keys, with at most `CONCURRENCY`
batches in flight. Every requested key must return exactly one valid vertex;
missing, duplicate, unexpected or malformed records fail the entire refresh.
Timeouts, lost leadership and SDK errors retain the active tree. `SKIP` still
applies only to an explicitly empty SID, not a missing key or field.

The file must list the full current eligible key set. Empty files, blank lines,
duplicate keys and keys outside `[A-Za-z0-9_.-]+` fail the round. Publish a complete
immutable file using an atomic rename; never edit the file in place during a
read. Each refresh opens the path again, so replacement/deletion of keys is
reflected in the next successfully built tree. Keep the manifest and table
consistent: a missing key retains the old tree instead of publishing a partial
one. A partial but syntactically valid file cannot be detected automatically;
reconcile completeness against the authoritative source. This is not an iGraph
snapshot or scan, and no automatic key-discovery API is assumed.

KV status reports `buckets=0`, `items` as the validated key count and
`maxBucketRows=1`. A dry run must reach `VALIDATED_NO_PUBLISH` before enabling
publication. SID syntax and Worker mapping requirements are unchanged; this
does not add support for a different tokenizer or SID encoding.
With `TABLE_TYPE=KV`, `IgraphReadProbe.java` also accepts one actual primary key
instead of a bucket number and performs a single read without publishing a tree.

## Packaging

The open-source common module contains only `SidBucketClient`. The SDK adapter
lives in `internal_source/java/igraph` and is included by FlexLB's internal
profile. The existing CI already installs `flexlb-common`, builds internal Java
modules, and packages FlexLB. No CI YAML or Dockerfile changes were made.

Pinned SDK: `com.alibaba.etao.igraph:igraph-client:2.1.7`; its required provided
dependencies are declared in the internal module. Dependency resolution, tests,
local Master packaging, packaged class loading and a small CSR encode/decode
check have passed. The adapter excludes EagleEye's extra SLF4J binding so the
package retains a single Logback implementation. This is not a full service
startup against real SDK discovery endpoints. The SDK bean is not created with
the feature disabled.

## Local verification

Use the repository `test-execution` skill; execute inside the existing development
container as the non-root owner. No Bazel/source/CI changes are needed for the
Java reader itself. For a missing/stale native Worker binary, run the skill's
precheck and wrapper before rebuilding its existing target.

Inside the container, set `JAVA_HOME`, `MAVEN_CMD` and `MAVEN_SETTINGS` to the
working local Java 21/Maven/internal-mirror configuration, then:

```bash
export CONSTRAINT_TREE_CPP_WORKER_BINARY=/absolute/repo/bazel-bin/rtp_llm/cpp/api_server/test/constraint_tree_test_server
bash rtp_llm/flexlb/scripts/test_igraph_constraint_tree.sh
```

The script refuses to run outside a container, as root, or without the native
test Worker, to avoid silently skipping its HTTP E2E. It performs:

- Internal adapter unit tests using real SDK types and mocked SDK responses.
- Reader tests for bounded async requests, SID dedup, timeout, retry, cancellation,
  malformed/overflow input, and same-SID item deletion.
- Poller tests for readiness/leadership gates, non-overlap, source-failure
  isolation, scheduler recovery, environment configuration, monotonically
  increasing local versions and HTTP control routes.
- Synthetic 2-million-item / 2-million-SID / 4096-bucket reader test, followed by
  fingerprinting, SID mapping, CSR construction and codec checks. Separate
  timings are recorded for local merge, mapping and construction; none is real
  iGraph RT or GPU latency. The existing million-variable-length-token-path
  construction regression also runs.
- Numeric 4000-bucket bounded-concurrency tests, exact large-ID modulo, server
  cap equality rejection, dry-run/no-publication and 2.5-million-item merge test.
- Fake bucket source -> real Java CSR builder/publisher -> native C++ HTTP Worker,
  failure retaining old tree, subsequent update and current/backup checks;
  existing mapping/restart/publication regressions are included.

The numeric update run had 7 internal SDK tests and 59 API tests (66 total).
After testing, build the local Java package inside the same container:

```bash
# From rtp_llm/flexlb; internal modules were installed by the test script.
"$MAVEN_CMD" -s "$MAVEN_SETTINGS" -B -pl flexlb-api -am -Pinternal -DskipTests clean package
# From the repository root, check only the packaged classes/dependencies.
"$JAVA_HOME/bin/java" --class-path 'rtp_llm/flexlb/flexlb-api/target/FlexLB/BOOT-INF/classes:rtp_llm/flexlb/flexlb-api/target/FlexLB/BOOT-INF/lib/*' rtp_llm/flexlb/scripts/IgraphPackageSmoke.java
```

Artifact: `rtp_llm/flexlb/flexlb-api/target/ai-whale.tgz`. This is the local
Master Java package, not a Whale inference image or an uploaded release.

Missing real-service acceptance inputs: test iGraph table, query/update domains,
read permission, completed initial data, and confirmed truncation/retention limits.
Use real data to measure bucket occupancy, per-query P50/P99, whole-round time,
maximum concurrent requests, Master heap/GC, and comparison with an authoritative
source dump before enabling publication. No live iGraph write/load test is
authorized or performed by the local test script.

The earlier C-tokenizer wrapper source defect was fixed and verified against
the real checkpoint vocabulary and actual inference Worker startup. Full C-coded
SID publication and fixed 1024/1500-beam historical-prompt replay passed on the
local BF16 checkpoint/H20, not the current online checkpoint/L20. See
`build_logs/csr_saro_release_validation_20260908.md` for exact evidence and limits.
The local Master Java package does not include the native Worker fix: deployments
must already run the mapping-aware CSR Worker. The numeric-bucket update changes
only Master; compatible Workers from the previous mapped-CSR release need not
be rebuilt or replaced.

## First test deployment

1. Upgrade all inference Workers to the mapping-aware build, with
   `CONSTRAINT_TREE_REQUIRED=true`, `WARM_UP=0`, `ACT_TYPE=bf16`, and no legacy
   `TREE_DECODE_CONFIG`. Keep business requests away until their trees are ready.
2. Deploy the matching Master image, initially with iGraph disabled. Verify
   Worker discovery and `/constraint_tree_mapping_status` on every Worker.
   Mixed fingerprints block publication until the model rollout is consistent.
3. Supply the real iGraph configuration above and verify initialization, delete
   semantics, bucket agreement and server limits. Only then enable source reads
   and acknowledge the two readiness/consistency flags.
4. Trigger `/rtp_llm/constraint_tree/source/refresh`. Check source item counts,
   then Master `READY` and every Worker's active version/digests. The default
   60-second reconciliation can lag behind actual Worker activation.
5. Send isolated requests with the actual beam schedule. The root must contain at
   least the first step's width of distinct first-token candidates. Later steps
   need enough valid candidates across surviving parents; otherwise the request
   fails closed. Fixed beams and positive `variable_num_beams` schedules are
   supported by the variable-beam Worker release; older fixed-only Workers still
   reject non-empty schedules. Upgrade and verify Workers before enabling traffic.

Master and Worker are separate release artifacts. Do not deploy only the Java
`ai-whale.tgz` and assume it updates the native inference implementation.
