# GIG heartbeat cancellation patch

This patch belongs to the upstream AIOS GIG implementation in `alibaba.git`
(host `gitlab.alibaba-inc.com`), base commit
`a72c82bd8719e484200bff47aa898247e913f5b6`. It is kept here as a pinned build
input; do not commit it to an unrelated upstream branch or modify an existing
checkout to apply it.

The original server queue retains cancelled `HeartbeatServerStream` objects
until its condition variable is notified, another stream is added, or shutdown
flushes the map. `receiveCancel` sets the cancellation flag without waking the
owner. The queue has no periodic reap. These objects retain their server handler,
ServerContext, HTTP/2 transport and TCP_CLOSE descriptors even after the Navi
request graphs finish. Normal `Runtime.stop` does call GIG shutdown; it is not a
missing server-stop call. The existing `receiveCancel` also locks its nonrecursive
flush mutex before trying to acquire it again, preventing its intended best-effort
cancel send.

The patch binds each stream weakly to the already shared queue after insertion.
Cancellation notifies this existing queue without holding stream locks. Binding
checks cancellation again, covering cancel-before-add and insertion/binding races.
A pending predicate under the existing condition mutex prevents notifications
from being lost before the worker starts waiting. Atomic flags make cancellation
state safe to observe across these threads. No thread, timer, network transport,
biz/VIP publication or Navi snapshot reload is added.

Map changes are serialized under the existing stream mutex. Handler stop calls
run after unlocking. Removal requires the same observed stream instance, so a
stale flush cannot remove a replacement with the same ID. Production IDs already
come from the manager's monotonic atomic counter; the replacement test deliberately
forces ID reuse to verify this guard. Stopped queues reject new streams. Weak
ownership permits callbacks after queue destruction without creating a cycle.

The internal C++ class layout changes. Rebuild GIG and the native core from the
same patched source; do not mix old/new objects or reuse an old native hash. Public
pybind APIs and cache wire/key/proto formats do not change. Both existing queue
objects and their worker threads are reused; no unique-to-shared conversion is
needed.

`apply_cancel_reap.py` accepts only a separately marked isolated git worktree at
the pinned upstream HEAD, verifies the patch and every before/after checksum, and
rejects symlink escapes, the primary checkout and partially applied sources.
`--check` performs no writes. Already applied identical input is recognized
without applying twice. Use a new build output base and preserve the existing
build overlay separately, including checksums and its replayable private patch.
The historical release did not record every transitive baseline file hash; keep
that provenance gap explicit rather than inferring equality from HEAD alone.

Focused C++ fixtures cover cancellation before insertion/binding, lost wakeups,
active peers, unique 257-stream concurrent insertion, overlapping producer/cancel workloads with an exact healthy-ID set, repeated cancellation,
replacement identity, busy flush mutex and callbacks after stop/destruction.
Native validation must also exercise real 1,500 persistent streams over two waves,
require graph/transport/socket-descriptor cleanup within the fixed 30-second bound after
a small warmup, and read the same stored payload using a new client after the
first closes. Record total descriptors, anonymous poller descriptors, threads and RSS separately; a socket cleanup pass does not mean every anonymous descriptor returns to its initial value. The second wave must not grow either descriptor class. These focused queue fixtures create no real sockets: only the persistent-session harness validates socket ownership. Keep CPU/GPU SPI and mixed-version regressions separate from this
single-machine session-capacity evidence.

Every candidate manifest must bind cache native source hashes, this patch SHA,
the upstream HEAD, the full baseline overlay hashes, the new core SHA/BuildID and
runtime libraries. No production restart, configuration reload or deployment is
part of applying or testing this patch.

The existing KMonitor shutdown patch is a separate mandatory dependency input.
Apply it with the standard `packaging/build_native.py` path while building the
patched isolated source. Its pinned `MetricsSystem.cpp` before/after hashes must
match actual source bytes; copying `_native_build.json` fields from a previous
wheel does not establish this. The first experimental heartbeat candidate did
exactly that and failed three shutdown regressions; it was rejected and must not
be deployed. The accepted rebuild must pass those regressions with both the
heartbeat and KMonitor patches actually compiled into the same core.

The 2026-12-04 isolated verification used base `a72c82bd`, heartbeat patch
`4f111db6`, KMonitor patch `3580e29a`, and a separately recorded 29-file baseline
overlay. The repaired unstripped core SHA is `1125fe744d4ad4d8ad3bdacc97d61e8a4868c4f267d17cb718f556a03700bb71`
(BuildID `e427c803687f7266ea4082bf202e132747fcd40d`). Real 1,500-session waves
closed in 6.53 and 10.12 seconds within the fixed 30-second bound, returning
socket FDs from 1,504 to the warm baseline 4, with no TCP_CLOSE FDs. A new client
read all 1,500 previously written 4 KiB payloads with matching hashes while the
same StoreR stayed running. One eventpoll/eventfd pair beyond the single-stream
warmup remained; total FDs stayed at 43 across both waves. RSS and thread counts
were retained and are recorded separately; the test does not claim all memory or
threads return to their initial values.

`mixed_sdk_heartbeat.py` runs old and new SDKs in separate processes and records
their actual imported native/Python hashes. It covers old e1 and fbbb clients
against the new server, plus the reverse direction, including variable file
append, metadata-only head, selected-file reads and root deletion on every node.
These remain isolated tests, not production rollout or 1,500-GPU workload proof.
