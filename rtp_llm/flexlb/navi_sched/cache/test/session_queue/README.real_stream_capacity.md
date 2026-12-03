# Persistent RPC session capacity fixture

Run `real_stream_capacity.py --count 1500 --capacity 8192 --waves 2` in an
existing native SDK environment. Set `GET_TEMP_DATA_PATH` and `TMPDIR` to an
isolated writable directory. The script disables KMon reporting and creates no
VIP registrations. For the old-limit control use `--capacity 1024 --waves 1`.

One Python/native client Runtime connects through 1,500 distinct loopback IPv4
addresses to one native server process. GIG static discovery is checked against
all endpoints. The harness submits batches through the existing native
`Runtime.call`, ChannelR pipes and persistent remote graphs. There is no
application thread pool or custom network transport. The client queue is
explicitly raised to 8192 in this fixture so it cannot obscure the server limit;
production client configuration is unchanged. Both native queues use four Navi
worker threads; other native transport threads can grow and are measured.

The fixture verifies LIST, per-session quota, PUT and GET with 4 KiB hashed
payloads, then 6,000 indexed requests sharing the original channels. Endpoint
identity, reply identity, payload SHA and unchanged connection generations are
checked. Actual kernel socket metadata and native TaskQueue scheduling samples
are recorded, including RSS, FD and thread counts.

With capacity 8192, all 1,500 streams perform RPCs and the server records
processing 1501, including its maintenance graph. The last scheduling queue
sample is zero. With processing/queue limits 1024/1024, only 1023 business
streams receive LIST replies; the native cap-skip log records processing 1024
and 477 queued streams. Connected TCP sockets alone do not prove admitted
sessions.

Close has a fixed 30-second bound. After closing the original Runtime, a new
single diagnostic stream must observe processing 2 (maintenance plus diagnostic)
and queue zero. The server's TCP table must return to its listening-only baseline.
This observes asynchronous destruction rather than assuming immediate release.
A second wave uses the same live server and measures descriptor reuse.

The initial unpatched two-wave run observed remaining AF_INET/SOCK_STREAM/TCP descriptors that
were absent from the TCP tables: FD 945/socket FD 906 after each wave, versus
39/4 before any traffic. There was no second-wave growth, but these descriptors
were not initially proven reclaimed or attributed to an internal owner. Later
GDB/source tracing attributed them to cancelled GIG heartbeat streams retained
in the owner queue until notification or shutdown. See `../../upstream_gig/README.md`
for the pinned dependency fix and isolated rebuild requirements. Do not call the
original observation complete FD reclamation, AF_UNIX sockets, or a bounded pool.
Both server processes exit normally at fixture cleanup.

TaskQueue increment/decrement logs are not a complete accounting journal:
logger initialization/shutdown changes their coverage. Use the actual logged
counter samples; never infer instantaneous processing by subtracting line counts.
Earlier fixture development exposed both this accounting mistake and delayed
post-close destruction; the accepted checks preserve those boundaries.

This fixture validates real persistent RPC session admission and dispatch on
one physical development machine. It is not 1,500 business workers, a physical
multi-node deployment, VIP/GIG subscription acceptance or a throughput benchmark.
Verbose scheduling logs materially affect timing. Production native files and
BUILD targets do not change for this fixture. The separate GIG source fix
requires a fresh native core; the test alone does not release it.

For the patched candidate add `--require-fd-baseline`. A single small stream warms
the framework before the full load. Within the original 30-second close bound,
all socket FD types, TCP states and TCP tables must return to that warm baseline.
The second wave reads the first wave's committed data from the same StoreR and
must not grow total FD or non-socket FD counts. Total FD, thread and RSS retention
is reported separately; it is not hidden by the socket cleanup assertion.

