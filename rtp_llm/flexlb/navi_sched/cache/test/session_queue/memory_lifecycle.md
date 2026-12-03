# Isolated process-memory observations

These probes reuse the installed 905 SDK/native (`2bbf8f85…`), real Navi/GIG
loopback streams and the existing `real_stream_capacity.py` logging helpers.
They never contact the production VIP or load a production model. Run in an
independent development directory with that SDK on `PYTHONPATH`:

```
python /absolute/path/memory_lifecycle.py controller
python /absolute/path/memory_retention.py controller
```

Each starts three independent servers and four independent client processes.
Each server receives a **test-only** container-size argument 768 MiB and execution
reserve 256 MiB, giving 512 MiB logical cache budget (1.5 GiB total). This is not
an enforced cgroup limit or a production memory configuration. The controller
stops its fixture if a sampled total RSS reaches16 GiB; this is a sampled guard,
not continuous peak enforcement.

Each client appends5/7/9/11 MiB to one file,32 MiB total, with two replicas and
8 MiB maximum blocks. Every read checks length and whole-file SHA256. Three
waves use distinct keys and the same fixed inputs. Phases include write, read,
root deletion with clients still open, all clients closed, and bounded actual
Navi processing2/queue0 diagnostic admission plus socket-baseline restoration.
The diagnostic is one extra stream/server, closed before the final socket
sample. Budget remaining is taken only after fresh LIST replies update that
same measurement client's capacity; it includes reserved quota and offers no
independent quota gauge.

The first actual run verified12 reads and retained process RSS after deletion
and graph/socket release. The three server totals were215.9 MiB warm and
862.7/914.0/860.9 MiB after the three waves. Fresh remaining-capacity replies
showed only22,740/45,480/68,220 bytes total used after cleanup. The initial
fixture measured its30s post-exit diagnostic bound after client exit; its sealed
report separately records held-open-to-reaped intervals0.306/0.388/0.476s.
The current helper starts its close timer before client close ACKs and records
those results.

`memory_retention.py` is a separate one-wave diagnostic. It samples quiet10s and
30s with no workload RPC, then checks standard allocator APIs **inside each own
test server only**. It never attaches to or injects into another process.
`malloc_trim(0)` is skipped unless mallinfo2 exists and the global malloc symbol
belongs to libc.so.6. The observed interpreter exposed glibc2.32, no mallinfo2,
and malloc symbol owner `python`; no trim was attempted. Server RSS stayed
847,424 KiB through both quiet samples versus222,748 KiB warm, with22,740 bytes
Store usage. This is an unresolved allocator/framework ownership boundary,
not proof of a production allocator leak or a justified production trim policy.

Raw logs/results are preserved by the launchers outside the repository. The
source and report scopes explicitly separate sampled RSS from complete allocator
accounting, live Store charge, quota, connections and long-run leak bounds.

The final independent `memory_libc_trim.py` fixture explicitly opens libc.so.6
and uses its standard malloc_info(0, FILE*) with correctly declared
fopen/fflush/fclose signatures. It parses only root-level XML totals/system
entries; individual heap totals are not summed again. It then invokes
malloc_trim(0) only in each own test server after all workload clients exit,
Navi graphs/sockets are reaped, and30s quiet time passes.

In that one-wave run, all three servers reported64 heaps. Global fast/rest free
bytes totaled880,416,742, while server RSS totaled941,944 KiB after quiet30s.
All three trim calls returned1; RSS fell to651,700 KiB (290,244 KiB less), with
Store charge unchanged at22,740 bytes. RSS still exceeded the224,872 KiB warm
baseline. Each server and the controller exited0. Peak sampled total fixture
RSS was2,080,845,824 bytes. This proves partial glibc page retention/release in
this isolated workload; it neither attributes the entire production difference
nor establishes a production trimming policy. Earlier experiment files remain
unchanged. No test invokes allocator APIs on a different or production process.
