package org.flexlb.constraint;

import lombok.extern.slf4j.Slf4j;
import org.flexlb.consistency.LBStatusConsistencyService;
import org.flexlb.constraint.source.SidBucketClient;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.core.env.Environment;
import org.springframework.stereotype.Component;

import javax.annotation.PostConstruct;
import javax.annotation.PreDestroy;
import java.time.Clock;
import java.time.Duration;
import java.nio.file.Path;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/** Disabled by default. A successful read denotes a complete keyspace traversal, not a source epoch. */
@Slf4j
@Component
@ConditionalOnProperty(name = "constraint.tree.igraph.enabled", havingValue = "true")
public class IgraphConstraintTreePoller {
    @FunctionalInterface
    private interface Reader {
        BucketSidReader.Result read(BooleanSupplier mayContinue, Consumer<BucketSidReader.Progress> progress,
                                     Consumer<String> validateSid) throws Exception;
    }

    private final Reader reader;
    private final ConstraintTreeBuildService builds;
    private final BooleanSupplier leader;
    private final String model;
    private final boolean sourceReady;
    private final boolean allowNonAtomicRead;
    private final boolean dryRun;
    private final long intervalSeconds;
    private long initialDelaySeconds;
    private int totalBuckets;
    private BucketSidReader diskReader;
    private Environment sourceEnvironment;
    private final Clock clock;
    private final AtomicBoolean running = new AtomicBoolean();
    private final AtomicBoolean closed = new AtomicBoolean();
    private final ScheduledExecutorService scheduler = Executors.newSingleThreadScheduledExecutor(runnable -> {
        Thread thread = new Thread(runnable, "constraint-tree-igraph-reader");
        thread.setDaemon(true);
        return thread;
    });
    private volatile Status status = new Status("IDLE", 0, 0, 0, 0, 0, 0, "not started");

    public record Status(String state, long startedAtMillis, long finishedAtMillis, long submittedVersion,
                         int buckets, long items, long uniqueSids, String message,
                         long skippedEmptySids, long eligibleItems, int maxBucketRows,
                         BucketSidReader.Progress progress, String failedBucket,
                         boolean mappingVerified, SidCodebook codebook) {
        public Status(String state, long startedAtMillis, long finishedAtMillis, long submittedVersion,
                      int buckets, long items, long uniqueSids, String message,
                      long skippedEmptySids, long eligibleItems, int maxBucketRows) {
            this(state, startedAtMillis, finishedAtMillis, submittedVersion, buckets, items, uniqueSids, message,
                    skippedEmptySids, eligibleItems, maxBucketRows, null, "", false, null);
        }
        public Status(String state, long startedAtMillis, long finishedAtMillis, long submittedVersion,
                      int buckets, long items, long uniqueSids, String message) {
            this(state, startedAtMillis, finishedAtMillis, submittedVersion, buckets, items, uniqueSids,
                    message, 0, items, 0);
        }
    }

    @Autowired
    public IgraphConstraintTreePoller(SidBucketClient client, ConstraintTreeBuildService builds,
                                     LBStatusConsistencyService consistency, Environment env) {
        this(createReader(client, env), builds, consistency::isMaster, required(env, "model"),
                Boolean.parseBoolean(env.getProperty("constraint.tree.igraph.source.ready", "false")),
                Boolean.parseBoolean(env.getProperty("constraint.tree.igraph.allow.non.atomic.read", "false")),
                number(env, "interval.seconds", 600), Clock.systemUTC(),
                Boolean.parseBoolean(env.getProperty("constraint.tree.igraph.dry.run", "false")));
        initialDelaySeconds = number(env, "initial.delay.seconds", (int) intervalSeconds);
        if (initialDelaySeconds < 0) { throw new IllegalArgumentException("initial delay must not be negative"); }
        totalBuckets = "KV".equals(env.getProperty("constraint.tree.igraph.table.type"))
                ? 0 : number(env, "bucket.count", 4096);
        sourceEnvironment = env;
        if (totalBuckets > 0) { diskReader = createBucketReader(client, env); }
    }

    private static Reader createReader(SidBucketClient client, Environment env) {
        var tableType = SidBucketClient.TableType.valueOf(env.getProperty("constraint.tree.igraph.table.type", "KKV"));
        if (tableType == SidBucketClient.TableType.KV) {
            return new KvSidReader(client, Path.of(required(env, "keys.file")), new KvSidReader.Settings(
                    number(env, "kv.batch.size", 256), number(env, "concurrency", 16),
                    Duration.ofMillis(number(env, "query.timeout.ms", 5000)),
                    Duration.ofSeconds(number(env, "round.timeout.seconds", 300)), number(env, "retries", 1),
                    BucketSidReader.EmptySidPolicy.valueOf(env.getProperty(
                            "constraint.tree.igraph.empty.sid.policy", "REJECT"))))::read;
        }
        return createBucketReader(client, env)::read;
    }

    private static BucketSidReader createBucketReader(SidBucketClient client, Environment env) {
        return new BucketSidReader(client, new BucketSidReader.Settings(
                        requiredPrefix(env), number(env, "bucket.count", 4096),
                        number(env, "concurrency", 16), number(env, "max.rows.per.bucket", 2000),
                        Duration.ofMillis(number(env, "query.timeout.ms", 30000)),
                        Duration.ofSeconds(number(env, "round.timeout.seconds", 300)),
                        number(env, "retries", 2),
                        BucketSidReader.BucketAlgorithm.valueOf(env.getProperty(
                                "constraint.tree.igraph.bucket.algorithm", "CRC32")),
                        number(env, "source.row.limit", 0),
                        BucketSidReader.EmptySidPolicy.valueOf(env.getProperty(
                                "constraint.tree.igraph.empty.sid.policy", "REJECT"))));
    }

    IgraphConstraintTreePoller(BucketSidReader reader, ConstraintTreeBuildService builds, BooleanSupplier leader,
                               String model, boolean sourceReady, boolean allowNonAtomicRead,
                               long intervalSeconds, Clock clock) {
        this(reader, builds, leader, model, sourceReady, allowNonAtomicRead, intervalSeconds, clock, false);
    }

    IgraphConstraintTreePoller(BucketSidReader reader, ConstraintTreeBuildService builds, BooleanSupplier leader,
                               String model, boolean sourceReady, boolean allowNonAtomicRead,
                               long intervalSeconds, Clock clock, boolean dryRun) {
        this(reader::read, builds, leader, model, sourceReady, allowNonAtomicRead, intervalSeconds, clock, dryRun);
    }

    private IgraphConstraintTreePoller(Reader reader, ConstraintTreeBuildService builds, BooleanSupplier leader,
                               String model, boolean sourceReady, boolean allowNonAtomicRead,
                               long intervalSeconds, Clock clock, boolean dryRun) {
        if (model == null || model.isBlank() || intervalSeconds < 1) {
            throw new IllegalArgumentException("model and positive polling interval are required");
        }
        this.reader = reader;
        this.builds = builds;
        this.leader = leader;
        this.model = model;
        this.sourceReady = sourceReady;
        this.allowNonAtomicRead = allowNonAtomicRead;
        this.dryRun = dryRun;
        this.intervalSeconds = intervalSeconds;
        this.initialDelaySeconds = intervalSeconds;
        this.clock = clock;
    }

    @PostConstruct
    public void start() {
        scheduler.scheduleWithFixedDelay(this::pollOnce, initialDelaySeconds, intervalSeconds, TimeUnit.SECONDS);
    }

    public Status getStatus() { return status; }

    public String getModel() { return model; }

    /** The HTTP handler only enqueues work; it never waits for the source or CSR build. */
    public boolean trigger() {
        if (!eligible() || !running.compareAndSet(false, true)) { return false; }
        try {
            scheduler.execute(this::readAndSubmit);
            return true;
        } catch (RuntimeException e) {
            running.set(false);
            throw e;
        }
    }

    public void pollOnce() {
        try {
            if (!eligible() || !running.compareAndSet(false, true)) { return; }
            readAndSubmit();
        } catch (RuntimeException e) {
            // ScheduledExecutor suppresses all later executions if a scheduled callback throws.
            // In particular, a transient failure of the leader/status lookup must not stop polling.
            status = new Status("FAILED", 0, clock.millis(), 0, 0, 0, 0,
                    "refresh eligibility check failed; existing tree retained: " + e.getMessage());
            log.error("iGraph refresh eligibility check failed; will retry next interval", e);
        }
    }

    private boolean eligible() {
        if (closed.get() || !leader.getAsBoolean()) { return false; }
        if (dryRun) { return true; }
        if (!sourceReady || !allowNonAtomicRead) {
            status = new Status("NOT_READY", 0, clock.millis(), 0, 0, 0, 0,
                    "confirm source initialization and explicitly accept non-atomic bucket reads before enabling publication");
            return false;
        }
        var state = builds.getStatus().state();
        return state != ConstraintTreeModels.BuildState.BUILDING
                && state != ConstraintTreeModels.BuildState.QUEUED
                && state != ConstraintTreeModels.BuildState.PUBLISHING;
    }

    private Status scanStatus(String state, long started, long finished, long version, String message,
                              BucketSidReader.Progress progress, boolean mappingVerified, SidCodebook codebook) {
        return new Status(state, started, finished, version, progress.buckets(), progress.items(),
                progress.uniqueSids(), message, progress.skippedEmptySids(),
                progress.items() - progress.skippedEmptySids(), progress.maxBucketRows(), progress,
                "FAILED".equals(state) ? progress.currentBucket() : "", mappingVerified, codebook);
    }

    private void readAndSubmit() {
        long started = clock.millis();
        var empty = new BucketSidReader.Progress(0, totalBuckets, 0, 0, 0, 0, 0, 0, "", 0);
        status = scanStatus("READING", started, 0, 0, "preflighting Worker SID mapping", empty, false, null);
        try {
            var mapping = builds.sourceMapping(model);
            if (mapping == null) { throw new IllegalStateException("Worker SID mapping is unavailable"); }
            SidCodebook codebook = mapping.resolvedCodebook();
            if (useDisk(mapping)) {
                readPacked(started, mapping);
                return;
            }
            boolean verified = true;
            status = scanStatus("READING", started, 0, 0, "reading configured iGraph source", empty, verified, codebook);
            var result = reader.read(() -> !closed.get() && leader.getAsBoolean(),
                    progress -> status = scanStatus("READING", started, 0, 0, "reading configured iGraph source",
                            progress, verified, codebook),
                    mapping::validateSid);
            if (!eligible()) { throw new IllegalStateException("no longer eligible to submit tree"); }
            var complete = new BucketSidReader.Progress(result.bucketCount(), totalBuckets, result.itemCount(),
                    result.sids().size(), result.maxBucketRows(), result.skippedEmptySids(), result.cappedBuckets(),
                    result.misplacedItems(), "", result.elapsedMillis());
            if (dryRun) {
                status = scanStatus("VALIDATED_NO_PUBLISH", started, clock.millis(), 0,
                        "dry run; source traversal completed; mappingVerified=" + verified
                                + "; maxBucketRows=" + result.maxBucketRows() + "; readMs=" + result.elapsedMillis()
                                + "; source completeness and snapshot consistency NOT verified; no tree submitted",
                        complete, verified, codebook);
                log.info("iGraph dry run: buckets={}, items={}, sids={}, maxBucketRows={}, readMs={}, skippedEmptySids={}",
                        result.bucketCount(), result.itemCount(), result.sids().size(),
                        result.maxBucketRows(), result.elapsedMillis(), result.skippedEmptySids());
                return;
            }
            long version = Math.max(clock.millis(), Math.addExact(builds.getStatus().requestedVersion(), 1));
            var request = new ConstraintTreeModels.BuildRequest(version, model, null, null, null, null, result.sids());
            var submission = builds.submit(request);
            if (submission.state() != ConstraintTreeModels.SubmissionState.ACCEPTED) {
                throw new IllegalStateException("tree submission rejected: " + submission.state());
            }
            status = scanStatus("SUBMITTED", started, clock.millis(), version,
                    "read completed; check constraint_tree/status for actual build and Worker activation",
                    complete, verified, codebook);
            log.info("iGraph tree input submitted: version={}, buckets={}, items={}, sids={}, readMs={}, skippedEmptySids={}",
                    version, result.bucketCount(), result.itemCount(), result.sids().size(), result.elapsedMillis(),
                    result.skippedEmptySids());
        } catch (Exception e) {
            Status previous = status;
            status = scanStatus("FAILED", started, clock.millis(), 0,
                    "source read/submission failed; existing tree retained: " + e.getMessage(),
                    previous.progress(), previous.mappingVerified(), previous.codebook());
            log.error("iGraph tree refresh failed; existing tree retained", e);
        } finally {
            running.set(false);
        }
    }

    private boolean useDisk(ConstraintTreeSidMapping mapping) {
        if (diskReader == null) { return false; }
        String mode = sourceEnvironment.getProperty("constraint.tree.igraph.storage.mode", "MEMORY");
        if ("MEMORY".equals(mode)) { return false; }
        if (!"AUTO".equals(mode) && !"PACKED_DISK".equals(mode)) {
            throw new IllegalArgumentException("storage.mode must be AUTO, PACKED_DISK or MEMORY");
        }
        try { new PackedSidCodec(mapping); return true; }
        catch (IllegalArgumentException e) { if ("PACKED_DISK".equals(mode)) { throw e; } return false; }
    }

    private void readPacked(long started, ConstraintTreeSidMapping mapping) throws Exception {
        var codec = new PackedSidCodec(mapping);
        Path root = Path.of(sourceEnvironment.getProperty("constraint.tree.work.dir",
                Path.of(System.getProperty("java.io.tmpdir"), "rtp-constraint-tree").toString()));
        var sourceIdentity = new java.util.TreeMap<String, String>();
        for (String key : new String[]{"model", "table", "table.type", "search.domain", "update.domain", "cluster",
                "src", "pkey.field", "item.field", "sid.field", "query.entity", "key.prefix", "bucket.count",
                "bucket.algorithm", "max.rows.per.bucket", "source.row.limit", "empty.sid.policy", "source.epoch"}) {
            sourceIdentity.put(key, sourceEnvironment.getProperty("constraint.tree.igraph." + key, ""));
        }
        var digest = ConstraintTreeSidMapping.newDigest();
        ConstraintTreeSidMapping.update(digest, "packed-scan-v1\n" + sourceIdentity + "\n" + mapping.fingerprint());
        String identity = java.util.HexFormat.of().formatHex(digest.digest());
        try (var store = new ExternalSidStore(root.resolve(identity), identity, codec,
                number(sourceEnvironment, "buffer.entries", 2_000_000),
                number(sourceEnvironment, "checkpoint.buckets", 1024), totalBuckets)) {
            var empty = store.resume();
            status = scanStatus("READING", started, 0, 0,
                    "packed disk scan; uniqueSids=-1 until exact merge; resuming bucket " + empty.buckets(),
                    empty, true, mapping.resolvedCodebook());
            var read = diskReader.scan(() -> !closed.get() && leader.getAsBoolean(),
                    progress -> status = scanStatus("READING", started, 0, 0,
                            "packed disk scan; global SID dedup pending (uniqueSids=-1)", progress, true,
                            mapping.resolvedCodebook()), sid -> { }, store);
            status = scanStatus("MERGING", started, 0, 0, "exact external SID merge/deduplication", read,
                    true, mapping.resolvedCodebook());
            var source = store.finish(mapping.fingerprint(), () -> !closed.get() && leader.getAsBoolean());
            var complete = new BucketSidReader.Progress(read.buckets(), totalBuckets, read.items(), source.count(),
                    read.maxBucketRows(), read.skippedEmptySids(), read.cappedBuckets(), read.misplacedItems(), "", read.elapsedMillis());
            if (!eligible()) { throw new IllegalStateException("no longer eligible to submit tree"); }
            if (dryRun) {
                store.reset();
                status = scanStatus("VALIDATED_NO_PUBLISH", started, clock.millis(), 0,
                        "dry run; exact packed SID merge completed; mappingVerified=true; maxBucketRows=" + read.maxBucketRows()
                                + "; readMs=" + read.elapsedMillis()
                                + "; source completeness and snapshot consistency NOT verified; no tree submitted",
                        complete, true, mapping.resolvedCodebook());
            } else {
                long version = Math.max(clock.millis(), Math.addExact(builds.getStatus().requestedVersion(), 1));
                var detached = store.detach(source);
                var submitted = builds.submitPacked(version, model, mapping, detached, root);
                if (submitted.state() != ConstraintTreeModels.SubmissionState.ACCEPTED) {
                    java.nio.file.Files.deleteIfExists(detached.file());
                    throw new IllegalStateException("packed tree submission rejected: " + submitted.state());
                }
                status = scanStatus("SUBMITTED", started, clock.millis(), version,
                        "disk CSR build submitted; check constraint_tree/status for activation", complete, true,
                        mapping.resolvedCodebook());
            }
        }
    }

    @PreDestroy
    public void close() {
        closed.set(true);
        scheduler.shutdownNow();
    }

    private static int number(Environment env, String key, int fallback) {
        return Integer.parseInt(env.getProperty("constraint.tree.igraph." + key, Integer.toString(fallback)));
    }

    private static String required(Environment env, String key) {
        String value = env.getProperty("constraint.tree.igraph." + key);
        if (value == null || value.isBlank()) { throw new IllegalArgumentException("missing iGraph " + key); }
        return value;
    }

    private static String requiredPrefix(Environment env) {
        String value = env.getProperty("constraint.tree.igraph.key.prefix");
        if (value == null && "ITEM_ID_MOD".equals(env.getProperty("constraint.tree.igraph.bucket.algorithm"))) {
            return "";
        }
        if (value == null) { throw new IllegalArgumentException("missing iGraph key.prefix for CRC32 mode"); }
        return value;
    }
}
