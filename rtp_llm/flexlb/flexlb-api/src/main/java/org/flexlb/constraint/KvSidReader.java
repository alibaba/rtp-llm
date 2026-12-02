package org.flexlb.constraint;

import org.flexlb.constraint.source.SidBucketClient;

import java.io.BufferedReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.regex.Pattern;

/** Reads a complete primary-key manifest and resolves every key before returning a replacement SID set. */
public final class KvSidReader {
    private static final Pattern KEY = Pattern.compile("[A-Za-z0-9_.-]+");
    private final SidBucketClient client;
    private final Path keysFile;
    private final Settings settings;

    public record Settings(int batchSize, int concurrency, Duration queryTimeout, Duration roundTimeout,
                           int retries, BucketSidReader.EmptySidPolicy emptySidPolicy) {
        public Settings {
            if (batchSize < 1 || batchSize > 4096 || concurrency < 1 || concurrency > 256
                    || queryTimeout == null || queryTimeout.toMillis() < 1
                    || roundTimeout == null || roundTimeout.toMillis() < 1
                    || retries < 0 || retries > 3 || emptySidPolicy == null) {
                throw new IllegalArgumentException("invalid KV reader settings");
            }
        }
    }

    public KvSidReader(SidBucketClient client, Path keysFile, Settings settings) {
        if (keysFile == null || !keysFile.isAbsolute()) {
            throw new IllegalArgumentException("iGraph keys.file must be an absolute path");
        }
        this.client = client;
        this.keysFile = keysFile;
        this.settings = settings;
    }

    public BucketSidReader.Result read(BooleanSupplier mayContinue) throws Exception {
        return read(mayContinue, progress -> { }, SidCodebook.legacyReader()::validateSid);
    }

    public BucketSidReader.Result read(BooleanSupplier mayContinue, Consumer<BucketSidReader.Progress> progress,
                                       Consumer<String> validateSid) throws Exception {
        long started = System.nanoTime();
        long deadline = started + settings.roundTimeout().toNanos();
        var keys = new HashSet<String>();
        var sids = new HashSet<String>();
        long items = 0;
        long skipped = 0;
        try (BufferedReader input = Files.newBufferedReader(keysFile, StandardCharsets.UTF_8)) {
            while (true) {
                check(mayContinue, deadline);
                var batches = new ArrayList<List<String>>();
                for (int i = 0; i < settings.concurrency(); i++) {
                    var batch = new ArrayList<String>();
                    for (int j = 0; j < settings.batchSize(); j++) {
                        String key = input.readLine();
                        if (key == null) { break; }
                        check(mayContinue, deadline);
                        if (!KEY.matcher(key).matches() || !keys.add(key)) {
                            throw new IllegalStateException("invalid or duplicate primary key in iGraph keys.file");
                        }
                        batch.add(key);
                    }
                    if (batch.isEmpty()) { break; }
                    batches.add(List.copyOf(batch));
                }
                if (batches.isEmpty()) { break; }
                var pending = new ArrayList<CompletableFuture<List<SidBucketClient.Row>>>();
                try {
                    for (var batch : batches) {
                        check(mayContinue, deadline);
                        pending.add(start(batch));
                    }
                    for (int i = 0; i < batches.size(); i++) {
                        var rows = await(pending.get(i), batches.get(i), mayContinue, deadline);
                        var remaining = new HashSet<>(batches.get(i));
                        if (rows == null || rows.size() != remaining.size()) {
                            throw new IllegalStateException("iGraph KV response does not contain every requested primary key");
                        }
                        for (var row : rows) {
                            if (row == null || !remaining.remove(row.pkey()) || row.itemId() == null
                                    || row.itemId().isBlank() || row.sid() == null) {
                                throw new IllegalStateException("invalid, unexpected or duplicate item in iGraph KV response");
                            }
                            items++;
                            if (row.sid().isEmpty() && settings.emptySidPolicy() == BucketSidReader.EmptySidPolicy.SKIP) {
                                skipped++;
                                continue;
                            }
                            try {
                                validateSid.accept(row.sid());
                            } catch (IllegalArgumentException e) {
                                throw new IllegalStateException("invalid SID in iGraph KV response: " + e.getMessage(), e);
                            }
                            sids.add(row.sid());
                        }
                    }
                } finally {
                    progress.accept(new BucketSidReader.Progress(0, 0, items, sids.size(), 1, skipped,
                            0, 0, batches.get(0).get(0),
                            TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - started)));
                    pending.forEach(future -> future.cancel(true));
                }
            }
        }
        check(mayContinue, deadline);
        if (sids.isEmpty()) {
            throw new IllegalStateException("empty KV source; retaining existing tree; items=" + items
                    + "; skippedEmptySids=" + skipped);
        }
        return new BucketSidReader.Result(List.copyOf(sids), items, 0,
                TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - started), 1, skipped);
    }

    private CompletableFuture<List<SidBucketClient.Row>> start(List<String> keys) {
        try { return client.readKeysAsync(keys, settings.queryTimeout()); }
        catch (Exception e) { return CompletableFuture.failedFuture(e); }
    }

    private List<SidBucketClient.Row> await(CompletableFuture<List<SidBucketClient.Row>> initial, List<String> keys,
                                           BooleanSupplier mayContinue, long deadline) throws Exception {
        var future = initial;
        try {
            for (int attempt = 0; ; attempt++) {
                check(mayContinue, deadline);
                try {
                    long remaining = Math.min(settings.queryTimeout().toNanos(), deadline - System.nanoTime());
                    return future.get(Math.max(1, remaining), TimeUnit.NANOSECONDS);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw e;
                } catch (Exception e) {
                    future.cancel(true);
                    if (attempt >= settings.retries()) {
                        throw new IllegalStateException("failed reading KV primary-key batch: "
                                + BucketSidReader.failureSummary(e), e);
                    }
                    check(mayContinue, deadline);
                    future = start(keys);
                }
            }
        } finally { future.cancel(true); }
    }

    private static void check(BooleanSupplier mayContinue, long deadline) {
        if (Thread.currentThread().isInterrupted() || !mayContinue.getAsBoolean()) {
            throw new IllegalStateException("KV read cancelled or leadership lost");
        }
        if (System.nanoTime() >= deadline) { throw new IllegalStateException("KV read round timed out"); }
    }
}
