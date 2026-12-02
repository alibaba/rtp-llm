package org.flexlb.constraint;

import org.flexlb.constraint.source.SidBucketClient;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;

import static org.junit.jupiter.api.Assertions.*;

class KvSidReaderTest {
    @TempDir Path directory;

    private SidBucketClient client(Function<List<String>, CompletableFuture<List<SidBucketClient.Row>>> read) {
        return new SidBucketClient() {
            public CompletableFuture<List<Row>> readAsync(String key, int limit, Duration timeout) {
                throw new AssertionError("KV manifest must not use bucket queries");
            }
            public CompletableFuture<List<Row>> readKeysAsync(List<String> keys, Duration timeout) {
                return read.apply(keys);
            }
        };
    }

    private KvSidReader.Settings settings(int batch, int concurrency, int retries, BucketSidReader.EmptySidPolicy policy) {
        return new KvSidReader.Settings(batch, concurrency, Duration.ofMillis(100), Duration.ofSeconds(10), retries, policy);
    }

    private List<SidBucketClient.Row> rows(List<String> keys, String sid) {
        return keys.stream().map(key -> new SidBucketClient.Row(key, key, sid)).toList();
    }

    @Test
    void readsActualPrimaryKeysInBatchesAndReloadsManifestIncludingDeletions() throws Exception {
        Path file = directory.resolve("ids");
        Files.writeString(file, "9000000001\n12345678901234567890\n42\n");
        var calls = new ArrayList<List<String>>();
        var reader = new KvSidReader(client(keys -> {
            calls.add(keys);
            return CompletableFuture.completedFuture(keys.stream().map(key ->
                    new SidBucketClient.Row(key, key, "42".equals(key) ? "C3C4" : "C1C2")).toList());
        }), file, settings(2, 2, 0, BucketSidReader.EmptySidPolicy.REJECT));
        var first = reader.read(() -> true);
        assertEquals(List.of(List.of("9000000001", "12345678901234567890"), List.of("42")), calls);
        assertEquals(3, first.itemCount());
        assertEquals(0, first.bucketCount());
        assertEquals(Set.of("C1C2", "C3C4"), Set.copyOf(first.sids()));
        Files.writeString(file, "42\n");
        calls.clear();
        var replacement = reader.read(() -> true);
        assertEquals(List.of(List.of("42")), calls);
        assertEquals(List.of("C3C4"), replacement.sids());
    }

    @Test
    void readsEntireManifestAcrossManyWindowsWithBoundedBatchSize() throws Exception {
        Path file = directory.resolve("ids");
        Files.write(file, java.util.stream.IntStream.range(0, 4097)
                .mapToObj(i -> Long.toString(9_000_000_000L + i)).toList());
        var calls = new AtomicInteger();
        var reader = new KvSidReader(client(keys -> {
            calls.incrementAndGet();
            assertTrue(keys.size() <= 256);
            return CompletableFuture.completedFuture(rows(keys, "C1C2"));
        }), file, settings(256, 4, 0, BucketSidReader.EmptySidPolicy.REJECT));
        var result = reader.read(() -> true);
        assertEquals(4097, result.itemCount());
        assertEquals(17, calls.get());
        assertEquals(List.of("C1C2"), result.sids());
    }

    @Test
    void rejectsEmptyInvalidDuplicateAndMissingManifests() throws Exception {
        Path file = directory.resolve("ids");
        var reader = new KvSidReader(client(keys -> CompletableFuture.completedFuture(rows(keys, "C1C2"))),
                file, settings(1, 1, 0, BucketSidReader.EmptySidPolicy.REJECT));
        assertThrows(java.io.IOException.class, () -> reader.read(() -> true));
        for (String value : List.of("", "1\n\n", "1\n1\n", "1;2\n", " 1\n")) {
            Files.writeString(file, value);
            assertThrows(IllegalStateException.class, () -> reader.read(() -> true));
        }
        assertThrows(IllegalArgumentException.class, () -> new KvSidReader(client(null), Path.of("relative"),
                settings(1, 1, 0, BucketSidReader.EmptySidPolicy.REJECT)));
    }

    @Test
    void rejectsMissingExtraDuplicateMalformedAndAllEmptyRows() throws Exception {
        Path file = directory.resolve("ids");
        Files.writeString(file, "100\n200\n");
        var cases = List.of(List.<SidBucketClient.Row>of(),
                List.of(new SidBucketClient.Row("100", "100", "C1C2")),
                List.of(new SidBucketClient.Row("100", "100", "C1C2"), new SidBucketClient.Row("100", "100", "C1C2")),
                List.of(new SidBucketClient.Row("100", "100", "C1C2"), new SidBucketClient.Row("300", "300", "C1C2")),
                List.of(new SidBucketClient.Row("100", "100", null), new SidBucketClient.Row("200", "200", "C1C2")),
                rows(List.of("100", "200"), "bad"), rows(List.of("100", "200"), ""));
        for (var response : cases) {
            var reader = new KvSidReader(client(keys -> CompletableFuture.completedFuture(response)), file,
                    settings(2, 1, 0, BucketSidReader.EmptySidPolicy.SKIP));
            assertThrows(IllegalStateException.class, () -> reader.read(() -> true));
        }
        var skip = new KvSidReader(client(keys -> CompletableFuture.completedFuture(List.of(
                new SidBucketClient.Row("100", "100", ""), new SidBucketClient.Row("200", "200", "C1C2")))), file,
                settings(2, 1, 0, BucketSidReader.EmptySidPolicy.SKIP)).read(() -> true);
        assertEquals(2, skip.itemCount());
        assertEquals(1, skip.skippedEmptySids());
        assertEquals(1, skip.eligibleItems());
    }

    @Test
    void boundsConcurrencyAndRetriesWithoutReturningPartialResults() throws Exception {
        Path file = directory.resolve("ids");
        Files.writeString(file, "100\n200\n300\n400\n500\n");
        var executor = Executors.newScheduledThreadPool(2);
        var active = new AtomicInteger();
        var peak = new AtomicInteger();
        var attempts = new AtomicInteger();
        try {
            var reader = new KvSidReader(client(keys -> {
                if (attempts.getAndIncrement() == 0) {
                    return CompletableFuture.failedFuture(new java.io.IOException("temporary"));
                }
                var future = new CompletableFuture<List<SidBucketClient.Row>>();
                peak.accumulateAndGet(active.incrementAndGet(), Math::max);
                executor.schedule(() -> { active.decrementAndGet(); future.complete(rows(keys, "C1C2")); },
                        5, TimeUnit.MILLISECONDS);
                return future;
            }), file, settings(1, 2, 1, BucketSidReader.EmptySidPolicy.REJECT));
            assertEquals(5, reader.read(() -> true).itemCount());
            assertEquals(6, attempts.get());
            assertTrue(peak.get() <= 2);
        } finally { executor.shutdownNow(); }
        var pending = new CompletableFuture<List<SidBucketClient.Row>>();
        var calls = new AtomicInteger();
        var reader = new KvSidReader(client(keys -> calls.getAndIncrement() == 0
                ? CompletableFuture.failedFuture(new java.io.IOException("failed batch")) : pending), file,
                settings(1, 2, 0, BucketSidReader.EmptySidPolicy.REJECT));
        assertThrows(IllegalStateException.class, () -> reader.read(() -> true));
        assertTrue(pending.isCancelled());
    }

    @Test
    void timeoutAndLeadershipLossCancelInFlightReads() throws Exception {
        Path file = directory.resolve("ids");
        Files.writeString(file, "100\n");
        var pending = new CompletableFuture<List<SidBucketClient.Row>>();
        var reader = new KvSidReader(client(keys -> pending), file,
                settings(1, 1, 0, BucketSidReader.EmptySidPolicy.REJECT));
        assertThrows(IllegalStateException.class, () -> reader.read(() -> true));
        assertTrue(pending.isCancelled());
        assertThrows(IllegalStateException.class, () -> reader.read(() -> false));
    }
}
