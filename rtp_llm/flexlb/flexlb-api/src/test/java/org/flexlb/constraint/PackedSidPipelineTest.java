package org.flexlb.constraint;

import org.flexlb.constraint.source.SidBucketClient;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.ArrayList;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

class PackedSidPipelineTest {
    @TempDir Path directory;
    static final String A = "<doc_0_1><doc_1_2><doc_2_3>";
    static final String B = "<doc_0_1><doc_1_4><doc_2_5>";

    static ConstraintTreeSidMapping mapping() {
        return ConstraintTreeSidMappingTest.mapping(Map.of("<doc_0_1>", 17, "<doc_1_2>", 19,
                "<doc_1_4>", 29, "<doc_2_3>", 23, "<doc_2_5>", 31),
                new SidCodebook("symbol_template", "<doc_{level}_{value}>", 3, 0)).validated();
    }

    @Test void encodesActualTokenIdsLosslesslyAndRejectsMalformedOrUnknownSid() {
        var codec = new PackedSidCodec(mapping());
        long packed = codec.encode(A);
        assertEquals(17, codec.token(packed, 0));
        assertEquals(19, codec.token(packed, 1));
        assertEquals(23, codec.token(packed, 2));
        assertNotEquals(packed, codec.encode(B));
        assertThrows(IllegalArgumentException.class, () -> codec.encode("<doc_0_1><doc_2_3><doc_1_2>"));
        assertThrows(IllegalArgumentException.class, () -> codec.encode("<doc_0_9><doc_1_2><doc_2_3>"));
    }

    @Test void resumesOnlyCommittedBucketsAndDeduplicatesAcrossRestartAndRuns() throws Exception {
        var settings = new BucketSidReader.Settings("", 3, 1, 10, Duration.ofMillis(20), Duration.ofSeconds(10),
                0, BucketSidReader.BucketAlgorithm.ITEM_ID_MOD, 0);
        var calls = new ArrayList<String>();
        SidBucketClient first = (key, limit, timeout) -> {
            calls.add(key);
            return key.equals("0") ? CompletableFuture.completedFuture(List.of(
                    new SidBucketClient.Row(key, "0", A), new SidBucketClient.Row(key, "3", A))) : new CompletableFuture<>();
        };
        Path scan = directory.resolve("scan");
        try (var store = new ExternalSidStore(scan, "identity", new PackedSidCodec(mapping()), 2, 1, 3)) {
            assertThrows(Exception.class, () -> new BucketSidReader(first, settings).scan(() -> true, p -> { }, s -> { }, store));
            assertEquals(1, store.resume().buckets());
            assertEquals(2, store.resume().items());
        }
        calls.clear();
        SidBucketClient next = (key, limit, timeout) -> {
            calls.add(key);
            return CompletableFuture.completedFuture(List.of(new SidBucketClient.Row(key, key, key.equals("1") ? A : B)));
        };
        try (var store = new ExternalSidStore(scan, "identity", new PackedSidCodec(mapping()), 2, 1, 3)) {
            var progress = new BucketSidReader(next, settings).scan(() -> true, p -> { }, s -> { }, store);
            assertEquals(List.of("1", "2"), calls);
            assertEquals(4, progress.items());
            assertEquals(-1, progress.uniqueSids(), "no approximate count may be advertised as exact");
            var merged = store.finish(mapping().fingerprint(), () -> true);
            assertEquals(2, merged.count());
            assertEquals(16, Files.size(merged.file()));
            var detached = store.detach(merged);
            assertTrue(Files.exists(detached.file()));
            assertFalse(Files.exists(scan.resolve("checkpoint.json")));
        }
    }

    @Test void boundedFanInMergeAndDiskCsrPreserveEveryAllowedSequence() throws Exception {
        var mapping = mapping();
        ExternalSidStore.Source source;
        try (var store = new ExternalSidStore(directory.resolve("scan"), "identity", new PackedSidCodec(mapping), 1, 1, 1)) {
            for (int i = 0; i < 100; i++) { store.add(i % 2 == 0 ? A : B); }
            store.checkpoint(new BucketSidReader.Progress(1, 1, 100, -1, 100, 0, 0, 0, "", 1));
            source = store.detach(store.finish(mapping.fingerprint(), () -> true));
        }
        var artifact = new DiskConstraintTreeBuilder().build(1, "model", mapping, source,
                directory.resolve("csr.bin"), () -> true);
        var decoded = ConstraintTreeCsrCodec.decode(Files.readAllBytes(artifact.file()));
        assertEquals(2, decoded.sidCount());
        assertEquals(mapping.fingerprint(), decoded.mappingFingerprint());
        assertEquals(source.contentSha256(), decoded.contentSha256());
        assertTrue(accepts(decoded, new int[]{17, 19, 23, mapping.endTokenId()}));
        assertTrue(accepts(decoded, new int[]{17, 29, 31, mapping.endTokenId()}));
        assertFalse(accepts(decoded, new int[]{17, 19, 31, mapping.endTokenId()}));
        assertFalse(accepts(decoded, new int[]{17, mapping.endTokenId()}));
        assertThrows(java.io.IOException.class, () -> new DiskConstraintTreeBuilder().build(2, "model", mapping,
                source, directory.resolve("cancelled.bin"), () -> false));
        assertFalse(Files.exists(directory.resolve("cancelled.bin")));
    }

    @Test void corruptCheckpointRunCannotBeResumed() throws Exception {
        Path scan = directory.resolve("scan");
        try (var store = new ExternalSidStore(scan, "id", new PackedSidCodec(mapping()), 2, 1, 2)) {
            store.add(A);
            store.checkpoint(new BucketSidReader.Progress(1, 2, 1, -1, 1, 0, 0, 0, "", 1));
        }
        Path run = scan.resolve("00000000.run");
        byte[] bytes = Files.readAllBytes(run); bytes[0] ^= 1; Files.write(run, bytes);
        assertThrows(java.io.IOException.class, () -> new ExternalSidStore(scan, "id", new PackedSidCodec(mapping()), 2, 1, 2));
    }

    @Test void singleRunHandoffCanBeInterruptedWithoutBreakingCheckpoint() throws Exception {
        Path scan = directory.resolve("single-run");
        ExternalSidStore.Source staged;
        try (var store = new ExternalSidStore(scan, "id", new PackedSidCodec(mapping()), 2, 1, 1)) {
            store.add(A);
            store.checkpoint(new BucketSidReader.Progress(1, 1, 1, -1, 1, 0, 0, 0, "", 1));
            staged = store.stageInput(store.finish(mapping().fingerprint(), () -> true));
            // Simulate process exit after the durable handoff, before reset.
        }
        try (var resumed = new ExternalSidStore(scan, "id", new PackedSidCodec(mapping()), 2, 1, 1)) {
            assertEquals(1, resumed.resume().buckets());
            var source = resumed.detach(resumed.finish(mapping().fingerprint(), () -> true));
            assertArrayEquals(Files.readAllBytes(staged.file()), Files.readAllBytes(source.file()));
            assertFalse(Files.exists(scan.resolve("checkpoint.json")));
        }
    }

    @Test void equalSizeSortedInputCorruptionIsRejectedBeforeCsrCreation() throws Exception {
        var mapping = mapping();
        ExternalSidStore.Source source = source("corrupt-source");
        var codec = new PackedSidCodec(mapping);
        Files.write(source.file(), ByteBuffer.allocate(8).putLong(codec.encode(B)).array());
        Path target = directory.resolve("corrupt-csr");
        var error = assertThrows(java.io.IOException.class, () -> new DiskConstraintTreeBuilder()
                .build(1, "model", mapping, source, target, () -> true));
        assertTrue(error.getMessage().contains("checksum mismatch"));
        assertFalse(Files.exists(target));
    }

    private ExternalSidStore.Source source(String name) throws Exception {
        try (var store = new ExternalSidStore(directory.resolve(name), name, new PackedSidCodec(mapping()), 2, 1, 1)) {
            store.add(A);
            store.checkpoint(new BucketSidReader.Progress(1, 1, 1, -1, 1, 0, 0, 0, "", 1));
            return store.detach(store.finish(mapping().fingerprint(), () -> true));
        }
    }

    @Test void acceptedBackupDownloadSurvivesRetirementAndReleasesOnCompletionOrCancel() throws Exception {
        var executor = org.mockito.Mockito.mock(java.util.concurrent.ExecutorService.class);
        org.mockito.Mockito.doAnswer(call -> { ((Runnable) call.getArgument(0)).run(); return null; })
                .when(executor).execute(org.mockito.ArgumentMatchers.any());
        var publisher = org.mockito.Mockito.mock(ConstraintTreePublisher.class);
        org.mockito.Mockito.when(publisher.sourceMapping("model")).thenReturn(mapping());
        org.mockito.Mockito.when(publisher.publish(org.mockito.ArgumentMatchers.any()))
                .thenReturn(new ConstraintTreeModels.PublicationResult(1, 1, List.of()));
        org.mockito.Mockito.when(executor.shutdownNow()).thenReturn(List.of());
        var builds = new ConstraintTreeBuildService(new ConstraintTreeBuilder(), executor, publisher);
        try {
            builds.submitPacked(1, "model", mapping(), source("one"), directory);
            Path first = builds.getCurrentArtifact().orElseThrow().file();
            byte[] expected = Files.readAllBytes(first);
            builds.submitPacked(2, "model", mapping(), source("two"), directory);
            var full = builds.acquireDownload(true).orElseThrow();
            var cancelled = builds.acquireDownload(true).orElseThrow();
            builds.submitPacked(3, "model", mapping(), source("three"), directory);
            assertEquals(1, full.version());
            assertTrue(Files.exists(first), "accepted lazy download must pin the retired file");
            try (var input = full.resource().getInputStream()) { assertArrayEquals(expected, input.readAllBytes()); }
            assertTrue(Files.exists(first), "the second download still owns a lease");
            org.springframework.core.io.buffer.DataBufferUtils.read(cancelled.resource(),
                    new org.springframework.core.io.buffer.DefaultDataBufferFactory(), 4)
                    .doOnNext(org.springframework.core.io.buffer.DataBufferUtils::release).take(1).blockLast();
            assertFalse(Files.exists(first), "cancelled body must release the final lease");
            assertTrue(Files.exists(builds.getCurrentArtifact().orElseThrow().file()));
            assertTrue(Files.exists(builds.getBackupArtifact().orElseThrow().file()));
        } finally { builds.destroy(); }
    }

    private static boolean accepts(ConstraintTreeCsrCodec.DecodedArtifact tree, int[] sequence) {
        int state = 0;
        for (int token : sequence) {
            if (state < 0) { return false; }
            int child = -2;
            for (int edge = tree.rowPtr()[state]; edge < tree.rowPtr()[state + 1]; edge++) {
                if (tree.colIdx()[edge] == token) { child = tree.nextState()[edge]; break; }
            }
            if (child == -2) { return false; }
            state = child;
        }
        return state == -1;
    }

    @Test void chunkOffsetsAndLengthsRemain64BitBeyondTwoGiB() throws Exception {
        long offset = (long) Integer.MAX_VALUE + 4096;
        Path file = directory.resolve("sparse.bin");
        try (var channel = FileChannel.open(file, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE,
                StandardOpenOption.READ)) {
            channel.write(ByteBuffer.wrap(new byte[]{7, 8, 9}), offset);
            var mapping = mapping();
            var artifact = new ConstraintTreeModels.SerializedArtifact(new ConstraintTreeModels.ArtifactMetadata(
                    1, "model", 13, 151645, 1, 1, 1, 1, 1, offset + 3), null, mapping.fingerprint(), "a".repeat(64), file);
            byte[] chunk = ConstraintTreeChunks.read(channel, artifact, offset, 16);
            var header = ByteBuffer.wrap(chunk).order(ByteOrder.LITTLE_ENDIAN);
            assertEquals(offset + 3, header.getLong(24));
            assertEquals(offset, header.getLong(32));
            assertEquals(3, header.getInt(40));
            assertArrayEquals(new byte[]{7, 8, 9}, java.util.Arrays.copyOfRange(chunk, 176, chunk.length));
        }
    }

    @Test void pollerUsesDiskCheckpointsAndDryRunNeverSubmitsPartialOrCompleteTree() {
        var builds = org.mockito.Mockito.mock(ConstraintTreeBuildService.class);
        org.mockito.Mockito.when(builds.sourceMapping("engine_service")).thenReturn(mapping());
        var leader = org.mockito.Mockito.mock(org.flexlb.consistency.LBStatusConsistencyService.class);
        org.mockito.Mockito.when(leader.isMaster()).thenReturn(true);
        var env = new org.springframework.mock.env.MockEnvironment()
                .withProperty("constraint.tree.igraph.model", "engine_service")
                .withProperty("constraint.tree.igraph.storage.mode", "PACKED_DISK")
                .withProperty("constraint.tree.work.dir", directory.toString())
                .withProperty("constraint.tree.igraph.bucket.algorithm", "ITEM_ID_MOD")
                .withProperty("constraint.tree.igraph.bucket.count", "2")
                .withProperty("constraint.tree.igraph.concurrency", "1")
                .withProperty("constraint.tree.igraph.checkpoint.buckets", "1")
                .withProperty("constraint.tree.igraph.buffer.entries", "1")
                .withProperty("constraint.tree.igraph.retries", "0")
                .withProperty("constraint.tree.igraph.dry.run", "true");
        var fail = new java.util.concurrent.atomic.AtomicBoolean(true);
        var calls = new ArrayList<String>();
        SidBucketClient client = (key, limit, timeout) -> {
            calls.add(key);
            return key.equals("1") && fail.get() ? CompletableFuture.failedFuture(new java.util.concurrent.TimeoutException())
                    : CompletableFuture.completedFuture(List.of(new SidBucketClient.Row(key, key, A)));
        };
        var poller = new IgraphConstraintTreePoller(client, builds, leader, env);
        try {
            poller.pollOnce();
            assertEquals("FAILED", poller.getStatus().state());
            assertEquals(1, poller.getStatus().buckets());
            assertTrue(poller.getStatus().mappingVerified());
            calls.clear(); fail.set(false);
            poller.pollOnce();
            assertEquals(List.of("1"), calls);
            assertEquals("VALIDATED_NO_PUBLISH", poller.getStatus().state());
            assertEquals(2, poller.getStatus().items());
            assertEquals(1, poller.getStatus().uniqueSids());
            org.mockito.Mockito.verify(builds, org.mockito.Mockito.never()).submit(org.mockito.ArgumentMatchers.any());
            org.mockito.Mockito.verify(builds, org.mockito.Mockito.never()).submitPacked(org.mockito.ArgumentMatchers.anyLong(),
                    org.mockito.ArgumentMatchers.anyString(), org.mockito.ArgumentMatchers.any(), org.mockito.ArgumentMatchers.any(), org.mockito.ArgumentMatchers.any());
        } finally { poller.close(); }
    }

    @Test void failedBuildKeepsRetryInputUntilSuperseded() throws Exception {
        var publisher = org.mockito.Mockito.mock(ConstraintTreePublisher.class);
        org.mockito.Mockito.when(publisher.sourceMapping("model")).thenThrow(new IllegalStateException("mapping changed"));
        var builds = new ConstraintTreeBuildService(new ConstraintTreeBuilder(), java.util.concurrent.Executors.newSingleThreadExecutor(), publisher);
        Path first = directory.resolve("first"), second = directory.resolve("second");
        Files.write(first, new byte[8]); Files.write(second, new byte[8]);
        var mapping = mapping();
        try {
            var source = new ExternalSidStore.Source(first, 1, 3, 18, mapping.fingerprint(), "a".repeat(64));
            builds.submitPacked(1, "model", mapping, source, directory);
            long deadline = System.nanoTime() + java.util.concurrent.TimeUnit.SECONDS.toNanos(5);
            while (builds.getStatus().state() != ConstraintTreeModels.BuildState.FAILED && System.nanoTime() < deadline) { Thread.sleep(10); }
            assertEquals(ConstraintTreeModels.BuildState.FAILED, builds.getStatus().state());
            assertTrue(Files.exists(first), "failed build must remain retryable");
            builds.submitPacked(2, "model", mapping, new ExternalSidStore.Source(second, 1, 3, 18,
                    mapping.fingerprint(), "b".repeat(64)), directory);
            assertFalse(Files.exists(first), "superseded failed input must not leak gigabytes per refresh");
        } finally { builds.destroy(); }
    }

    @Test void supersededQueuedBuildReleasesItsDiskInput() throws Exception {
        var executor = ConstraintTreeBuildService.createBuildExecutor();
        var blocked = new java.util.concurrent.CountDownLatch(1);
        var release = new java.util.concurrent.CountDownLatch(1);
        executor.execute(() -> {
            blocked.countDown();
            try { release.await(); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
        });
        assertTrue(blocked.await(5, java.util.concurrent.TimeUnit.SECONDS));
        var builds = new ConstraintTreeBuildService(new ConstraintTreeBuilder(), executor,
                org.mockito.Mockito.mock(ConstraintTreePublisher.class));
        Path file = directory.resolve("queued"); Files.write(file, new byte[8]);
        var mapping = mapping();
        try {
            builds.submitPacked(1, "model", mapping, new ExternalSidStore.Source(file, 1, 3, 18,
                    mapping.fingerprint(), "a".repeat(64)), directory);
            builds.submit(new ConstraintTreeModels.BuildRequest(2, "model", null, null, null, null, List.of("1_2")));
            assertFalse(Files.exists(file));
        } finally { release.countDown(); builds.destroy(); }
    }
}
