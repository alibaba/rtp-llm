package org.flexlb.mock.frontend;

import static org.junit.jupiter.api.Assertions.*;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.flexlb.mock.frontend.FrontendProtocol.*;
import org.flexlb.mock.protocol.MultimodalProtocol;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Verifies indexed request reconstruction and replay from one shared dataset.
 */
class IndexedTrafficReaderTest {
    @TempDir Path directory;

    @Test void reconstructsSharedTextAcrossAnInteriorBranchAndInsertsMedia() throws Exception {
        try (var dataset = new IndexedTrafficReader(fixture())) {
            var image = dataset.entry(0, 0);
            var branch = dataset.entry(1, 0).input();
            var shortPrefix = dataset.entry(2, 0).input();
            assertEquals(List.of(2, 1, 0, 1, 1), image.input().getTokenIdsList());
            assertEquals(List.of(2, 1, 3, 1), branch.getTokenIdsList());
            assertEquals(List.of(2, 1), shortPrefix.getTokenIdsList());
            assertEquals("mock-image:1", image.input().getMultimodalInputs(0).getMultimodalUrl());
            assertEquals(List.of(924), image.expectedImageTokens());
        }
    }

    @Test void playerTouchesOnlyItsOrdinalsAndUsesTheirOriginalTimes() throws Exception {
        var rows = new ArrayList<ByteBuffer>();
        for (int i = 0; i <= 2048; i++) {
            var row = ByteBuffer.allocate(74).putLong(i).putLong(3).putInt(-1).putInt(50).putShort((short) 1);
            for (int image = 0; image < 3; image++) row.putLong(1).putInt(image).putInt(924);
            rows.add(row);
        }
        var chain = ByteBuffer.allocate(20).putLong(1).putLong(0).putInt(3);
        var path = InputFixture.indexed(directory.resolve("paged.mckidx"), rows, chain, 2048,
            List.of(new int[]{1024, 768}), List.of(3), 0);
        String identity;
        try (var dataset = new IndexedTrafficReader(path)) { identity = dataset.identity; }
        byte[] data = Files.readAllBytes(path);
        // Corrupt page 1. A player assigned to pages 0 and 2 must still finish.
        var header = ByteBuffer.wrap(data);
        data[Math.toIntExact(header.getLong(56) + header.getLong(112 + 20))] ^= 1;
        Files.write(path, data);
        var plan = new FrontendReplayPlan(null, path.toString(), 0, 2048, identity, null, 2.0, 1, 4, 1000, 1000);
        var items = new ArrayList<ReplayWorker.Item>();
        long past = System.nanoTime() - 2_000_000_000;
        var clock = new ReplayClock(past, plan.qps(), plan.replay_speed(), plan.initial_rate());
        ReplayWorker.play(plan, clock, 2, MultimodalProtocol.IMAGE_TOKEN, items::add);
        assertEquals(List.of(1L, 2049L), items.stream().map(ReplayWorker.Item::requestId).toList());
        assertEquals(List.of(0L, 1_024_000_000L), items.stream().map(item -> {
            try { return clock.deadline(item.requestId() - 1, item.entry().arrivalMs()); }
            catch (IOException error) { throw new AssertionError(error); }
        }).toList());
        assertEquals(List.of(924, 924, 924), items.getFirst().entry().expectedImageTokens());
        try (var dataset = new IndexedTrafficReader(path)) {
            assertEquals(1023, dataset.entry(1023, MultimodalProtocol.IMAGE_TOKEN).arrivalMs());
            assertThrows(IOException.class, () -> dataset.entry(1024, MultimodalProtocol.IMAGE_TOKEN));
        }
    }

    @Test void fixedTotalQpsInterleavesWorkerDeadlines() throws Exception {
        var path = fixture();
        try (var input = new IndexedTrafficReader(path)) {
            long past = System.nanoTime() - 1_000_000_000;
            var expected = List.of(List.of(0L, 20_000_000L, 40_000_000L), List.of(10_000_000L, 30_000_000L));
            for (int worker = 0; worker < 2; worker++) {
                var plan = new FrontendReplayPlan(null, path.toString(), worker, 2,
                    input.identity, 100.0, null, 1, 4, 1000, 1000);
                var times = new ArrayList<Long>();
                var clock = new ReplayClock(past, plan.qps(), plan.replay_speed(), plan.initial_rate());
                ReplayWorker.play(plan, clock, expected.get(worker).size(), MultimodalProtocol.IMAGE_TOKEN, item -> times.add(assertDoesNotThrow(() ->
                    clock.deadline(item.requestId() - 1, item.entry().arrivalMs()))));
                assertEquals(expected.get(worker), times);
            }
        }
    }

    @Test void warmupScalesBothClocksAndJoinsTheFormalScheduleAtTheBoundary() throws Exception {
        var warmup = new InitialRate(4000, 0.25);
        var fixedQps = new ReplayClock(0, 2.0, null, warmup);
        assertEquals(0L, fixedQps.deadline(0, 0));
        assertEquals(2_000_000_000L, fixedQps.deadline(1, 0));
        assertEquals(4_000_000_000L, fixedQps.deadline(2, 0));
        assertEquals(4_500_000_000L, fixedQps.deadline(3, 0));
        assertThrows(IOException.class, () -> fixedQps.checkPlaybackEnd(1, 0));
        assertDoesNotThrow(() -> fixedQps.checkPlaybackEnd(2, 0));

        var sourceTime = new ReplayClock(0, null, 2.0, warmup);
        assertEquals(2_000_000_000L, sourceTime.deadline(9, 1000));
        assertEquals(4_000_000_000L, sourceTime.deadline(10, 2000));
        assertEquals(4_500_000_000L, sourceTime.deadline(11, 3000));
        assertThrows(IOException.class, () -> sourceTime.checkPlaybackEnd(0, 172_800_000));
        assertThrows(IllegalArgumentException.class, () -> new InitialRate(0, 0.25));
        assertThrows(IllegalArgumentException.class, () -> new InitialRate(1000, 1.0));
    }

    @Test void outputLengthsStayIndependentAndFallbackIsOnlyForMissingValues() throws Exception {
        var rows = new ArrayList<ByteBuffer>();
        rows.add(ByteBuffer.allocate(26).putLong(0).putLong(1).putInt(37).putInt(50).putShort((short) 1));
        rows.add(ByteBuffer.allocate(26).putLong(1).putLong(1).putInt(-1).putInt(50).putShort((short) 1));
        rows.add(ByteBuffer.allocate(26).putLong(2).putLong(1).putInt(9).putInt(50).putShort((short) 0));
        rows.add(ByteBuffer.allocate(26).putLong(3).putLong(1).putInt(-1).putInt(50).putShort((short) 0));
        rows.add(ByteBuffer.allocate(26).putLong(4).putLong(1).putInt(0).putInt(50).putShort((short) 0));
        var chain = ByteBuffer.allocate(20).putLong(1).putLong(0).putInt(1);
        var path = InputFixture.indexed(directory.resolve("lengths.mckidx"), rows, chain, 4, List.of(), List.of(8192), 1);
        try (var dataset = new IndexedTrafficReader(path)) {
            assertEquals(1, dataset.missingOutput);
            var observed = dataset.entry(0, 1000);
            assertEquals(8192, observed.maxOutputTokens());
            assertEquals(37, ReplayWorker.playbackLimit(observed, 6));
            assertEquals(8192, ReplayWorker.playbackLimit(dataset.entry(1, 1000), 6));
            assertEquals(9, ReplayWorker.playbackLimit(dataset.entry(2, 1000), null));
            var unknown = dataset.entry(3, 1000);
            assertThrows(IOException.class, () -> ReplayWorker.playbackLimit(unknown, null));
            assertEquals(6, ReplayWorker.playbackLimit(unknown, 6));
            var zero = dataset.entry(4, 1000);
            assertEquals(0, zero.observedOutputTokens());
            assertThrows(IOException.class, () -> ReplayWorker.playbackLimit(zero, 6));
        }
        try (var frontend = new FrontendNode("frontend-0", directory.resolve("topology.json"), directory.resolve("worker"))) {
            var json = new ObjectMapper();
            json.writeValue(directory.resolve("topology.json").toFile(),
                List.of(Map.of("role", "frontend", "control", frontend.url())));
            var error = assertThrows(IOException.class, () ->
                frontend.startReplay(new Start(null, path.toString(), 1.0, null, 1, 4, 1000, 1000)));
            assertTrue(error.getMessage().contains("fallback_max_output_tokens"));
            var plan = json.readTree(directory.resolve("worker/coordinator/plan.json").toFile());
            assertEquals(path.toString(), plan.path("config").path("requests_file").asText());
            assertFalse(plan.has("count"));
            assertFalse(plan.has("sha256"));
            assertFalse(frontend.stopReplay(new Empty()).errors().isEmpty());
            assertFalse(Files.exists(directory.resolve("worker/playback")));
        }
    }

    @Test void publicStartUsesOneSharedFileWithoutWritingShards() throws Exception {
        var source = fixture(false);
        var topology = directory.resolve("topology.json");
        var zeroDirectory = directory.resolve("zero");
        var oneDirectory = directory.resolve("one");
        var json = new ObjectMapper();
        try (var backend = new BackendRpcTransportTest.Harness();
             var zero = new FrontendNode("frontend-0", topology, zeroDirectory);
             var one = new FrontendNode("frontend-1", topology, oneDirectory)) {
            json.writeValue(topology.toFile(), List.of(backend.endpoint(),
                Map.of("role", "frontend", "control", zero.url()), Map.of("role", "frontend", "control", one.url())));
            zero.startReplay(new Start(List.of(PlaybackTest.master(backend)), source.toString(), null, 2.0, 4, 8, 3000, 1000, false, null, new InitialRate(20, 0.25)));
            PlaybackTest.eventually(() -> zero.state().done() && one.state().done());
            var summary = zero.stopReplay(new Empty());
            assertTrue(summary.errors().isEmpty(), summary.toString());
            assertEquals(3, zero.state().issued());
            assertEquals(2, one.state().issued());
            assertEquals(5, backend.schedules.get());
            assertFalse(Files.exists(zeroDirectory.resolve("coordinator/shards")));
            for (var directory : List.of(zeroDirectory, oneDirectory)) {
                var plan = json.readTree(directory.resolve("playback/plan.json").toFile());
                assertEquals(source.toString(), plan.get("requests_file").asText());
                assertEquals(20, plan.at("/initial_rate/duration_ms").intValue());
                assertEquals(0.25, plan.at("/initial_rate/rate_scale").doubleValue());
            }
        }
    }

    private Path fixture() throws Exception { return fixture(true); }

    private Path fixture(boolean image) throws Exception {
        var rows = new ArrayList<ByteBuffer>();
        for (int i = 0; i < 5; i++) {
            long leaf = i == 2 ? 2 : i % 2 == 0 ? 4 : 6;
            var row = ByteBuffer.allocate(i == 0 && image ? 42 : 26);
            row.putLong(i * 10).putLong(leaf).putInt(-1).putInt(50).putShort((short) 1);
            if (i == 0 && image) row.putLong(1).putInt(2).putInt(924);
            rows.add(row);
        }
        var chains = ByteBuffer.allocate(40).putLong(1).putLong(0).putInt(4).putLong(5).putLong(2).putInt(2);
        return InputFixture.indexed(directory.resolve("traffic.mckidx"), rows, chains, 40, List.of(new int[]{1024, 768}), List.of(3), 0);
    }
}
