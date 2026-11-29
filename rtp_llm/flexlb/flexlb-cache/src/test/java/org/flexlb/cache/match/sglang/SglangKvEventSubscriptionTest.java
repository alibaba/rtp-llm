package org.flexlb.cache.match.sglang;

import org.flexlb.cache.domain.CacheMatchQuery;
import org.flexlb.cache.telemetry.CacheMetricsReporter;
import org.flexlb.config.CacheMatchConfiguration;
import org.flexlb.config.SglangKvEventsConfig;
import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.master.WorkerStatusProvider;
import org.flexlb.dao.route.RoleType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.msgpack.core.MessageBufferPacker;
import org.msgpack.core.MessagePack;
import org.zeromq.SocketType;
import org.zeromq.ZContext;
import org.zeromq.ZMQ;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

class SglangKvEventSubscriptionTest {

    @ParameterizedTest
    @ValueSource(longs = {0, 105})
    @Timeout(12)
    void bootstrapsAcrossReplayMessagesAndRepairsMissedFinalLiveRemoval(long firstSequence) throws Exception {
        SglangKvEventsConfig config = new SglangKvEventsConfig();
        config.setReconcileIntervalMs(300);
        config.setReplayTimeoutMs(2_000);
        WorkerStatus worker = WorkerStatus.createDiscovered(RoleType.PREFILL, "default", "127.0.0.1", 80, 81, "site");
        SglangWorkerCache cache = new SglangWorkerCache(1_000);
        try (ZContext publisherContext = new ZContext();
                ZContext masterContext = new ZContext();
                ZMQ.Socket live = publisherContext.createSocket(SocketType.PUB);
                ZMQ.Socket replay = publisherContext.createSocket(SocketType.ROUTER)) {
            replay.setReceiveTimeOut(2_000);
            config.setPublishPort(live.bindToRandomPort("tcp://127.0.0.1"));
            config.setReplayPort(replay.bindToRandomPort("tcp://127.0.0.1"));
            SglangKvEventSubscription subscription =
                    new SglangKvEventSubscription(masterContext, config, worker, cache);
            Thread reader = Thread.ofVirtual().start(subscription);
            try {
                byte[] subscriber = receiveReplayStart(replay, 0);
                byte[] topic = config.getTopic().getBytes(StandardCharsets.UTF_8);
                sendReplay(replay, subscriber, topic, firstSequence, store(11));
                assertNull(cache.findPrefix(List.of(11L), 64));
                sendReplay(replay, subscriber, topic, firstSequence + 1, store(22));
                sendReplay(replay, subscriber, new byte[0], -1, new byte[0]);
                waitForMatch(cache, 2);

                subscriber = receiveReplayStart(replay, firstSequence + 2);
                sendReplay(replay, subscriber, topic, firstSequence + 2, remove(22));
                sendReplay(replay, subscriber, new byte[0], -1, new byte[0]);
                waitForMatch(cache, 1);
                assertEquals(firstSequence == 0 ? SglangWorkerCache.PredictionState.COMPLETE
                        : SglangWorkerCache.PredictionState.PARTIAL, cache.predictionState());

                // The next live batch exposes a missing STORE. Replay also includes the live REMOVE.
                assertTrue(live.sendMore(topic));
                assertTrue(live.sendMore(sequence(firstSequence + 4)));
                assertTrue(live.send(remove(11)));
                subscriber = receiveReplayStart(replay, firstSequence + 3);
                sendReplay(replay, subscriber, topic, firstSequence + 3, store(22));
                sendReplay(replay, subscriber, topic, firstSequence + 4, remove(11));
                sendReplay(replay, subscriber, new byte[0], -1, new byte[0]);
                waitForMatch(cache, 0);
                assertEquals(HostCacheMatch.local(1), cache.findPrefix(List.of(22L), 64));

                // Lose two batches entirely. Only the live STORE survives the gap.
                assertTrue(live.sendMore(topic));
                assertTrue(live.sendMore(sequence(firstSequence + 7)));
                assertTrue(live.send(store(11)));
                // Answer both periodic and gap-triggered replay until the live STORE advances the cursor.
                long cursor;
                do {
                    subscriber = replay.recv();
                    assertNotNull(subscriber);
                    assertArrayEquals(new byte[0], replay.recv());
                    cursor = ByteBuffer.wrap(replay.recv()).getLong();
                    sendReplay(replay, subscriber, new byte[0], -1, new byte[0]);
                } while (cursor == firstSequence + 5);
                assertEquals(firstSequence + 8, cursor);
                waitForMatch(cache, 1);
                assertEquals(HostCacheMatch.local(0), cache.findPrefix(List.of(22L), 64));
                assertEquals(SglangWorkerCache.PredictionState.PARTIAL, cache.predictionState());
            } finally {
                subscription.stop();
                reader.join(TimeUnit.SECONDS.toMillis(3));
                assertTrue(!reader.isAlive(), "Subscription did not stop");
                assertNull(cache.findPrefix(List.of(11L), 64));
            }
        }
    }

    @Test
    @Timeout(12)
    void discoversFusionWorkersAndMatchesTheirPartiallyReplayedPrefix() throws Exception {
        SglangKvEventsConfig config = new SglangKvEventsConfig();
        WorkerStatusProvider workers = mock(WorkerStatusProvider.class);
        WorkerStatus worker = WorkerStatus.createDiscovered(RoleType.PDFUSION, "g", "127.0.0.1", 80, 81, "site");
        when(workers.getWorkerStatuses(RoleType.PDFUSION, null)).thenReturn(List.of(worker));
        when(workers.getWorkerStatuses(RoleType.PDFUSION, "g")).thenReturn(List.of(worker));
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        when(configuration.getSglangKvEvents()).thenReturn(config);
        var provider = new SglangKvEventCacheMatchProvider(workers, configuration, mock(CacheMetricsReporter.class));
        var query = new CacheMatchQuery("fusion", List.of(11L), 64, RoleType.PDFUSION, "g");
        try (ZContext context = new ZContext();
                ZMQ.Socket live = context.createSocket(SocketType.PUB);
                ZMQ.Socket replay = context.createSocket(SocketType.ROUTER)) {
            replay.setReceiveTimeOut(3000);
            config.setPublishPort(live.bindToRandomPort("tcp://127.0.0.1"));
            config.setReplayPort(replay.bindToRandomPort("tcp://127.0.0.1"));
            provider.start();
            try {
                byte[] subscriber = receiveReplayStart(replay, 0);
                sendReplay(replay, subscriber, config.getTopic().getBytes(StandardCharsets.UTF_8), 105, store(11));
                sendReplay(replay, subscriber, new byte[0], -1, new byte[0]);
                long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
                while (provider.findMatchingWorkers(query).isEmpty() && System.nanoTime() < deadline) {
                    Thread.sleep(10);
                }
                assertEquals(HostCacheMatch.local(1), provider.findMatchingWorkers(query).get(worker.getGenerationId()));
            } finally {
                provider.stop();
            }
        }
    }

    private byte[] receiveReplayStart(ZMQ.Socket replay, long sequence) {
        byte[] subscriber = replay.recv();
        assertNotNull(subscriber, "Missing replay request");
        assertArrayEquals(new byte[0], replay.recv());
        assertArrayEquals(sequence(sequence), replay.recv());
        return subscriber;
    }

    private void sendReplay(ZMQ.Socket replay, byte[] subscriber, byte[] topic, long sequence, byte[] payload) {
        assertTrue(replay.sendMore(subscriber));
        assertTrue(replay.sendMore(new byte[0]));
        assertTrue(replay.sendMore(topic));
        assertTrue(replay.sendMore(sequence(sequence)));
        assertTrue(replay.send(payload));
    }

    private void waitForMatch(SglangWorkerCache cache, int blocks) throws InterruptedException {
        HostCacheMatch expected = HostCacheMatch.local(blocks);
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
        HostCacheMatch match;
        do {
            match = cache.findPrefix(List.of(11L, 22L), 64);
            if (expected.equals(match)) {
                return;
            }
            Thread.sleep(10);
        } while (System.nanoTime() - deadline < 0);
        assertEquals(expected, match);
    }

    private byte[] sequence(long value) {
        return ByteBuffer.allocate(Long.BYTES).putLong(value).array();
    }

    private byte[] store(long hash) throws IOException {
        try (MessageBufferPacker wire = MessagePack.newDefaultBufferPacker()) {
            wire.packArrayHeader(2)
                    .packDouble(1.5)
                    .packArrayHeader(1)
                    .packMapHeader(3)
                    .packString("type")
                    .packString("BlockStored")
                    .packString("block_hashes")
                    .packArrayHeader(1)
                    .packLong(hash)
                    .packString("block_size")
                    .packInt(64);
            return wire.toByteArray();
        }
    }

    private byte[] remove(long hash) throws IOException {
        try (MessageBufferPacker wire = MessagePack.newDefaultBufferPacker()) {
            wire.packArrayHeader(2)
                    .packDouble(1.5)
                    .packArrayHeader(1)
                    .packMapHeader(2)
                    .packString("type")
                    .packString("BlockRemoved")
                    .packString("block_hashes")
                    .packArrayHeader(1)
                    .packLong(hash);
            return wire.toByteArray();
        }
    }
}
