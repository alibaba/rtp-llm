package org.flexlb.cache.match.sglang;

import org.flexlb.dao.cache.HostCacheMatch;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.flexlb.cache.match.sglang.SglangKvEventBatch.Action.CLEAR;
import static org.flexlb.cache.match.sglang.SglangKvEventBatch.Action.REMOVE;
import static org.flexlb.cache.match.sglang.SglangKvEventBatch.Action.STORE;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

class SglangWorkerCacheTest {

    private final SglangWorkerCache cache = new SglangWorkerCache(3);

    @Test
    void matchesOnlyContiguousGpuBlocksAtTheRequestedBlockSize() {
        cache.update(0, batch(STORE, Long.MIN_VALUE, 2, 3));
        assertNull(cache.findPrefix(List.of(Long.MIN_VALUE), 64));
        cache.finishReplay();
        assertEquals(HostCacheMatch.local(2), cache.findPrefix(List.of(Long.MIN_VALUE, 2L, 4L, 3L), 64));
        assertEquals(HostCacheMatch.local(0), cache.findPrefix(List.of(Long.MIN_VALUE), 128));

        cache.update(1, batch(REMOVE, 2));
        assertEquals(HostCacheMatch.local(1), cache.findPrefix(List.of(Long.MIN_VALUE, 2L, 3L), 64));
        cache.update(2, batch(CLEAR));
        assertEquals(HostCacheMatch.local(0), cache.findPrefix(List.of(Long.MIN_VALUE), 64));
    }

    @Test
    void rebuildsKnownBlocksFromFirstRetainedBatchAfterEachGap() {
        cache.update(0, batch(STORE, 1));
        cache.finishReplay();
        cache.update(105, batch(STORE, 7));
        assertNull(cache.findPrefix(List.of(7L), 64));
        cache.finishReplay();
        assertEquals(HostCacheMatch.local(0), cache.findPrefix(List.of(1L), 64));
        assertEquals(HostCacheMatch.local(1), cache.findPrefix(List.of(7L), 64));

        cache.update(106, batch(STORE, 8));
        assertEquals(SglangWorkerCache.PredictionState.PARTIAL, cache.predictionState());
        assertEquals(HostCacheMatch.local(2), cache.findPrefix(List.of(7L, 8L), 64));
        cache.update(111, batch(STORE, 9));
        cache.finishReplay();
        assertEquals(HostCacheMatch.local(0), cache.findPrefix(List.of(7L), 64));
        assertEquals(HostCacheMatch.local(1), cache.findPrefix(List.of(9L), 64));
    }

    @Test
    void skipsNewHashesAtCapacityAndReusesSpaceAfterRemove() {
        cache.update(0, batch(STORE, 1, 2, 3));
        cache.finishReplay();
        cache.update(1, batch(STORE, 4));
        assertEquals(HostCacheMatch.local(3), cache.findPrefix(List.of(1L, 2L, 3L, 4L), 64));
        cache.update(2, batch(REMOVE, 2));
        cache.update(3, batch(STORE, 4));
        assertEquals(HostCacheMatch.local(1), cache.findPrefix(List.of(1L, 2L, 3L), 64));
        assertEquals(HostCacheMatch.local(2), cache.findPrefix(List.of(3L, 4L), 64));
    }

    @Test
    void clearRestoresCompleteHistoryAtItsPositionInTheBatch() {
        cache.update(105, new SglangKvEventBatch(List.of(
                new SglangKvEventBatch.BlockChange(STORE, new long[]{1}, 64),
                new SglangKvEventBatch.BlockChange(CLEAR, new long[0], 0),
                new SglangKvEventBatch.BlockChange(STORE, new long[]{2}, 64))));
        cache.finishReplay();
        assertEquals(SglangWorkerCache.PredictionState.COMPLETE, cache.predictionState());
        assertEquals(HostCacheMatch.local(0), cache.findPrefix(List.of(1L), 64));
        assertEquals(HostCacheMatch.local(1), cache.findPrefix(List.of(2L), 64));
        cache.reset();
        assertEquals(SglangWorkerCache.PredictionState.UNAVAILABLE, cache.predictionState());
        assertNull(cache.findPrefix(List.of(2L), 64));
        assertEquals(0, cache.nextSequence());
    }

    private SglangKvEventBatch batch(SglangKvEventBatch.Action action, long... hashes) {
        return new SglangKvEventBatch(List.of(new SglangKvEventBatch.BlockChange(action, hashes, 64)));
    }
}
