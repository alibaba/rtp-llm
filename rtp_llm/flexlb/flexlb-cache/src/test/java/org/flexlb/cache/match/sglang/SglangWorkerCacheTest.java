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
    void incompleteHistoryStaysUnavailableUntilClear() {
        cache.update(13, batch(STORE, 7));
        cache.finishReplay();
        assertNull(cache.findPrefix(List.of(7L), 64));

        cache.update(14, batch(CLEAR));
        cache.update(15, batch(STORE, 9));
        cache.finishReplay();
        assertEquals(HostCacheMatch.local(0), cache.findPrefix(List.of(7L), 64));
        assertEquals(HostCacheMatch.local(1), cache.findPrefix(List.of(9L), 64));
    }

    @Test
    void exceedingTheBlockLimitInvalidatesTheWholeView() {
        cache.update(0, batch(STORE, 1, 2, 3));
        cache.finishReplay();
        cache.update(1, batch(STORE, 4));
        assertNull(cache.findPrefix(List.of(1L), 64));
        cache.update(2, batch(REMOVE, 4));
        cache.finishReplay();
        assertNull(cache.findPrefix(List.of(1L), 64));
    }

    private SglangKvEventBatch batch(SglangKvEventBatch.Action action, long... hashes) {
        return new SglangKvEventBatch(List.of(new SglangKvEventBatch.BlockChange(action, hashes, 64)));
    }
}
