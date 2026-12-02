package org.flexlb.cache.core;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ShardedRecentCacheKeyWindowTest {

    @Test
    void should_restart_history_coverage_on_each_leadership_term() {
        AtomicLong now = new AtomicLong(0L);
        ShardedRecentCacheKeyWindow window = new ShardedRecentCacheKeyWindow(1000L, 40L, now::get);
        window.recordForLeader(1L, List.of());
        now.set(900L);
        window.recordForLeader(1L, List.of(11L));
        now.set(1000L);
        RecentCacheKeyWindow.Snapshot ready = window.recordForLeader(1L, List.of(11L));
        assertTrue(ready.isHistoryComplete());
        assertEquals(1L, ready.getRequestHitOccurrences());
        now.set(1100L);
        RecentCacheKeyWindow.Snapshot newTerm = window.recordForLeader(2L, List.of(11L));
        assertFalse(newTerm.isHistoryComplete());
        assertEquals(0L, newTerm.getHistoryCoverageMs());
        assertEquals(0L, newTerm.getRequestHitOccurrences());
    }

    @Test
    void should_count_hits_across_requests_with_different_request_ids() {
        AtomicLong now = new AtomicLong(0L);
        ShardedRecentCacheKeyWindow window =
                new ShardedRecentCacheKeyWindow(1000L, 320L, now::get);

        RecentCacheKeyWindow.Snapshot first = window.record("1", List.of(11L, 22L, 33L));
        assertEquals(0L, first.getRequestHitOccurrences());

        now.set(10L);
        RecentCacheKeyWindow.Snapshot second = window.record("2", List.of(11L, 22L, 44L));
        assertEquals(3L, second.getRequestOccurrences());
        assertEquals(2L, second.getRequestHitOccurrences());
    }

    @Test
    void should_count_all_request_occurrences() {
        AtomicLong now = new AtomicLong(0L);
        ShardedRecentCacheKeyWindow window =
                new ShardedRecentCacheKeyWindow(1000L, 40L, now::get);

        window.record("7", List.of(1L, 2L, 3L, 4L, 5L));
        now.set(10L);
        RecentCacheKeyWindow.Snapshot snapshot =
                window.record("99", List.of(1L, 2L, 3L, 4L, 5L, 6L));

        assertEquals(6L, snapshot.getRequestOccurrences());
        assertEquals(5L, snapshot.getRequestHitOccurrences());
    }

    @Test
    void should_expire_shared_history_before_matching() {
        AtomicLong now = new AtomicLong(0L);
        ShardedRecentCacheKeyWindow window =
                new ShardedRecentCacheKeyWindow(1000L, 40L, now::get);

        window.record("1", List.of(11L));
        now.set(999L);
        assertEquals(1L, window.record("2", List.of(11L)).getRequestHitOccurrences());
        now.set(1999L);
        assertEquals(0L, window.record("3", List.of(11L)).getRequestHitOccurrences());
    }

    @Test
    void should_apply_capacity_to_the_global_history() {
        ShardedRecentCacheKeyWindow window =
                new ShardedRecentCacheKeyWindow(1000L, 4L, () -> 0L);

        window.record("1", List.of(11L, 22L));
        window.record("2", List.of(33L, 44L));
        assertEquals(1L, window.record("3", List.of(33L)).getRequestHitOccurrences());
        // The oldest whole request was evicted to retain the preceding record.
        assertEquals(2L, window.record("4", List.of(11L, 22L, 33L, 44L))
                .getRequestHitOccurrences());
    }

    @Test
    void should_not_count_duplicate_keys_as_hits_within_the_same_request() {
        ShardedRecentCacheKeyWindow window =
                new ShardedRecentCacheKeyWindow(1000L, 40L, () -> 0L);

        assertEquals(0L, window.record("1", List.of(11L, 11L)).getRequestHitOccurrences());
        assertEquals(2L, window.record("2", List.of(11L, 11L)).getRequestHitOccurrences());
    }

    @Test
    void should_match_contiguous_prefix_without_inserting_or_ignoring_expiry_and_epoch() {
        AtomicLong now = new AtomicLong(0L);
        ShardedRecentCacheKeyWindow window =
                new ShardedRecentCacheKeyWindow(1000L, 40L, now::get);

        assertEquals(0, window.prefixMatchBlocks(List.of(11L, 22L), null));
        // Read-only probe must not insert keys into the window.
        assertEquals(0, window.prefixMatchBlocks(List.of(11L, 22L), null));

        window.recordForLeader(1L, List.of(11L, 22L, 33L));
        now.set(10L);
        assertEquals(2, window.prefixMatchBlocks(List.of(11L, 22L, 99L, 33L), 1L));
        assertEquals(0, window.prefixMatchBlocks(List.of(99L, 11L, 22L), 1L));
        // Unrecorded leader epoch starts cold.
        assertEquals(0, window.prefixMatchBlocks(List.of(11L, 22L), 2L));

        now.set(1001L);
        assertEquals(0, window.prefixMatchBlocks(List.of(11L, 22L), 1L));
    }

    @Test
    void should_atomically_match_and_retain_concurrent_requests() throws Exception {
        int requestCount = 32;
        ShardedRecentCacheKeyWindow window =
                new ShardedRecentCacheKeyWindow(1000L, requestCount * 3L, () -> 0L);
        CountDownLatch start = new CountDownLatch(1);
        List<Future<RecentCacheKeyWindow.Snapshot>> results = new ArrayList<>();
        var executor = Executors.newFixedThreadPool(8);
        try {
            for (long requestId = 0; requestId < requestCount; requestId++) {
                long id = requestId;
                results.add(executor.submit(() -> {
                    start.await();
                    return window.record(String.valueOf(id), List.of(11L, 22L, 11L));
                }));
            }
            start.countDown();
            int coldRequests = 0;
            for (Future<RecentCacheKeyWindow.Snapshot> result : results) {
                RecentCacheKeyWindow.Snapshot snapshot = result.get(5, TimeUnit.SECONDS);
                assertEquals(3L, snapshot.getRequestOccurrences());
                if (snapshot.getRequestHitOccurrences() == 0L) {
                    coldRequests++;
                } else {
                    assertEquals(3L, snapshot.getRequestHitOccurrences());
                }
            }
            assertEquals(1, coldRequests);
        } finally {
            start.countDown();
            executor.shutdownNow();
        }
    }
}
