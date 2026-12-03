package org.flexlb.mock.master;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Checks that the Mock snapshot reflects inherited cache retirement and stays immutable.
 */
class MockGlobalCacheIndexTest {
    @Test
    void snapshotPreservesSharedMappingsAndCannotChangeTheIndex() {
        var cacheIndex = new MockGlobalCacheIndex();
        cacheIndex.addCacheBlock(Long.MIN_VALUE, "retiring");
        cacheIndex.addCacheBlock(Long.MIN_VALUE, "surviving");
        cacheIndex.addCacheBlock(Long.MAX_VALUE, "retiring");

        String sharedKey = Long.toString(Long.MIN_VALUE);
        var snapshot = cacheIndex.readSnapshot().workersByBlockKey();
        var expectedBeforeRetirement =
                Map.of(
                        sharedKey,
                        List.of("retiring", "surviving"),
                        Long.toString(Long.MAX_VALUE),
                        List.of("retiring"));
        assertEquals(expectedBeforeRetirement, snapshot);
        assertThrows(UnsupportedOperationException.class, snapshot::clear);
        assertThrows(UnsupportedOperationException.class, () -> snapshot.get(sharedKey).clear());

        cacheIndex.removeAllCacheBlockOfEngine("retiring", Set.of(Long.MIN_VALUE, Long.MAX_VALUE));
        assertEquals(
                Map.of(sharedKey, List.of("surviving")),
                cacheIndex.readSnapshot().workersByBlockKey());
        assertEquals(expectedBeforeRetirement, snapshot);
    }
}
