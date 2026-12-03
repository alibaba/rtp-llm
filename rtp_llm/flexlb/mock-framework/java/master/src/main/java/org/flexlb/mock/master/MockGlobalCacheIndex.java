package org.flexlb.mock.master;

import org.flexlb.cache.match.localsync.GlobalCacheIndex;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Runs the inherited cache index in Mock Master and builds read-only snapshots for its control API.
 */
public final class MockGlobalCacheIndex extends GlobalCacheIndex {
    public Snapshot readSnapshot() {
        Map<String, List<String>> workersByBlockKey = new HashMap<>();
        forEachIndexedBlock(
                (blockKey, workers) ->
                        workersByBlockKey.put(
                                blockKey.toString(), workers.stream().sorted().toList()));
        return new Snapshot(Map.copyOf(workersByBlockKey));
    }

    public record Snapshot(Map<String, List<String>> workersByBlockKey) {}
}
