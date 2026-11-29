package org.flexlb.cache.match.sglang;

import org.flexlb.dao.cache.HostCacheMatch;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.locks.StampedLock;

/**
 * One publisher's GPU block hashes. The subscription thread owns the sequence cursor.
 */
final class SglangWorkerCache {
    private final StampedLock blocksLock = new StampedLock();
    private final int maxBlocks;
    private Map<Long, Integer> blockSizes = new HashMap<>();
    private long nextSequence;
    private boolean completeHistory = true;
    private boolean available;

    enum PredictionState { UNAVAILABLE, COMPLETE, PARTIAL }

    SglangWorkerCache(int maxBlocks) {
        this.maxBlocks = maxBlocks;
    }

    long nextSequence() {
        return nextSequence;
    }

    PredictionState predictionState() {
        long stamp = blocksLock.readLock();
        try {
            if (!available) {
                return PredictionState.UNAVAILABLE;
            }
            return completeHistory ? PredictionState.COMPLETE : PredictionState.PARTIAL;
        } finally {
            blocksLock.unlockRead(stamp);
        }
    }

    void suspendMatches() {
        long stamp = blocksLock.writeLock();
        try {
            available = false;
        } finally {
            blocksLock.unlockWrite(stamp);
        }
    }

    void reset() {
        long stamp = blocksLock.writeLock();
        try {
            available = false;
            completeHistory = true;
            nextSequence = 0;
            blockSizes = new HashMap<>();
        } finally {
            blocksLock.unlockWrite(stamp);
        }
    }

    void update(long sequence, SglangKvEventBatch batch) {
        long stamp = blocksLock.writeLock();
        try {
            if (sequence != nextSequence) {
                // The replay buffer no longer contains all changes since our last sequence.
                blockSizes = new HashMap<>();
                completeHistory = false;
                available = false;
            }
            nextSequence = sequence + 1;
            for (SglangKvEventBatch.BlockChange change : batch.changes()) {
                updateBlocks(change);
            }
        } finally {
            blocksLock.unlockWrite(stamp);
        }
    }

    private void updateBlocks(SglangKvEventBatch.BlockChange change) {
        if (change.action() == SglangKvEventBatch.Action.CLEAR) {
            blockSizes = new HashMap<>();
            completeHistory = true;
        } else {
            for (long hash : change.hashes()) {
                if (change.action() == SglangKvEventBatch.Action.REMOVE) {
                    blockSizes.remove(hash);
                } else if (blockSizes.size() < maxBlocks || blockSizes.containsKey(hash)) {
                    blockSizes.put(hash, change.blockSize());
                } else {
                    // Keep tracking removals for known blocks even when a new hash cannot fit.
                    completeHistory = false;
                }
            }
        }
    }

    void finishReplay() {
        long stamp = blocksLock.writeLock();
        try {
            available = true;
        } finally {
            blocksLock.unlockWrite(stamp);
        }
    }

    HostCacheMatch findPrefix(List<Long> hashes, long blockSize) {
        // A busy cache or a replay in progress gives the selector no cache prediction for this worker.
        long stamp = blocksLock.tryReadLock();
        if (stamp == 0) {
            return null;
        }
        try {
            if (!available) {
                return null;
            }
            long prefixBlocks = 0;
            for (Long hash : hashes) {
                Integer storedSize = blockSizes.get(hash);
                if (storedSize == null || storedSize != blockSize) {
                    break;
                }
                prefixBlocks++;
            }
            return HostCacheMatch.local(prefixBlocks);
        } finally {
            blocksLock.unlockRead(stamp);
        }
    }
}
