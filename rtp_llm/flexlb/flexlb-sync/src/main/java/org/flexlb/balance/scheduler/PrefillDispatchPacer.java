package org.flexlb.balance.scheduler;

/** Per-Prefill dispatch loop state. Only successful commits consume the observed refill window. */
final class PrefillDispatchPacer {
    private final long pollIntervalNanos;
    private long remaining;
    private long spacingNanos;
    private long lastCommitNanos;
    private boolean sentFirst;

    PrefillDispatchPacer(long pollIntervalNanos) {
        this.pollIntervalNanos = pollIntervalNanos;
    }

    void reopened(long blockedNanos, long slots) {
        remaining = slots > 1 ? slots : 0L;
        spacingNanos = remaining == 0L ? 0L : Math.min(pollIntervalNanos, blockedNanos) / slots;
        sentFirst = false;
    }

    boolean active() {
        return remaining > 0L && spacingNanos > 0L;
    }

    long delayNanos(long now) {
        return active() && sentFirst ? Math.max(0L, spacingNanos - (now - lastCommitNanos)) : 0L;
    }

    void committed(long now) {
        if (active()) {
            remaining--;
            sentFirst = true;
            lastCommitNanos = now;
        }
    }

    void reset() {
        remaining = 0L;
    }
}
