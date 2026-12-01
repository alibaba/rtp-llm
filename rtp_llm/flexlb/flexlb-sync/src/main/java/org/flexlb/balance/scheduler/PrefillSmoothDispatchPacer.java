package org.flexlb.balance.scheduler;

import org.flexlb.balance.endpoint.PrefillState.DirectPrefillDispatchSnapshot;

/**
 * Pure Master-side producer-consumer rate-matching law for {@code QUEUE + NON_BATCH} Prefill workers.
 *
 * <p>Goals:
 * <ol>
 *   <li><b>Zero inter-forward gap</b>: never delay requests when the worker has no excess backlog
 *       beyond the next forward batch; even under saturation, immediately maintain a safety floor
 *       ({@value #SAFETY_FLOOR_FRACTION} of one batch) and finish filling 100% of the next batch
 *       at least {@code leadMs} before the running forward ends.</li>
 *   <li><b>Retain excess backlog in Master for migration</b>: once pending (in-transit + waiting,
 *       local + foreign) work reaches {@code max_batch_tokens_size} (inclusive crossing, matching
 *       engine FIFO admission so batches are never split) or the hard waiting cap, hold batches
 *       #2..N in the Master queue so hotspot migration can balance load across P nodes.</li>
 * </ol>
 */
final class PrefillSmoothDispatchPacer {

    static final double SAFETY_FLOOR_FRACTION = 0.35;
    static final double LEAD_FRACTION_OF_PREDICTED = 0.25;
    static final long MIN_LEAD_POLL_MULTIPLIER = 2L;

    record Decision(long waitMs, boolean waitForStateChange) {
        static final Decision READY = new Decision(0L, false);
        static final Decision WAIT_STATE = new Decision(Long.MAX_VALUE, true);

        boolean ready() {
            return !waitForStateChange && waitMs <= 0L;
        }
    }

    private PrefillSmoothDispatchPacer() {
    }

    static Decision evaluate(
            DirectPrefillDispatchSnapshot snapshot,
            long maxBatchTokensSize,
            int maxWaitingCap,
            long predictedRunningMs,
            long pollIntervalMs,
            long nowMs) {

        long fullTokenBudget = maxBatchTokensSize > 0L ? maxBatchTokensSize : Long.MAX_VALUE;
        long fullCountBudget = maxWaitingCap > 0 ? maxWaitingCap : Long.MAX_VALUE;

        // 1. One-batch inclusive-crossing ceiling: allow while pending < budget, pause once reached.
        if (snapshot.pendingInputTokens() >= fullTokenBudget
                || snapshot.pendingRequestCount() >= fullCountBudget) {
            return Decision.WAIT_STATE;
        }

        // 2. Without genuine excess backlog beyond the next batch, every queued request belongs to
        //    the very next forward anyway — dispatch immediately for zero gap and zero extra TTFT.
        boolean hasExcessBacklog =
                (fullTokenBudget < Long.MAX_VALUE
                        && saturatedAdd(snapshot.pendingInputTokens(), snapshot.masterQueuedInputTokens())
                                > fullTokenBudget)
                || (fullCountBudget < Long.MAX_VALUE
                        && saturatedAdd(snapshot.pendingRequestCount(), snapshot.masterQueuedRequestCount())
                                > fullCountBudget);
        if (!hasExcessBacklog) {
            return Decision.READY;
        }

        // 3. If worker is idle or no reliable running-batch duration exists, refill immediately.
        if (snapshot.runningRequestCount() <= 0
                || snapshot.runningBatchFirstSeenMs() <= 0L
                || predictedRunningMs <= 0L) {
            return Decision.READY;
        }

        long safePollMs = Math.max(1L, pollIntervalMs);
        // Add one poll interval to elapsed time so observation lag never causes us to finish late.
        long conservativeElapsedMs = Math.max(0L, nowMs - snapshot.runningBatchFirstSeenMs()) + safePollMs;
        long conservativeRemainingMs = Math.max(0L, predictedRunningMs - conservativeElapsedMs);
        long leadMs = Math.max(MIN_LEAD_POLL_MULTIPLIER * safePollMs,
                Math.round(LEAD_FRACTION_OF_PREDICTED * predictedRunningMs));
        long paceWindowMs = predictedRunningMs - safePollMs - leadMs;

        // Short forward or inside the pre-completion lead buffer: open full 1-batch cushion immediately.
        if (paceWindowMs <= 0L || conservativeRemainingMs <= leadMs) {
            return Decision.READY;
        }

        double progress = Math.max(0.0, Math.min(1.0,
                1.0 - (double) (conservativeRemainingMs - leadMs) / (double) paceWindowMs));
        double allowedFraction = SAFETY_FLOOR_FRACTION + (1.0 - SAFETY_FLOOR_FRACTION) * progress;

        double tokenFraction = fullTokenBudget < Long.MAX_VALUE
                ? (double) snapshot.pendingInputTokens() / (double) fullTokenBudget : 0.0;
        double countFraction = fullCountBudget < Long.MAX_VALUE
                ? (double) snapshot.pendingRequestCount() / (double) fullCountBudget : 0.0;
        double neededFraction = Math.max(tokenFraction, countFraction);

        if (neededFraction <= allowedFraction) {
            return Decision.READY;
        }
        double deltaProgress = (neededFraction - allowedFraction) / (1.0 - SAFETY_FLOOR_FRACTION);
        long waitMs = Math.max(1L, (long) Math.ceil(deltaProgress * paceWindowMs));
        return new Decision(waitMs, false);
    }

    private static long saturatedAdd(long left, long right) {
        return left > Long.MAX_VALUE - right ? Long.MAX_VALUE : left + right;
    }
}
