package org.flexlb.balance.scheduler;

import org.flexlb.balance.endpoint.PrefillState.DirectPrefillDispatchSnapshot;
import org.flexlb.balance.prediction.PrefillBatchFeatures;

/**
 * Pure Master-side producer-consumer rate-matching law for {@code QUEUE + NON_BATCH} Prefill workers.
 *
 * <p>Goals:
 * <ol>
 *   <li><b>Zero inter-forward gap</b>: never delay requests when the worker has no excess backlog
 *       beyond the next forward batch or when worker waiting is empty; maintain a protective
 *       {@value #SAFETY_FLOOR_FRACTION} safety floor, anchor the ramp to the post-pop starting
 *       deficit so count-capped workers refill smoothly instead of stalling until the end, and
 *       finish refilling at least {@code leadMs} before the running forward ends.</li>
 *   <li><b>Adaptive running-duration calibration</b>: self-calibrate against observed running-batch
 *       durations (asymmetric EWMA to correct over-prediction quickly) and fall back to observed
 *       ms/compute-token throughput when the configured predictor is missing or wrong-scale.</li>
 *   <li><b>Retain excess backlog in Master for migration</b>: once pending (in-transit + waiting,
 *       local + foreign) work reaches {@code max_batch_tokens_size} (inclusive crossing, matching
 *       engine FIFO admission so batches are never split) or the hard waiting cap, hold batches
 *       #2..N in the Master queue so hotspot migration can balance load across P nodes.</li>
 * </ol>
 */
final class PrefillSmoothDispatchPacer {

    static final double SAFETY_FLOOR_FRACTION = 0.25;
    static final double LEAD_FRACTION_OF_PREDICTED = 0.20;
    static final long MIN_LEAD_POLL_MULTIPLIER = 2L;
    static final double CALIBRATION_EWMA_ALPHA = 0.25;
    static final double CALIBRATION_DOWN_ALPHA = 0.50;
    static final double MIN_CALIBRATION_RATIO = 0.25;
    static final double MAX_CALIBRATION_RATIO = 4.0;
    static final long MIN_CALIBRATION_SAMPLE_MS = 100L;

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

        // 1. One-batch inclusive-crossing ceiling (measured in uncached compute tokens, so high
        //    prefix-cache hit rates never starve the GPU): allow while pending < budget, pause once reached.
        if (snapshot.pendingComputeTokens() >= fullTokenBudget
                || snapshot.pendingRequestCount() >= fullCountBudget) {
            return Decision.WAIT_STATE;
        }

        // 2. Without genuine excess backlog beyond the next batch, every queued request belongs to
        //    the very next forward anyway — dispatch immediately for zero gap and zero extra TTFT.
        boolean hasExcessBacklog =
                (fullTokenBudget < Long.MAX_VALUE
                        && saturatedAdd(snapshot.pendingComputeTokens(), snapshot.masterQueuedComputeTokens())
                                > fullTokenBudget)
                || (fullCountBudget < Long.MAX_VALUE
                        && saturatedAdd(snapshot.pendingRequestCount(), snapshot.masterQueuedRequestCount())
                                > fullCountBudget);
        if (!hasExcessBacklog) {
            return Decision.READY;
        }

        // 3. If worker is idle, waiting queue is completely empty, or no reliable running duration exists,
        //    refill immediately so the worker never starves.
        if (snapshot.pendingRequestCount() <= 0L
                || snapshot.runningRequestCount() <= 0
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

        double waitProgress = 0.0;
        if (fullTokenBudget < Long.MAX_VALUE) {
            double tokenFraction = (double) snapshot.pendingComputeTokens() / (double) fullTokenBudget;
            double startTokenFraction =
                    clamp01((double) snapshot.runningBatchStartPendingComputeTokens() / (double) fullTokenBudget);
            double baseToken = Math.max(SAFETY_FLOOR_FRACTION, startTokenFraction);
            waitProgress = Math.max(waitProgress,
                    dimensionWaitProgress(tokenFraction, baseToken, progress));
        }
        if (fullCountBudget < Long.MAX_VALUE) {
            double countFraction = (double) snapshot.pendingRequestCount() / (double) fullCountBudget;
            double startCountFraction =
                    clamp01((double) snapshot.runningBatchStartPendingCount() / (double) fullCountBudget);
            double baseCount = Math.max(SAFETY_FLOOR_FRACTION, startCountFraction);
            waitProgress = Math.max(waitProgress,
                    dimensionWaitProgress(countFraction, baseCount, progress));
        }

        if (waitProgress <= 0.0) {
            return Decision.READY;
        }
        long waitMs = Math.max(1L, (long) Math.ceil(waitProgress * paceWindowMs));
        return new Decision(waitMs, false);
    }

    private static double dimensionWaitProgress(double neededFraction, double baseFraction, double progress) {
        if (baseFraction >= 1.0) {
            return 0.0;
        }
        double allowedFraction = baseFraction + (1.0 - baseFraction) * progress;
        if (neededFraction <= allowedFraction) {
            return 0.0;
        }
        return (neededFraction - allowedFraction) / (1.0 - baseFraction);
    }

    static double updateDurationCalibration(double currentRatio, long predictedMs, long actualMs) {
        if (predictedMs < MIN_CALIBRATION_SAMPLE_MS || actualMs < MIN_CALIBRATION_SAMPLE_MS) {
            return currentRatio;
        }
        double sampleRatio = Math.max(MIN_CALIBRATION_RATIO,
                Math.min(MAX_CALIBRATION_RATIO, (double) actualMs / (double) predictedMs));
        double alpha = sampleRatio < currentRatio ? CALIBRATION_DOWN_ALPHA : CALIBRATION_EWMA_ALPHA;
        return currentRatio + alpha * (sampleRatio - currentRatio);
    }

    static double updateMsPerComputeToken(double currentMsPerToken, long computeTokens, long actualMs) {
        if (computeTokens <= 0L || actualMs < MIN_CALIBRATION_SAMPLE_MS) {
            return currentMsPerToken;
        }
        double sample = (double) actualMs / (double) computeTokens;
        if (currentMsPerToken <= 0.0) {
            return sample;
        }
        return currentMsPerToken + CALIBRATION_EWMA_ALPHA * (sample - currentMsPerToken);
    }

    static long calibrateDurationMs(
            long rawPredictedMs,
            long runningComputeTokens,
            double calibrationRatio,
            long ewmaObservedMs,
            double ewmaMsPerComputeToken) {
        if (rawPredictedMs >= MIN_CALIBRATION_SAMPLE_MS) {
            return Math.max(1L, Math.round(rawPredictedMs * calibrationRatio));
        }
        // Predictor is unconfigured or wrong-unit (e.g., returns 0-1ms on real batches):
        // fall back to observed per-token duration scaled by current running compute tokens.
        if (ewmaObservedMs > 0L) {
            if (ewmaMsPerComputeToken > 0.0 && runningComputeTokens > 0L) {
                long byTokens = Math.round(runningComputeTokens * ewmaMsPerComputeToken);
                long lower = Math.max(MIN_CALIBRATION_SAMPLE_MS, Math.round(0.5 * ewmaObservedMs));
                long upper = Math.max(lower, Math.round(2.0 * ewmaObservedMs));
                return Math.max(lower, Math.min(upper, byTokens));
            }
            return ewmaObservedMs;
        }
        return rawPredictedMs;
    }

    static long computeTokensOf(PrefillBatchFeatures features) {
        if (features == null) {
            return 0L;
        }
        long sum = 0L;
        for (PrefillBatchFeatures.Item item : features.items()) {
            sum = saturatedAdd(sum, Math.max(0L, item.seqLen() - item.hitCache()));
        }
        return sum;
    }

    private static double clamp01(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }

    private static long saturatedAdd(long left, long right) {
        return left > Long.MAX_VALUE - right ? Long.MAX_VALUE : left + right;
    }
}
