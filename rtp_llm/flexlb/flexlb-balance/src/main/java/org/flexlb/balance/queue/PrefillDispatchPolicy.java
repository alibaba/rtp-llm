package org.flexlb.balance.queue;

import org.flexlb.config.scheduler.PrefillDispatchConfig;
import org.flexlb.worker.endpoint.PrefillEndpoint;

import java.util.concurrent.TimeUnit;
import java.util.function.Predicate;

import static com.google.common.math.LongMath.saturatedAdd;

/**
 * Evaluates per-Prefill dispatch allowance, candidate selection, and timed wakeups under hard
 * stream and optional pending-token limits.
 */
abstract class PrefillDispatchPolicy {
    static final long NO_WAKEUP = Long.MIN_VALUE;

    final boolean priorityOrdering;

    PrefillDispatchPolicy(boolean priorityOrdering) {
        this.priorityOrdering = priorityOrdering;
    }

    static PrefillDispatchPolicy fromConfig(
            PrefillDispatchConfig config, boolean priorityOrdering) {
        if (config == null || config.getPolicy() == null) {
            return new Immediate(priorityOrdering);
        }
        return switch (config.getPolicy()) {
            case IMMEDIATE -> new Immediate(priorityOrdering);
            case SMOOTH -> new Smooth(config.getSmooth(), priorityOrdering);
        };
    }

    boolean allowsImmediate(
            PrefillEndpoint.SelectionSnapshot snapshot, long nowNanos, long requiredTokens) {
        return evaluate(snapshot, nowNanos).fits(requiredTokens);
    }

    abstract Decision evaluate(PrefillEndpoint.SelectionSnapshot snapshot, long nowNanos);

    <T extends Candidate> Selection<T> selectNext(
            PrefillEndpoint.SelectionSnapshot snapshot,
            long nowNanos,
            Iterable<T> orderedCandidates,
            int minPriority,
            Predicate<T> eligible) {
        var decision = evaluate(snapshot, nowNanos);
        if (!decision.canDispatch()) return Selection.blocked();
        var it = orderedCandidates.iterator();
        if (!it.hasNext()) return Selection.blocked();
        var head = it.next();
        int headPriority = head.priority();
        if (priorityOrdering && headPriority < minPriority) return Selection.deferred();
        boolean headFits = decision.fits(head.computeTokens());
        if (headFits && eligible.test(head)) return Selection.selected(head);
        boolean allowLower = allowsLowerPriorityBackfill(snapshot, head.computeTokens());
        int maxScan = maxBackfillScan();
        for (int scanned = 1; it.hasNext() && scanned < maxScan; scanned++) {
            var candidate = it.next();
            if (priorityOrdering
                    && (candidate.priority() < minPriority
                            || (!allowLower && candidate.priority() < headPriority))) {
                break;
            }
            if (decision.fits(candidate.computeTokens()) && eligible.test(candidate)) {
                return Selection.selected(candidate);
            }
        }
        return headFits ? Selection.deferred() : Selection.blocked();
    }

    boolean allowsLowerPriorityBackfill(
            PrefillEndpoint.SelectionSnapshot snapshot, long headTokens) {
        return false;
    }

    int maxBackfillScan() {
        return Integer.MAX_VALUE;
    }

    QueueReadiness evaluateQueueState(
            PrefillEndpoint.SelectionSnapshot snapshot,
            long nowNanos,
            Iterable<? extends Candidate> orderedCandidates) {
        var decision = evaluate(snapshot, nowNanos);
        if (!decision.canDispatch() && decision.nextCheckAtNanos == NO_WAKEUP) {
            return QueueReadiness.BLOCKED;
        }
        var it = orderedCandidates.iterator();
        if (!it.hasNext()) return QueueReadiness.BLOCKED;
        var head = it.next();
        int headPriority = head.priority();
        long headTokens = head.computeTokens();
        if (decision.fits(headTokens)) return QueueReadiness.ready(headPriority);
        boolean allowLower = allowsLowerPriorityBackfill(snapshot, headTokens);
        long minTokens = headTokens;
        int maxScan = maxBackfillScan();
        for (int scanned = 1; it.hasNext() && scanned < maxScan; scanned++) {
            var candidate = it.next();
            if (priorityOrdering && !allowLower && candidate.priority() < headPriority) break;
            long tokens = candidate.computeTokens();
            if (decision.fits(tokens)) {
                return QueueReadiness.ready(allowLower ? candidate.priority() : headPriority);
            }
            if (tokens < minTokens) minTokens = tokens;
        }
        long nextAt = nextWakeupAtNanos(snapshot, nowNanos, Math.max(1L, minTokens));
        return nextAt != NO_WAKEUP ? QueueReadiness.timed(nextAt) : QueueReadiness.BLOCKED;
    }

    long nextWakeupAtNanos(
            PrefillEndpoint.SelectionSnapshot snapshot, long nowNanos, long requiredTokens) {
        return NO_WAKEUP;
    }

    private static int hardStreamSlots(PrefillEndpoint.SelectionSnapshot snapshot) {
        if (snapshot == null || !snapshot.acceptingRequests()) return 0;
        long slots = Math.max(0L, snapshot.maxInflightRequests() - snapshot.outstandingRequests());
        return (int) Math.min(Integer.MAX_VALUE, slots);
    }

    private static Decision allowTokensOrIdleCrossLine(
            int maxRequests, long deltaTokens, boolean idleOrEmptyPending) {
        if (idleOrEmptyPending) {
            return new Decision(maxRequests, Math.max(0L, deltaTokens), true, NO_WAKEUP);
        }
        return deltaTokens > 0L
                ? new Decision(maxRequests, deltaTokens, false, NO_WAKEUP)
                : Decision.blocked(NO_WAKEUP);
    }

    /**
     * Minimal candidate attributes inspected by dispatch policies during ordered queue scanning.
     */
    interface Candidate {
        long computeTokens();

        int priority();
    }

    /**
     * Outcome of choosing the next dispatchable entry from an ordered worker queue.
     */
    record Selection<T>(T candidate, boolean deferredByEligibility) {
        private static <T> Selection<T> selected(T candidate) {
            return new Selection<>(candidate, false);
        }

        private static <T> Selection<T> deferred() {
            return new Selection<>(null, true);
        }

        private static <T> Selection<T> blocked() {
            return new Selection<>(null, false);
        }
    }

    /**
     * Next readiness state, optional ramp wakeup timestamp, and top ready priority for a non-empty
     * worker queue.
     */
    record QueueReadiness(boolean readyNow, long nextCheckAtNanos, int readyPriority) {
        private static final QueueReadiness BLOCKED =
                new QueueReadiness(false, NO_WAKEUP, Integer.MIN_VALUE);

        boolean isTimed() {
            return !readyNow && nextCheckAtNanos != NO_WAKEUP;
        }

        private static QueueReadiness ready(int readyPriority) {
            return new QueueReadiness(true, NO_WAKEUP, readyPriority);
        }

        private static QueueReadiness timed(long nextCheckAtNanos) {
            return new QueueReadiness(false, nextCheckAtNanos, Integer.MIN_VALUE);
        }
    }

    /**
     * Internal dispatch allowance for one evaluation pass.
     */
    record Decision(
            int maxRequests, long tokenBudget, boolean allowCrossLine, long nextCheckAtNanos) {
        private static Decision blocked(long nextCheckAtNanos) {
            return new Decision(0, 0L, false, nextCheckAtNanos);
        }

        private boolean fits(long tokens) {
            return canDispatch() && (allowCrossLine || tokens <= tokenBudget);
        }

        private boolean canDispatch() {
            return maxRequests > 0 && (tokenBudget > 0L || allowCrossLine);
        }
    }

    /**
     * Dispatches immediately up to the worker's hard stream and optional pending-token caps.
     */
    static final class Immediate extends PrefillDispatchPolicy {
        Immediate(boolean priorityOrdering) {
            super(priorityOrdering);
        }

        @Override
        Decision evaluate(PrefillEndpoint.SelectionSnapshot snapshot, long nowNanos) {
            int maxRequests = hardStreamSlots(snapshot);
            if (maxRequests <= 0) return Decision.blocked(NO_WAKEUP);
            Long cap = snapshot.maxPendingComputeTokens();
            if (cap == null) return new Decision(maxRequests, Long.MAX_VALUE, true, NO_WAKEUP);
            return allowTokensOrIdleCrossLine(
                    maxRequests,
                    cap - snapshot.pendingComputeTokens(),
                    snapshot.runningRequests() == 0L || snapshot.pendingRequests() == 0L);
        }
    }

    /**
     * Releases pending-token credit smoothly across the running batch while honoring hard limits
     * and bounded small-request backfilling behind an oversized head.
     */
    static final class Smooth extends PrefillDispatchPolicy {
        private static final long DEFAULT_BATCH_TOKENS = 16_384L;
        private static final int MAX_BACKFILL_SCAN = 64;

        private final PrefillDispatchConfig.SmoothPacingConfig config;

        Smooth(PrefillDispatchConfig.SmoothPacingConfig config, boolean priorityOrdering) {
            super(priorityOrdering);
            this.config = config;
        }

        @Override
        int maxBackfillScan() {
            return MAX_BACKFILL_SCAN;
        }

        @Override
        boolean allowsLowerPriorityBackfill(
                PrefillEndpoint.SelectionSnapshot snapshot, long headTokens) {
            return saturatedAdd(snapshot.pendingComputeTokens(), headTokens)
                    > resolveTargetBatchTokens(snapshot);
        }

        @Override
        Decision evaluate(PrefillEndpoint.SelectionSnapshot snapshot, long nowNanos) {
            int hardSlots = hardStreamSlots(snapshot);
            if (hardSlots <= 0) return Decision.blocked(NO_WAKEUP);
            long pendingCap =
                    Math.min(snapshot.maxInflightRequests(), config.getMaxWaitingRequests());
            int maxRequests =
                    (int)
                            Math.min(
                                    hardSlots,
                                    Math.max(0L, pendingCap - snapshot.pendingRequests()));
            if (maxRequests <= 0) {
                return snapshot.runningRequests() == 0L && snapshot.pendingRequests() == 0L
                        ? new Decision(1, 0L, true, NO_WAKEUP)
                        : Decision.blocked(NO_WAKEUP);
            }
            long targetTokens = resolveTargetBatchTokens(snapshot);
            long durationMs = snapshot.ewmaBatchDurationMs();
            if (snapshot.runningRequests() == 0L || durationMs <= 0L) {
                return allowTokensOrIdleCrossLine(
                        maxRequests,
                        targetTokens - snapshot.pendingComputeTokens(),
                        snapshot.pendingRequests() == 0L);
            }
            long elapsedMs = elapsedMs(snapshot, nowNanos);
            double rampMs = rampMs(durationMs);
            double progress = Math.max(0.0, Math.min(1.0, elapsedMs / rampMs));
            double floorTokens = targetTokens * config.getSafetyFloorRatio();
            long allowedTokens =
                    Math.min(
                            targetTokens,
                            Math.round(floorTokens + (targetTokens - floorTokens) * progress));
            long deltaTokens = allowedTokens - snapshot.pendingComputeTokens();
            if (snapshot.pendingRequests() == 0L || deltaTokens > 0L) {
                return allowTokensOrIdleCrossLine(
                        maxRequests, deltaTokens, snapshot.pendingRequests() == 0L);
            }
            return Decision.blocked(nextWakeupAtNanos(snapshot, nowNanos, 1L));
        }

        @Override
        long nextWakeupAtNanos(
                PrefillEndpoint.SelectionSnapshot snapshot, long nowNanos, long requiredTokens) {
            if (snapshot == null
                    || !snapshot.acceptingRequests()
                    || snapshot.runningRequests() <= 0L
                    || snapshot.ewmaBatchDurationMs() <= 0L) {
                return NO_WAKEUP;
            }
            long targetTokens = resolveTargetBatchTokens(snapshot);
            double floorTokens = targetTokens * config.getSafetyFloorRatio();
            double span = targetTokens - floorTokens;
            long desiredTokens = saturatedAdd(snapshot.pendingComputeTokens(), requiredTokens);
            if (desiredTokens > targetTokens || span <= 0.0) return NO_WAKEUP;
            long elapsedMs = elapsedMs(snapshot, nowNanos);
            double rampMs = rampMs(snapshot.ewmaBatchDurationMs());
            if (elapsedMs >= rampMs) return NO_WAKEUP;
            double targetProgress =
                    Math.max(0.0, Math.min(1.0, (desiredTokens - floorTokens) / span));
            long waitMs = Math.max(1L, (long) Math.ceil(targetProgress * rampMs - elapsedMs));
            long nextAt = nowNanos + TimeUnit.MILLISECONDS.toNanos(waitMs);
            return nextAt == NO_WAKEUP ? NO_WAKEUP + 1L : nextAt;
        }

        private long resolveTargetBatchTokens(PrefillEndpoint.SelectionSnapshot snapshot) {
            long base =
                    config.getBatchTokens() != null
                            ? config.getBatchTokens()
                            : snapshot.engineMaxBatchTokens() > 0L
                                    ? snapshot.engineMaxBatchTokens()
                                    : snapshot.maxPendingComputeTokens() != null
                                            ? snapshot.maxPendingComputeTokens()
                                            : DEFAULT_BATCH_TOKENS;
            return snapshot.maxPendingComputeTokens() != null
                    ? Math.min(base, snapshot.maxPendingComputeTokens())
                    : base;
        }

        private long elapsedMs(PrefillEndpoint.SelectionSnapshot snapshot, long nowNanos) {
            return saturatedAdd(
                    snapshot.runningElapsedMs(),
                    Math.max(
                            0L,
                            TimeUnit.NANOSECONDS.toMillis(nowNanos - snapshot.capturedAtNanos())));
        }

        private double rampMs(long durationMs) {
            double leadMs =
                    Math.max(config.getMinLeadTimeMs(), config.getLeadTimeRatio() * durationMs);
            return Math.max(1.0, durationMs - leadMs);
        }
    }
}
