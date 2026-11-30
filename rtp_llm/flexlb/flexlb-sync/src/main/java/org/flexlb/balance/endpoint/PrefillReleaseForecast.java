package org.flexlb.balance.endpoint;

import org.flexlb.balance.prediction.InvalidPrefillPredictionException;
import org.flexlb.balance.prediction.PrefillBatchFeatures;
import org.flexlb.balance.prediction.PrefillPredictionBoundary;
import org.flexlb.balance.prediction.PrefillTimePredictor;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.enums.TaskPhase;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;
import java.util.function.LongSupplier;

/** Estimates when one extra status poll may observe a Prefill forward release. */
final class PrefillReleaseForecast {
    private final LongSupplier nanoTime;
    private WorkerStatus.EngineObservation latestObservation;
    private long latestSampleNanos;
    private Forward forward;
    private WorkerStatus.EngineObservation scheduledFrom;

    PrefillReleaseForecast() {
        this(System::nanoTime);
    }

    PrefillReleaseForecast(LongSupplier nanoTime) {
        this.nanoTime = nanoTime;
    }

    /**
     * Observe every accepted snapshot, including when the route queue is open.
     * Returns a relative delay for one probe, or -1 to keep the regular poll cadence.
     * The probe still needs a status response to release capacity.
     */
    synchronized long nextProbeDelayNanos(
            WorkerStatus.EngineObservation observation,
            long rpcStartedNanos,
            long pollIntervalNanos,
            PrefillTimePredictor predictor,
            boolean waitingForCapacity) {
        long now = nanoTime.getAsLong();
        long rpcElapsed = now - rpcStartedNanos;
        if (rpcElapsed < 0L || pollIntervalNanos <= 0L) {
            return -1L;
        }
        long sampledAt = rpcStartedNanos + rpcElapsed / 2L;
        long observationGap = latestObservation == null ? 0L : sampledAt - latestSampleNanos;
        latestObservation = observation;
        latestSampleNanos = sampledAt;

        Map<Long, Long> members = runningMembers(observation);
        if (members.isEmpty()) {
            forward = null;
            scheduledFrom = null;
            return -1L;
        }
        // A canceled member can disappear before the rest of its forward completes.
        if (forward == null || !forward.members.entrySet().containsAll(members.entrySet())) {
            // The worker sampled during this RPC. With a prior observation, use
            // the midpoint of the last observation interval to estimate forward entry.
            long lookback = Math.max(0L, Math.min(observationGap, pollIntervalNanos)) / 2L;
            forward = new Forward(members, features(observation), sampledAt - lookback);
            scheduledFrom = null;
        }
        long untilRegularPoll = pollIntervalNanos - rpcElapsed;
        if (!waitingForCapacity || scheduledFrom != null || untilRegularPoll <= 0L) {
            return -1L;
        }

        final double durationMs;
        try {
            durationMs = PrefillPredictionBoundary.predictDecisionGroupMs(
                    predictor.evaluator(), forward.features);
        } catch (InvalidPrefillPredictionException invalidPrediction) {
            return -1L;
        }
        if (durationMs == 0.0) {
            return -1L;
        }
        long durationNanos = (long) Math.ceil(durationMs * 1_000_000.0);
        long delay = durationNanos - (now - forward.startedAtNanos);
        if (delay < 0L || delay >= untilRegularPoll) {
            return -1L;
        }
        scheduledFrom = observation;
        return delay;
    }

    synchronized boolean isCurrent(WorkerStatus.EngineObservation observation) {
        return observation != null && observation == latestObservation
                && observation == scheduledFrom && forward != null;
    }

    private static Map<Long, Long> runningMembers(WorkerStatus.EngineObservation observation) {
        if (observation.role() != RoleType.PREFILL || observation.dpSize() != 1L) {
            return Map.of();
        }
        Map<Long, Long> members = new HashMap<>();
        for (var task : observation.runningTaskList().values()) {
            if (task.phase() == TaskPhase.RUNNING) {
                members.put(task.requestId(), task.iterateCount());
            }
        }
        return members;
    }

    private static PrefillBatchFeatures features(WorkerStatus.EngineObservation observation) {
        var items = new ArrayList<PrefillBatchFeatures.Item>();
        for (var task : observation.runningTaskList().values()) {
            if (task.phase() == TaskPhase.RUNNING) {
                long input = Math.max(0L, task.inputLength());
                long reuse = Math.max(0L, Math.min(input, task.prefixLength()));
                items.add(new PrefillBatchFeatures.Item(input, reuse));
            }
        }
        return new PrefillBatchFeatures(items);
    }

    private record Forward(Map<Long, Long> members, PrefillBatchFeatures features, long startedAtNanos) {
    }
}
