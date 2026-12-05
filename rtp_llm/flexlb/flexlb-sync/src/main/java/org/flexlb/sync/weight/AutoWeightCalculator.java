package org.flexlb.sync.weight;

import org.flexlb.config.EmbeddingWeightConfig;
import org.flexlb.dao.embedding.EmbeddingWeightSnapshot;
import org.flexlb.dao.embedding.EmbeddingWeightTarget;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.master.WorkerStatus.EngineObservation;
import org.flexlb.dao.master.WorkerStatus.TopologySnapshot;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Zero-manual-weight auto-weight calculator for heterogeneous Embedding worker fleets.
 *
 * <p>Uses pure per-step execution speed ({@code 1 / stepLatencyMs}) as the steady-state hardware
 * capacity anchor (avoiding arrival-driven batch-size positive feedback on under-saturated fleets),
 * applies queue-depth backpressure dampening, and guards stability with EWMA smoothing, per-tick
 * step-change clamping, minimum probe weight floors, warmup median assignment, and idle freeze
 * during zero-traffic windows.
 */
public final class AutoWeightCalculator {
    private static final double MATERIAL_WEIGHT_DELTA = 1e-3;
    private static final String STATE_ACTIVE = "ACTIVE";
    private static final String STATE_WARMUP = "WARMUP";

    private final EmbeddingWeightConfig config;
    private final Map<String, WorkerAccumulator> accumulators = new HashMap<>();

    private long version = 0L;
    private EmbeddingWeightSnapshot lastSnapshot;

    public AutoWeightCalculator(EmbeddingWeightConfig config) {
        this.config = Objects.requireNonNull(config, "config");
    }

    public synchronized EmbeddingWeightSnapshot compute(
            String modelName, Collection<WorkerStatus> discoveredWorkers, long nowMs) {
        String safeModel = modelName == null ? "" : modelName;
        List<ActiveWorker> activeWorkers = new ArrayList<>();
        Set<String> seenKeys = new HashSet<>();

        if (discoveredWorkers != null) {
            for (WorkerStatus ws : discoveredWorkers) {
                if (ws == null || !ws.isActiveGeneration() || !ws.pollHealth().reportedAlive()) {
                    continue;
                }
                TopologySnapshot topo = ws.topologySnapshot();
                if (topo == null || topo.ip() == null || topo.ip().isBlank()) {
                    continue;
                }
                String targetAddress = resolveTargetAddress(topo);
                String httpAddress = topo.ip() + ":" + topo.port();
                String group = topo.group() == null ? "" : topo.group();
                seenKeys.add(targetAddress);

                WorkerAccumulator acc =
                        accumulators.compute(
                                targetAddress,
                                (k, prev) ->
                                        (prev == null || prev.generationId != ws.getGenerationId())
                                                ? new WorkerAccumulator(ws.getGenerationId())
                                                : prev);
                updateAccumulator(acc, ws.committedEngineObservation());
                activeWorkers.add(new ActiveWorker(targetAddress, httpAddress, group, acc));
            }
        }

        // Prune departed or unhealthy workers so restarted instances start fresh.
        accumulators.keySet().retainAll(seenKeys);
        activeWorkers.sort(Comparator.comparing(ActiveWorker::address));

        if (activeWorkers.isEmpty()) {
            return publishSnapshot(safeModel, nowMs, List.of());
        }

        // Pass 1: compute damped raw scores for warmed-up workers.
        List<Double> warmedScores = new ArrayList<>();
        Map<String, Double> rawScoreByAddr = new HashMap<>(activeWorkers.size());
        for (ActiveWorker aw : activeWorkers) {
            WorkerAccumulator acc = aw.accumulator;
            if (isWarmedUp(acc)) {
                double queueExcess = Math.max(0.0, acc.ewmaWaiting - config.getQueueThreshold());
                double penalty = 1.0 + config.getQueuePenaltyBeta() * queueExcess;
                double score = acc.ewmaThroughput / penalty;
                rawScoreByAddr.put(aw.address, score);
                warmedScores.add(score);
            }
        }

        double meanScore = 0.0;
        double warmupWeight = 1.0;
        if (!warmedScores.isEmpty()) {
            double sum = 0.0;
            for (double s : warmedScores) {
                sum += s;
            }
            meanScore = sum / warmedScores.size();
            List<Double> normalizedWarmed = new ArrayList<>(warmedScores.size());
            for (double s : warmedScores) {
                normalizedWarmed.add(clampBounds(s / meanScore));
            }
            warmupWeight = median(normalizedWarmed);
        }

        // Pass 2: assign normalized weights with floor/cap and per-tick rate clamping.
        List<EmbeddingWeightTarget> targets = new ArrayList<>(activeWorkers.size());
        for (ActiveWorker aw : activeWorkers) {
            WorkerAccumulator acc = aw.accumulator;
            boolean warmed = rawScoreByAddr.containsKey(aw.address);
            double desiredWeight =
                    warmed
                            ? clampBounds(rawScoreByAddr.get(aw.address) / meanScore)
                            : clampBounds(warmupWeight);

            double finalWeight;
            if (!acc.hasPublishedWeight) {
                finalWeight = desiredWeight;
                acc.hasPublishedWeight = true;
            } else {
                double maxDelta = Math.abs(acc.lastPublishedWeight) * config.getMaxStepChangeRatio();
                double lo = Math.max(config.getMinWeightRatio(), acc.lastPublishedWeight - maxDelta);
                double hi = Math.min(config.getMaxWeightRatio(), acc.lastPublishedWeight + maxDelta);
                finalWeight = clamp(desiredWeight, lo, hi);
            }
            finalWeight = roundWeight(finalWeight);
            acc.lastPublishedWeight = finalWeight;

            targets.add(
                    new EmbeddingWeightTarget(
                            aw.address,
                            aw.httpAddress,
                            aw.group,
                            finalWeight,
                            warmed ? STATE_ACTIVE : STATE_WARMUP,
                            new EmbeddingWeightTarget.Metrics(
                                    roundMetric(acc.ewmaExecMs),
                                    roundMetric(acc.ewmaThroughput),
                                    roundMetric(acc.ewmaWaiting),
                                    acc.observedSteps)));
        }

        return publishSnapshot(safeModel, nowMs, targets);
    }

    private void updateAccumulator(WorkerAccumulator acc, EngineObservation obs) {
        if (obs == null) {
            return;
        }
        double alpha = config.getEwmaAlpha();
        double waiting = Math.max(0L, obs.waitingQueryLen());
        if (!acc.waitingInitialized) {
            acc.ewmaWaiting = waiting;
            acc.waitingInitialized = true;
        } else {
            acc.ewmaWaiting = (1.0 - alpha) * acc.ewmaWaiting + alpha * waiting;
        }

        long iterateCount = obs.iterateCount();
        double stepLatencyMs = obs.stepLatencyMs();
        if (iterateCount > acc.lastIterateCount
                && Double.isFinite(stepLatencyMs)
                && stepLatencyMs > 0.0) {
            long stepDelta =
                    acc.lastIterateCount < 0L
                            ? iterateCount
                            : Math.max(1L, iterateCount - acc.lastIterateCount);
            double clampedMs = Math.max(stepLatencyMs, config.getMinStepLatencyMs());
            // Use pure per-step execution speed (1 / stepLatencyMs) rather than
            // batchRequests / stepLatencyMs to avoid arrival-driven batch-size positive feedback.
            double instantStepSpeed = 1.0 / clampedMs;
            if (!acc.throughputInitialized) {
                acc.ewmaExecMs = clampedMs;
                acc.ewmaThroughput = instantStepSpeed;
                acc.throughputInitialized = true;
            } else {
                acc.ewmaExecMs = (1.0 - alpha) * acc.ewmaExecMs + alpha * clampedMs;
                acc.ewmaThroughput =
                        (1.0 - alpha) * acc.ewmaThroughput + alpha * instantStepSpeed;
            }
            acc.observedSteps += stepDelta;
            acc.lastIterateCount = iterateCount;
        } else if (acc.lastIterateCount < 0L && iterateCount >= 0L) {
            acc.lastIterateCount = iterateCount;
        }
    }

    private boolean isWarmedUp(WorkerAccumulator acc) {
        return acc.throughputInitialized
                && acc.ewmaThroughput > 0.0
                && acc.observedSteps >= config.getWarmupSteps();
    }

    private String resolveTargetAddress(TopologySnapshot topo) {
        int offset = config.getTargetPortOffset();
        int targetPort = offset > 0 ? topo.port() + offset : topo.grpcPort();
        return topo.ip() + ":" + targetPort;
    }

    private EmbeddingWeightSnapshot publishSnapshot(
            String modelName, long nowMs, List<EmbeddingWeightTarget> targets) {
        if (lastSnapshot == null || hasMaterialChange(lastSnapshot.targets(), targets)) {
            version++;
        }
        lastSnapshot =
                new EmbeddingWeightSnapshot(
                        modelName, version, nowMs, config.getSnapshotTtlMs(), targets);
        return lastSnapshot;
    }

    private static boolean hasMaterialChange(
            List<EmbeddingWeightTarget> prev, List<EmbeddingWeightTarget> next) {
        if (prev.size() != next.size()) {
            return true;
        }
        for (int i = 0; i < prev.size(); i++) {
            EmbeddingWeightTarget a = prev.get(i);
            EmbeddingWeightTarget b = next.get(i);
            if (!Objects.equals(a.address(), b.address())
                    || !Objects.equals(a.group(), b.group())
                    || !Objects.equals(a.state(), b.state())
                    || Math.abs(a.weight() - b.weight()) > MATERIAL_WEIGHT_DELTA) {
                return true;
            }
        }
        return false;
    }

    private double clampBounds(double weight) {
        return clamp(weight, config.getMinWeightRatio(), config.getMaxWeightRatio());
    }

    private static double clamp(double value, double min, double max) {
        if (value < min) {
            return min;
        }
        return Math.min(value, max);
    }

    private static double median(List<Double> values) {
        List<Double> sorted = new ArrayList<>(values);
        sorted.sort(Double::compareTo);
        int n = sorted.size();
        if (n % 2 == 1) {
            return sorted.get(n / 2);
        }
        return 0.5 * (sorted.get(n / 2 - 1) + sorted.get(n / 2));
    }

    private static double roundWeight(double value) {
        return Math.rint(value * 10_000.0) / 10_000.0;
    }

    private static double roundMetric(double value) {
        return Math.rint(value * 1_000.0) / 1_000.0;
    }

    private record ActiveWorker(
            String address, String httpAddress, String group, WorkerAccumulator accumulator) {}

    private static final class WorkerAccumulator {
        final long generationId;
        long lastIterateCount = -1L;
        long observedSteps = 0L;
        boolean throughputInitialized;
        boolean waitingInitialized;
        boolean hasPublishedWeight;
        double ewmaExecMs;
        double ewmaThroughput;
        double ewmaWaiting;
        double lastPublishedWeight = 1.0;

        WorkerAccumulator(long generationId) {
            this.generationId = generationId;
        }
    }
}
