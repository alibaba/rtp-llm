package org.flexlb.sync.weight;

import org.flexlb.config.EmbeddingWeightConfig;
import org.flexlb.dao.embedding.EmbeddingWeightSnapshot;
import org.flexlb.dao.embedding.EmbeddingWeightTarget;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.master.WorkerStatus.EngineObservation;
import org.flexlb.dao.master.WorkerStatus.StepMetrics;
import org.flexlb.dao.route.RoleType;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AutoWeightCalculatorTest {

    @Test
    void convergesToInversePureExecutionLatencyAcrossHeterogeneousGpus() {
        EmbeddingWeightConfig cfg = new EmbeddingWeightConfig();
        cfg.setWarmupSteps(5L);
        cfg.setEwmaAlpha(0.3);
        cfg.setMaxStepChangeRatio(0.5);
        AutoWeightCalculator calculator = new AutoWeightCalculator(cfg);

        WorkerStatus mi308x = discoveredWorker("na175_MI308X", "10.0.0.1", 29430);
        WorkerStatus zw810e = discoveredWorker("na175_ZW810E", "10.0.0.2", 29430);
        WorkerStatus zw610 = discoveredWorker("na175_ZW610", "10.0.0.3", 29430);

        EmbeddingWeightSnapshot snapshot = null;
        for (int step = 1; step <= 25; step++) {
            commitStep(mi308x, 3.57, step, 1L, 0L);
            commitStep(zw810e, 6.26, step, 1L, 0L);
            commitStep(zw610, 7.90, step, 1L, 0L);
            snapshot =
                    calculator.compute(
                            "mainse_sku_relevance_llm_v2",
                            List.of(mi308x, zw810e, zw610),
                            1_000L * step);
        }

        Map<String, EmbeddingWeightTarget> byAddr = indexByAddress(snapshot);
        assertEquals(3, byAddr.size());
        assertTrue(byAddr.containsKey("10.0.0.1:29437"));
        assertTrue(byAddr.containsKey("10.0.0.2:29437"));
        assertTrue(byAddr.containsKey("10.0.0.3:29437"));

        double wMi = byAddr.get("10.0.0.1:29437").weight();
        double w810 = byAddr.get("10.0.0.2:29437").weight();
        double w610 = byAddr.get("10.0.0.3:29437").weight();

        // Expected ratios: MI308X/ZW610 ≈ 7.90/3.57 ≈ 2.213, ZW810E/ZW610 ≈ 7.90/6.26 ≈ 1.262
        assertEquals(7.90 / 3.57, wMi / w610, 0.05);
        assertEquals(7.90 / 6.26, w810 / w610, 0.05);
        assertEquals("ACTIVE", byAddr.get("10.0.0.1:29437").state());
    }

    @Test
    void doesNotCreateBatchSizePositiveFeedbackOnHomogeneousGpus() {
        EmbeddingWeightConfig cfg = new EmbeddingWeightConfig();
        cfg.setWarmupSteps(5L);
        cfg.setEwmaAlpha(0.3);
        cfg.setMaxStepChangeRatio(0.25);
        AutoWeightCalculator calculator = new AutoWeightCalculator(cfg);

        WorkerStatus busyCard = discoveredWorker("ea119_MI308X", "10.0.0.1", 28930);
        WorkerStatus idleCard = discoveredWorker("ea119_MI308X", "10.0.0.2", 28930);

        // Simulate higher arrival batch (3 vs 1) with equal step latency (20ms) and mild queue
        // buildup (1.2 vs 0) on busyCard: weight must shift AWAY from busyCard, never toward it.
        EmbeddingWeightSnapshot underSkew = null;
        for (int step = 1; step <= 25; step++) {
            commitStep(busyCard, 20.0, step, 3L, 1L);
            commitStep(idleCard, 20.0, step, 1L, 0L);
            underSkew =
                    calculator.compute(
                            "engine_service", List.of(busyCard, idleCard), step * 1_000L);
        }
        Map<String, EmbeddingWeightTarget> skewed = indexByAddress(underSkew);
        double wBusy = skewed.get("10.0.0.1:28937").weight();
        double wIdle = skewed.get("10.0.0.2:28937").weight();
        assertTrue(
                wBusy < wIdle,
                "busy card with larger batch and waiting queue must receive lower weight than idle"
                        + " peer, got busy="
                        + wBusy
                        + ", idle="
                        + wIdle);

        // Even with 0 waiting on both cards and different batch sizes (3 vs 1), identical step
        // latency must converge to 1.0 : 1.0 instead of 3 : 1.
        EmbeddingWeightSnapshot balanced = null;
        for (int step = 26; step <= 60; step++) {
            commitStep(busyCard, 20.0, step, 3L, 0L);
            commitStep(idleCard, 20.0, step, 1L, 0L);
            balanced =
                    calculator.compute(
                            "engine_service", List.of(busyCard, idleCard), step * 1_000L);
        }
        Map<String, EmbeddingWeightTarget> converged = indexByAddress(balanced);
        assertEquals(1.0, converged.get("10.0.0.1:28937").weight(), 0.02);
        assertEquals(1.0, converged.get("10.0.0.2:28937").weight(), 0.02);
    }

    @Test
    void dampensThrottledCardWithQueueBackpressureAndRecoversWithFloor() {
        EmbeddingWeightConfig cfg = new EmbeddingWeightConfig();
        cfg.setWarmupSteps(3L);
        cfg.setEwmaAlpha(0.4);
        cfg.setQueuePenaltyBeta(0.5);
        cfg.setQueueThreshold(1.0);
        cfg.setMaxStepChangeRatio(0.25);
        cfg.setMinWeightRatio(0.10);
        AutoWeightCalculator calculator = new AutoWeightCalculator(cfg);

        WorkerStatus fast = discoveredWorker("g1", "10.0.0.1", 29430);
        WorkerStatus slow = discoveredWorker("g1", "10.0.0.2", 29430);

        EmbeddingWeightSnapshot steady = null;
        for (int step = 1; step <= 10; step++) {
            commitStep(fast, 5.0, step, 1L, 0L);
            commitStep(slow, 5.0, step, 1L, 0L);
            steady = calculator.compute("m", List.of(fast, slow), step * 1_000L);
        }
        assertEquals(1.0, indexByAddress(steady).get("10.0.0.2:29437").weight(), 0.02);

        // Inject thermal throttling (3x slower + queue buildup = 12) on slow card.
        EmbeddingWeightSnapshot degraded = null;
        for (int step = 11; step <= 25; step++) {
            commitStep(fast, 5.0, step, 1L, 0L);
            commitStep(slow, 15.0, step, 1L, 12L);
            degraded = calculator.compute("m", List.of(fast, slow), step * 1_000L);
        }
        double degradedWeight = indexByAddress(degraded).get("10.0.0.2:29437").weight();
        assertTrue(degradedWeight < 0.35, "throttled card should be strongly demoted");
        assertTrue(
                degradedWeight >= cfg.getMinWeightRatio(),
                "throttled card must retain floor probe weight for recovery");

        // Recover back to 5.0ms and 0 queue.
        EmbeddingWeightSnapshot recovered = null;
        for (int step = 26; step <= 50; step++) {
            commitStep(fast, 5.0, step, 1L, 0L);
            commitStep(slow, 5.0, step, 1L, 0L);
            recovered = calculator.compute("m", List.of(fast, slow), step * 1_000L);
        }
        assertEquals(1.0, indexByAddress(recovered).get("10.0.0.2:29437").weight(), 0.05);
    }

    @Test
    void coldStartUsesWarmupMedianIdleFreezesAndVersionStaysStable() {
        EmbeddingWeightConfig cfg = new EmbeddingWeightConfig();
        cfg.setWarmupSteps(10L);
        cfg.setMaxStepChangeRatio(0.15);
        AutoWeightCalculator calculator = new AutoWeightCalculator(cfg);

        WorkerStatus w1 = discoveredWorker("g1", "10.0.0.1", 29430);
        WorkerStatus w2 = discoveredWorker("g1", "10.0.0.2", 29430);
        for (int step = 1; step <= 15; step++) {
            commitStep(w1, 4.0, step, 1L, 0L);
            commitStep(w2, 8.0, step, 1L, 0L);
            calculator.compute("m", List.of(w1, w2), step * 1_000L);
        }

        // Idle ticks without iterateCount progress must not drift weights or bump version.
        EmbeddingWeightSnapshot beforeIdle =
                calculator.compute("m", List.of(w1, w2), 20_000L);
        EmbeddingWeightSnapshot afterIdle =
                calculator.compute("m", List.of(w1, w2), 21_000L);
        assertEquals(beforeIdle.version(), afterIdle.version());
        assertEquals(
                indexByAddress(beforeIdle).get("10.0.0.1:29437").weight(),
                indexByAddress(afterIdle).get("10.0.0.1:29437").weight(),
                1e-9);

        // Add brand-new node with 0 steps: must start in WARMUP at median weight.
        WorkerStatus cold = discoveredWorker("g2", "10.0.0.3", 29430);
        commitStep(cold, 0.0, 0L, 0L, 0L);
        EmbeddingWeightSnapshot withCold =
                calculator.compute("m", List.of(w1, w2, cold), 22_000L);
        EmbeddingWeightTarget coldTarget = indexByAddress(withCold).get("10.0.0.3:29437");
        assertEquals("WARMUP", coldTarget.state());
        assertEquals(1.0, coldTarget.weight(), 0.05);
        assertTrue(withCold.version() > afterIdle.version());
    }

    private static WorkerStatus discoveredWorker(String group, String ip, int httpPort) {
        return WorkerStatus.createDiscovered(
                RoleType.PDFUSION, group, ip, httpPort, httpPort + 1, "site-a");
    }

    private static void commitStep(
            WorkerStatus ws, double stepLatencyMs, long iterateCount, long batchReq, long waiting) {
        StepMetrics stepMetrics =
                iterateCount > 0L
                        ? new StepMetrics(iterateCount, iterateCount * 100L, 128L * batchReq, batchReq, 128L * batchReq, 0L, 0.0)
                        : null;
        EngineObservation obs =
                new EngineObservation(
                        RoleType.PDFUSION,
                        0L,
                        0L,
                        0L,
                        Map.of(),
                        stepLatencyMs,
                        iterateCount,
                        1L,
                        1L,
                        0L,
                        0L,
                        0,
                        0,
                        null,
                        512L,
                        4096L,
                        batchReq,
                        waiting,
                        stepMetrics);
        WorkerStatus.StatusObservation statusObs =
                ws.bindStatusObservation(obs, true, iterateCount + 1L, 0L, Map.of());
        ws.lock.lock();
        try {
            ws.recordSuccessfulPoll(true);
            WorkerStatus.PreparedStatus prepared = ws.prepareNewStatus(statusObs);
            ws.publishPreparedStatus(prepared);
        } finally {
            ws.lock.unlock();
        }
    }

    private static Map<String, EmbeddingWeightTarget> indexByAddress(
            EmbeddingWeightSnapshot snapshot) {
        return snapshot.targets().stream()
                .collect(Collectors.toMap(EmbeddingWeightTarget::address, Function.identity()));
    }
}
