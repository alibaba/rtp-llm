package org.flexlb.balance.endpoint;

import org.flexlb.balance.prediction.FormulaPredictor;
import org.flexlb.balance.prediction.PrefillTimePredictor;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.enums.TaskPhase;
import org.junit.jupiter.api.Test;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

import static java.util.concurrent.TimeUnit.MILLISECONDS;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PrefillReleaseForecastTest {
    private final AtomicLong clock = new AtomicLong();
    private final PrefillReleaseForecast forecast = new PrefillReleaseForecast(clock::get);

    @Test
    void forecastsFromRunningUncachedWorkAndLocalObservationInterval() {
        var predictor = new FormulaPredictor("sum(computeTokens) / 100");
        var running = prefill(
                task(10, 0, TaskPhase.RUNNING, 1_000, 450),
                task(20, 4, TaskPhase.RUNNING, 2_000, 700),
                task(30, 0, TaskPhase.RECEIVED, 100_000, 0),
                task(40, 1, TaskPhase.KV_ALLOCATED, 100_000, 0));

        assertEquals(-1L, observe(prefill(), 0, 1, predictor, true));
        // The second sample is at 21.5ms. The 20ms lookback window puts
        // entry at 11.5ms. The running members have 18.5ms of predicted work.
        assertEquals(MILLISECONDS.toNanos(7L), observe(running, 20, 23, predictor, true));
        assertTrue(forecast.isCurrent(running));
    }

    @Test
    void remembersFirstAppearanceBeforeRouteCapacityIsBlocked() {
        var predictor = new FormulaPredictor("32");
        var member = task(1, 0, TaskPhase.RUNNING, 1_000, 500);
        assertEquals(-1L, observe(prefill(member), 2, 4, predictor, false));
        var blocked = prefill(member);
        assertEquals(MILLISECONDS.toNanos(13L), observe(blocked, 20, 22, predictor, true));
        assertTrue(forecast.isCurrent(blocked));
    }

    @Test
    void newerAcceptedSnapshotInvalidatesTimerAndCancellationDoesNotRearmForward() {
        var predictor = new FormulaPredictor("12");
        var first = task(1, 10, TaskPhase.RUNNING, 2_000, 0);
        var second = task(2, 0, TaskPhase.RUNNING, 3_000, 0);
        var original = prefill(first, second);

        assertEquals(MILLISECONDS.toNanos(11L), observe(original, 0, 2, predictor, true));
        assertTrue(forecast.isCurrent(original));
        var survivor = prefill(first);
        assertEquals(-1L, observe(survivor, 6, 8, predictor, true));
        assertFalse(forecast.isCurrent(original));
        assertFalse(forecast.isCurrent(survivor));

        var next = prefill(task(1, 11, TaskPhase.RUNNING, 2_000, 0));
        assertEquals(MILLISECONDS.toNanos(5L), observe(next, 18, 20, predictor, true));
        assertTrue(forecast.isCurrent(next));
        assertEquals(-1L, observe(prefill(), 21, 22, predictor, true));
        assertFalse(forecast.isCurrent(next));
    }

    @Test
    void onlyProbesBeforeRegularPollAndSkipsMissingOrInvalidForecasts() {
        var member = task(1, 0, TaskPhase.RUNNING, 100, 200);
        assertEquals(-1L, observe(status(RoleType.PREFILL, 2, member), 0, 2,
                new FormulaPredictor("10"), true));
        assertEquals(-1L, observe(status(RoleType.DECODE, 1, member), 20, 22,
                new FormulaPredictor("10"), true));
        var running = prefill(member);
        assertEquals(-1L, observe(running, 40, 42, new FormulaPredictor("29"), true),
                "predicted release is on the next regular poll");
        assertEquals(-1L, observe(running, 60, 62, new FormulaPredictor("-1"), true));
        assertEquals(-1L, observe(running, 80, 82, new FormulaPredictor("0"), true));
        assertEquals(-1L, observe(running, 100, 121, new FormulaPredictor("90"), true),
                "a delayed status has already exhausted the regular poll window");
        assertFalse(forecast.isCurrent(running));
    }

    private long observe(WorkerStatus.EngineObservation observation, long rpcStartedMs,
                         long receivedMs, PrefillTimePredictor predictor, boolean blocked) {
        clock.set(MILLISECONDS.toNanos(receivedMs));
        return forecast.nextProbeDelayNanos(observation, MILLISECONDS.toNanos(rpcStartedMs),
                MILLISECONDS.toNanos(20L), predictor, blocked);
    }

    private static WorkerStatus.EngineObservation prefill(WorkerStatus.TaskObservation... tasks) {
        return status(RoleType.PREFILL, 1L, tasks);
    }

    private static WorkerStatus.EngineObservation status(RoleType role, long dpSize,
                                                         WorkerStatus.TaskObservation... tasks) {
        Map<String, WorkerStatus.TaskObservation> byId = new HashMap<>();
        for (var task : tasks) {
            byId.put(Long.toString(task.requestId()), task);
        }
        return new WorkerStatus.EngineObservation(role, 0L, 0L, 0L, byId,
                0.0, 0L, dpSize, 1L, 0L, 100_000L, 100_000L, 0L, 0L);
    }

    private static WorkerStatus.TaskObservation task(long id, long iterations,
                                                     TaskPhase phase, long input, long reuse) {
        return new WorkerStatus.TaskObservation(id, reuse, 0L, input, 0L, iterations,
                -1L, 0L, 0L, null, 0L, phase, -1L, null);
    }
}
