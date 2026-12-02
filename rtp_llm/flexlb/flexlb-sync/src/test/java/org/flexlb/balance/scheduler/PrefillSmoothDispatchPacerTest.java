package org.flexlb.balance.scheduler;

import org.flexlb.balance.endpoint.PrefillState.DirectPrefillDispatchSnapshot;
import org.flexlb.balance.scheduler.PrefillSmoothDispatchPacer.Decision;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PrefillSmoothDispatchPacerTest {

    private static final long BATCH_TOKENS = 1_048_576L;
    private static final int WAITING_CAP = 64;
    private static final long POLL_MS = 50L;

    @Test
    void pausesAtOneBatchInclusiveWatermarkAndAllowsBelowIt() {
        var atCap = new DirectPrefillDispatchSnapshot(
                BATCH_TOKENS, 4, 2_000_000L, 10, 1_000L, 2, null, 0L, 0L, 0L, 0L, 0L);
        Decision decision = PrefillSmoothDispatchPacer.evaluate(
                atCap, BATCH_TOKENS, WAITING_CAP, 2_000L, POLL_MS, 1_500L);
        assertTrue(decision.waitForStateChange());

        var justBelowNoExcess = new DirectPrefillDispatchSnapshot(
                BATCH_TOKENS - 1, 3, 1L, 1, 1_000L, 2, null, 0L, 0L, 0L, 0L, 0L);
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                justBelowNoExcess, BATCH_TOKENS, WAITING_CAP, 2_000L, POLL_MS, 1_000L).ready());
    }

    @Test
    void neverDelaysWhenNoExcessBacklogBeyondNextBatch() {
        var snapshot = new DirectPrefillDispatchSnapshot(
                400_000L, 2, 500_000L, 2, 1_000L, 2, null, 0L, 0L, 0L, 0L, 0L);
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                snapshot, BATCH_TOKENS, WAITING_CAP, 2_000L, POLL_MS, 1_000L).ready());
    }

    @Test
    void enforcesSafetyFloorThenPacesLinearlyToLeadBuffer() {
        // Below 25% safety floor dispatches immediately even under saturation.
        var belowFloor = new DirectPrefillDispatchSnapshot(
                200_000L, 2, 3_000_000L, 20, 1_000L, 2, null, 0L, 0L, 0L, 0L, 0L);
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                belowFloor, BATCH_TOKENS, WAITING_CAP, 2_000L, POLL_MS, 1_000L).ready());

        // Above 25% right after batch start waits for the pacing ramp.
        var aboveFloor = new DirectPrefillDispatchSnapshot(
                400_000L, 4, 3_000_000L, 20, 1_000L, 2, null, 0L, 0L, 0L, 0L, 0L);
        Decision waitDecision = PrefillSmoothDispatchPacer.evaluate(
                aboveFloor, BATCH_TOKENS, WAITING_CAP, 2_000L, POLL_MS, 1_000L);
        assertFalse(waitDecision.ready());
        assertTrue(waitDecision.waitMs() > 0L);

        // Inside 20% lead buffer (400ms before predicted end): ready immediately.
        var nearFinish = new DirectPrefillDispatchSnapshot(
                950_000L, 8, 3_000_000L, 20, 1_000L, 2, null, 0L, 0L, 0L, 0L, 0L);
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                nearFinish, BATCH_TOKENS, WAITING_CAP, 2_000L, POLL_MS, 2_550L).ready());
    }

    @Test
    void deficitAnchoredCountCapSpreadsRefillAcrossWholeWindowInsteadOfEndBurst() {
        // Worker has max_batch_tokens_size == 0, waitingMax == 64; popped 10 reqs -> startPendingCount = 54.
        // At t=0 after batch start, pending=54 -> allowed=54/64 -> ready for #55.
        var atStart = new DirectPrefillDispatchSnapshot(
                540_000L, 54, 500_000L, 40, 1_000L, 10, null, 540_000L, 54L, 0L, 0L, 0L);
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                atStart, 0L, WAITING_CAP, 2_000L, POLL_MS, 1_000L).ready());

        // After dispatching #55 (pending=55), deficit-anchored ramp waits ~1/10 of paceWindow (~155ms),
        // rather than stalling for 84% of the forward.
        var afterOne = new DirectPrefillDispatchSnapshot(
                550_000L, 55, 490_000L, 39, 1_000L, 10, null, 540_000L, 54L, 0L, 0L, 0L);
        Decision anchored = PrefillSmoothDispatchPacer.evaluate(
                afterOne, 0L, WAITING_CAP, 2_000L, POLL_MS, 1_000L);
        assertFalse(anchored.ready());
        assertTrue(anchored.waitMs() <= 200L, "deficit-anchored should pace 1 req per ~155ms, got " + anchored.waitMs());
    }

    @Test
    void calibratesMismatchedAndBrokenOneMsPredictorFromObservedBatches() {
        // Over-prediction corrects faster (alpha_down = 0.50).
        double ratioDown = PrefillSmoothDispatchPacer.updateDurationCalibration(1.0, 2_000L, 1_000L);
        assertEquals(0.75, ratioDown, 1e-6);

        // Under-prediction adapts gently (alpha_up = 0.25).
        double ratioUp = PrefillSmoothDispatchPacer.updateDurationCalibration(1.0, 1_000L, 2_000L);
        assertEquals(1.25, ratioUp, 1e-6);

        // Broken 1ms predictor (e.g. sum(computeTokens)/20000000) falls back to observed ms/token.
        double msPerTok = PrefillSmoothDispatchPacer.updateMsPerComputeToken(0.0, 1_000_000L, 2_000L);
        assertEquals(0.002, msPerTok, 1e-9);
        long est = PrefillSmoothDispatchPacer.calibrateDurationMs(
                1L, 750_000L, 1.0, 2_000L, msPerTok);
        assertEquals(1_500L, est);
    }

    @Test
    void highCacheHitComputeTokensDoNotStarveSmallBatchTokenBudget() {
        // Mirrors GLM-5.1: 128K max_batch_tokens_size, 91% cache hit -> 5 reqs * 5.4K = 27K compute tokens
        // (even though full input length would be 5 * 60K = 300K >> 131K!). Below 25% safety floor (32.7K),
        // pacer dispatches immediately to keep KVCM async loading and GPU fed.
        long budget128k = 131_072L;
        var highHit = new DirectPrefillDispatchSnapshot(
                27_000L, 5, 500_000L, 80, 1_000L, 8, null, 0L, 0L, 0L, 0L, 0L);
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                highHit, budget128k, WAITING_CAP, 600L, POLL_MS, 1_000L).ready());
    }
}
