package org.flexlb.balance.scheduler;

import org.flexlb.balance.endpoint.PrefillState.DirectPrefillDispatchSnapshot;
import org.flexlb.balance.prediction.PrefillBatchFeatures;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PrefillSmoothDispatchPacerTest {

    private static final PrefillBatchFeatures SAMPLE_RUNNING =
            new PrefillBatchFeatures(List.of(new PrefillBatchFeatures.Item(1_000_000L, 0L)));

    @Test
    void inclusiveCrossingAllowsFourthRequestAndPausesOnceBudgetReached() {
        // 3 x 295k = 885k < 1_048_576: idle worker admits the 4th (crossing) request immediately.
        var belowBudget = new DirectPrefillDispatchSnapshot(885_000L, 3L, 295_000L, 1L, 0L, 0, null);
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                belowBudget, 1_048_576L, 64, 0L, 50L, 1_000L).ready());

        // 4 x 295k = 1_180k >= 1_048_576: pauses until state change (RUNNING or completion).
        var atOrAboveBudget = new DirectPrefillDispatchSnapshot(1_180_000L, 4L, 295_000L, 1L, 0L, 0, null);
        var decision = PrefillSmoothDispatchPacer.evaluate(
                atOrAboveBudget, 1_048_576L, 64, 0L, 50L, 1_000L);
        assertFalse(decision.ready());
        assertTrue(decision.waitForStateChange());
    }

    @Test
    void noExcessBacklogDispatchesImmediatelyEvenDuringLongForward() {
        // pending(400k) + masterQueued(500k) = 900k <= 1_048_576 -> all belong to the very next batch.
        var noExcess = new DirectPrefillDispatchSnapshot(400_000L, 4L, 500_000L, 5L, 1_000L, 4, SAMPLE_RUNNING);
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                noExcess, 1_048_576L, 64, 2_000L, 50L, 1_000L).ready());
    }

    @Test
    void shortForwardOpensImmediatelyWithoutDelay() {
        // Predicted 136ms with 50ms poll -> lead=100ms, paceWindow = 136 - 50 - 100 <= 0 -> ready immediately.
        var snap = new DirectPrefillDispatchSnapshot(400_000L, 2L, 1_500_000L, 5L, 1_000L, 1, SAMPLE_RUNNING);
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                snap, 1_048_576L, 64, 136L, 50L, 1_020L).ready());
    }

    @Test
    void saturatedLongForwardMaintainsSafetyFloorThenPacesAndFinishesBeforeLeadBuffer() {
        // predicted=2000ms, poll=50ms -> lead=500ms, paceWindow=1450ms, safetyFloor=0.35 (~367k tokens).
        // Pending 295k (28.1% <= 35% floor) is admitted immediately even at t=firstSeen (1000ms).
        var belowFloor = new DirectPrefillDispatchSnapshot(295_000L, 1L, 1_500_000L, 5L, 1_000L, 4, SAMPLE_RUNNING);
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                belowFloor, 1_048_576L, 64, 2_000L, 50L, 1_000L).ready());

        // Pending 590k (56.3% > 35% floor): waits for ramp to advance from 0.35 -> 0.563 (~474ms).
        var aboveFloor = new DirectPrefillDispatchSnapshot(590_000L, 2L, 1_500_000L, 5L, 1_000L, 4, SAMPLE_RUNNING);
        var waitThird = PrefillSmoothDispatchPacer.evaluate(
                aboveFloor, 1_048_576L, 64, 2_000L, 50L, 1_000L);
        assertFalse(waitThird.ready());
        assertFalse(waitThird.waitForStateChange());
        assertTrue(waitThird.waitMs() >= 450L && waitThird.waitMs() <= 500L,
                "expected ~474ms pacing wait, got " + waitThird.waitMs());

        // Once elapsed reaches 480ms (t=1480), 3rd request is ready.
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                aboveFloor, 1_048_576L, 64, 2_000L, 50L, 1_480L).ready());

        // Inside the pre-completion lead buffer (t=2460 -> conservativeRemaining=490ms <= 500ms):
        // full 1-batch cushion opens immediately so 4th request lands well before forward completion.
        var afterThird = new DirectPrefillDispatchSnapshot(885_000L, 3L, 1_500_000L, 5L, 1_000L, 4, SAMPLE_RUNNING);
        assertTrue(PrefillSmoothDispatchPacer.evaluate(
                afterThird, 1_048_576L, 64, 2_000L, 50L, 2_460L).ready());
    }

    @Test
    void countCapAlsoStopsAtHardWaitingLimit() {
        var fullCount = new DirectPrefillDispatchSnapshot(200_000L, 64L, 200_000L, 10L, 1_000L, 32, SAMPLE_RUNNING);
        var decision = PrefillSmoothDispatchPacer.evaluate(
                fullCount, 1_048_576L, 64, 2_000L, 50L, 2_900L);
        assertEquals(PrefillSmoothDispatchPacer.Decision.WAIT_STATE, decision);
    }
}
