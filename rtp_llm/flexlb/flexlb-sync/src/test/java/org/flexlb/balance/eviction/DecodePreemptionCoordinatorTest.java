package org.flexlb.balance.eviction;

import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.DecodeEndpoint.DecodeRequestView;
import org.flexlb.balance.preemption.CancelTarget;
import org.flexlb.balance.preemption.VictimTerminal;
import org.flexlb.balance.scheduler.PreemptionRegistration;
import org.flexlb.balance.scheduler.RequestRegistry;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.enums.DecodeTaskPhase;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.List;
import java.util.Optional;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class DecodePreemptionCoordinatorTest {

    @Test
    void commitsOnlyAfterEveryExactVictimIsTerminal() throws Exception {
        Fixture fixture = fixture();
        RequestRegistry requests = fixture.requests();
        DecodeEndpoint endpoint = fixture.endpoint();

        CompletableFuture<VictimTerminal> firstTerminal = new CompletableFuture<>();
        CompletableFuture<VictimTerminal> secondTerminal = new CompletableFuture<>();
        PreemptionRegistration first = claim(11L, firstTerminal);
        PreemptionRegistration second = claim(12L, secondTerminal);
        when(requests.tryClaim(org.mockito.ArgumentMatchers.anyString(), anyLong(), anyLong(), any()))
                .thenAnswer(invocation -> Optional.of(
                        "11".equals(invocation.getArgument(0)) ? first : second));

        EngineCancelChannel cancelChannel = mock(EngineCancelChannel.class);
        when(cancelChannel.cancel(any(), org.mockito.ArgumentMatchers.anyString(), anyLong())).thenReturn(
                CompletableFuture.completedFuture(
                        EngineCancelChannel.CancelAck.ACCEPTED));
        DecodePreemptionCoordinator coordinator =
                new DecodePreemptionCoordinator(cancelChannel, requests);
        CompletableFuture<DecodePreemptionCoordinator.PreemptionResult> result =
                coordinator.preempt(new DecodePreemptionCoordinator.PreemptionCommand(
                        endpoint, "20", 64L, 64L, 70,
                        new DecodeEndpoint.AdmissionCapacity(2L, 100L),
                        List.of(victim(11L, 101L), victim(12L, 102L)),
                        1_000L, 1_000L, () -> true, "test"));

        assertFalse(result.isDone());
        firstTerminal.complete(new VictimTerminal("11"));
        assertFalse(result.isDone(), "one terminal cannot release two victims");
        secondTerminal.complete(new VictimTerminal("12"));

        assertTrue(result.get(1, TimeUnit.SECONDS).committed());
        verify(cancelChannel).cancel(eq(new CancelTarget("10.0.0.1", 9090)), eq("11"), anyLong());
        verify(cancelChannel).cancel(eq(new CancelTarget("10.0.0.1", 9090)), eq("12"), anyLong());
        verify(endpoint).finishPreemption(1L, DecodeEndpoint.PreemptionDecision.COMMIT);
        verify(endpoint, never()).finishPreemption(anyLong(), eq(DecodeEndpoint.PreemptionDecision.ABORT));
    }

    @ParameterizedTest
    @EnumSource(value = EngineCancelChannel.CancelAck.class, names = {"ACCEPTED", "FAILED"})
    void timeoutBeginsAfterAckAndLateTerminalCannotReopenIncoming(
            EngineCancelChannel.CancelAck acknowledgement) throws Exception {
        Fixture fixture = fixture();
        CompletableFuture<VictimTerminal> terminal = new CompletableFuture<>();
        PreemptionRegistration victimClaim = claim(11L, terminal);
        when(fixture.requests().tryClaim(org.mockito.ArgumentMatchers.anyString(), anyLong(), anyLong(), any()))
                .thenReturn(Optional.of(victimClaim));
        EngineCancelChannel channel = mock(EngineCancelChannel.class);
        CompletableFuture<EngineCancelChannel.CancelAck> ack = new CompletableFuture<>();
        when(channel.cancel(any(), org.mockito.ArgumentMatchers.anyString(), anyLong())).thenReturn(ack);
        DecodePreemptionCoordinator coordinator =
                new DecodePreemptionCoordinator(channel, fixture.requests());
        CompletableFuture<DecodePreemptionCoordinator.PreemptionResult> outcome =
                coordinator.preempt(new DecodePreemptionCoordinator.PreemptionCommand(
                        fixture.endpoint(), "20", 64L, 64L, 70,
                        new DecodeEndpoint.AdmissionCapacity(1L, 100L),
                        List.of(victim(11L, 101L)),
                        50L, 20L, () -> true, "test"));

        // Transport owns the ACK deadline. The terminal-wait budget starts
        // only when that phase resolves, even if the transport outcome is unknown.
        assertThrows(TimeoutException.class, () -> outcome.get(60L, TimeUnit.MILLISECONDS));
        ack.complete(acknowledgement);
        var timedOut = outcome.get(1L, TimeUnit.SECONDS);
        assertFalse(timedOut.committed());
        assertTrue(timedOut.controlFailure());
        assertEquals("cancel_terminal_unknown", timedOut.detail());
        verify(fixture.endpoint()).finishPreemption(1L, DecodeEndpoint.PreemptionDecision.ABORT);
        verify(victimClaim, never()).release();
        assertFalse(terminal.isDone(), "timing out admission must retain the victim terminal observation");

        terminal.complete(new VictimTerminal("11"));
        assertSame(timedOut, outcome.join());
        verify(fixture.endpoint(), never()).finishPreemption(anyLong(), eq(DecodeEndpoint.PreemptionDecision.COMMIT));
    }

    @ParameterizedTest
    @ValueSource(longs = {0L, 102L})
    void dispatchRetriesWhenVictimFinishesOrRequestIdIsReusedBeforeCancel(long replacementToken) {
        Fixture fixture = fixture();
        when(fixture.requests().findCancelTarget("11", 101L)).thenReturn(Optional.empty());
        if (replacementToken != 0L) {
            when(fixture.endpoint().reservationHandle("11")).thenReturn(
                    new DecodeEndpoint.ReservationHandle(9L, "11", replacementToken));
        }
        EngineCancelChannel channel = mock(EngineCancelChannel.class);
        var result = new DecodePreemptionCoordinator(channel, fixture.requests())
                .preemptForDispatch(singleVictim(fixture)).join();

        assertFalse(result.committed());
        assertFalse(result.controlFailure());
        verify(channel, never()).cancel(any(), org.mockito.ArgumentMatchers.anyString(), anyLong());
        verify(fixture.requests(), never()).tryClaim(org.mockito.ArgumentMatchers.anyString(), anyLong(), anyLong(), any());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void missingControlTargetFailsDispatchWhenTheExactVictimStillExists(boolean engineConfirmed) {
        Fixture fixture = fixture();
        var reservation = new DecodeEndpoint.ReservationHandle(9L, "11", 101L);
        when(fixture.requests().findCancelTarget("11", 101L)).thenReturn(Optional.empty());
        if (engineConfirmed) {
            when(fixture.endpoint().isAcceptedByEngine(reservation)).thenReturn(true);
        } else {
            when(fixture.endpoint().reservationHandle("11")).thenReturn(reservation);
        }
        EngineCancelChannel channel = mock(EngineCancelChannel.class);
        var result = new DecodePreemptionCoordinator(channel, fixture.requests())
                .preemptForDispatch(singleVictim(fixture)).join();

        assertTrue(result.controlFailure());
        assertEquals("cancel_owner_missing:11", result.detail());
        verify(channel, never()).cancel(any(), org.mockito.ArgumentMatchers.anyString(), anyLong());
    }

    @Test
    void dispatchReleasesVictimClaimAndRetriesIfGenerationRetiresBeforeCancel() {
        Fixture fixture = fixture();
        PreemptionRegistration victimClaim = claim(11L, new CompletableFuture<>());
        when(fixture.requests().tryClaim(org.mockito.ArgumentMatchers.anyString(), anyLong(), anyLong(), any())).thenReturn(Optional.of(victimClaim));
        when(fixture.endpoint().beginPreemption(anyLong(), anyList(), org.mockito.ArgumentMatchers.anyString(), anyLong(), anyLong(),
                anyInt(), any())).thenReturn(DecodeEndpoint.PreemptionBeginResult.ENDPOINT_RETIRED);
        EngineCancelChannel channel = mock(EngineCancelChannel.class);
        var result = new DecodePreemptionCoordinator(channel, fixture.requests())
                .preemptForDispatch(singleVictim(fixture)).join();

        assertFalse(result.committed());
        assertFalse(result.controlFailure());
        verify(victimClaim).release();
        verify(channel, never()).cancel(any(), org.mockito.ArgumentMatchers.anyString(), anyLong());
    }

    private static DecodePreemptionCoordinator.PreemptionCommand singleVictim(Fixture fixture) {
        return new DecodePreemptionCoordinator.PreemptionCommand(
                fixture.endpoint(), "20", 64L, 64L, 70, new DecodeEndpoint.AdmissionCapacity(1L, 100L),
                List.of(victim(11L, 101L)), 1_000L, 1_000L, () -> true, "test");
    }

    private static Fixture fixture() {
        RequestRegistry requests = mock(RequestRegistry.class);
        DecodeEndpoint endpoint = mock(DecodeEndpoint.class);
        WorkerStatus status = mock(WorkerStatus.class);
        when(endpoint.getStatus()).thenReturn(status);
        when(status.getGenerationId()).thenReturn(9L);
        when(endpoint.beginPreemption(
                anyLong(),
                anyList(),
                org.mockito.ArgumentMatchers.anyString(),
                anyLong(),
                anyLong(),
                anyInt(),
                any(DecodeEndpoint.AdmissionCapacity.class)))
                .thenReturn(DecodeEndpoint.PreemptionBeginResult.SUCCESS);
        when(endpoint.updatePreemption(anyLong(), any(DecodeEndpoint.PreemptionUpdate.class))).thenReturn(true);
        when(endpoint.finishPreemption(anyLong(), eq(DecodeEndpoint.PreemptionDecision.COMMIT))).thenReturn(true);
        when(requests.findCancelTarget(org.mockito.ArgumentMatchers.anyString(), anyLong())).thenReturn(
                Optional.of(new CancelTarget("10.0.0.1", 9090)));
        return new Fixture(requests, endpoint);
    }

    private record Fixture(RequestRegistry requests, DecodeEndpoint endpoint) { }

    private static PreemptionRegistration claim(
            long requestId,
            CompletableFuture<VictimTerminal> terminal) {
        PreemptionRegistration claim = mock(PreemptionRegistration.class);
        when(claim.requestId()).thenReturn(String.valueOf(requestId));
        when(claim.applyPhase(any())).thenReturn(true);
        when(claim.attemptToken()).thenReturn(1L);
        when(claim.terminalObservation()).thenReturn(terminal);
        return claim;
    }

    private static DecodeRequestView victim(long requestId, long reservationToken) {
        return new DecodeRequestView(
                String.valueOf(requestId), 30, 64L, 64L,
                DecodeTaskPhase.ACCEPTED_NOT_RUNNING,
                true, reservationToken, false, false);
    }
}
