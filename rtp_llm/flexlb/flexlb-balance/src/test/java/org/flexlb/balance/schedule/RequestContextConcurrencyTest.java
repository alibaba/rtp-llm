package org.flexlb.balance.schedule;

import org.flexlb.balance.request.Request;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.strategy.RoleSelection;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.AdmissionRejectReason;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.RequestEventType;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.endpoint.WorkerRequestEvent;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Verifies single-winner transitions and stage exclusivity on {@link RequestContext}.
 */
class RequestContextConcurrencyTest {
    @Test
    void registrationFreezesInputsOnTheSameRequestObject() {
        var context = new RequestContext(new FlexlbConfig());
        context.setRequest(Request.builder().requestId("request").seqLen(100L).build());
        context.setSchedulingMetadata(SchedulingMetadata.of(50, null, Long.MAX_VALUE, 50));
        var input = context.getRequest();
        var metadata = context.getSchedulingMetadata();
        var future = RequestProtocolTestSupport.newTestFuture();
        context.register(
                future,
                System.currentTimeMillis(),
                60_000L,
                StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
        assertSame(input, context.getRequest());
        assertSame(metadata, context.getSchedulingMetadata());
        assertSame(future, context.getFuture());
        assertEquals("request", context.getRequestId());
        assertEquals(RequestState.State.QUEUED, context.toRequestState().state());
        assertThrows(
                IllegalStateException.class,
                () -> context.setRequest(input.toBuilder().requestId("other").build()));
        assertThrows(
                IllegalStateException.class,
                () -> context.setSchedulingMetadata(SchedulingMetadata.of(70, null, 60_000L, 50)));
        assertThrows(IllegalStateException.class, () -> context.setPhase(RequestPhase.ENCODER));
    }

    @Test
    void cancellationDuringSelectionReportsCancelRequestedAndArchivesOnExit() {
        var context = registeredRequest("cancel-during-selection");
        var attempt = context.beginRouteSelection();
        assertNotNull(attempt);
        var pendingOutcome =
                context.endPending(
                        CancelReason.CLIENT_CANCELLED,
                        RequestState.State.CANCELLED,
                        null,
                        StrategyErrorType.REQUEST_CANCELLED,
                        "client cancelled",
                        1100L);
        assertNull(pendingOutcome.archived());
        assertEquals(RequestState.State.CANCEL_REQUESTED, context.toRequestState().state());
        assertFalse(context.canPublishRoute(attempt));
        assertFalse(
                context.tryCommitRoute(
                        attempt,
                        mockRoute(context, RoleType.DECODE),
                        1150L,
                        0L,
                        StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED));
        assertNull(context.committedRoute());

        var finished = context.finishSelectionWithoutCommit(attempt, null, 1200L);
        assertNotNull(finished.archived());
        assertEquals(RequestState.State.CANCELLED, finished.archived().state());
        assertEquals(RequestContext.Phase.CLOSED, context.phase());
        assertEquals(RequestState.State.CANCELLED, context.toRequestState().state());
    }

    @Test
    void obsoleteSelectionCannotCompleteCurrentAttemptOrAnotherRequest() {
        var context = registeredRequest("obsolete-selection");
        var first = context.beginRouteSelection();
        context.finishSelectionWithoutCommit(first, null, 1100L);
        var second = context.beginRouteSelection();
        assertTrue(second.id() > first.id());
        assertNull(context.finishSelectionWithoutCommit(first, null, 1200L));
        assertNull(
                context.finishSelectionWithoutCommit(
                        first,
                        Response.buildErrorResponse(
                                StrategyErrorType.DISPATCH_FAILED, "selection failed"),
                        1200L));
        var foreign = new RequestContext.SelectionAttempt(registeredRequest("other"), second.id());
        assertNull(context.finishSelectionWithoutCommit(foreign, null, 1200L));
        assertEquals(second, context.currentSelectionAttempt());
    }

    @Test
    void failBeforeCommitDuringSelectionPreservesOriginalErrorResponse() {
        var context = registeredRequest("fail-during-selection");
        var attempt = context.beginRouteSelection();
        assertNotNull(attempt);
        var explicitFailure =
                Response.error(
                        StrategyErrorType.RESOURCE_EXHAUSTED,
                        AdmissionRejectReason.RESOURCE_EXHAUSTED,
                        "decode kv exhausted");
        var pendingOutcome =
                context.endPending(
                        null,
                        RequestState.State.FAILED,
                        explicitFailure,
                        null,
                        explicitFailure.getErrorMessage(),
                        1100L);
        assertNull(pendingOutcome.archived());
        assertEquals(RequestContext.Phase.ENDING, context.phase());

        var finished = context.finishSelectionWithoutCommit(attempt, null, 1200L);
        assertNotNull(finished);
        assertNotNull(finished.archived());
        assertEquals(RequestState.State.FAILED, finished.archived().state());
        assertSame(explicitFailure, finished.responseToDispatch());
        assertEquals(
                StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(),
                finished.responseToDispatch().getCode());
        assertEquals(
                AdmissionRejectReason.RESOURCE_EXHAUSTED,
                finished.responseToDispatch().getAdmissionRejectReason());
    }

    @Test
    void uncommittedRouteIgnoresWorkerEventsAndCommittedRouteEndsOnce() {
        var context = registeredRequest("worker-events");
        var attempt = context.beginRouteSelection();
        var route = mockRoute(context, RoleType.DECODE);
        assertFalse(
                WorkerEventTestSupport.applyWorkerEvent(
                        context,
                        route,
                        new WorkerRequestEvent(
                                route.decodeRegistration(),
                                RoleType.DECODE,
                                route.decodeEndpoint(),
                                RequestEventType.ENDPOINT_CLOSED,
                                0L,
                                "uncommitted decode closed",
                                1050L)));
        assertTrue(
                context.tryCommitRoute(
                        attempt, route, 1080L, 0L, StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED));
        assertSame(route, context.committedRoute());
        assertEquals(RequestState.State.ACKNOWLEDGED, context.toRequestState().state());

        assertTrue(
                WorkerEventTestSupport.applyWorkerEvent(
                        context,
                        route,
                        new WorkerRequestEvent(
                                route.decodeRegistration(),
                                RoleType.DECODE,
                                route.decodeEndpoint(),
                                RequestEventType.ENDPOINT_CLOSED,
                                0L,
                                "decode closed",
                                1100L)));
        assertEquals(RequestState.State.FAILED, context.toRequestState().state());
        assertEquals("decode closed", context.toRequestState().detail());
        assertNull(context.beginRouteSelection());
    }

    @ParameterizedTest
    @EnumSource(
            value = RoleType.class,
            names = {"PREFILL", "PDFUSION", "DECODE", "ENCODER"})
    void workerReportRequiresExactRoleRegistrationAndEndpoint(RoleType role) {
        var context = registeredRequest("exact-" + role.name());
        var attempt = context.beginRouteSelection();
        var route = mockRoute(context, role);
        assertTrue(
                context.tryCommitRoute(
                        attempt, route, 1050L, 0L, StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED));
        var selected = route.role(role);
        var foreignReg = mock(WorkerEndpoint.RequestRegistration.class);
        var foreignEndpoint = mock(WorkerEndpoint.class);

        assertFalse(
                WorkerEventTestSupport.applyWorkerEvent(
                        context,
                        route,
                        new WorkerRequestEvent(
                                foreignReg,
                                role,
                                selected.endpoint(),
                                RequestEventType.FAILED,
                                42L,
                                "old registration",
                                1100L)));
        assertFalse(
                WorkerEventTestSupport.applyWorkerEvent(
                        context,
                        route,
                        new WorkerRequestEvent(
                                selected.registration(),
                                role,
                                foreignEndpoint,
                                RequestEventType.FAILED,
                                42L,
                                "old endpoint",
                                1100L)));
        assertEquals(RequestState.State.ACKNOWLEDGED, context.toRequestState().state());

        assertTrue(
                WorkerEventTestSupport.applyWorkerEvent(
                        context,
                        route,
                        new WorkerRequestEvent(
                                selected.registration(),
                                role,
                                selected.endpoint(),
                                RequestEventType.FAILED,
                                42L,
                                "current registration",
                                1100L)));
        assertEquals(RequestState.State.FAILED, context.toRequestState().state());
    }

    @Test
    void concurrentCommitAndCancelHasExactlyOneWinner() throws Exception {
        var workers = Executors.newFixedThreadPool(2);
        try {
            for (int i = 0; i < 64; i++) {
                var context = registeredRequest("race-" + i);
                var attempt = context.beginRouteSelection();
                var route = mockRoute(context, RoleType.DECODE);
                var ready = new CountDownLatch(2);
                var start = new CountDownLatch(1);
                var commit =
                        workers.submit(
                                () -> {
                                    ready.countDown();
                                    assertTrue(start.await(5, TimeUnit.SECONDS));
                                    return context.tryCommitRoute(
                                            attempt,
                                            route,
                                            1100L,
                                            0L,
                                            StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
                                });
                var cancel =
                        workers.submit(
                                () -> {
                                    ready.countDown();
                                    assertTrue(start.await(5, TimeUnit.SECONDS));
                                    var outcome =
                                            context.endPending(
                                                    CancelReason.CLIENT_CANCELLED,
                                                    RequestState.State.CANCELLED,
                                                    null,
                                                    StrategyErrorType.REQUEST_CANCELLED,
                                                    "cancelled",
                                                    1100L);
                                    return outcome != null;
                                });
                assertTrue(ready.await(5, TimeUnit.SECONDS));
                start.countDown();
                boolean committed = commit.get(5, TimeUnit.SECONDS);
                boolean cancelledPending = cancel.get(5, TimeUnit.SECONDS);
                assertTrue(
                        committed ^ cancelledPending,
                        "commit and pre-commit cancel must be mutually exclusive");
                if (committed) {
                    assertSame(route, context.committedRoute());
                } else {
                    assertNull(context.committedRoute());
                }
            }
        } finally {
            workers.shutdownNow();
            assertTrue(workers.awaitTermination(5, TimeUnit.SECONDS));
        }
    }

    private static RequestContext registeredRequest(String id) {
        var config = SchedulingTestConfig.newConfig();
        var context = new RequestContext(config);
        context.setRequest(Request.builder().requestId(id).seqLen(16L).build());
        context.setSchedulingMetadata(SchedulingMetadata.of(50, null, 100_000L, 50));
        var future = RequestProtocolTestSupport.newTestFuture();
        context.register(future, 1000L, 10_000L, StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
        return context;
    }

    private static RequestRoute mockRoute(RequestContext context, RoleType role) {
        var route = mock(RequestRoute.class);
        when(route.requestId()).thenReturn(context.getRequestId());
        if (role == RoleType.DECODE) {
            var decode = mock(DecodeEndpoint.class);
            var reg = new DecodeEndpoint.RequestRegistration(1L, context.getRequestId());
            var prefill = mock(PrefillEndpoint.class);
            var pReg = mock(PrefillEndpoint.RequestRegistration.class);
            when(route.decodeEndpoint()).thenReturn(decode);
            when(route.decodeRegistration()).thenReturn(reg);
            when(route.prefillEndpoint()).thenReturn(prefill);
            when(route.prefillRegistration()).thenReturn(pReg);
            var decodeRole = mockRole(RoleType.DECODE, decode, reg);
            var prefillRole = mockRole(RoleType.PREFILL, prefill, pReg);
            when(route.role(RoleType.DECODE)).thenReturn(decodeRole);
            when(route.role(RoleType.PREFILL)).thenReturn(prefillRole);
        } else if (role == RoleType.ENCODER) {
            var encoder = mock(org.flexlb.worker.endpoint.EncoderEndpoint.class);
            var reg = mock(org.flexlb.worker.endpoint.EncoderEndpoint.RequestRegistration.class);
            var encoderRole = mockRole(RoleType.ENCODER, encoder, reg);
            when(route.encoderEndpoint()).thenReturn(encoder);
            when(route.encoderRegistration()).thenReturn(reg);
            when(route.role(RoleType.ENCODER)).thenReturn(encoderRole);
        } else {
            var prefill = mock(PrefillEndpoint.class);
            var reg = mock(PrefillEndpoint.RequestRegistration.class);
            var roleSelection = mockRole(role, prefill, reg);
            when(route.prefillEndpoint()).thenReturn(prefill);
            when(route.prefillRegistration()).thenReturn(reg);
            when(route.role(role)).thenReturn(roleSelection);
        }
        return route;
    }

    private static RoleSelection mockRole(
            RoleType role, WorkerEndpoint endpoint, WorkerEndpoint.RequestRegistration reg) {
        var selection = mock(RoleSelection.class);
        when(selection.role()).thenReturn(role);
        when(selection.endpoint()).thenReturn(endpoint);
        when(selection.registration()).thenReturn(reg);
        return selection;
    }
}
