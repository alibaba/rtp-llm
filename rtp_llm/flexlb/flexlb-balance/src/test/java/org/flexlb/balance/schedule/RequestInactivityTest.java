package org.flexlb.balance.schedule;

import org.flexlb.balance.request.Request;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Checks inactivity and worker handoff deadlines against exact committed request identities.
 */
class RequestInactivityTest {
    @ParameterizedTest
    @EnumSource(
            value = RoleType.class,
            names = {"PREFILL", "DECODE"})
    void matchingActivityRenewsInactivityWithoutChangingRoute(RoleType role) {
        var context = context();
        var route = context.committedRoute();
        var previous = context.deadlines().inactivity();
        org.junit.jupiter.api.Assertions.assertFalse(
                WorkerEventTestSupport.applyWorkerEvent(
                        context,
                        route,
                        event(
                                        route,
                                        role,
                                        org.flexlb.worker.endpoint.RequestEventType.ACTIVE,
                                        1500L)
                                .workerEvent()));
        assertEquals(2500L, context.activeExecution().inactivityExpiresAtMs());
        assertSame(route, context.committedRoute());
        assertSame(previous, context.deadlines().inactivity());
        assertEquals(RequestContext.Phase.OPEN, context.phase());
    }

    @Test
    void obsoleteRouteAndDecodeReservationCannotRenewInactivity() {
        var context = context();
        var route = context.committedRoute();
        long beforeInactivity = context.activeExecution().inactivityExpiresAtMs();
        var beforeDeadlines = context.deadlines();
        var oldRoute = mock(RequestRoute.class);
        org.junit.jupiter.api.Assertions.assertFalse(
                WorkerEventTestSupport.applyWorkerEvent(
                        context,
                        oldRoute,
                        event(
                                        oldRoute,
                                        RoleType.PREFILL,
                                        org.flexlb.worker.endpoint.RequestEventType.ACTIVE,
                                        1500L)
                                .workerEvent()));
        org.junit.jupiter.api.Assertions.assertFalse(
                WorkerEventTestSupport.applyWorkerEvent(
                        context,
                        route,
                        new WorkerEventTestSupport.RequestEvent(
                                        route,
                                        new DecodeEndpoint.RequestRegistration(1L, "request"),
                                        RoleType.DECODE,
                                        null,
                                        org.flexlb.worker.endpoint.RequestEventType.ACTIVE,
                                        0L,
                                        null,
                                        1500L)
                                .workerEvent()));
        assertEquals(beforeInactivity, context.activeExecution().inactivityExpiresAtMs());
        assertSame(beforeDeadlines, context.deadlines());
    }

    @Test
    void onlyCompletedPrefillStartsDecodeHandoffDeadline() {
        var context = context();
        var route = context.committedRoute();
        assertNull(context.deadlines().visibility());
        WorkerEventTestSupport.applyWorkerEvent(
                context,
                route,
                event(
                                route,
                                RoleType.PREFILL,
                                org.flexlb.worker.endpoint.RequestEventType.ACTIVE,
                                1200L)
                        .workerEvent());
        assertNull(context.deadlines().visibility());
        WorkerEventTestSupport.applyWorkerEvent(
                context,
                route,
                event(
                                route,
                                RoleType.PREFILL,
                                org.flexlb.worker.endpoint.RequestEventType.COMPLETED,
                                1500L)
                        .workerEvent());
        assertEquals(11500L, context.deadlines().visibility().atMs());
        WorkerEventTestSupport.applyWorkerEvent(
                context,
                route,
                event(
                                route,
                                RoleType.DECODE,
                                org.flexlb.worker.endpoint.RequestEventType.ACTIVE,
                                1600L)
                        .workerEvent());
        assertNull(context.deadlines().visibility());
        assertEquals(2600L, context.activeExecution().inactivityExpiresAtMs());
    }

    @Test
    void inactivityCancelsUnreleasedRoleAfterSuccessfulCompletion() {
        var context = context();
        var route = context.committedRoute();
        WorkerEventTestSupport.applyWorkerEvent(
                context,
                route,
                event(
                                route,
                                RoleType.DECODE,
                                org.flexlb.worker.endpoint.RequestEventType.COMPLETED,
                                1500L)
                        .workerEvent());
        var completedState = context.activeExecution().endState();
        synchronized (context) {
            var execution = context.activeExecution();
            execution.markInactivityTimeout("request inactive", 2500L);
            context.refreshDeadlines();
        }
        assertSame(completedState, context.activeExecution().endState());
        org.junit.jupiter.api.Assertions.assertNotNull(context.cancellationReason());
        org.junit.jupiter.api.Assertions.assertTrue(context.activeExecution().needsEngineCancel());
        org.junit.jupiter.api.Assertions.assertFalse(context.isRemoteReleased(route));
    }

    private static RequestContext context() {
        var context = new RequestContext(new FlexlbConfig());
        context.setRequest(Request.builder().requestId("request").seqLen(100L).build());
        RequestProtocolTestSupport.register(
                context,
                "request",
                1000L,
                60000L,
                1000L,
                StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
        var prefill = org.mockito.Mockito.mock(org.flexlb.worker.endpoint.PrefillEndpoint.class);
        var decode = mock(DecodeEndpoint.class);
        var prefillStatus = createDiscovered(RoleType.PREFILL, null, "127.0.0.1", 8080, 8090, null);
        var decodeStatus = createDiscovered(RoleType.DECODE, null, "127.0.0.2", 8080, 8090, null);
        when(prefill.getStatus()).thenReturn(prefillStatus);
        when(decode.getStatus()).thenReturn(decodeStatus);
        var prefillRegistration =
                mock(org.flexlb.worker.endpoint.PrefillEndpoint.RequestRegistration.class);
        when(prefillRegistration.requestId()).thenReturn("request");
        var route =
                new RequestRoute(
                        context.getRequestId(),
                        context.getConfig().getRequestLifecycle(),
                        java.util.List.of(
                                org.flexlb.balance.strategy.RoleSelection.prefill(
                                        prefill,
                                        prefillStatus.topologySnapshot(),
                                        0L,
                                        0L,
                                        prefillRegistration),
                                org.flexlb.balance.strategy.RoleSelection.decode(
                                        decode,
                                        decodeStatus.topologySnapshot(),
                                        new DecodeEndpoint.RequestRegistration(1L, "request"))));
        var selecting = context.beginRouteSelection();
        synchronized (context) {
            org.junit.jupiter.api.Assertions.assertTrue(
                    context.tryCommitRoute(
                            selecting,
                            route,
                            1000L,
                            0L,
                            StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED));
        }
        assertNull(context.currentSelectionAttempt());
        org.junit.jupiter.api.Assertions.assertNotNull(context.committedRoute());
        return context;
    }

    private static WorkerEventTestSupport.RequestEvent event(
            RequestRoute route,
            RoleType role,
            org.flexlb.worker.endpoint.RequestEventType type,
            long nowMs) {
        return new WorkerEventTestSupport.RequestEvent(
                route,
                role == RoleType.DECODE ? route.decodeRegistration() : null,
                role,
                null,
                type,
                0L,
                null,
                nowMs);
    }
}
