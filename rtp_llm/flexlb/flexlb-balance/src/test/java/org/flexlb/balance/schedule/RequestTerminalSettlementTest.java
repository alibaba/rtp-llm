package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.config.ConfigService;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.RequestEventType;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BiConsumer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.same;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Verifies scheduling timeout diagnostics retention and committed route cleanup/archiving.
 */
@Timeout(15)
class RequestTerminalSettlementTest {
    @Test
    void nextPlacementAttemptCannotReuseEarlierCapacityAsItsTimeoutCause() {
        var config = SchedulingTestConfig.newConfig();
        var service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        var lifecycle =
                SchedulerTestSupport.create(
                        service,
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        mock(TheoryCacheHitReporter.class));
        var runtime = SchedulerTestSupport.runtime(lifecycle);
        try {
            var context = RequestProtocolTestSupport.context(config, 4203L);
            RequestProtocolTestSupport.submitForManualPlacement(lifecycle, context);
            var first = RequestProtocolTestSupport.beginAdmission(lifecycle, context);
            assertNotNull(first);
            context.recordRoutingDiagnostics(
                    first, Map.of("cause", "D1 capacity exhausted", "capturedAtMs", 10L));
            assertEquals(
                    "D1 capacity exhausted",
                    context.telemetry().schedulingDiagnostics().get("cause"));
            lifecycle.endSelection(first);

            var current = RequestProtocolTestSupport.beginAdmission(lifecycle, context);
            assertNotNull(current);
            try {
                assertNull(context.telemetry().schedulingDiagnostics());
                context.recordRoutingDiagnostics(first, Map.of("cause", "late D1 result"));
                assertNull(context.telemetry().schedulingDiagnostics());
                context.recordRoutingDiagnostics(current, Map.of("cause", "current observation"));
                context.recordRoutingDiagnostics(current, null);
                assertNull(context.telemetry().schedulingDiagnostics());

                lifecycle.cancel(context, CancelReason.DEADLINE_EXCEEDED);
                var timeout = context.telemetry().schedulingDiagnostics();
                assertEquals("PLACEMENT", timeout.get("stage"));
                assertFalse(timeout.containsKey("lastPlacementObservation"));
                assertTrue(
                        String.valueOf(timeout.get("cause")).contains("request deadline exceeded"));
                assertFalse(String.valueOf(timeout.get("cause")).contains("D1"));

                context.recordRoutingDiagnostics(current, Map.of("cause", "late current result"));
                assertEquals(timeout, context.telemetry().schedulingDiagnostics());
            } finally {
                lifecycle.endSelection(current);
            }
        } finally {
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void latePlacementDiagnosticsCannotOverwriteFrozenTimeoutEvidence() {
        var config = SchedulingTestConfig.newConfig();
        var service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        var lifecycle =
                SchedulerTestSupport.create(
                        service,
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        mock(TheoryCacheHitReporter.class));
        var runtime = SchedulerTestSupport.runtime(lifecycle);
        try {
            var context = RequestProtocolTestSupport.context(config, 42L);
            RequestProtocolTestSupport.submitForManualPlacement(lifecycle, context);
            var admission = RequestProtocolTestSupport.beginAdmission(lifecycle, context);
            assertNotNull(admission);
            context.recordRoutingDiagnostics(admission, Map.of("cause", "earlier placement"));
            lifecycle.cancel(context, CancelReason.DEADLINE_EXCEEDED);
            var timeoutEvidence = context.telemetry().schedulingDiagnostics();
            assertEquals("PLACEMENT", timeoutEvidence.get("stage"));
            assertEquals(
                    "earlier placement",
                    ((Map<?, ?>) timeoutEvidence.get("lastPlacementObservation")).get("cause"));
            assertThrows(
                    UnsupportedOperationException.class,
                    () -> timeoutEvidence.put("cause", "overwritten"));
            context.recordRoutingDiagnostics(admission, Map.of("cause", "late placement"));
            assertEquals(timeoutEvidence, context.telemetry().schedulingDiagnostics());
            lifecycle.endSelection(admission);
        } finally {
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void lastWorkerReportArchivesRepositoryAndForgetsCancellationTask() throws Exception {
        var config = SchedulingTestConfig.newConfig();
        var service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        var lifecycle =
                SchedulerTestSupport.create(
                        service,
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        mock(TheoryCacheHitReporter.class));
        var runtime = SchedulerTestSupport.runtime(lifecycle);
        var original = runtime.dispatcher;
        try {
            var context = RequestProtocolTestSupport.context(config, 9398L);
            var future = RequestProtocolTestSupport.submitForManualPlacement(lifecycle, context);
            var endpoint = mock(PrefillEndpoint.class);
            var route =
                    SchedulingTestConfig.createRoute(
                            context,
                            new Response(),
                            null,
                            null,
                            endpoint,
                            null,
                            null,
                            System.currentTimeMillis());
            RequestProtocolTestSupport.bind(
                    lifecycle, new RequestProtocolTestSupport.Registered(route, future));
            var cancellations = mock(EngineRequestCanceller.class);
            SchedulerTestServices.setDependency(runtime, "dispatcher", cancellations);
            WorkerEventTestSupport.publish(
                    lifecycle,
                    context,
                    new WorkerEventTestSupport.RequestEvent(
                            route,
                            null,
                            RoleType.PDFUSION,
                            endpoint,
                            RequestEventType.COMPLETED,
                            0L,
                            "finished",
                            System.currentTimeMillis()));
            RequestProtocolTestSupport.awaitCondition(
                    () -> runtime.requests().findArchived("9398", RequestPhase.GENERATION) != null);
            assertEquals(RequestContext.Phase.CLOSED, context.phase());
            verify(cancellations).remove(route);
        } finally {
            SchedulerTestServices.setDependency(runtime, "dispatcher", original);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void externalCancelBeforeCommitCompletesWhileSelectionFinishes() {
        var config = SchedulingTestConfig.newConfig();
        var service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        var lifecycle =
                SchedulerTestSupport.create(
                        service,
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        mock(TheoryCacheHitReporter.class));
        var runtime = SchedulerTestSupport.runtime(lifecycle);
        try {
            var context = RequestProtocolTestSupport.context(config, 9401L);
            var future = RequestProtocolTestSupport.submitForManualPlacement(lifecycle, context);
            var attempt = RequestProtocolTestSupport.beginAdmission(lifecycle, context);
            assertNotNull(attempt);

            assertTrue(future.cancel(false));
            assertTrue(future.isCancelled());
            assertEquals(RequestState.State.CANCEL_REQUESTED, context.toRequestState().state());
            assertFalse(context.canPublishRoute(attempt));
            assertNull(runtime.requests().findArchived("9401", RequestPhase.GENERATION));

            lifecycle.endSelection(attempt);
            var terminal = runtime.requests().findArchived("9401", RequestPhase.GENERATION);
            assertNotNull(terminal);
            assertEquals(RequestState.State.CANCELLED, terminal.state());
            assertEquals(RequestContext.Phase.CLOSED, context.phase());
        } finally {
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void externalFutureOperationUnderContextLockLeavesRequestUnchanged() {
        var config = SchedulingTestConfig.newConfig();
        var service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        var lifecycle =
                SchedulerTestSupport.create(
                        service,
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        mock(TheoryCacheHitReporter.class));
        var runtime = SchedulerTestSupport.runtime(lifecycle);
        try {
            var context = RequestProtocolTestSupport.context(config, 9402L);
            var future = RequestProtocolTestSupport.submitForManualPlacement(lifecycle, context);
            synchronized (context) {
                assertThrows(IllegalStateException.class, () -> future.cancel(false));
                assertThrows(
                        IllegalStateException.class,
                        () -> future.complete(Response.error(StrategyErrorType.DISPATCH_FAILED)));
                assertThrows(
                        IllegalStateException.class,
                        () -> future.completeExceptionally(new IllegalStateException("boom")));
            }
            assertFalse(future.isDone());
            assertEquals(RequestState.State.QUEUED, context.toRequestState().state());
            assertNull(runtime.requests().findArchived("9402", RequestPhase.GENERATION));
        } finally {
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void responseDispatchFailureAfterCommitTriggersRemoteCancelAndCleanup() {
        var config = SchedulingTestConfig.newConfig();
        var requests = new RequestRepository();
        var timer = new ExpirationTimer(requests, (task, delayMs) -> new CompletableFuture<>());
        var canceller = mock(EngineRequestCanceller.class);
        var replyHandlerRef =
                new AtomicReference<BiConsumer<RequestRoute, EngineGrpcClient.CancelReply>>();
        when(canceller.cancelRequest(any(), any(), any(), any()))
                .thenAnswer(
                        inv -> {
                            replyHandlerRef.set(inv.getArgument(2));
                            return CompletableFuture.completedFuture(null);
                        });
        var responses = new ResponseDispatcher(1);
        var tracker =
                new RouteExecutionTracker(
                        requests,
                        timer,
                        canceller,
                        java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor());
        var lifecycle =
                new RequestLifecycle(
                        requests, timer, responses, tracker, mock(TheoryCacheHitReporter.class));
        try {
            var context = RequestProtocolTestSupport.context(config, 9403L);
            var future =
                    lifecycle.register(
                            context, StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED, () -> {});
            var attempt = lifecycle.tryBeginSelection(context);
            assertNotNull(attempt);

            var endpoint = mock(PrefillEndpoint.class);
            when(endpoint.acceptsNewRequests()).thenReturn(true);
            var route =
                    SchedulingTestConfig.createRoute(
                            context,
                            new Response(),
                            null,
                            null,
                            endpoint,
                            null,
                            null,
                            System.currentTimeMillis());
            var prefillReg = route.prefillRegistration();
            when(endpoint.confirmSelection(same(prefillReg), any(), anyLong()))
                    .thenReturn(WorkerEndpoint.CommitStatus.COMMITTED);

            responses.close();
            var result = lifecycle.commitRoute(attempt, route);
            assertEquals(RequestLifecycle.RouteCommitResult.Status.COMMITTED, result.status());
            var completionFailure = assertThrows(CompletionException.class, future::join);
            assertInstanceOf(RejectedExecutionException.class, completionFailure.getCause());
            verify(canceller).cancelRequest(same(context), same(route), any(), any());
            assertNotNull(replyHandlerRef.get());

            replyHandlerRef.get().accept(route, EngineGrpcClient.CancelReply.REQUEST_CLEANED);
            verify(endpoint).releaseRequest(prefillReg);
            verify(canceller).remove(route);
            var terminal = requests.findArchived("9403", RequestPhase.GENERATION);
            assertNotNull(terminal);
            assertEquals(RequestState.State.FAILED, terminal.state());
            assertEquals(RequestContext.Phase.CLOSED, context.phase());
        } finally {
            timer.close();
        }
    }

    @Test
    void settleExecutionUpdatesExpirationTimerOutsideContextLock() {
        var config = SchedulingTestConfig.newConfig();
        var requests = new RequestRepository();
        var observedLockHeld = new AtomicBoolean();
        var scheduleCalls = new java.util.concurrent.atomic.AtomicInteger();
        var contextRef = new AtomicReference<RequestContext>();
        var timer =
                new ExpirationTimer(
                        requests,
                        (task, delayMs) -> {
                            var ctx = contextRef.get();
                            if (ctx != null && Thread.holdsLock(ctx)) {
                                observedLockHeld.set(true);
                            }
                            scheduleCalls.incrementAndGet();
                            return new CompletableFuture<>();
                        });
        var canceller = mock(EngineRequestCanceller.class);
        var responses = new ResponseDispatcher(1);
        var tracker =
                new RouteExecutionTracker(
                        requests,
                        timer,
                        canceller,
                        java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor());
        var lifecycle =
                new RequestLifecycle(
                        requests, timer, responses, tracker, mock(TheoryCacheHitReporter.class));
        try {
            var context = RequestProtocolTestSupport.context(config, 9404L);
            contextRef.set(context);
            lifecycle.register(context, StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED, () -> {});
            var attempt = lifecycle.tryBeginSelection(context);
            assertNotNull(attempt);
            var endpoint = mock(PrefillEndpoint.class);
            var route =
                    SchedulingTestConfig.createRoute(
                            context,
                            new Response(),
                            null,
                            null,
                            endpoint,
                            null,
                            null,
                            System.currentTimeMillis());
            assertTrue(
                    context.tryCommitRoute(
                            attempt,
                            route,
                            System.currentTimeMillis(),
                            0L,
                            StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED));

            int before = scheduleCalls.get();
            org.springframework.test.util.ReflectionTestUtils.invokeMethod(
                    tracker, "reconcileEndingExecution", context);
            assertTrue(scheduleCalls.get() > before);
            assertFalse(
                    observedLockHeld.get(),
                    "ExpirationTimer.update must never run while holding the RequestContext lock");
        } finally {
            timer.close();
            responses.close();
        }
    }

    @Test
    void earlyWorkerCompletedEventBeforeTryCommitRouteIsNotDropped() throws Exception {
        var config = SchedulingTestConfig.newConfig();
        var requests = new RequestRepository();
        var timer = new ExpirationTimer(requests, (task, delayMs) -> new CompletableFuture<>());
        var canceller = mock(EngineRequestCanceller.class);
        var responses = new ResponseDispatcher(1);
        var work = java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor();
        var tracker = new RouteExecutionTracker(requests, timer, canceller, work);
        var lifecycle =
                new RequestLifecycle(
                        requests, timer, responses, tracker, mock(TheoryCacheHitReporter.class));
        try {
            var context = RequestProtocolTestSupport.context(config, 9405L);
            var future =
                    lifecycle.register(
                            context, StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED, () -> {});
            var attempt = lifecycle.tryBeginSelection(context);
            assertNotNull(attempt);

            var endpoint = mock(PrefillEndpoint.class);
            when(endpoint.acceptsNewRequests()).thenReturn(true);
            var route =
                    SchedulingTestConfig.createRoute(
                            context,
                            new Response(),
                            null,
                            null,
                            endpoint,
                            null,
                            null,
                            System.currentTimeMillis());
            var prefillReg = route.prefillRegistration();
            // Simulate Worker reporting COMPLETED right as confirmSelection binds the event sink,
            // BEFORE commitRoute enters synchronized(ctx) and calls tryCommitRoute.
            when(endpoint.confirmSelection(same(prefillReg), any(), anyLong()))
                    .thenAnswer(
                            inv -> {
                                var sink =
                                        (org.flexlb.worker.endpoint.WorkerEventSink)
                                                inv.getArgument(1);
                                sink.onWorkerRequestEvent(
                                        new org.flexlb.worker.endpoint.WorkerRequestEvent(
                                                prefillReg,
                                                RoleType.PDFUSION,
                                                endpoint,
                                                RequestEventType.COMPLETED,
                                                0L,
                                                "early-done",
                                                System.currentTimeMillis()));
                                return WorkerEndpoint.CommitStatus.COMMITTED;
                            });

            var result = lifecycle.commitRoute(attempt, route);
            assertEquals(RequestLifecycle.RouteCommitResult.Status.COMMITTED, result.status());
            assertTrue(future.get(2, java.util.concurrent.TimeUnit.SECONDS).isSuccess());
            var terminal = requests.findArchived("9405", RequestPhase.GENERATION);
            assertNotNull(
                    terminal,
                    "early COMPLETED event arriving between confirmSelection and tryCommitRoute"
                            + " must archive the request instead of being dropped");
            assertEquals(RequestState.State.COMPLETED, terminal.state());
            assertEquals(RequestContext.Phase.CLOSED, context.phase());
        } finally {
            timer.close();
            responses.close();
            work.close();
        }
    }

    @Test
    void postCommitCancelAndWorkerCompletedRetainsCancelledAndArchivesAfterBothRolesRelease()
            throws Exception {
        var config = SchedulingTestConfig.newConfig();
        var requests = new RequestRepository();
        var timer = new ExpirationTimer(requests, (task, delayMs) -> new CompletableFuture<>());
        var canceller = mock(EngineRequestCanceller.class);
        var responses = new ResponseDispatcher(1);
        var work = java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor();
        var tracker = new RouteExecutionTracker(requests, timer, canceller, work);
        var lifecycle =
                new RequestLifecycle(
                        requests, timer, responses, tracker, mock(TheoryCacheHitReporter.class));
        try {
            var context = RequestProtocolTestSupport.context(config, 9406L);
            var future =
                    lifecycle.register(
                            context, StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED, () -> {});
            var attempt = lifecycle.tryBeginSelection(context);
            assertNotNull(attempt);

            var prefill = mock(PrefillEndpoint.class);
            var decode = mock(DecodeEndpoint.class);
            when(prefill.acceptsNewRequests()).thenReturn(true);
            when(decode.acceptsNewRequests()).thenReturn(true);
            when(decode.registrationState(any()))
                    .thenReturn(
                            org.flexlb.worker.endpoint.DecodeResources.RegistrationState
                                    .UNCONFIRMED);
            when(prefill.releaseRequest(any())).thenReturn(true);
            when(decode.releaseRequest(any())).thenReturn(true);
            var decodeReg = new DecodeEndpoint.RequestRegistration(2L, "9406");
            var route =
                    SchedulingTestConfig.createRoute(
                            context,
                            new Response(),
                            null,
                            null,
                            prefill,
                            decode,
                            decodeReg,
                            System.currentTimeMillis());
            when(prefill.confirmSelection(any(), any(), anyLong()))
                    .thenReturn(WorkerEndpoint.CommitStatus.COMMITTED);
            when(decode.confirmSelection(any(), any()))
                    .thenReturn(WorkerEndpoint.CommitStatus.COMMITTED);

            var result = lifecycle.commitRoute(attempt, route);
            assertEquals(RequestLifecycle.RouteCommitResult.Status.COMMITTED, result.status());
            assertTrue(future.get(2, java.util.concurrent.TimeUnit.SECONDS).isSuccess());

            // Client cancels after commit; Decode then reports COMPLETED before Prefill releases.
            var cancelState = lifecycle.cancel(context, CancelReason.CLIENT_CANCELLED);
            assertEquals(RequestState.State.CANCELLED, cancelState.state());
            tracker.onWorkerRequestEvent(
                    context,
                    route,
                    new org.flexlb.worker.endpoint.WorkerRequestEvent(
                            decodeReg,
                            RoleType.DECODE,
                            decode,
                            RequestEventType.COMPLETED,
                            0L,
                            "done",
                            System.currentTimeMillis()));
            assertEquals(
                    RequestState.State.CANCELLED,
                    context.toRequestState().state(),
                    "late COMPLETED must not overwrite CANCELLED end state");
            assertNull(
                    requests.findArchived("9406", RequestPhase.GENERATION),
                    "request must not archive before Prefill also releases");

            // Once Prefill releases, request archives as CANCELLED and releases both endpoints.
            tracker.onWorkerRequestEvent(
                    context,
                    route,
                    new org.flexlb.worker.endpoint.WorkerRequestEvent(
                            route.prefillRegistration(),
                            RoleType.PREFILL,
                            prefill,
                            RequestEventType.COMPLETED,
                            0L,
                            "prefill-done",
                            System.currentTimeMillis()));
            var terminal = requests.findArchived("9406", RequestPhase.GENERATION);
            assertNotNull(terminal);
            assertEquals(RequestState.State.CANCELLED, terminal.state());
            assertEquals(RequestContext.Phase.CLOSED, context.phase());
        } finally {
            timer.close();
            responses.close();
            work.close();
        }
    }
}
