package org.flexlb.balance.schedule;

import org.flexlb.balance.request.Request;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.RoleSelection;
import org.flexlb.balance.strategy.SelectionResult;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.scheduler.SchedulerConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.AdmissionRejectReason;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.FutureTask;
import java.util.concurrent.RejectedExecutionException;
import java.util.function.BiConsumer;

import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.AdditionalAnswers.delegatesTo;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.isNull;
import static org.mockito.ArgumentMatchers.same;
import static org.mockito.Mockito.atLeastOnce;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Checks that requests deliver their selected outcome and leave the live directory even when
 * completion competes with cancellation or a cleanup operation fails.
 */
@Timeout(15)
class RequestOutcomeDeliveryTest {
    private final RequestRepository repository = new RequestRepository();
    private final ExpirationTimer timer =
            new ExpirationTimer(repository, (task, delay) -> new CompletableFuture<>());
    private final ExecutorService workers = Executors.newVirtualThreadPerTaskExecutor();
    private final ExecutorService requestWork = mock(ExecutorService.class, delegatesTo(workers));
    private final ResponseDispatcher responses = new ResponseDispatcher(1);
    private final EngineRequestCanceller canceller = mock(EngineRequestCanceller.class);
    private final RouteExecutionTracker tracker =
            new RouteExecutionTracker(repository, timer, canceller, requestWork);
    private final RequestLifecycle lifecycle =
            new RequestLifecycle(
                    repository, timer, responses, tracker, mock(TheoryCacheHitReporter.class));
    private final RequestRouteSelector router = mock(RequestRouteSelector.class);
    private final DirectRequestScheduler scheduler = new DirectRequestScheduler(router, lifecycle);

    @AfterEach
    void close() {
        scheduler.close();
        timer.close();
        workers.close();
        responses.close();
    }

    @Test
    void futureCancelCannotReplaceSchedulingTimeoutDuringSelection() throws Exception {
        var context = newRequest();
        var future = SchedulerTestServices.submit(lifecycle, scheduler, context);
        var attempt = lifecycle.tryBeginSelection(context);
        assertNotNull(attempt);

        var deadline = context.deadlines().request();
        lifecycle.onDeadline(deadline, deadline.atMs());
        boolean cancelled = future.cancel(false);
        lifecycle.endSelection(attempt);

        assertFalse(cancelled, "the deadline had already selected the response");
        assertEquals(
                StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED.getErrorCode(),
                future.get(2, SECONDS).getCode());
        assertTerminal(context, RequestState.State.TIMED_OUT);
    }

    @Test
    void rollbackFailurePreservesEarlierAdmissionRejection() throws Exception {
        var context = newRequest();
        var future = SchedulerTestServices.submit(lifecycle, scheduler, context);
        var attempt = lifecycle.tryBeginSelection(context);
        assertNotNull(attempt);
        var rejection =
                Response.error(
                        StrategyErrorType.RESOURCE_EXHAUSTED,
                        AdmissionRejectReason.RESOURCE_EXHAUSTED,
                        "decode kv exhausted");
        lifecycle.failBeforeCommit(context, rejection);

        lifecycle.endSelection(
                attempt,
                Response.buildErrorResponse(
                        StrategyErrorType.DISPATCH_FAILED, "route rollback failed"));

        var delivered = future.get(2, SECONDS);
        assertEquals(rejection.getCode(), delivered.getCode());
        assertEquals(rejection.getAdmissionRejectReason(), delivered.getAdmissionRejectReason());
        assertEquals(rejection.getErrorMessage(), delivered.getErrorMessage());
        assertEquals(
                rejection.getErrorMessage(),
                assertTerminal(context, RequestState.State.FAILED).detail());
    }

    @Test
    void routeResponseConstructionFailureCompletesCallerAndArchivesRequest() {
        var context = newRequest();
        var prefill = mock(PrefillEndpoint.class);
        when(prefill.acceptsNewRequests()).thenReturn(true);
        var registration = mock(PrefillEndpoint.RequestRegistration.class);
        when(registration.requestId()).thenReturn(context.getRequestId());
        var selection = mock(RoleSelection.class);
        when(selection.role()).thenReturn(RoleType.PREFILL);
        when(selection.endpoint()).thenReturn(prefill);
        when(selection.registration()).thenReturn(registration);
        when(selection.toServerStatus(context.getRequestId()))
                .thenThrow(new IllegalStateException("route response construction failed"));
        var route =
                new RequestRoute(
                        context.getRequestId(),
                        context.getConfig().getRequestLifecycle(),
                        List.of(selection));
        when(prefill.confirmSelection(same(registration), any(), anyLong()))
                .thenReturn(WorkerEndpoint.CommitStatus.COMMITTED);
        when(router.selectAndRegister(same(context), isNull()))
                .thenReturn(SelectionResult.success(route));
        when(canceller.cancelRequest(any(), any(), any(), any()))
                .thenAnswer(
                        invocation -> {
                            BiConsumer<RequestRoute, EngineGrpcClient.CancelReply> reply =
                                    invocation.getArgument(2);
                            reply.accept(
                                    invocation.getArgument(1),
                                    EngineGrpcClient.CancelReply.REQUEST_CLEANED);
                            return CompletableFuture.completedFuture(null);
                        });

        var future = SchedulerTestServices.submit(lifecycle, scheduler, context);
        scheduler.start();
        assertTrue(scheduler.awaitStopped(System.nanoTime() + SECONDS.toNanos(2)));

        verify(selection, atLeastOnce()).toServerStatus(context.getRequestId());
        assertTrue(
                future.handle(
                                (response, failure) ->
                                        failure != null
                                                || (response != null && !response.isSuccess()))
                        .completeOnTimeout(false, 2, SECONDS)
                        .join(),
                "the caller must receive a failed response or an exception when building the route response fails");
        assertTerminal(context, RequestState.State.FAILED);
    }

    @Test
    void rejectedDeadlineCleanupCanDeliverTimeoutAndRemoveLiveRequest() throws Exception {
        var context = newRequest();
        var future = SchedulerTestServices.submit(lifecycle, scheduler, context);
        var deadline = context.deadlines().request();
        doThrow(new RejectedExecutionException("first cleanup submission rejected"))
                .doAnswer(
                        invocation -> {
                            workers.execute(invocation.getArgument(0));
                            return null;
                        })
                .when(requestWork)
                .execute(any());

        // A scheduled task records exceptions in its Future. Cleanup may recover here or during
        // drain.
        new FutureTask<Void>(() -> lifecycle.onDeadline(deadline, deadline.atMs()), null).run();
        tracker.awaitWork();
        lifecycle.closeRemainingRequestsOnShutdown();
        tracker.awaitWork();

        assertTerminal(context, RequestState.State.TIMED_OUT);
        assertEquals(
                StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED.getErrorCode(),
                future.get(2, SECONDS).getCode());
    }

    private static RequestContext newRequest() {
        var config = new FlexlbConfig();
        config.getScheduler().setType(SchedulerConfig.Type.DIRECT);
        var context = new RequestContext(config);
        context.setRequest(Request.builder().requestId("9471").seqLen(16L).build());
        context.setSchedulingMetadata(
                SchedulingMetadata.of(
                        50, null, System.currentTimeMillis() + SECONDS.toMillis(60), 50));
        return context;
    }

    private RequestState assertTerminal(RequestContext context, RequestState.State expected) {
        assertNull(repository.findActive(context.getRequestId()));
        var state = repository.findArchived(context.getRequestId(), context.getPhase());
        assertNotNull(state);
        assertEquals(expected, state.state());
        return state;
    }
}
