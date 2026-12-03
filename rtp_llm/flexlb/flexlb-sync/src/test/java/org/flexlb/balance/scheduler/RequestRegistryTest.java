package org.flexlb.balance.scheduler;

import com.google.protobuf.ByteString;
import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.EncoderEndpoint;
import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.eviction.DecodePreemptionCoordinator;
import org.flexlb.balance.eviction.EngineCancelChannel;
import org.flexlb.balance.eviction.EvictionManager;
import org.flexlb.balance.preemption.CancelTarget;
import org.flexlb.balance.scheduler.RequestLifecycleTestSupport.Registered;
import org.flexlb.balance.scheduler.RequestSlot.AdmissionHandle;
import org.flexlb.balance.scheduler.RequestSlot.DeliveryClaim;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.VictimStage;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RequestPhase;
import org.flexlb.dao.route.RoleType;
import org.flexlb.service.monitor.BatchSchedulerReporter;
import org.flexlb.service.monitor.RequestSchedulerReporter;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.test.util.ReflectionTestUtils;

import java.lang.ref.WeakReference;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

import static org.flexlb.balance.scheduler.RequestLifecycleTestSupport.awaitCondition;
import static org.flexlb.balance.scheduler.RequestLifecycleTestSupport.commitRoute;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

/**
 * Canonical request-generation ownership tests, independent of the facade.
 */
class RequestRegistryTest {

    private FlexlbConfig config;
    private RequestRegistry lifecycle;
    private RequestSchedulerReporter requestReporter;

    @BeforeEach
    void setUp() {
        config = SchedulingTestConfig.batchConfig();
        SchedulingTestConfig.usePriorityQueue(config);
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        requestReporter = mock(RequestSchedulerReporter.class);
        lifecycle =
                new RequestRegistry(
                        configService, mock(BatchSchedulerReporter.class), requestReporter);
    }

    @AfterEach
    void tearDown() {
        if (lifecycle.closeAdmissionAndAwaitMutations()) {
            lifecycle.closeOutstandingAndTerminalize();
            lifecycle.closeExpiration();
            lifecycle.closePublisher();
        }
    }

    @Test
    void distinctStringIdsKeepTheirOriginalLifecycleIdentity() throws Exception {
        Map<String, CompletableFuture<Response>> responses = new HashMap<>();
        for (String requestId : List.of("00123", "123", "req-abc", "9223372036854775808")) {
            BalanceContext context = RequestLifecycleTestSupport.context(config, requestId);
            CompletableFuture<Response> future = lifecycle.register(context);
            responses.put(requestId, future);
            assertEquals(requestId, lifecycle.getRequestState(requestId, 0L).requestId());
            assertFalse(future.isDone());
        }
        assertEquals(4, lifecycle.trackedRequestCount());

        for (var response : responses.entrySet()) {
            String requestId = response.getKey();
            RequestState cancelled =
                    lifecycle.cancelRequest(requestId, 0L, CancelReason.CLIENT_CANCELLED);
            assertEquals(requestId, cancelled.requestId());
            assertEquals(
                    StrategyErrorType.REQUEST_CANCELLED.getErrorCode(),
                    response.getValue().get(5, TimeUnit.SECONDS).getCode());
            assertEquals(
                    RequestState.Phase.CANCELLED, lifecycle.getRequestState(requestId, 0L).state());
        }
        assertEquals(0, lifecycle.trackedRequestCount());
    }

    @Test
    void lifecycleRetainsOriginalNumericIdAcrossStateAndCancellation() {
        BalanceContext context = RequestLifecycleTestSupport.context(config, "007");
        context.setOriginalNumericRequestId(123L);
        lifecycle.register(context);

        assertEquals(123L, lifecycle.getRequestState("007", 0L).originalNumericRequestId());
        RequestState cancelled = lifecycle.cancelRequest("007", 0L, CancelReason.CLIENT_CANCELLED);
        assertEquals("007", cancelled.requestId());
        assertEquals(123L, cancelled.originalNumericRequestId());
    }

    @Test
    void reportsUnexpectedRegistrationFailureWithoutRegisteringTheRequest() {
        BalanceContext context = context(101L);
        config.getRequestLifecycle().setRequest(null);

        Response response = lifecycle.register(context).join();

        assertFalse(response.isSuccess());
        assertEquals(StrategyErrorType.DISPATCH_FAILED.getErrorCode(), response.getCode());
        assertEquals(0, lifecycle.trackedRequestCount());
        verify(requestReporter).reportLifecycleFailure("registration");
    }

    @Test
    void cancelTargetUsesDecodeAndPreservesIpv6PrefillControlRoute() {
        ServerStatus prefill = mock(ServerStatus.class);
        when(prefill.getServerIp()).thenReturn("2001:db8::1");
        when(prefill.getGrpcPort()).thenReturn(9090);
        ServerStatus decode = mock(ServerStatus.class);
        when(decode.getServerIp()).thenReturn("10.0.0.2");
        when(decode.getGrpcPort()).thenReturn(9091);
        ScheduledRequest item =
                new ScheduledRequest(
                        context(100L),
                        new CompletableFuture<>(),
                        new Response(),
                        prefill,
                        decode,
                        null,
                        mock(DecodeEndpoint.class),
                        new DecodeEndpoint.ReservationHandle(1L, "100", 1L),
                        System.currentTimeMillis());

        CancelTarget target =
                ReflectionTestUtils.invokeMethod(RequestRegistry.class, "cancelTarget", item);

        assertNotNull(target);
        assertTrue(target.isRoutable());
        assertEquals(new CancelTarget("10.0.0.2", 9091, "[2001:db8::1]:9090"), target);
    }

    @Test
    void duplicateRegistrationCannotReplaceTheCanonicalExactGeneration() {
        BalanceContext context = context(101L);
        CompletableFuture<Response> canonical = lifecycle.register(context);

        CompletableFuture<Response> duplicate = lifecycle.register(context(101L));

        assertFalse(canonical.isDone());
        assertTrue(duplicate.isDone());
        assertEquals(StrategyErrorType.INVALID_REQUEST.getErrorCode(), duplicate.join().getCode());
        assertSame(canonical, lifecycle.requestSlot("101").future());
        assertEquals(1, lifecycle.trackedRequestCount());
    }

    @Test
    void sameBusinessRequestHasIndependentEncoderAndGenerationRecords() {
        BalanceContext encoder = context(106L);
        encoder.setRequestPhase(RequestPhase.ENCODER);
        CompletableFuture<Response> encoderFuture = lifecycle.register(encoder);
        CompletableFuture<Response> generationFuture = lifecycle.register(context(106L));

        assertFalse(encoderFuture.isDone());
        assertFalse(generationFuture.isDone());
        assertEquals(2, lifecycle.trackedRequestCount());
        assertEquals(1, lifecycle.trackedRequestStats().generationRequests());
        assertEquals(1, lifecycle.trackedRequestStats().encoderRequests());
        assertEquals(1, lifecycle.trackedRequestCount(RequestPhase.ENCODER));
        assertEquals(1, lifecycle.trackedRequestCount(RequestPhase.GENERATION));
        assertEquals(
                RequestState.Phase.QUEUED,
                lifecycle.getRequestState("106", 0L, RequestPhase.ENCODER).state());
        assertEquals(RequestState.Phase.QUEUED, lifecycle.getRequestState("106", 0L).state());

        lifecycle.cancelRequest("106", 0L, CancelReason.CLIENT_CANCELLED, RequestPhase.ENCODER);

        assertEquals(
                RequestState.Phase.CANCELLED,
                lifecycle.getRequestState("106", 0L, RequestPhase.ENCODER).state());
        assertEquals(RequestState.Phase.QUEUED, lifecycle.getRequestState("106", 0L).state());
        assertFalse(generationFuture.isDone());
        assertEquals(0, lifecycle.trackedRequestCount(RequestPhase.ENCODER));
        assertEquals(0, lifecycle.trackedRequestStats().encoderRequests());
        assertEquals(1, lifecycle.trackedRequestStats().generationRequests());
        assertEquals(1, lifecycle.trackedRequestCount(RequestPhase.GENERATION));
    }

    @Test
    void encoderPlacementFailureCompletesItsPhaseWithoutTouchingGeneration() throws Exception {
        BalanceContext encoder = context(111L);
        encoder.setRequestPhase(RequestPhase.ENCODER);
        CompletableFuture<Response> encoderFuture = lifecycle.register(encoder);
        CompletableFuture<Response> generationFuture = lifecycle.register(context(111L));

        assertTrue(
                lifecycle.publishDecisionResponseAsync(
                        "111",
                        encoderFuture,
                        Response.error(StrategyErrorType.NO_ENCODER_WORKER),
                        RequestPhase.ENCODER));

        assertEquals(
                StrategyErrorType.NO_ENCODER_WORKER.getErrorCode(),
                encoderFuture.get(5, TimeUnit.SECONDS).getCode());
        assertEquals(
                RequestState.Phase.FAILED,
                lifecycle.getRequestState("111", 0L, RequestPhase.ENCODER).state());
        assertEquals(RequestState.Phase.QUEUED, lifecycle.getRequestState("111", 0L).state());
        assertFalse(generationFuture.isDone());
    }

    @Test
    void encoderRouteCountsPendingUntilWorkerReportsRunningThenFinished() throws Exception {
        BalanceContext context = context(107L);
        context.setRequestPhase(RequestPhase.ENCODER);
        CompletableFuture<Response> future = lifecycle.register(context);
        WorkerStatus worker = mock(WorkerStatus.class);
        EncoderEndpoint endpoint =
                new EncoderEndpoint(worker, new EndpointEventProjector(lifecycle));
        Response route = new Response();
        route.setSuccess(true);

        try (var pin = endpoint.tryPinGeneration()) {
            assertTrue(lifecycle.claimEncoderRoute("107", future, pin));
        }
        assertEquals(1, endpoint.pendingEncoderRequestCount());
        assertFalse(future.isDone());
        assertEquals(
                RequestState.Phase.DISPATCHING,
                lifecycle.getRequestState("107", 0L, RequestPhase.ENCODER).state());

        assertTrue(lifecycle.publishEncoderRoute("107", future, route));
        assertTrue(future.get(5, TimeUnit.SECONDS).isSuccess());
        assertEquals(
                RequestState.Phase.ACKNOWLEDGED,
                lifecycle.getRequestState("107", 0L, RequestPhase.ENCODER).state());

        WorkerStatus.TaskObservation task = mock(WorkerStatus.TaskObservation.class);
        when(task.requestId()).thenReturn("107");
        WorkerStatus.StatusObservation running = mock(WorkerStatus.StatusObservation.class);
        when(running.owner()).thenReturn(worker);
        when(running.activeTasks()).thenReturn(Map.of("107", task));
        endpoint.observeStatusHeartbeat(worker, running).run();

        assertEquals(0, endpoint.pendingEncoderRequestCount());
        assertEquals(
                RequestState.Phase.ACKNOWLEDGED,
                lifecycle.getRequestState("107", 0L, RequestPhase.ENCODER).state());

        WorkerStatus.StatusObservation finished = mock(WorkerStatus.StatusObservation.class);
        when(finished.alive()).thenReturn(true);
        when(finished.activeTasks()).thenReturn(Map.of());
        when(finished.finishedTasks()).thenReturn(Map.of("107", task));
        WorkerStatus.PreparedStatus prepared = mock(WorkerStatus.PreparedStatus.class);
        when(prepared.observation()).thenReturn(finished);
        endpoint.applyPreparedStatus(worker, prepared).run();

        assertEquals(
                RequestState.Phase.COMPLETED,
                lifecycle.getRequestState("107", 0L, RequestPhase.ENCODER).state());
        assertEquals(0, endpoint.pendingEncoderRequestCount());
    }

    @Test
    void encoderLoadUsesActiveWorkerInputLengthWithoutPrefixSubtraction() throws Exception {
        BalanceContext context = context(109L);
        context.setRequestPhase(RequestPhase.ENCODER);
        context.getRequest().setSeqLen(1000);
        context.getRequest().setEncoderCacheHitLen(200L);
        CompletableFuture<Response> future = lifecycle.register(context);
        WorkerStatus worker = mock(WorkerStatus.class);
        WorkerStatus.EngineObservation engine = mock(WorkerStatus.EngineObservation.class);
        when(worker.committedEngineObservation()).thenReturn(engine);
        when(engine.runningTaskList()).thenReturn(Map.of());
        EncoderEndpoint endpoint =
                new EncoderEndpoint(worker, new EndpointEventProjector(lifecycle));

        try (var pin = endpoint.tryPinGeneration()) {
            assertTrue(lifecycle.claimEncoderRoute("109", future, pin));
        }
        assertEquals(800L, endpoint.inflightUncachedTokenEstimate());

        WorkerStatus.TaskObservation task = mock(WorkerStatus.TaskObservation.class);
        WorkerStatus.TaskTelemetry telemetry = mock(WorkerStatus.TaskTelemetry.class);
        when(task.requestId()).thenReturn("109");
        when(task.inputLength()).thenReturn(400L);
        when(task.prefixLength()).thenReturn(600L);
        when(task.telemetry()).thenReturn(telemetry);
        when(telemetry.prefixLengthValid()).thenReturn(false);
        when(engine.runningTaskList()).thenReturn(Map.of("109", task));
        WorkerStatus.StatusObservation running = mock(WorkerStatus.StatusObservation.class);
        when(running.owner()).thenReturn(worker);
        when(running.activeTasks()).thenReturn(Map.of("109", task));
        endpoint.observeStatusHeartbeat(worker, running).run();

        assertEquals(400L, endpoint.inflightUncachedTokenEstimate());

        when(telemetry.prefixLengthValid()).thenReturn(true);
        assertEquals(400L, endpoint.inflightUncachedTokenEstimate());

        lifecycle.cancelRequest("109", 0L, CancelReason.CLIENT_CANCELLED, RequestPhase.ENCODER);
        when(engine.runningTaskList()).thenReturn(Map.of());
        assertEquals(0L, endpoint.inflightUncachedTokenEstimate());
    }

    @Test
    void encoderCacheOnlyFinishedIgnoresOriginalPromptLength() throws Exception {
        BalanceContext context = context(110L);
        context.setRequestPhase(RequestPhase.ENCODER);
        context.getRequest().setSeqLen(1000);
        context.getRequest().setEncoderCacheHitLen(0L);
        CompletableFuture<Response> future = lifecycle.register(context);
        WorkerStatus worker = mock(WorkerStatus.class);
        WorkerStatus.EngineObservation engine = mock(WorkerStatus.EngineObservation.class);
        when(worker.committedEngineObservation()).thenReturn(engine);
        when(engine.runningTaskList()).thenReturn(Map.of());
        EncoderEndpoint endpoint =
                new EncoderEndpoint(worker, new EndpointEventProjector(lifecycle));

        try (var pin = endpoint.tryPinGeneration()) {
            assertTrue(lifecycle.claimEncoderRoute("110", future, pin));
        }
        assertEquals(1000L, endpoint.inflightUncachedTokenEstimate());

        WorkerStatus.TaskObservation task = mock(WorkerStatus.TaskObservation.class);
        when(task.requestId()).thenReturn("110");
        when(task.inputLength()).thenReturn(40L);
        WorkerStatus.StatusObservation finished = mock(WorkerStatus.StatusObservation.class);
        when(finished.alive()).thenReturn(true);
        when(finished.activeTasks()).thenReturn(Map.of());
        when(finished.finishedTasks()).thenReturn(Map.of("110", task));
        WorkerStatus.PreparedStatus prepared = mock(WorkerStatus.PreparedStatus.class);
        when(prepared.observation()).thenReturn(finished);
        endpoint.applyPreparedStatus(worker, prepared).run();

        assertEquals(0L, endpoint.inflightUncachedTokenEstimate());
        assertEquals(
                RequestState.Phase.COMPLETED,
                lifecycle.getRequestState("110", 0L, RequestPhase.ENCODER).state());
    }

    @Test
    void concurrentEncoderSelectionsKeepEveryPendingRequest() throws Exception {
        EncoderEndpoint endpoint =
                new EncoderEndpoint(
                        mock(WorkerStatus.class), new EndpointEventProjector(lifecycle));
        int requestCount = 32;
        CountDownLatch start = new CountDownLatch(1);
        try (var executor = Executors.newFixedThreadPool(8)) {
            List<Future<Boolean>> selected = new ArrayList<>();
            for (int index = 0; index < requestCount; index++) {
                String requestId = "encoder-" + index;
                selected.add(
                        executor.submit(
                                () -> {
                                    start.await();
                                    return endpoint.trackSelectedRequest(requestId, 0L);
                                }));
            }
            start.countDown();
            for (Future<Boolean> result : selected) {
                assertTrue(result.get(5, TimeUnit.SECONDS));
            }
            assertEquals(requestCount, endpoint.pendingEncoderRequestCount());
            assertFalse(endpoint.trackSelectedRequest("encoder-0", 0L));
        }
        for (int index = 0; index < requestCount; index++) {
            endpoint.forgetRequest("encoder-" + index);
        }
        assertEquals(0, endpoint.pendingEncoderRequestCount());
    }

    @Test
    void encoderStatusAndCleanupRaceCannotDoubleReleasePendingRequest() throws Exception {
        WorkerStatus worker = mock(WorkerStatus.class);
        EncoderEndpoint endpoint =
                new EncoderEndpoint(worker, new EndpointEventProjector(lifecycle));
        try (var executor = Executors.newFixedThreadPool(2)) {
            for (int index = 0; index < 32; index++) {
                String requestId = "encoder-race-" + index;
                assertTrue(endpoint.trackSelectedRequest(requestId, 0L));
                WorkerStatus.TaskObservation task = mock(WorkerStatus.TaskObservation.class);
                when(task.requestId()).thenReturn(requestId);
                WorkerStatus.StatusObservation status = mock(WorkerStatus.StatusObservation.class);
                when(status.owner()).thenReturn(worker);
                when(status.activeTasks()).thenReturn(Map.of(requestId, task));
                CountDownLatch start = new CountDownLatch(1);
                Future<?> observed =
                        executor.submit(
                                () -> {
                                    start.await();
                                    endpoint.observeStatusHeartbeat(worker, status).run();
                                    return null;
                                });
                Future<?> forgotten =
                        executor.submit(
                                () -> {
                                    start.await();
                                    endpoint.forgetRequest(requestId);
                                    return null;
                                });
                start.countDown();
                observed.get(5, TimeUnit.SECONDS);
                forgotten.get(5, TimeUnit.SECONDS);
                assertEquals(0, endpoint.pendingEncoderRequestCount());
            }
        }
    }

    @Test
    void encoderRetirementFailsOnlyItsOwnPhaseAndReleasesPendingCount() throws Exception {
        BalanceContext context = context(108L);
        context.setRequestPhase(RequestPhase.ENCODER);
        CompletableFuture<Response> encoderFuture = lifecycle.register(context);
        CompletableFuture<Response> generationFuture = lifecycle.register(context(108L));
        WorkerStatus worker = mock(WorkerStatus.class);
        EncoderEndpoint endpoint =
                new EncoderEndpoint(worker, new EndpointEventProjector(lifecycle));
        Response route = new Response();
        route.setSuccess(true);
        try (var pin = endpoint.tryPinGeneration()) {
            assertTrue(lifecycle.claimEncoderRoute("108", encoderFuture, pin));
        }
        assertTrue(lifecycle.publishEncoderRoute("108", encoderFuture, route));
        assertTrue(encoderFuture.get(5, TimeUnit.SECONDS).isSuccess());
        endpoint.close();
        endpoint.awaitRetirement();

        assertEquals(
                RequestState.Phase.FAILED,
                lifecycle.getRequestState("108", 0L, RequestPhase.ENCODER).state());
        assertEquals(RequestState.Phase.QUEUED, lifecycle.getRequestState("108", 0L).state());
        assertEquals(0, endpoint.pendingEncoderRequestCount());
        assertFalse(generationFuture.isDone());
    }

    @Test
    void encoderWorkerFailureAndInactivityEndOnlyEncoderTracking() throws Exception {
        BalanceContext failedContext = context(109L);
        failedContext.setRequestPhase(RequestPhase.ENCODER);
        CompletableFuture<Response> failedFuture = lifecycle.register(failedContext);
        WorkerStatus failedWorker = mock(WorkerStatus.class);
        EncoderEndpoint failedEndpoint =
                new EncoderEndpoint(failedWorker, new EndpointEventProjector(lifecycle));
        Response route = new Response();
        route.setSuccess(true);
        try (var pin = failedEndpoint.tryPinGeneration()) {
            assertTrue(lifecycle.claimEncoderRoute("109", failedFuture, pin));
        }
        assertTrue(lifecycle.publishEncoderRoute("109", failedFuture, route));
        failedFuture.get(5, TimeUnit.SECONDS);
        WorkerStatus.TaskObservation failedTask = mock(WorkerStatus.TaskObservation.class);
        when(failedTask.requestId()).thenReturn("109");
        when(failedTask.errorCode()).thenReturn(7L);
        WorkerStatus.StatusObservation failed = mock(WorkerStatus.StatusObservation.class);
        when(failed.alive()).thenReturn(true);
        when(failed.activeTasks()).thenReturn(Map.of());
        when(failed.finishedTasks()).thenReturn(Map.of("109", failedTask));
        WorkerStatus.PreparedStatus prepared = mock(WorkerStatus.PreparedStatus.class);
        when(prepared.observation()).thenReturn(failed);
        failedEndpoint.applyPreparedStatus(failedWorker, prepared).run();
        assertEquals(
                RequestState.Phase.FAILED,
                lifecycle.getRequestState("109", 0L, RequestPhase.ENCODER).state());
        assertEquals(0, failedEndpoint.pendingEncoderRequestCount());

        BalanceContext inactiveContext = context(110L);
        inactiveContext.setRequestPhase(RequestPhase.ENCODER);
        CompletableFuture<Response> inactiveFuture = lifecycle.register(inactiveContext);
        WorkerStatus inactiveWorker = mock(WorkerStatus.class);
        EncoderEndpoint inactiveEndpoint =
                new EncoderEndpoint(inactiveWorker, new EndpointEventProjector(lifecycle));
        try (var pin = inactiveEndpoint.tryPinGeneration()) {
            assertTrue(lifecycle.claimEncoderRoute("110", inactiveFuture, pin));
        }
        assertTrue(lifecycle.publishEncoderRoute("110", inactiveFuture, route));
        inactiveFuture.get(5, TimeUnit.SECONDS);
        lifecycle.expireInactiveRequest(
                lifecycle.requestSlot("110", RequestPhase.ENCODER), Long.MAX_VALUE);
        assertEquals(
                RequestState.Phase.TIMED_OUT,
                lifecycle.getRequestState("110", 0L, RequestPhase.ENCODER).state());
        assertEquals(0, inactiveEndpoint.pendingEncoderRequestCount());
    }

    @Test
    void encoderCancelAfterRouteClearsLocalTracking() throws Exception {
        BalanceContext context = context(112L);
        context.setRequestPhase(RequestPhase.ENCODER);
        CompletableFuture<Response> future = lifecycle.register(context);
        WorkerStatus worker = mock(WorkerStatus.class);
        EncoderEndpoint endpoint =
                new EncoderEndpoint(worker, new EndpointEventProjector(lifecycle));
        Response route = new Response();
        route.setSuccess(true);
        try (var pin = endpoint.tryPinGeneration()) {
            assertTrue(lifecycle.claimEncoderRoute("112", future, pin));
        }
        assertTrue(lifecycle.publishEncoderRoute("112", future, route));
        future.get(5, TimeUnit.SECONDS);
        assertEquals(1, endpoint.pendingEncoderRequestCount());

        lifecycle.cancelRequest("112", 0L, CancelReason.CLIENT_CANCELLED, RequestPhase.ENCODER);

        assertEquals(
                RequestState.Phase.CANCELLED,
                lifecycle.getRequestState("112", 0L, RequestPhase.ENCODER).state());
        assertEquals(0, endpoint.pendingEncoderRequestCount());
    }

    @Test
    void encoderCancelBetweenEndpointClaimAndRoutePublicationRejectsSuccess() throws Exception {
        BalanceContext context = context(113L);
        context.setRequestPhase(RequestPhase.ENCODER);
        CompletableFuture<Response> future = lifecycle.register(context);
        EncoderEndpoint endpoint =
                new EncoderEndpoint(
                        mock(WorkerStatus.class), new EndpointEventProjector(lifecycle));
        try (var pin = endpoint.tryPinGeneration()) {
            assertTrue(lifecycle.claimEncoderRoute("113", future, pin));
        }
        assertEquals(
                RequestState.Phase.DISPATCHING,
                lifecycle.getRequestState("113", 0L, RequestPhase.ENCODER).state());
        assertEquals(1, endpoint.pendingEncoderRequestCount());

        lifecycle.cancelRequest("113", 0L, CancelReason.CLIENT_CANCELLED, RequestPhase.ENCODER);

        Response route = new Response();
        route.setSuccess(true);
        assertFalse(lifecycle.publishEncoderRoute("113", future, route));
        assertEquals(
                StrategyErrorType.REQUEST_CANCELLED.getErrorCode(),
                future.get(5, TimeUnit.SECONDS).getCode());
        assertEquals(
                RequestState.Phase.CANCELLED,
                lifecycle.getRequestState("113", 0L, RequestPhase.ENCODER).state());
        assertEquals(0, endpoint.pendingEncoderRequestCount());
    }

    @Test
    void terminalRecordPreservesIdentityWithoutRetainingRequestContext() throws Exception {
        WeakReference<BalanceContext> contextReference = cancelAndReferenceContext(103L);
        RequestSlot terminal = lifecycle.requestSlot("103");
        assertEquals(RequestState.Phase.CANCELLED, terminal.snapshot().state());

        for (int attempt = 0; attempt < 20 && !contextReference.refersTo(null); attempt++) {
            System.gc();
            Thread.sleep(50L);
        }

        assertTrue(
                contextReference.refersTo(null),
                "terminal identity must not retain the request payload");
        assertSame(terminal, lifecycle.requestSlot("103"));
        assertEquals(
                StrategyErrorType.INVALID_REQUEST.getErrorCode(),
                lifecycle.register(context(103L)).join().getCode());
    }

    @Test
    void globalWaitingRequestsHaveNoQuantityAdmissionLimit() {
        var low = context(1L);
        low.setSchedulingMetadata(SchedulingMetadata.explicit(10, Long.MAX_VALUE));
        var waiting = lifecycle.register(low);
        for (long id = 2; id <= 1001; id++) {
            var high = context(id);
            high.setSchedulingMetadata(SchedulingMetadata.explicit(90, Long.MAX_VALUE));
            assertFalse(lifecycle.register(high).isDone());
        }
        assertFalse(waiting.isDone(), "higher priority arrivals must not evict waiting requests");
        assertEquals(1001, lifecycle.trackedRequestCount());
        assertEquals(
                StrategyErrorType.INVALID_REQUEST.getErrorCode(),
                lifecycle.register(context(1L)).join().getCode());
        for (long id = 1; id <= 1001; id++) {
            lifecycle.cancelRequest(Long.toString(id), 0L, CancelReason.CLIENT_CANCELLED);
        }
        assertEquals(0, lifecycle.trackedRequestCount());
    }

    @Test
    void publicQueriesOwnTheirLockAndPrivateDecisionsStillRequireIt() {
        lifecycle.register(context(102L));
        RequestSlot slot = lifecycle.requestSlot("102");
        assertNull(slot.activeItem());
        assertTrue(slot.isOpen());
        assertTrue(slot.isLiveGeneration());
        IllegalStateException failure =
                assertThrows(
                        IllegalStateException.class,
                        () ->
                                org.springframework.test.util.ReflectionTestUtils.invokeMethod(
                                        slot,
                                        "recordCancellationLocked",
                                        CancelReason.CLIENT_CANCELLED,
                                        "client cancelled"));
        assertTrue(failure.getMessage().contains("requires slot lock"));
        assertEquals(RequestState.Phase.QUEUED, slot.snapshot().state());
    }

    @Test
    void deliveredRequestsHaveNoExtraGlobalQuantityGate() {
        for (long id = 201; id <= 401; id++) {
            Registered registered = registerItem(id);
            assertEquals(PlacementResult.Status.SUCCESS, commitRoute(lifecycle, registered));
            assertNotNull(
                    RequestLifecycleTestSupport.claimRoute(
                            lifecycle, registered.item(), () -> true));
        }
        assertEquals(201, lifecycle.trackedRequestCount());
    }

    @Test
    void admissionHandleDefersCancellationUntilItsExactCapabilityCloses() {
        CompletableFuture<Response> future = lifecycle.register(context(301L));
        AdmissionHandle scope = lifecycle.claimAdmissionHandle("301", future);
        assertNotNull(scope);

        RequestState requested = lifecycle.cancelRequest("301", 0L, CancelReason.CLIENT_CANCELLED);

        assertEquals(RequestState.Phase.CANCEL_REQUESTED, requested.state());
        assertFalse(
                future.isDone(), "the admission mutation still owns rollback and terminal cleanup");

        scope.close();

        assertEquals(StrategyErrorType.REQUEST_CANCELLED.getErrorCode(), future.join().getCode());
        assertEquals(RequestState.Phase.CANCELLED, lifecycle.getRequestState("301", 0L).state());
    }

    @Test
    void repeatedCancellationDuringAdmissionKeepsTheFirstCause() throws Exception {
        CompletableFuture<Response> future = lifecycle.register(context(303L));
        AdmissionHandle admission = lifecycle.claimAdmissionHandle("303", future);
        assertNotNull(admission);

        lifecycle.cancelRequest("303", 0L, CancelReason.CLIENT_CANCELLED);
        lifecycle.cancelRequest("303", 0L, CancelReason.DEADLINE_EXCEEDED);
        assertFalse(future.isDone());

        admission.close();

        assertEquals(
                StrategyErrorType.REQUEST_CANCELLED.getErrorCode(),
                future.get(5, TimeUnit.SECONDS).getCode());
        assertEquals(RequestState.Phase.CANCELLED, lifecycle.getRequestState("303", 0L).state());
        assertEquals(0, lifecycle.trackedRequestCount());
    }

    @Test
    void admissionFailurePreservesAnEarlierCancellation() throws Exception {
        CompletableFuture<Response> future = lifecycle.register(context(304L));
        AdmissionHandle admission = lifecycle.claimAdmissionHandle("304", future);
        assertNotNull(admission);

        lifecycle.cancelRequest("304", 0L, CancelReason.CLIENT_CANCELLED);
        admission.terminate(Response.error(StrategyErrorType.RESOURCE_EXHAUSTED));
        admission.close();

        assertEquals(
                StrategyErrorType.REQUEST_CANCELLED.getErrorCode(),
                future.get(5, TimeUnit.SECONDS).getCode());
        assertEquals(RequestState.Phase.CANCELLED, lifecycle.getRequestState("304", 0L).state());
        assertEquals(0, lifecycle.trackedRequestCount());
    }

    @Test
    void queueDecisionResponsePublishesOutsideTheDecisionCaller() throws Exception {
        CompletableFuture<Response> future = lifecycle.register(context(302L));
        CountDownLatch published = new CountDownLatch(1);
        AtomicReference<String> callbackThread = new AtomicReference<>();
        future.thenAccept(
                response -> {
                    callbackThread.set(Thread.currentThread().getName());
                    published.countDown();
                });

        Response rejection = Response.error(StrategyErrorType.RESOURCE_EXHAUSTED);
        assertTrue(lifecycle.publishDecisionResponseAsync("302", future, rejection));
        assertTrue(published.await(5, TimeUnit.SECONDS));
        assertNotEquals(Thread.currentThread().getName(), callbackThread.get());
        assertEquals(
                StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(),
                future.get(5, TimeUnit.SECONDS).getCode());
    }

    @Test
    void shutdownGateWaitsForTheExactAdmissionHandleAndRejectsNewWork() throws Exception {
        CompletableFuture<Response> heldFuture = lifecycle.register(context(401L));
        AdmissionHandle held = lifecycle.claimAdmissionHandle("401", heldFuture);
        assertNotNull(held);
        ExecutorService executor = Executors.newSingleThreadExecutor();
        try {
            Future<Boolean> shutdownOwner =
                    executor.submit(lifecycle::closeAdmissionAndAwaitMutations);
            awaitCondition(lifecycle::isShuttingDown);
            assertFalse(
                    shutdownOwner.isDone(),
                    "shutdown must not overtake an exact admission mutation");

            CompletableFuture<Response> rejected = lifecycle.register(context(402L));
            assertEquals(
                    StrategyErrorType.DISPATCH_FAILED.getErrorCode(), rejected.join().getCode());

            held.close();
            assertTrue(shutdownOwner.get(5, TimeUnit.SECONDS));
            lifecycle.closeOutstandingAndTerminalize();
            lifecycle.closeExpiration();
            lifecycle.closePublisher();
            assertEquals(
                    StrategyErrorType.DISPATCH_FAILED.getErrorCode(),
                    heldFuture.get(5, TimeUnit.SECONDS).getCode());
        } finally {
            executor.shutdownNow();
        }
    }

    @Test
    void cancelRequiresTheExpectedBatchGenerationAndUnknownIdsStayAbsent() {
        var ctx = context(501L);
        ctx.setGenerateInputPb(ByteString.copyFromUtf8("still queued"));
        CompletableFuture<Response> future = lifecycle.register(ctx);

        assertNull(lifecycle.cancelRequest("999", 0L, CancelReason.CLIENT_CANCELLED));
        assertNull(lifecycle.cancelRequest("501", 91L, CancelReason.CLIENT_CANCELLED));
        assertFalse(future.isDone());
        assertNotNull(ctx.getGenerateInputPb());

        RequestState exact = lifecycle.cancelRequest("501", 0L, CancelReason.CLIENT_CANCELLED);
        assertNotNull(exact);
        assertEquals(StrategyErrorType.REQUEST_CANCELLED.getErrorCode(), future.join().getCode());
        assertNull(ctx.getGenerateInputPb());
    }

    @Test
    void publishedQueueDeadlineReleasesLocalReservationWithoutEngineCancel() {
        Registered registered = registerItem(602L);
        assertEquals(PlacementResult.Status.SUCCESS, commitRoute(lifecycle, registered));
        RequestSlot slot = lifecycle.requestSlot("602");
        synchronized (slot) {
            org.springframework.test.util.ReflectionTestUtils
                    .<RequestSlot.EngineObservation>invokeMethod(
                            slot,
                            "applyPrefillStatusLocked",
                            registered.item().prefillEp(),
                            org.flexlb.dao.route.RoleType.PREFILL,
                            org.flexlb.balance.endpoint.PrefillState.WorkerStatusFact.active(
                                    registered.item()),
                            System.currentTimeMillis());
        }
        lifecycle.cancelRequest("602", 0L, CancelReason.DEADLINE_EXCEEDED);
        assertEquals(RequestState.Phase.TIMED_OUT, lifecycle.getRequestState("602", 0L).state());
        verify(registered.item().decodeEp())
                .release(
                        registered.item().decodeReservation(),
                        DecodeEndpoint.ReleaseReason.COUNTERPART_FINISHED);
    }

    @Test
    void expiredArrivalDoesNotDisturbTheWaitingRequests() throws Exception {
        var low = lifecycle.register(context(1));
        var expired = context(2);
        expired.setSchedulingMetadata(
                SchedulingMetadata.explicit(90, System.currentTimeMillis() - 1L));
        // QUEUE expiry before placement is admission capacity exhaustion (8431).
        assertEquals(
                StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(),
                lifecycle.register(expired).get(5, TimeUnit.SECONDS).getCode());
        assertFalse(low.isDone());
        assertEquals(1, lifecycle.trackedRequestCount());
    }

    @Test
    void samePriorityRequestWaitsForPrefillCapacityAndTimesOut() throws Exception {
        SchedulingTestConfig.preemption(config)
                .setAllowedVictimStages(Set.of(VictimStage.DECODE_RESERVED));
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mock(DefaultRouter.class);
        var reporter = mock(BatchSchedulerReporter.class);
        var cancelChannel = mock(EngineCancelChannel.class);
        var preemptionCoordinator = mock(DecodePreemptionCoordinator.class);
        var eviction =
                new EvictionManager(
                        requestReporter, cancelChannel, preemptionCoordinator, lifecycle, reporter);
        var availability = new PlacementAvailability();
        var prefill = mock(PrefillEndpoint.class);
        var blocker = PlacementKey.anyGroup(RoleType.PREFILL);
        var route = mock(RouteAdmission.class);
        AtomicBoolean waiterDeadlineReached = new AtomicBoolean();
        BalanceContext waiter = spy(context(604L));
        var decodeBinding = ScheduledRequest.DecodeBinding.capture(waiter);
        when(waiter.requestExpired(anyLong())).thenAnswer(call -> waiterDeadlineReached.get());
        when(router.select(waiter, null)).thenReturn(PlacementResult.success(route));
        when(route.tryEnqueue(any(), any(), any())).thenReturn(PlacementResult.blocked(blocker));
        when(route.blockedEndpoint()).thenReturn(prefill);
        when(route.decodeBinding()).thenReturn(decodeBinding);

        var scheduler =
                new RequestScheduler(
                        configService,
                        router,
                        mock(EndpointRegistry.class),
                        reporter,
                        eviction,
                        lifecycle,
                        availability);
        try {
            Registered incumbent = registerItem(603L);
            assertEquals(PlacementResult.Status.SUCCESS, commitRoute(lifecycle, incumbent));
            String incumbentId = incumbent.item().requestId();
            var incumbentPhase = lifecycle.getRequestState(incumbentId, 0L).state();

            CompletableFuture<Response> waiting = scheduler.submit(waiter);
            awaitCondition(() -> scheduler.getBlockedRequestCount() == 1);
            assertFalse(waiting.isDone());
            assertFalse(incumbent.future().isDone());

            waiterDeadlineReached.set(true);
            availability.capacityChanged(blocker);

            assertEquals(
                    StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(),
                    waiting.get(5, TimeUnit.SECONDS).getCode());
            assertEquals(
                    RequestState.Phase.TIMED_OUT,
                    lifecycle.getRequestState(waiter.getRequestId(), 0L).state());
            awaitCondition(() -> scheduler.getQueuedRequestCount() == 0);
            assertEquals(incumbentPhase, lifecycle.getRequestState(incumbentId, 0L).state());
            assertFalse(incumbent.future().isDone());
            verifyNoInteractions(cancelChannel, preemptionCoordinator);
        } finally {
            scheduler.closePlacement();
        }
    }

    @Test
    void concurrentGlobalAdmissionRetainsEveryUniqueRequest() throws Exception {
        try (var executor = Executors.newFixedThreadPool(8)) {
            List<Future<CompletableFuture<Response>>> futures = new ArrayList<>();
            for (long id = 1; id <= 128; id++) {
                long requestId = id;
                futures.add(executor.submit(() -> lifecycle.register(context(requestId))));
            }
            for (var future : futures) {
                assertFalse(future.get(5, TimeUnit.SECONDS).isDone());
            }
            assertEquals(128, lifecycle.trackedRequestCount());
        }
    }

    @Test
    void oldDeliveryAndPreemptionCapabilitiesCannotReachAReusedRequestId() {
        Registered registered = registerItem(703L);
        assertEquals(PlacementResult.Status.SUCCESS, commitRoute(lifecycle, registered));
        RequestSlot old = lifecycle.requestSlot("703");
        DeliveryClaim delivery =
                RequestLifecycleTestSupport.claimBatchWithoutPrediction(
                        lifecycle, registered.item(), 17L, () -> true);
        assertNotNull(delivery);
        PreemptionRegistration preemption =
                lifecycle.tryClaim("703", 1L, 19L, "victim").orElseThrow();

        old.expireInactiveRequest(
                RequestLifecycleTestSupport.<Long>inspect(old, "inactivityExpiresAtMsLocked"));
        registered.future().join();
        assertTrue(lifecycle.removeExactTerminalRecord(old, Long.MAX_VALUE));
        CompletableFuture<Response> replacement = lifecycle.register(context(703L));

        delivery.complete(org.flexlb.balance.delivery.DeliveryResult.delivered());
        assertFalse(preemption.completePreemption("late engine cancellation"));
        assertFalse(preemption.release());
        assertNull(old.cancelRequest(0L, CancelReason.CLIENT_CANCELLED));
        assertFalse(replacement.isDone());
        assertEquals(RequestState.Phase.QUEUED, lifecycle.getRequestState("703", 0L).state());
    }

    @Test
    void invalidBatchIdentityCannotTransferEndpointOwnership() {
        Registered registered = registerItem(704L);
        assertEquals(PlacementResult.Status.SUCCESS, commitRoute(lifecycle, registered));
        var transaction = mock(BatchDeliveryStrategy.BatchTransaction.class);
        when(transaction.batchId()).thenReturn(0L);

        assertThrows(
                IllegalArgumentException.class,
                () -> lifecycle.claimBatchDelivery(registered.item(), transaction));

        org.mockito.Mockito.verify(transaction, org.mockito.Mockito.never())
                .transferToEndpoint(registered.item());
        assertEquals(RequestState.Phase.QUEUED, lifecycle.getRequestState("704", 0L).state());
        assertFalse(registered.future().isDone());
    }

    @Test
    void invalidResultDoesNotConsumeDeliveryAndDuplicateResultCannotChangeItsOutcome()
            throws Exception {
        Registered registered = registerItem(705L);
        assertEquals(PlacementResult.Status.SUCCESS, commitRoute(lifecycle, registered));
        DeliveryClaim claim =
                RequestLifecycleTestSupport.claimBatch(
                        lifecycle, registered.item(), 23L, () -> true);
        assertNotNull(claim);

        assertThrows(NullPointerException.class, () -> claim.complete(null));
        assertEquals(RequestState.Phase.DISPATCHING, lifecycle.getRequestState("705", 23L).state());
        claim.complete(org.flexlb.balance.delivery.DeliveryResult.delivered());
        assertTrue(registered.future().get(5, TimeUnit.SECONDS).isSuccess());
        assertThrows(
                IllegalStateException.class,
                () ->
                        claim.complete(
                                org.flexlb.balance.delivery.DeliveryResult.notSent(
                                        new IllegalStateException("duplicate failure"))));

        assertEquals(
                RequestState.Phase.ACKNOWLEDGED, lifecycle.getRequestState("705", 23L).state());
        org.mockito.Mockito.verify(registered.item().decodeEp(), org.mockito.Mockito.never())
                .release(
                        registered.item().decodeReservation(),
                        DecodeEndpoint.ReleaseReason.NOT_SENT);
    }

    private WeakReference<BalanceContext> cancelAndReferenceContext(long requestId) {
        BalanceContext context = context(requestId);
        CompletableFuture<Response> future = lifecycle.register(context);
        lifecycle.cancelRequest(Long.toString(requestId), 0L, CancelReason.CLIENT_CANCELLED);
        assertEquals(StrategyErrorType.REQUEST_CANCELLED.getErrorCode(), future.join().getCode());
        return new WeakReference<>(context);
    }

    private BalanceContext context(long requestId) {
        return RequestLifecycleTestSupport.context(config, requestId);
    }

    private Registered registerItem(long requestId) {
        BalanceContext context = context(requestId);
        CompletableFuture<Response> future = lifecycle.register(context);
        DecodeEndpoint decode = mock(DecodeEndpoint.class);
        DecodeEndpoint.ReservationHandle reservation =
                new DecodeEndpoint.ReservationHandle(1L, Long.toString(requestId), 1L);
        return new Registered(
                new ScheduledRequest(
                        context,
                        future,
                        new Response(),
                        null,
                        null,
                        null,
                        decode,
                        reservation,
                        System.currentTimeMillis()),
                future);
    }
}
