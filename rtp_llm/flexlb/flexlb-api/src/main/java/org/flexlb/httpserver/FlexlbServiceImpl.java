package org.flexlb.httpserver;

import io.grpc.Context;
import io.grpc.Status;
import io.grpc.stub.ServerCallStreamObserver;
import io.grpc.stub.StreamObserver;
import io.opentelemetry.api.trace.Span;
import org.flexlb.balance.scheduler.CancelReason;
import org.flexlb.balance.scheduler.RequestState;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.config.ConfigService;
import org.flexlb.consistency.LBStatusConsistencyService;
import org.flexlb.consistency.MasterElectService;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.loadbalance.AdmissionRejectReason;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.dao.pv.PvLogData;
import org.flexlb.dao.route.RequestPhase;
import org.flexlb.dao.route.RoleType;
import org.flexlb.dao.route.ServiceRoute;
import org.flexlb.engine.grpc.RequestId;
import org.flexlb.interceptor.GrpcQosHeaderInterceptor;
import org.flexlb.interceptor.GrpcServerTimingInterceptor;
import org.flexlb.interceptor.GrpcTraceInterceptor;
import org.flexlb.schedule.grpc.FlexlbScheduleProtocol;
import org.flexlb.schedule.grpc.FlexlbServiceGrpc;
import org.flexlb.service.RouteService;
import org.flexlb.service.monitor.BatchSchedulerReporter;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.service.monitor.RequestSchedulerReporter;
import org.flexlb.telemetry.FlexlbTrace;
import org.flexlb.util.JsonUtils;
import org.flexlb.util.Logger;
import org.flexlb.util.PriorityNormalizer;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

import java.io.IOException;
import java.nio.channels.UnresolvedAddressException;
import java.util.EnumSet;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * <p>Schedule translates the RPC input into a request context and delegates placement to
 * RequestScheduler. Request-state and cancellation RPCs operate on the existing request identity.
 * The RPC layer translates results without owning worker capacity or endpoint retirement.
 */
@Component
public class FlexlbServiceImpl extends FlexlbServiceGrpc.FlexlbServiceImplBase {
    private static final org.slf4j.Logger pvLogger = LoggerFactory.getLogger("pvLogger");
    private static final org.slf4j.Logger scheduleLogger = LoggerFactory.getLogger("flexlbLogger");

    private final RouteService routeService;
    private final MasterElectService masterElectService;
    private final EngineHealthReporter engineHealthReporter;
    private final FlexlbGrpcForwarder grpcForwarder;
    private final ConfigService configService;
    private final BatchSchedulerReporter batchSchedulerReporter;
    private final ServerScheduleLatencyRecorder serverLatencyRecorder;
    private final RequestSchedulerReporter requestSchedulerReporter;
    private final CacheAwareService cacheAwareService;

    @Autowired
    public FlexlbServiceImpl(
            RouteService routeService,
            LBStatusConsistencyService lbStatusConsistencyService,
            EngineHealthReporter engineHealthReporter,
            FlexlbGrpcForwarder grpcForwarder,
            ConfigService configService,
            BatchSchedulerReporter batchSchedulerReporter,
            ServerScheduleLatencyRecorder serverLatencyRecorder,
            RequestSchedulerReporter requestSchedulerReporter,
            CacheAwareService cacheAwareService) {
        this(
                routeService,
                (MasterElectService) lbStatusConsistencyService,
                engineHealthReporter,
                grpcForwarder,
                configService,
                batchSchedulerReporter,
                serverLatencyRecorder,
                requestSchedulerReporter,
                cacheAwareService);
    }

    FlexlbServiceImpl(
            RouteService routeService,
            MasterElectService masterElectService,
            EngineHealthReporter engineHealthReporter,
            FlexlbGrpcForwarder grpcForwarder,
            ConfigService configService,
            BatchSchedulerReporter batchSchedulerReporter,
            ServerScheduleLatencyRecorder serverLatencyRecorder,
            RequestSchedulerReporter requestSchedulerReporter,
            CacheAwareService cacheAwareService) {
        this.routeService = routeService;
        this.masterElectService = masterElectService;
        this.engineHealthReporter = engineHealthReporter;
        this.grpcForwarder = grpcForwarder;
        this.configService = configService;
        this.batchSchedulerReporter = batchSchedulerReporter;
        this.serverLatencyRecorder = serverLatencyRecorder;
        this.requestSchedulerReporter = requestSchedulerReporter;
        this.cacheAwareService = cacheAwareService;
    }

    FlexlbServiceImpl(
            RouteService routeService,
            MasterElectService masterElectService,
            EngineHealthReporter engineHealthReporter,
            FlexlbGrpcForwarder grpcForwarder,
            ConfigService configService,
            BatchSchedulerReporter batchSchedulerReporter,
            ServerScheduleLatencyRecorder serverLatencyRecorder,
            RequestSchedulerReporter requestSchedulerReporter) {
        this(
                routeService,
                masterElectService,
                engineHealthReporter,
                grpcForwarder,
                configService,
                batchSchedulerReporter,
                serverLatencyRecorder,
                requestSchedulerReporter,
                null);
    }

    @Override
    public void schedule(
            FlexlbScheduleProtocol.FlexlbScheduleRequestPB request,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver) {
        Long interceptedEntryNanos = GrpcServerTimingInterceptor.getNanos();
        serverLatencyRecorder.recordArrival(
                interceptedEntryNanos != null ? interceptedEntryNanos : System.nanoTime());
        FlexlbTrace.recordScheduleEvent(entryTraceContext(), "flexlb.request.received");
        AtomicBoolean completionClaimed = new AtomicBoolean(false);
        BalanceContext context = null;
        ScheduleOrigin errorOrigin = ScheduleOrigin.ENTRY_ERROR;

        try {
            context = buildContext(request);
            BalanceContext requestContext = context;
            boolean consistencyEnabled = masterElectService.isNeedConsistency();
            boolean masterAtEntry = consistencyEnabled && masterElectService.isMaster();
            boolean forwardToMaster = consistencyEnabled && !masterAtEntry;
            engineHealthReporter.reportArriveDelayTime(requestContext);

            if (forwardToMaster) {
                if (request.getForwardHop() != 0) {
                    completeOnce(
                            context.getRequestId(),
                            context,
                            notMasterResponse(context),
                            responseObserver,
                            ScheduleOrigin.ENTRY_ERROR,
                            completionClaimed);
                    return;
                }
                errorOrigin = ScheduleOrigin.FORWARDED_TO_MASTER;
                Context callerContext = Context.current();
                var forwardedCancellation = new ForwardedScheduleCancellation(responseObserver);
                grpcForwarder
                        .forwardScheduleToMaster(request)
                        .whenComplete(
                                (result, error) -> {
                                    // The callback may run on another thread; keep the caller's
                                    // deadline and cancellation.
                                    callerContext.run(
                                            () ->
                                                    handleForwardCompletion(
                                                            requestContext,
                                                            responseObserver,
                                                            completionClaimed,
                                                            forwardedCancellation,
                                                            result,
                                                            error));
                                });
                return;
            }

            ScheduleOrigin routeOrigin =
                    consistencyEnabled
                            ? ScheduleOrigin.LOCAL_MASTER
                            : ScheduleOrigin.LOCAL_STANDALONE;
            errorOrigin = routeOrigin;
            routeAndComplete(requestContext, responseObserver, completionClaimed, routeOrigin);

        } catch (Exception e) {
            String requestId = RequestId.parse(request);
            Logger.error("FlexlbService.schedule error, request_id={}", requestId, e);
            completeOnce(
                    requestId,
                    context,
                    buildErrorResponse(e),
                    responseObserver,
                    errorOrigin,
                    completionClaimed);
        }
    }

    /**
     * Returns the Encoder or Generation request record selected by phase.
     * An omitted phase reads Generation for existing callers.
     */
    @Override
    public void getRequestState(
            FlexlbScheduleProtocol.GetRequestStateRequestPB request,
            StreamObserver<FlexlbScheduleProtocol.GetRequestStateResponsePB> responseObserver) {
        String requestId;
        RequestPhase phase;
        try {
            requestId = RequestId.parse(request);
            phase = requestPhase(request.getPhase());
        } catch (IllegalArgumentException error) {
            responseObserver.onError(
                    Status.INVALID_ARGUMENT
                            .withDescription(error.getMessage())
                            .withCause(error)
                            .asRuntimeException());
            return;
        }
        FlexlbTrace.setRequestAttributes(Span.fromContext(entryTraceContext()), requestId);
        RequestState snapshot = getRequestStateForPhase(requestId, request.getBatchId(), phase);
        if (snapshot == null && shouldForwardToMaster()) {
            Context callerContext = Context.current();
            grpcForwarder
                    .forwardGetRequestStateToMaster(request)
                    .whenComplete(
                            (forwarded, error) -> {
                                if (callerContext.isCancelled()) {
                                    return;
                                }
                                if (error != null) {
                                    responseObserver.onError(error);
                                    return;
                                }
                                responseObserver.onNext(
                                        forwarded != null && forwarded.getFound()
                                                ? forwarded
                                                : FlexlbScheduleProtocol.GetRequestStateResponsePB
                                                        .getDefaultInstance());
                                responseObserver.onCompleted();
                            });
            return;
        }
        FlexlbScheduleProtocol.GetRequestStateResponsePB.Builder response =
                FlexlbScheduleProtocol.GetRequestStateResponsePB.newBuilder()
                        .setFound(snapshot != null);
        if (snapshot != null) {
            response.setLifecycle(toLifecycleProto(snapshot));
        }
        responseObserver.onNext(response.build());
        responseObserver.onCompleted();
    }

    /**
     * Reduce one Encoder or Generation request record into its cancellation lifecycle.
     * An omitted phase cancels Generation for existing callers.
     *
     * <p>Every node first checks its local lifecycle ownership. A found response
     * is authoritative even after leadership changes. Only a hop-zero miss on a
     * follower may be forwarded to the current Master.</p>
     *
     * <p>A found response always carries the reducer's authoritative snapshot:
     * {@code CANCEL_REQUESTED} means accepted but still awaiting engine proof;
     * {@code CANCELLED}/{@code TIMED_OUT} are terminal; another state means the
     * request was found but this cancellation did not replace an earlier
     * terminal or priority-preemption owner.</p>
     */
    @Override
    public void cancel(
            FlexlbScheduleProtocol.FlexlbCancelRequestPB request,
            StreamObserver<FlexlbScheduleProtocol.FlexlbCancelResponsePB> responseObserver) {
        String requestId;
        RequestPhase phase;
        try {
            requestId = RequestId.parse(request);
            phase = requestPhase(request.getPhase());
        } catch (IllegalArgumentException error) {
            responseObserver.onError(
                    Status.INVALID_ARGUMENT
                            .withDescription(error.getMessage())
                            .withCause(error)
                            .asRuntimeException());
            return;
        }
        FlexlbTrace.setRequestAttributes(Span.fromContext(entryTraceContext()), requestId);
        FlexlbScheduleProtocol.FlexlbCancelResponsePB localResponse;
        try {
            localResponse = cancelLocally(request, requestId, phase);
        } catch (Exception error) {
            Logger.error("FlexlbService.cancel error, request_id={}", requestId, error);
            try {
                failCancel(
                        Status.INTERNAL
                                .withDescription("Cancellation reducer failed")
                                .withCause(error),
                        responseObserver);
            } catch (Exception completionError) {
                Logger.warn(
                        "FlexlbService.cancel error completion failed, request_id={}",
                        requestId,
                        completionError);
            }
            return;
        }

        if (localResponse.getFound() || request.getForwardHop() != 0 || !shouldForwardToMaster()) {
            try {
                completeCancel(localResponse, responseObserver);
            } catch (Exception completionError) {
                Logger.warn(
                        "FlexlbService.cancel response completion error, request_id={}",
                        requestId,
                        completionError);
            }
            return;
        }

        AtomicBoolean completionClaimed = new AtomicBoolean(false);
        try {
            grpcForwarder
                    .forwardCancelToMaster(request)
                    .whenComplete(
                            (forwardResult, forwardError) ->
                                    handleCancelForwardCompletion(
                                            requestId,
                                            localResponse,
                                            responseObserver,
                                            completionClaimed,
                                            forwardResult,
                                            forwardError));
        } catch (Exception error) {
            failCancelOnce(
                    requestId,
                    cancelForwardStatus(failureName(error), "", error),
                    responseObserver,
                    completionClaimed);
        }
    }

    /**
     * Route locally when the Master is unreachable or explicitly declines ownership.
     */
    boolean shouldScheduleLocally(
            BalanceContext context, FlexlbGrpcForwarder.MasterForwardResult result) {
        if (result == null || !requestActive(context)) {
            return false;
        }
        var response = result.response();
        if (response != null) {
            return declinedOwnership(response);
        }
        if (!result.masterFound()) {
            return true;
        }
        if (result.error() != null) {
            Status.Code code = Status.fromThrowable(result.error()).getCode();
            if (code == Status.Code.UNAVAILABLE || code == Status.Code.UNKNOWN) {
                for (Throwable cause = result.error(); cause != null; cause = cause.getCause()) {
                    if (cause instanceof IOException
                            || cause instanceof UnresolvedAddressException) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    private FlexlbScheduleProtocol.FlexlbScheduleResponsePB notMasterResponse(
            BalanceContext context) {
        RequestState owned =
                isAdmissionRequest(context)
                        ? getRequestStateForPhase(
                                context.getRequestId(), 0, context.getRequestPhase())
                        : null;
        if (owned != null) {
            // A repeated request must not be advertised as unaccepted after leadership changes.
            return buildMasterForwardFailureResponse("REQUEST_ALREADY_OWNED", "").toBuilder()
                    .setLifecycle(toLifecycleProto(owned))
                    .build();
        }
        return FlexlbScheduleProtocol.FlexlbScheduleResponsePB.newBuilder()
                .setCode(StrategyErrorType.NOT_MASTER.getErrorCode())
                .setErrorMessage(StrategyErrorType.NOT_MASTER.getErrorMsg())
                .build();
    }

    private static boolean isAdmissionRequest(BalanceContext ctx) {
        return ctx == null || ctx.getRequest() == null || !ctx.getRequest().isVitRouteOnly();
    }

    private RequestState getRequestStateForPhase(
            String requestId, long batchId, RequestPhase phase) {
        return phase == RequestPhase.ENCODER
                ? routeService.getRequestState(requestId, batchId, phase)
                : routeService.getRequestState(requestId, batchId);
    }

    private FlexlbScheduleProtocol.FlexlbScheduleResponsePB buildMasterForwardFailureResponse(
            String failure, String masterHost) {
        StrategyErrorType errorType = StrategyErrorType.BATCH_SLO_EXPIRED;
        String detail = "Master scheduling failed (" + failure + "); do not retry or route locally";
        FlexlbScheduleProtocol.FlexlbScheduleResponsePB.Builder builder =
                FlexlbScheduleProtocol.FlexlbScheduleResponsePB.newBuilder()
                        .setSuccess(false)
                        .setCode(errorType.getErrorCode())
                        .setErrorMessage(errorType.buildErrorMessage(detail));
        if (masterHost != null && !masterHost.isBlank()) {
            builder.setRealMasterHost(masterHost);
        }
        return builder.build();
    }

    private static FlexlbScheduleProtocol.RequestLifecyclePB toLifecycleProto(
            RequestState snapshot) {
        FlexlbScheduleProtocol.RequestLifecyclePB.Builder lifecycle =
                FlexlbScheduleProtocol.RequestLifecyclePB.newBuilder()
                        .setRequestIdStr(snapshot.requestId())
                        .setState(
                                switch (snapshot.state()) {
                                    case QUEUED ->
                                            FlexlbScheduleProtocol.RequestStatePB
                                                    .REQUEST_STATE_QUEUED;
                                    case DISPATCHING ->
                                            FlexlbScheduleProtocol.RequestStatePB
                                                    .REQUEST_STATE_DISPATCHING;
                                    case ACKNOWLEDGED ->
                                            FlexlbScheduleProtocol.RequestStatePB
                                                    .REQUEST_STATE_ACKNOWLEDGED;
                                    case CANCEL_REQUESTED ->
                                            FlexlbScheduleProtocol.RequestStatePB
                                                    .REQUEST_STATE_CANCEL_REQUESTED;
                                    case CANCELLED ->
                                            FlexlbScheduleProtocol.RequestStatePB
                                                    .REQUEST_STATE_CANCELLED;
                                    case TIMED_OUT ->
                                            FlexlbScheduleProtocol.RequestStatePB
                                                    .REQUEST_STATE_TIMED_OUT;
                                    case FAILED ->
                                            FlexlbScheduleProtocol.RequestStatePB
                                                    .REQUEST_STATE_FAILED;
                                    case COMPLETED ->
                                            FlexlbScheduleProtocol.RequestStatePB
                                                    .REQUEST_STATE_COMPLETED;
                                });
        lifecycle.setRequestId(snapshot.originalNumericRequestId());
        if (snapshot.batchId() > 0) {
            lifecycle.setBatchId(snapshot.batchId());
        }
        return lifecycle.build();
    }

    private void handleForwardCompletion(
            BalanceContext context,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver,
            AtomicBoolean completionClaimed,
            ForwardedScheduleCancellation forwardedCancellation,
            FlexlbGrpcForwarder.MasterForwardResult forwardResult,
            Throwable forwardError) {
        // Normalize exceptional completion so the routing decision has one input.
        if (forwardError != null) {
            forwardResult = FlexlbGrpcForwarder.MasterForwardResult.failed(forwardError, "");
        } else if (forwardResult == null) {
            forwardResult = FlexlbGrpcForwarder.MasterForwardResult.failed("MISSING_RESULT", "");
        }

        if (shouldScheduleLocally(context, forwardResult)) {
            routeAndComplete(
                    context, responseObserver, completionClaimed, ScheduleOrigin.LOCAL_FALLBACK);
            return;
        }

        context.setGenerateInputPb(null);
        var response = forwardResult.response();
        if (isAdmissionRequest(context)
                && forwardResult.mayHaveSent()
                && !forwardResult.masterHost().isBlank()
                && (response == null || !declinedOwnership(response))) {
            String originalMaster = forwardResult.masterHost();
            forwardedCancellation.bind(
                    () ->
                            reconcileForwardedRoute(
                                    context.getRequestId(),
                                    context.getOriginalNumericRequestId(),
                                    context.getRequestPhase(),
                                    originalMaster,
                                    FlexlbScheduleProtocol.CancelReasonPB
                                            .CANCEL_REASON_CLIENT_CANCELLED,
                                    context.getTraceContext()));
            if (Context.current().isCancelled()) {
                forwardedCancellation.cancel();
            }
        }

        if (response != null) {
            completeOnce(
                    context.getRequestId(),
                    context,
                    response,
                    responseObserver,
                    ScheduleOrigin.FORWARDED_TO_MASTER,
                    completionClaimed,
                    forwardedCancellation);
            return;
        }

        var forwardStatus =
                forwardResult.error() == null
                        ? Status.UNKNOWN
                        : Status.fromThrowable(forwardResult.error());
        if (forwardStatus.getCode() == Status.Code.RESOURCE_EXHAUSTED && requestActive(context)) {
            var rejection =
                    FlexlbScheduleProtocol.FlexlbScheduleResponsePB.newBuilder()
                            .setCode(StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode())
                            .setErrorMessage(
                                    forwardStatus.getDescription() == null
                                            ? StrategyErrorType.RESOURCE_EXHAUSTED.getErrorMsg()
                                            : forwardStatus.getDescription())
                            .setAdmissionRejectReason(
                                    FlexlbScheduleProtocol.ScheduleFailureReasonPB
                                            .RESOURCE_EXHAUSTED)
                            .setRealMasterHost(forwardResult.masterHost())
                            .build();
            completeOnce(
                    context.getRequestId(),
                    context,
                    rejection,
                    responseObserver,
                    ScheduleOrigin.FORWARD_FAILED,
                    completionClaimed,
                    () -> {},
                    null,
                    forwardStatus);
            return;
        }

        // No usable master response and local scheduling is not allowed: return the failure.
        var failureResponse =
                buildMasterForwardFailureResponse(
                        forwardResult.failure(), forwardResult.masterHost());
        if (!requestActive(context)) {
            Context callerContext = Context.current();
            boolean expired =
                    context.requestExpired(System.currentTimeMillis())
                            || (callerContext.getDeadline() != null
                                    && callerContext.getDeadline().isExpired());
            if (!expired) {
                failureResponse =
                        failureResponse.toBuilder()
                                .setCode(StrategyErrorType.REQUEST_CANCELLED.getErrorCode())
                                .build();
            }
        }
        completeOnce(
                context.getRequestId(),
                context,
                failureResponse,
                responseObserver,
                ScheduleOrigin.FORWARD_FAILED,
                completionClaimed);
    }

    private void routeAndComplete(
            BalanceContext context,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver,
            AtomicBoolean completionClaimed,
            ScheduleOrigin origin) {
        var executor = GrpcOverloadInterceptor.directScheduleExecutor();
        if (!context.getConfig().isDirect() || executor == null) {
            startLocalRoute(context, responseObserver, completionClaimed, origin);
            return;
        }

        Context callerContext = Context.current();
        try {
            executor.execute(
                    callerContext.wrap(
                            () -> {
                                if (!callerContext.isCancelled()) {
                                    startLocalRoute(
                                            context, responseObserver, completionClaimed, origin);
                                }
                            }));
        } catch (RejectedExecutionException saturated) {
            if (!callerContext.isCancelled() && completionClaimed.compareAndSet(false, true)) {
                responseObserver.onError(
                        Status.RESOURCE_EXHAUSTED
                                .withDescription(saturated.getMessage())
                                .asRuntimeException());
            }
        }
    }

    private void startLocalRoute(
            BalanceContext context,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver,
            AtomicBoolean completionClaimed,
            ScheduleOrigin origin) {
        CompletableFuture<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> routeFuture;
        try {
            // route() registers the scheduler owner synchronously. Install the
            // cancellation listener only after that owner exists, so an
            // already-cancelled Context cannot race ahead of registration.
            routeFuture = routeLocally(context);
        } catch (Exception error) {
            Logger.warn(
                    "FlexlbService.schedule local route error, request_id={}",
                    context.getRequestId(),
                    error);
            completeOnce(
                    context.getRequestId(),
                    context,
                    buildErrorResponse(error),
                    responseObserver,
                    origin,
                    completionClaimed);
            return;
        }
        Context inboundContext = Context.current();
        Context.CancellationListener cancellationListener =
                ignored -> {
                    if (!completionClaimed.compareAndSet(false, true)) {
                        return;
                    }
                    if (isAdmissionRequest(context)) {
                        cancelUndeliveredRoute(context.getRequestId(), context.getRequestPhase());
                    }
                };
        inboundContext.addListener(cancellationListener, Runnable::run);
        Runnable removeCancellationListener =
                () -> inboundContext.removeListener(cancellationListener);
        routeFuture.whenComplete(
                (response, routeError) -> {
                    if (routeError != null) {
                        Logger.warn(
                                "FlexlbService.schedule async error, request_id={}",
                                context.getRequestId(),
                                routeError);
                    }
                    completeOnce(
                            context.getRequestId(),
                            context,
                            routeError == null ? response : buildErrorResponse(routeError),
                            responseObserver,
                            origin,
                            completionClaimed,
                            removeCancellationListener);
                });
    }

    private CompletableFuture<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> routeLocally(
            BalanceContext ctx) {
        return routeService
                .route(ctx)
                .thenApply(
                        response -> {
                            // RouteService's side-effect callback may run after this dependent
                            // stage.
                            // Publish the result before response completion reports balancing
                            // metrics.
                            ctx.setResponse(response);
                            if (response != null
                                    && response.isSuccess()
                                    && cacheAwareService != null) {
                                try {
                                    cacheAwareService.updateFromRoutedRequest(
                                            ctx.getRequest(), response.getServerStatus());
                                } catch (RuntimeException error) {
                                    Logger.warn(
                                            "Local Standby metadata update failed, request_id={}",
                                            ctx.getRequestId(),
                                            error);
                                }
                            }
                            FlexlbScheduleProtocol.FlexlbScheduleResponsePB.Builder builder =
                                    toProtoResponse(response).toBuilder();
                            RequestState lifecycle =
                                    isAdmissionRequest(ctx)
                                            ? getRequestStateForPhase(
                                                    ctx.getRequestId(), 0, ctx.getRequestPhase())
                                            : null;
                            if (lifecycle != null) {
                                builder.setLifecycle(toLifecycleProto(lifecycle));
                            }
                            return builder.build();
                        });
    }

    private FlexlbScheduleProtocol.FlexlbScheduleResponsePB toProtoResponse(Response response) {
        FlexlbScheduleProtocol.FlexlbScheduleResponsePB.Builder builder =
                FlexlbScheduleProtocol.FlexlbScheduleResponsePB.newBuilder();
        if (response == null) {
            return builder.setSuccess(false)
                    .setCode(StrategyErrorType.DISPATCH_FAILED.getErrorCode())
                    .setErrorMessage("null schedule response")
                    .build();
        }
        builder.setSuccess(response.isSuccess());
        builder.setCode(response.getCode());
        if (response.getErrorMessage() != null) {
            builder.setErrorMessage(response.getErrorMessage());
        }
        if (response.getRealMasterHost() != null) {
            builder.setRealMasterHost(response.getRealMasterHost());
        }
        builder.setQueueLength(response.getQueueLength() != null ? response.getQueueLength() : 0);
        builder.setEnqueuedByMaster(response.isEnqueuedByMaster());
        builder.setAdmissionRejectReason(
                toProtoAdmissionRejectReason(response.getAdmissionRejectReason()));

        if (response.getServerStatus() != null) {
            for (ServerStatus ss : response.getServerStatus()) {
                FlexlbScheduleProtocol.FlexlbServerStatusPB.Builder status =
                        FlexlbScheduleProtocol.FlexlbServerStatusPB.newBuilder()
                                .setRole(ss.getRole().getCode())
                                .setServerIp(ss.getServerIp() != null ? ss.getServerIp() : "")
                                .setHttpPort(ss.getHttpPort())
                                .setGrpcPort(ss.getGrpcPort())
                                .setGroup(ss.getGroup() != null ? ss.getGroup() : "")
                                .setWorkerGeneration(ss.getWorkerGeneration())
                                .addAllPreemptRequestIds(ss.getPreemptRequestIds());
                if (ss.getEngineIndex() != null) {
                    status.setEngineIndex(ss.getEngineIndex());
                }
                builder.addServerStatus(status.build());
            }
        }
        return builder.build();
    }

    private static FlexlbScheduleProtocol.ScheduleFailureReasonPB toProtoAdmissionRejectReason(
            AdmissionRejectReason reason) {
        if (reason == null) {
            return FlexlbScheduleProtocol.ScheduleFailureReasonPB
                    .SCHEDULE_FAILURE_REASON_UNSPECIFIED;
        }
        return switch (reason) {
            case HIGHER_PRIORITY_AHEAD ->
                    FlexlbScheduleProtocol.ScheduleFailureReasonPB.HIGHER_PRIORITY_AHEAD;
            case SAME_PRIORITY_AHEAD ->
                    FlexlbScheduleProtocol.ScheduleFailureReasonPB.SAME_PRIORITY_AHEAD;
            case RESOURCE_EXHAUSTED ->
                    FlexlbScheduleProtocol.ScheduleFailureReasonPB.RESOURCE_EXHAUSTED;
            case UNSPECIFIED ->
                    FlexlbScheduleProtocol.ScheduleFailureReasonPB
                            .SCHEDULE_FAILURE_REASON_UNSPECIFIED;
        };
    }

    private void completeOnce(
            String requestId,
            BalanceContext context,
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver,
            ScheduleOrigin origin,
            AtomicBoolean completionClaimed) {
        completeOnce(
                requestId,
                context,
                response,
                responseObserver,
                origin,
                completionClaimed,
                () -> {},
                null,
                null);
    }

    private void completeOnce(
            String requestId,
            BalanceContext context,
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver,
            ScheduleOrigin origin,
            AtomicBoolean completionClaimed,
            ForwardedScheduleCancellation forwardedCancellation) {
        completeOnce(
                requestId,
                context,
                response,
                responseObserver,
                origin,
                completionClaimed,
                () -> {},
                forwardedCancellation,
                null);
    }

    private void completeOnce(
            String requestId,
            BalanceContext context,
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver,
            ScheduleOrigin origin,
            AtomicBoolean completionClaimed,
            Runnable completionCleanup) {
        completeOnce(
                requestId,
                context,
                response,
                responseObserver,
                origin,
                completionClaimed,
                completionCleanup,
                null,
                null);
    }

    private void completeOnce(
            String requestId,
            BalanceContext context,
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver,
            ScheduleOrigin origin,
            AtomicBoolean completionClaimed,
            Runnable completionCleanup,
            ForwardedScheduleCancellation forwardedCancellation,
            Status grpcError) {
        if (!completionClaimed.compareAndSet(false, true)) {
            completionCleanup.run();
            return;
        }
        try {
            completeSchedule(
                    context, response, responseObserver, origin, forwardedCancellation, grpcError);
        } catch (Exception error) {
            Logger.warn(
                    "FlexlbService.schedule response completion error, request_id={}",
                    requestId,
                    error);
        } finally {
            completionCleanup.run();
        }
    }

    private void completeSchedule(
            BalanceContext ctx,
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> observer,
            ScheduleOrigin origin,
            ForwardedScheduleCancellation forwardedCancellation,
            Status grpcError) {
        recordScheduleTrace(ctx, response, origin);
        if (ctx != null
                && ctx.getAckAtMs() > 0
                && ctx.getResponse() != null
                && ctx.getResponse().getServerStatus() != null) {
            for (ServerStatus worker : ctx.getResponse().getServerStatus()) {
                if (worker != null
                        && (worker.getRole() == RoleType.PREFILL
                                || worker.getRole() == RoleType.PDFUSION)) {
                    batchSchedulerReporter.reportAckToResponseTimeMs(
                            worker.getRole().name(),
                            worker.getMetricIpPort() == null ? "" : worker.getMetricIpPort(),
                            Math.max(0L, System.currentTimeMillis() - ctx.getAckAtMs()));
                    break;
                }
            }
        }
        if (ctx != null) {
            ctx.setSuccess(response.getSuccess());
            if (!response.getSuccess()) {
                ctx.setErrorMessage(response.getErrorMessage());
            }
        }
        try {
            if (grpcError == null) {
                observer.onNext(response);
                observer.onCompleted();
            } else {
                observer.onError(grpcError.asRuntimeException());
            }
        } catch (RuntimeException deliveryError) {
            if (response.getSuccess() && ctx != null && isAdmissionRequest(ctx)) {
                if (ownsLocalRoute(origin)) {
                    cancelUndeliveredRoute(ctx.getRequestId(), ctx.getRequestPhase());
                } else if (forwardedCancellation != null) {
                    forwardedCancellation.cancel();
                }
            }
            throw deliveryError;
        } finally {
            try {
                if (ctx != null) {
                    serverLatencyRecorder.recordCompletion(ctx, System.nanoTime());
                    if (origin != ScheduleOrigin.FORWARDED_TO_MASTER) {
                        engineHealthReporter.reportRequestPayload(ctx);
                    }
                }
            } catch (RuntimeException monitoringError) {
                Logger.warn(
                        "Failed to report schedule completion metrics, request_id={}",
                        ctx == null ? "" : ctx.getRequestId(),
                        monitoringError);
            } finally {
                if (ctx != null) {
                    logPvRecord(ctx, response, origin);
                }
            }
        }
        if (ctx != null) {
            engineHealthReporter.reportBalancingService(ctx);
            if (!ctx.getRequest().isVitRouteOnly()) {
                reportPrioritySchedule(ctx, response);
            }
        }
    }

    private static void recordScheduleTrace(
            BalanceContext ctx,
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response,
            ScheduleOrigin origin) {
        try {
            // Forwarded responses need not populate ctx.response. The wire
            // response is the result actually delivered to this caller.
            io.opentelemetry.context.Context traceContext =
                    ctx == null ? entryTraceContext() : ctx.getTraceContext();
            FlexlbTrace.schedulingEvent(traceContext, "flexlb.response.ready");
            FlexlbTrace.setScheduleAttribute(
                    traceContext, FlexlbTrace.SCHEDULE_CODE, (long) response.getCode());
            FlexlbTrace.setScheduleAttribute(
                    traceContext, FlexlbTrace.ENQUEUED_BY_MASTER, response.getEnqueuedByMaster());
            if (response.getSuccess()) {
                for (var server : response.getServerStatusList()) {
                    String address = server.getServerIp() + ":" + server.getHttpPort();
                    if (RoleType.PREFILL.getCode().equals(server.getRole())
                            || RoleType.PDFUSION.getCode().equals(server.getRole())) {
                        FlexlbTrace.setScheduleAttribute(
                                traceContext, FlexlbTrace.PREFILL_ADDRESS, address);
                    } else if (RoleType.DECODE.getCode().equals(server.getRole())) {
                        FlexlbTrace.setScheduleAttribute(
                                traceContext, FlexlbTrace.DECODE_ADDRESS, address);
                    } else if (ctx != null
                            && ctx.getRequest().isVitRouteOnly()
                            && RoleType.VIT.getCode().equals(server.getRole())) {
                        FlexlbTrace.setScheduleAttribute(
                                traceContext,
                                FlexlbTrace.VIT_ADDRESS,
                                server.getServerIp() + ":" + server.getGrpcPort());
                    }
                }
            } else {
                String errorType =
                        switch (origin) {
                            case ENTRY_ERROR -> "FLEXLB_INTERNAL_ERROR";
                            case FORWARD_FAILED -> "FLEXLB_FORWARD_FAILED";
                            default -> FlexlbTrace.scheduleFailureType(response.getCode());
                        };
                FlexlbTrace.markBusinessError(traceContext, response.getCode(), errorType);
            }
            if (ctx != null && ownsLocalRoute(origin)) {
                FlexlbTrace.setScheduleDuration(
                        traceContext,
                        FlexlbTrace.ROUTE_SUBMIT_MS,
                        ctx.getServiceStartNanos(),
                        ctx.getRouteSubmittedNanos());
                FlexlbTrace.setScheduleDuration(
                        traceContext,
                        FlexlbTrace.BATCH_WAIT_MS,
                        ctx.getRouteSubmittedNanos(),
                        ctx.getBatchDispatchedNanos());
                FlexlbTrace.setScheduleDuration(
                        traceContext,
                        FlexlbTrace.ACK_TO_RESPONSE_MS,
                        ctx.getAckAtNanos(),
                        System.nanoTime());
            }
        } catch (Throwable ignored) {
            // Telemetry must not suppress response publication or cancellation reconciliation.
        }
    }

    private static io.opentelemetry.context.Context entryTraceContext() {
        io.opentelemetry.context.Context context = GrpcTraceInterceptor.getOtelContext();
        return context != null ? context : io.opentelemetry.context.Context.current();
    }

    private static boolean ownsLocalRoute(ScheduleOrigin origin) {
        return origin == ScheduleOrigin.LOCAL_MASTER
                || origin == ScheduleOrigin.LOCAL_FALLBACK
                || origin == ScheduleOrigin.LOCAL_STANDALONE;
    }

    private void cancelUndeliveredRoute(String requestId, RequestPhase phase) {
        try {
            cancelRequestForPhase(requestId, 0L, CancelReason.CLIENT_CANCELLED, phase);
        } catch (Exception error) {
            Logger.warn(
                    "FlexlbService.schedule cancellation failed, request_id={}", requestId, error);
        }
    }

    private RequestState cancelRequestForPhase(
            String requestId, long batchId, CancelReason reason, RequestPhase phase) {
        return phase == RequestPhase.ENCODER
                ? routeService.cancelRequest(requestId, batchId, reason, phase)
                : routeService.cancelRequest(requestId, batchId, reason);
    }

    /** Write one PV record on the node that made the scheduling decision. */
    private void logPvRecord(
            BalanceContext ctx,
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response,
            ScheduleOrigin origin) {
        if (origin == ScheduleOrigin.FORWARDED_TO_MASTER) {
            return;
        }
        try {
            ctx.finishRequestTiming();
            FlexlbScheduleProtocol.RequestLifecyclePB lifecycle =
                    response.hasLifecycle()
                            ? response.getLifecycle()
                            : FlexlbScheduleProtocol.RequestLifecyclePB.getDefaultInstance();
            PvLogData data =
                    new PvLogData(
                            ctx,
                            response.getCode(),
                            response.getAdmissionRejectReason().name(),
                            origin.name(),
                            lifecycle.getBatchId(),
                            lifecycle.getState().name(),
                            response.getRealMasterHost(),
                            System.currentTimeMillis());
            String json = JsonUtils.toStringOrEmpty(data);
            if (json.isEmpty()) {
                Logger.warn("Failed to serialize PV log: request_id={}", ctx.getRequestId());
            } else if (data.isSuccess()) {
                pvLogger.info(json);
            } else {
                pvLogger.error(json);
            }
        } catch (Exception e) {
            Logger.warn("Failed to write PV log: request_id={}", ctx.getRequestId(), e);
        }
    }

    /**
     * Per-request schedule summary plus
     * {@code auto_tpm.schedule.latency_ms} for every scheduler mode.
     */
    private void reportPrioritySchedule(
            BalanceContext ctx, FlexlbScheduleProtocol.FlexlbScheduleResponsePB response) {
        try {
            long now = System.currentTimeMillis();
            long latencyMs = now - ctx.getStartTime();
            boolean success = response.getSuccess();
            String result = success ? "success" : "error_" + response.getCode();
            requestSchedulerReporter.reportScheduleLatency(ctx.getPriority(), result, latencyMs);
            // Approximate TTFT: schedule-complete minus arrival, as seen by
            // FlexLB. The true TTFT (first token emitted by the engine) is not
            // observable here, so this proxy omits engine-side prefill
            // execution time.
            requestSchedulerReporter.reportTtft(ctx.getPriority(), latencyMs);
            String selectedPrefill = "";
            String selectedDecode = "";
            String selectedEncoder = "";
            if (ctx.getResponse() != null && ctx.getResponse().getServerStatus() != null) {
                for (ServerStatus ss : ctx.getResponse().getServerStatus()) {
                    if (ss == null) {
                        continue;
                    }
                    String selectedAddress =
                            ss.getMetricIpPort() == null ? "" : ss.getMetricIpPort();
                    if (ss.getRole() != null && ss.getRole().supportsPrefill()) {
                        selectedPrefill = selectedAddress;
                    } else if (ss.getRole() == RoleType.DECODE) {
                        selectedDecode = selectedAddress;
                    } else if (ss.getRole() == RoleType.ENCODER) {
                        selectedEncoder = selectedAddress;
                    }
                }
            }
            // Keep request summaries at DEBUG while metrics remain always-on.
            String logFormat =
                    "[request-scheduler] request_id={} phase={} priority={} seq_len={} "
                            + "encoder_cache_hit_len={} max_new_tokens={} "
                            + "request_expires_at_ms={} plan_type={} plan_cost={} "
                            + "victim_count={} selected_encoder={} selected_prefill={} selected_decode={} "
                            + "failure_reason={} commit_result={}";
            Object[] logArgs = {
                ctx.getRequestId(),
                ctx.getRequestPhase(),
                ctx.getPriority(),
                ctx.getRequest().getSeqLen(),
                ctx.getRequest().getEncoderCacheHitLen(),
                ctx.getRequest().getMaxNewTokens(),
                ctx.getRequestExpiresAtMs(),
                ctx.getPlanType(),
                ctx.getPlanCost(),
                ctx.getVictimCount(),
                selectedEncoder,
                selectedPrefill,
                selectedDecode,
                success ? "" : response.getErrorMessage(),
                result
            };
            scheduleLogger.debug(logFormat, logArgs);
        } catch (Exception e) {
            Logger.debug(
                    "[request-scheduler] schedule observability report failed, request_id={}",
                    ctx.getRequestId(),
                    e);
        }
    }

    private FlexlbScheduleProtocol.FlexlbScheduleResponsePB buildErrorResponse(Throwable error) {
        Throwable cause = unwrapCompletion(error);
        if (cause instanceof TimeoutException
                || Status.fromThrowable(cause).getCode() == Status.Code.DEADLINE_EXCEEDED) {
            return buildErrorResponse(
                    StrategyErrorType.BATCH_SLO_EXPIRED.getErrorCode(),
                    "request scheduling deadline exceeded");
        }
        if (cause instanceof InvalidScheduleRequestException invalidRequest) {
            return buildErrorResponse(
                    invalidRequest.errorType.getErrorCode(),
                    invalidRequest.getMessage() != null
                            ? invalidRequest.getMessage()
                            : invalidRequest.errorType.getErrorMsg());
        }
        return buildErrorResponse(
                StrategyErrorType.DISPATCH_FAILED.getErrorCode(),
                cause.getMessage() != null ? cause.getMessage() : "internal scheduling error");
    }

    private static Throwable unwrapCompletion(Throwable error) {
        while ((error instanceof CompletionException || error instanceof ExecutionException)
                && error.getCause() != null) {
            error = error.getCause();
        }
        return error;
    }

    private FlexlbScheduleProtocol.FlexlbScheduleResponsePB buildErrorResponse(
            int code, String message) {
        return FlexlbScheduleProtocol.FlexlbScheduleResponsePB.newBuilder()
                .setSuccess(false)
                .setCode(code)
                .setErrorMessage(message)
                .build();
    }

    private static boolean declinedOwnership(
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response) {
        return !response.getSuccess()
                && response.getCode() == StrategyErrorType.NOT_MASTER.getErrorCode()
                && !response.getEnqueuedByMaster()
                && !response.hasLifecycle()
                && response.getServerStatusCount() == 0
                && response.getAdmissionRejectReasonValue() == 0;
    }

    private void reconcileForwardedRoute(
            String requestId,
            long originalNumericRequestId,
            RequestPhase phase,
            String masterHost,
            FlexlbScheduleProtocol.CancelReasonPB reason,
            io.opentelemetry.context.Context traceContext) {
        if (masterHost == null || masterHost.isBlank()) {
            return;
        }
        FlexlbScheduleProtocol.FlexlbCancelRequestPB.Builder cancelRequest =
                FlexlbScheduleProtocol.FlexlbCancelRequestPB.newBuilder()
                        .setRequestIdStr(requestId)
                        .setReason(reason);
        cancelRequest.setRequestId(originalNumericRequestId);
        if (phase == RequestPhase.ENCODER) {
            cancelRequest.setPhase(FlexlbScheduleProtocol.RequestPhasePB.REQUEST_PHASE_ENCODER);
        }
        try {
            Context.ROOT
                    .call(
                            () ->
                                    grpcForwarder.forwardCompensatingCancelToMaster(
                                            cancelRequest.build(), masterHost, traceContext))
                    .whenComplete(
                            (cancelResult, cancelError) -> {
                                if (cancelError != null) {
                                    Logger.warn(
                                            "FlexlbService.schedule cancellation reconciliation failed, request_id={} master={}",
                                            requestId,
                                            masterHost,
                                            cancelError);
                                } else if (cancelResult == null
                                        || cancelResult.response() == null) {
                                    Logger.warn(
                                            "FlexlbService.schedule cancellation reconciliation incomplete, request_id={} master={} failure={}",
                                            requestId,
                                            masterHost,
                                            cancelResult == null
                                                    ? "MISSING_RESULT"
                                                    : cancelResult.failure());
                                }
                            });
        } catch (Exception error) {
            Logger.warn(
                    "FlexlbService.schedule cancellation reconciliation failed to start, request_id={} master={}",
                    requestId,
                    masterHost,
                    error);
        }
    }

    private boolean requestActive(BalanceContext context) {
        Context inbound = Context.current();
        return !inbound.isCancelled()
                && (inbound.getDeadline() == null || !inbound.getDeadline().isExpired())
                && !context.requestExpired(System.currentTimeMillis());
    }

    private void handleCancelForwardCompletion(
            String requestId,
            FlexlbScheduleProtocol.FlexlbCancelResponsePB localResponse,
            StreamObserver<FlexlbScheduleProtocol.FlexlbCancelResponsePB> responseObserver,
            AtomicBoolean completionClaimed,
            FlexlbGrpcForwarder.CancelForwardResult forwardResult,
            Throwable forwardError) {
        try {
            if (forwardError != null) {
                failCancelOnce(
                        requestId,
                        cancelForwardStatus(failureName(forwardError), "", forwardError),
                        responseObserver,
                        completionClaimed);
                return;
            }

            FlexlbScheduleProtocol.FlexlbCancelResponsePB response =
                    forwardResult == null ? null : forwardResult.response();
            if (response != null) {
                completeCancelOnce(requestId, response, responseObserver, completionClaimed);
                return;
            }

            if (forwardResult != null && !forwardResult.masterFound()) {
                // No Master address was selected and no RPC was attempted.
                completeCancelOnce(requestId, localResponse, responseObserver, completionClaimed);
                return;
            }

            // An attempted cancellation may already be committed by the
            // Master. Never run the reducer locally after this point.
            failCancelOnce(
                    requestId,
                    cancelForwardStatus(
                            forwardResult == null ? "MISSING_RESULT" : forwardResult.failure(),
                            forwardResult == null ? "" : forwardResult.masterHost(),
                            null),
                    responseObserver,
                    completionClaimed);
        } catch (Exception error) {
            failCancelOnce(
                    requestId,
                    cancelForwardStatus(failureName(error), "", error),
                    responseObserver,
                    completionClaimed);
        }
    }

    private void failCancelOnce(
            String requestId,
            Status status,
            StreamObserver<FlexlbScheduleProtocol.FlexlbCancelResponsePB> responseObserver,
            AtomicBoolean completionClaimed) {
        if (!completionClaimed.compareAndSet(false, true)) {
            return;
        }
        try {
            failCancel(status, responseObserver);
        } catch (Exception error) {
            Logger.warn(
                    "FlexlbService.cancel error completion failed, request_id={}",
                    requestId,
                    error);
        }
    }

    private static void failCancel(
            Status status,
            StreamObserver<FlexlbScheduleProtocol.FlexlbCancelResponsePB> responseObserver) {
        responseObserver.onError(status.asRuntimeException());
    }

    private static Status cancelForwardStatus(String failure, String masterHost, Throwable error) {
        Status source = error == null ? Status.UNAVAILABLE : Status.fromThrowable(error);
        Status status =
                source.getCode() == Status.Code.UNKNOWN || source.getCode() == Status.Code.OK
                        ? Status.UNAVAILABLE
                        : source;
        String target = masterHost == null || masterHost.isBlank() ? "" : " at " + masterHost;
        return status.withDescription(
                        "Master cancellation failed"
                                + target
                                + " ("
                                + failure
                                + "); not retried locally")
                .withCause(error);
    }

    private static String failureName(Throwable error) {
        Throwable cause = unwrapCompletion(error);
        Status status = Status.fromThrowable(cause);
        return status.getCode() == Status.Code.UNKNOWN
                ? cause.getClass().getSimpleName()
                : status.getCode().name();
    }

    private void completeCancelOnce(
            String requestId,
            FlexlbScheduleProtocol.FlexlbCancelResponsePB response,
            StreamObserver<FlexlbScheduleProtocol.FlexlbCancelResponsePB> responseObserver,
            AtomicBoolean completionClaimed) {
        if (!completionClaimed.compareAndSet(false, true)) {
            return;
        }
        try {
            completeCancel(response, responseObserver);
        } catch (Exception error) {
            Logger.warn(
                    "FlexlbService.cancel response completion error, request_id={}",
                    requestId,
                    error);
        }
    }

    private static void completeCancel(
            FlexlbScheduleProtocol.FlexlbCancelResponsePB response,
            StreamObserver<FlexlbScheduleProtocol.FlexlbCancelResponsePB> responseObserver) {
        responseObserver.onNext(response);
        responseObserver.onCompleted();
    }

    private FlexlbScheduleProtocol.FlexlbCancelResponsePB cancelLocally(
            FlexlbScheduleProtocol.FlexlbCancelRequestPB request,
            String requestId,
            RequestPhase phase) {
        RequestState snapshot =
                cancelRequestForPhase(
                        requestId,
                        request.getBatchId(),
                        toCancelReason(request.getReason()),
                        phase);
        FlexlbScheduleProtocol.FlexlbCancelResponsePB.Builder response =
                FlexlbScheduleProtocol.FlexlbCancelResponsePB.newBuilder()
                        .setFound(snapshot != null);
        if (snapshot != null) {
            response.setLifecycle(toLifecycleProto(snapshot));
        }
        return response.build();
    }

    private static CancelReason toCancelReason(FlexlbScheduleProtocol.CancelReasonPB reason) {
        return reason == FlexlbScheduleProtocol.CancelReasonPB.CANCEL_REASON_DEADLINE_EXCEEDED
                ? CancelReason.DEADLINE_EXCEEDED
                : CancelReason.CLIENT_CANCELLED;
    }

    private BalanceContext buildContext(FlexlbScheduleProtocol.FlexlbScheduleRequestPB pb) {
        var config = configService.loadBalanceConfig();
        BalanceContext ctx = new BalanceContext(config);
        ctx.setRequestMessageBytes(GrpcServerTimingInterceptor.getRequestMessageBytes());
        ctx.recordRequestTiming(pb.getRequestTimeMs(), null);
        ctx.setTraceContext(entryTraceContext());
        Span span = Span.fromContext(ctx.getTraceContext());
        String requestId;
        try {
            requestId = RequestId.parse(pb);
        } catch (IllegalArgumentException error) {
            throw new InvalidScheduleRequestException(error.getMessage(), error);
        }
        ctx.setOriginalNumericRequestId(pb.getRequestId());
        FlexlbTrace.setRequestAttributes(span, requestId);
        FlexlbTrace.setAttribute(span, FlexlbTrace.SCHEDULE_PRIORITY, (long) pb.getPriority());
        Set<RoleType> requestedRoles = requestedRoles(pb);
        ctx.setRequestedRoles(requestedRoles);
        ServiceRoute modelRoute =
                requestedRoles == null ? configService.modelServiceConfig() : null;
        Set<RoleType> effectiveRoles =
                requestedRoles != null
                        ? requestedRoles
                        : modelRoute == null ? Set.of() : Set.copyOf(modelRoute.getAllRoleTypes());
        if (effectiveRoles.equals(Set.of(RoleType.ENCODER))) {
            ctx.setRequestPhase(RequestPhase.ENCODER);
        }

        if (config.isBatchDispatch() && ctx.getRequestPhase() != RequestPhase.ENCODER) {
            var generateInput = pb.getGenerateInput();
            if (generateInput.isEmpty()) {
                throw new InvalidScheduleRequestException(
                        StrategyErrorType.GENERATE_INPUT_REQUIRED,
                        "generate_input is required for BATCH generation");
            }
            try {
                RequestId.requireMatchingGenerateInput(requestId, generateInput);
            } catch (IllegalArgumentException error) {
                throw new InvalidScheduleRequestException(error.getMessage(), error);
            }
            if (!pb.getVitRouteOnly()) {
                ctx.setGenerateInputPb(generateInput);
            }
        }

        Request request = new Request();
        request.setRequestId(requestId);
        request.setBlockCacheKeys(pb.getBlockCacheKeysList());
        request.setCacheAffinityKeys(pb.getCacheAffinityKeysList());
        request.setVitRouteOnly(pb.getVitRouteOnly());
        if (pb.hasSelectedVit()) {
            var selected = pb.getSelectedVit();
            ServerStatus vit = new ServerStatus();
            vit.setRole(RoleType.VIT.getCode().equals(selected.getRole()) ? RoleType.VIT : null);
            vit.setServerIp(selected.getServerIp());
            vit.setHttpPort(selected.getHttpPort());
            vit.setGrpcPort(selected.getGrpcPort());
            vit.setGroup(selected.getGroup().isEmpty() ? null : selected.getGroup());
            vit.setWorkerGeneration(selected.getWorkerGeneration());
            if (selected.hasEngineIndex()) {
                vit.setEngineIndex(selected.getEngineIndex());
            }
            request.setSelectedVit(vit);
        }
        request.setSeqLen(pb.getSeqLen());
        if (pb.hasEncoderCacheHitLen()) {
            if (pb.getEncoderCacheHitLen() < 0 || pb.getEncoderCacheHitLen() > pb.getSeqLen()) {
                throw new InvalidScheduleRequestException(
                        "encoder_cache_hit_len must be in [0, seq_len]");
            }
            request.setEncoderCacheHitLen(pb.getEncoderCacheHitLen());
        }
        // Keep the wire values for transport compatibility and request
        // observability. FlexLB scheduling expiration is owned by the QUEUE
        // configuration below, not by the caller.
        if (pb.getGenerateTimeout() > 0) {
            request.setGenerateTimeout(pb.getGenerateTimeout());
        }
        request.setRequestTimeMs(pb.getRequestTimeMs());
        request.setMaxNewTokens(pb.getMaxNewTokens());
        request.setNumBeams(pb.getNumBeams());
        request.setForceDisableSpRun(pb.getForceDisableSpRun());
        request.setModel(pb.getModel());
        request.setApiKey(pb.getApiKey());
        request.setCacheKeyBlockSize(pb.getCacheKeyBlockSize());
        request.setBlockSize(pb.getCacheKeyBlockSize());
        if (pb.getBlockCacheKeysCount() > 0 && pb.getCacheKeyBlockSize() <= 0) {
            throw new InvalidScheduleRequestException(
                    "cache_key_block_size must be greater than 0 when block_cache_keys are provided");
        }

        // QUEUE owns one absolute scheduling deadline, measured from FlexLB
        // admission through delivery acknowledgement. DIRECT never queues and
        // therefore has no scheduling timeout. RequestRegistry separately installs
        // inactivity tracking from requestLifecycle.request.timeoutMs in both modes.
        long requestExpiresAtMs =
                config.isQueue()
                        ? config.queueScheduler().resolveExpiresAtMs(ctx.getStartTime())
                        : Long.MAX_VALUE;
        int defaultPriority =
                config.isPriorityOrdering()
                        ? config.priorityOrdering().getDefaultPriority()
                        : PriorityNormalizer.DEFAULT_PRIORITY;
        SchedulingMetadata schedulingMetadata =
                SchedulingMetadata.of(
                        pb.getPriority(),
                        GrpcQosHeaderInterceptor.get(),
                        requestExpiresAtMs,
                        defaultPriority);
        request.setPriority(schedulingMetadata.priority());
        ctx.setRequest(request);
        ctx.setSchedulingMetadata(schedulingMetadata);
        if (!pb.getVitRouteOnly()) {
            requestSchedulerReporter.reportRequest(schedulingMetadata.priority());
        }

        // Capture gRPC server entry time from interceptor context for delay metric splitting
        Long grpcEntryTime = GrpcServerTimingInterceptor.get();
        if (grpcEntryTime != null) {
            ctx.setGrpcEntryTime(grpcEntryTime);
        }
        Long grpcEntryNanos = GrpcServerTimingInterceptor.getNanos();
        if (grpcEntryNanos != null) {
            ctx.setGrpcEntryNanos(grpcEntryNanos);
        }

        return ctx;
    }

    /**
     * Returns null when all configured roles are requested, otherwise the distinct roles.
     * Encoder is normally requested before a separate Generation Schedule call.
     */
    private static Set<RoleType> requestedRoles(
            FlexlbScheduleProtocol.FlexlbScheduleRequestPB request) {
        if (request.getScheduleRolesCount() == 0) {
            return null;
        }
        EnumSet<RoleType> roles = EnumSet.noneOf(RoleType.class);
        for (int role : request.getScheduleRolesValueList()) {
            FlexlbScheduleProtocol.ScheduleRolePB scheduleRole =
                    FlexlbScheduleProtocol.ScheduleRolePB.forNumber(role);
            if (scheduleRole == null) {
                throw new InvalidScheduleRequestException("invalid schedule_roles value: " + role);
            }
            roles.add(
                    switch (scheduleRole) {
                        case SCHEDULE_ROLE_ENCODER -> RoleType.ENCODER;
                        case SCHEDULE_ROLE_PREFILL -> RoleType.PREFILL;
                        case SCHEDULE_ROLE_DECODE -> RoleType.DECODE;
                        case SCHEDULE_ROLE_PDFUSION -> RoleType.PDFUSION;
                        default ->
                                throw new InvalidScheduleRequestException(
                                        "invalid schedule_roles value: " + role);
                    });
        }
        return Set.copyOf(roles);
    }

    private static RequestPhase requestPhase(FlexlbScheduleProtocol.RequestPhasePB phase) {
        return switch (phase) {
            case REQUEST_PHASE_ENCODER -> RequestPhase.ENCODER;
            case REQUEST_PHASE_GENERATION, REQUEST_PHASE_UNSPECIFIED -> RequestPhase.GENERATION;
            default -> throw new IllegalArgumentException("Unsupported request phase: " + phase);
        };
    }

    private boolean shouldForwardToMaster() {
        return masterElectService.isNeedConsistency() && !masterElectService.isMaster();
    }

    /**
     * Signals an invalid scheduling payload before it enters request admission.
     */
    private static final class InvalidScheduleRequestException extends IllegalArgumentException {
        private final StrategyErrorType errorType;

        private InvalidScheduleRequestException(String message) {
            this(StrategyErrorType.INVALID_REQUEST, message);
        }

        private InvalidScheduleRequestException(String message, Throwable cause) {
            super(message, cause);
            this.errorType = StrategyErrorType.INVALID_REQUEST;
        }

        private InvalidScheduleRequestException(StrategyErrorType errorType, String message) {
            super(message);
            this.errorType = errorType;
        }
    }

    /**
     * Runs the compensating cancel once the inbound RPC is cancelled and its original Master is known.
     */
    private static final class ForwardedScheduleCancellation {
        private final AtomicBoolean cancelled = new AtomicBoolean();
        private final AtomicBoolean compensated = new AtomicBoolean();
        private final AtomicReference<Runnable> action = new AtomicReference<>();

        private ForwardedScheduleCancellation(StreamObserver<?> observer) {
            if (observer instanceof ServerCallStreamObserver<?> transport) {
                transport.setOnCancelHandler(this::cancel);
                if (transport.isCancelled()) {
                    cancel();
                }
            }
        }

        private void cancel() {
            cancelled.set(true);
            runIfCancelled();
        }

        private void runIfCancelled() {
            Runnable compensation = action.get();
            if (cancelled.get() && compensation != null && compensated.compareAndSet(false, true)) {
                compensation.run();
            }
        }

        private void bind(Runnable compensation) {
            if (!action.compareAndSet(null, compensation)) {
                throw new IllegalStateException(
                        "Forwarded Schedule already has a cancellation action");
            }
            runIfCancelled();
        }
    }

    private enum ScheduleOrigin {
        FORWARDED_TO_MASTER,
        FORWARD_FAILED,
        LOCAL_MASTER,
        LOCAL_FALLBACK,
        LOCAL_STANDALONE,
        ENTRY_ERROR
    }
}
