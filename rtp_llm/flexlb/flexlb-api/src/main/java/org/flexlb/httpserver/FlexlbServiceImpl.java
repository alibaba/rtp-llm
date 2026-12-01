package org.flexlb.httpserver;

import org.flexlb.engine.grpc.RequestId;
import io.grpc.Context;
import io.grpc.Status;
import io.grpc.stub.ServerCallStreamObserver;
import io.grpc.stub.StreamObserver;
import io.opentelemetry.api.trace.Span;
import org.flexlb.balance.scheduler.CancelReason;
import org.flexlb.balance.scheduler.RequestState;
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
import org.flexlb.dao.route.RoleType;
import org.flexlb.interceptor.GrpcQosHeaderInterceptor;
import org.flexlb.interceptor.GrpcServerTimingInterceptor;
import org.flexlb.interceptor.GrpcTraceInterceptor;
import org.flexlb.schedule.grpc.FlexlbScheduleProtocol;
import org.flexlb.schedule.grpc.FlexlbScheduleProtocol.ScheduleRolePB;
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

import java.net.ConnectException;
import java.net.UnknownHostException;
import java.nio.channels.UnresolvedAddressException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

@Component
public class FlexlbServiceImpl extends FlexlbServiceGrpc.FlexlbServiceImplBase {

    private static final org.slf4j.Logger pvLogger =
            LoggerFactory.getLogger("pvLogger");

    private final RouteService routeService;
    private final MasterElectService masterElectService;
    private final EngineHealthReporter engineHealthReporter;
    private final FlexlbGrpcForwarder grpcForwarder;
    private final ConfigService configService;
    private final BatchSchedulerReporter batchSchedulerReporter;
    private final ServerScheduleLatencyRecorder serverLatencyRecorder;
    private final RequestSchedulerReporter requestSchedulerReporter;

    @Autowired
    public FlexlbServiceImpl(RouteService routeService,
                             LBStatusConsistencyService lbStatusConsistencyService,
                             EngineHealthReporter engineHealthReporter,
                             FlexlbGrpcForwarder grpcForwarder,
                             ConfigService configService,
                             BatchSchedulerReporter batchSchedulerReporter,
                             ServerScheduleLatencyRecorder serverLatencyRecorder,
                             RequestSchedulerReporter requestSchedulerReporter) {
        this(routeService, (MasterElectService) lbStatusConsistencyService,
                engineHealthReporter, grpcForwarder,
                configService, batchSchedulerReporter, serverLatencyRecorder,
                requestSchedulerReporter);
    }

    FlexlbServiceImpl(RouteService routeService,
                      MasterElectService masterElectService,
                      EngineHealthReporter engineHealthReporter,
                      FlexlbGrpcForwarder grpcForwarder,
                      ConfigService configService,
                      BatchSchedulerReporter batchSchedulerReporter,
                      ServerScheduleLatencyRecorder serverLatencyRecorder,
                      RequestSchedulerReporter requestSchedulerReporter) {
        this.routeService = routeService;
        this.masterElectService = masterElectService;
        this.engineHealthReporter = engineHealthReporter;
        this.grpcForwarder = grpcForwarder;
        this.configService = configService;
        this.batchSchedulerReporter = batchSchedulerReporter;
        this.serverLatencyRecorder = serverLatencyRecorder;
        this.requestSchedulerReporter = requestSchedulerReporter;
    }

    @Override
    public void schedule(FlexlbScheduleProtocol.FlexlbScheduleRequestPB request,
                         StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver) {
        FlexlbTrace.event(entryTraceContext(), "flexlb.request.received");
        String requestId = RequestId.parse(request);
        Long interceptedEntryNanos = GrpcServerTimingInterceptor.getNanos();
        serverLatencyRecorder.recordArrival(
                interceptedEntryNanos != null ? interceptedEntryNanos : System.nanoTime());
        ScheduleCompletion completionClaimed = new ScheduleCompletion(responseObserver);
        BalanceContext context = null;
        ScheduleOrigin errorOrigin = ScheduleOrigin.ENTRY_ERROR;

        try {
            context = buildContext(request);
            BalanceContext requestContext = context;
            boolean consistencyEnabled = masterElectService.isNeedConsistency();
            boolean masterAtEntry = consistencyEnabled
                    && masterElectService.isMaster();
            boolean forwardToMaster = consistencyEnabled && !masterAtEntry;
            FlexlbTrace.event(requestContext.getTraceContext(), "flexlb.routing.started",
                    io.opentelemetry.api.common.Attributes.builder()
                            .put("flexlb.forward_to_master", forwardToMaster).build());
            engineHealthReporter.reportArriveDelayTime(requestContext);

            if (forwardToMaster) {
                if (request.getForwardHop() != 0) {
                    completeOnce(RequestId.parse(request), context,
                            notMasterResponse(RequestId.parse(request), isAdmissionRequest(context)),
                            responseObserver, ScheduleOrigin.ENTRY_ERROR, completionClaimed);
                    return;
                }
                errorOrigin = ScheduleOrigin.FORWARDED_TO_MASTER;
                Context callerContext = Context.current();
                grpcForwarder.forwardScheduleToMaster(request).whenComplete((result, error) -> {
                    // The callback may run on another thread; keep the caller's deadline and cancellation.
                    callerContext.run(() -> handleForwardCompletion(
                            requestId, requestContext, responseObserver, completionClaimed, result, error));
                });
                return;
            }

            ScheduleOrigin routeOrigin = consistencyEnabled
                    ? ScheduleOrigin.LOCAL_MASTER
                    : ScheduleOrigin.LOCAL_STANDALONE;
            errorOrigin = routeOrigin;
            routeAndComplete(requestId, requestContext, responseObserver,
                    completionClaimed, routeOrigin);

        } catch (Exception e) {
            Logger.error("FlexlbService.schedule error, request_id={}", RequestId.parse(request), e);
            completeOnce(RequestId.parse(request), context, buildErrorResponse(e),
                    responseObserver, errorOrigin, completionClaimed);
        }
    }

    private FlexlbScheduleProtocol.FlexlbScheduleResponsePB notMasterResponse(String requestId, boolean admissionRequest) {
        RequestState owned = admissionRequest ? routeService.getRequestState(requestId, 0) : null;
        if (owned != null) {
            // A repeated request must not be advertised as unaccepted after leadership changes.
            return buildMasterForwardFailureResponse("REQUEST_ALREADY_OWNED", "")
                    .toBuilder().setLifecycle(toLifecycleProto(owned)).build();
        }
        return FlexlbScheduleProtocol.FlexlbScheduleResponsePB.newBuilder()
                .setCode(StrategyErrorType.NOT_MASTER.getErrorCode())
                .setErrorMessage(StrategyErrorType.NOT_MASTER.getErrorMsg()).build();
    }

    private void handleForwardCompletion(
            String requestId,
            BalanceContext context,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver,
            ScheduleCompletion completionClaimed,
            FlexlbGrpcForwarder.MasterForwardResult forwardResult,
            Throwable forwardError) {
        // Normalize exceptional completion so the routing decision has one input.
        if (forwardError != null) {
            forwardResult = FlexlbGrpcForwarder.MasterForwardResult.failed(forwardError, "");
        } else if (forwardResult == null) {
            forwardResult = FlexlbGrpcForwarder.MasterForwardResult.failed("MISSING_RESULT", "");
        }

        if (shouldScheduleLocally(context, forwardResult)) {
            routeAndComplete(requestId, context, responseObserver, completionClaimed, ScheduleOrigin.LOCAL_FALLBACK);
            return;
        }

        if (isAdmissionRequest(context) && forwardResult.masterFound()
                && !forwardResult.masterHost().isBlank()) {
            String originalMaster = forwardResult.masterHost();
            completionClaimed.bindCancellation(() -> reconcileForwardedRoute(
                    requestId, originalMaster,
                    FlexlbScheduleProtocol.CancelReasonPB.CANCEL_REASON_CLIENT_CANCELLED,
                    context.getTraceContext()));
        }

        if (forwardResult.response() != null) {
            completeOnce(requestId, context, forwardResult.response(),
                    responseObserver, ScheduleOrigin.FORWARDED_TO_MASTER, completionClaimed, forwardResult.masterHost());
            return;
        }

        // No usable master response and local scheduling is not allowed: return the failure.
        var failureResponse = buildMasterForwardFailureResponse(forwardResult.failure(), forwardResult.masterHost());
        if (!requestActive(context)) {
            Context callerContext = Context.current();
            boolean expired = context.requestExpired(System.currentTimeMillis())
                    || (callerContext.getDeadline() != null && callerContext.getDeadline().isExpired());
            if (!expired) {
                failureResponse = failureResponse.toBuilder()
                        .setCode(StrategyErrorType.REQUEST_CANCELLED.getErrorCode()).build();
            }
        }
        completeOnce(requestId, context, failureResponse,
                responseObserver, ScheduleOrigin.FORWARD_FAILED, completionClaimed);
    }

    /** Retry locally only when forwarding could not have admitted the request. */
    boolean shouldScheduleLocally(BalanceContext context, FlexlbGrpcForwarder.MasterForwardResult result) {
        if (result == null || !requestActive(context)) {
            return false;
        }
        var response = result.response();
        if (response != null) {
            return !response.getSuccess()
                    && response.getCode() == StrategyErrorType.NOT_MASTER.getErrorCode()
                    && !response.getEnqueuedByMaster() && !response.hasLifecycle()
                    && response.getServerStatusCount() == 0 && response.getAdmissionRejectReasonValue() == 0;
        }
        if (!result.masterFound()) {
            return true;
        }
        if (result.error() != null && Status.fromThrowable(result.error()).getCode() == Status.Code.UNAVAILABLE) {
            for (Throwable cause = result.error(); cause != null; cause = cause.getCause()) {
                if (cause instanceof ConnectException
                        || cause instanceof UnknownHostException
                        || cause instanceof UnresolvedAddressException) {
                    return true;
                }
            }
        }
        // Disconnects and RPC timeouts may occur after admission; do not replay them.
        return false;
    }

    private boolean requestActive(BalanceContext context) {
        Context inbound = Context.current();
        return !inbound.isCancelled()
                && (inbound.getDeadline() == null || !inbound.getDeadline().isExpired())
                && !context.requestExpired(System.currentTimeMillis());
    }

    private void reconcileForwardedRoute(
            String requestId,
            String masterHost,
            FlexlbScheduleProtocol.CancelReasonPB reason,
            io.opentelemetry.context.Context traceContext) {
        if (masterHost == null || masterHost.isBlank()) {
            return;
        }
        var cancelBuilder =
                FlexlbScheduleProtocol.FlexlbCancelRequestPB.newBuilder()
                        .setRequestIdStr(requestId)
                        .setReason(reason);
        RequestId.canonicalEngineId(requestId).ifPresent(cancelBuilder::setRequestId);
        var cancelRequest = cancelBuilder.build();
        try {
            Context.ROOT.call(() -> grpcForwarder.forwardCompensatingCancelToMaster(
                    cancelRequest, masterHost, traceContext))
                    .whenComplete((cancelResult, cancelError) -> {
                        if (cancelError != null) {
                            Logger.warn(
                                    "FlexlbService.schedule cancellation reconciliation failed, request_id={} master={}",
                                    requestId, masterHost, cancelError);
                        } else if (cancelResult == null || cancelResult.response() == null) {
                            Logger.warn(
                                    "FlexlbService.schedule cancellation reconciliation incomplete, request_id={} master={} failure={}",
                                    requestId, masterHost,
                                    cancelResult == null ? "MISSING_RESULT" : cancelResult.failure());
                        }
                    });
        } catch (Exception error) {
            Logger.warn(
                    "FlexlbService.schedule cancellation reconciliation failed to start, request_id={} master={}",
                    requestId, masterHost, error);
        }
    }

    private void routeAndComplete(
            String requestId,
            BalanceContext context,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver,
            ScheduleCompletion completionClaimed,
            ScheduleOrigin origin) {
        CompletableFuture<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> routeFuture;
        try {
            // route() registers the scheduler owner synchronously. Install the
            // cancellation listener only after that owner exists, so an
            // already-cancelled Context cannot race ahead of registration.
            routeFuture = routeLocally(context);
        } catch (Exception error) {
            Logger.warn("FlexlbService.schedule local route error, request_id={}",
                    requestId, error);
            completeOnce(
                    requestId,
                    context,
                    buildErrorResponse(error),
                    responseObserver,
                    origin,
                    completionClaimed);
            return;
        }
        Context inboundContext = Context.current();
        if (isAdmissionRequest(context)) {
            completionClaimed.bindCancellation(() -> cancelUndeliveredRoute(requestId));
        }
        Context.CancellationListener cancellationListener = ignored -> {
            // grpc-java also cancels a normally completed call's Context with a null
            // cause. Actual transport cancellation has its dedicated handler.
            if (!completionClaimed.transportCancellation || inboundContext.cancellationCause() != null) {
                completionClaimed.cancel();
            }
        };
        inboundContext.addListener(cancellationListener, Runnable::run);
        Runnable removeCancellationListener =
                () -> inboundContext.removeListener(cancellationListener);
        routeFuture.whenComplete((response, routeError) -> {
            try {
                completeOnce(requestId, context,
                        routeError == null ? response : buildErrorResponse(routeError),
                        responseObserver, origin, completionClaimed);
            } finally {
                removeCancellationListener.run();
            }
        });
    }

    private void completeOnce(
            String requestId,
            BalanceContext context,
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver,
            ScheduleOrigin origin,
            ScheduleCompletion completionClaimed) {
        completeOnce(requestId, context, response, responseObserver, origin,
                completionClaimed, "");
    }

    private void completeOnce(
            String requestId,
            BalanceContext context,
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response,
            StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responseObserver,
            ScheduleOrigin origin,
            ScheduleCompletion completion,
            String masterHost) {
        if (!completion.tryRespond()) {
            return;
        }
        try {
            completeSchedule(context, response, responseObserver, origin, masterHost, completion);
        } catch (Exception error) {
            Logger.warn("FlexlbService.schedule response completion error, request_id={}",
                    requestId, error);
        }
    }

    /** Response arbitration and transport cancellation have different completion boundaries. */
    private static final class ScheduleCompletion {
        private final boolean transportCancellation;
        private final AtomicBoolean responseClaimed = new AtomicBoolean();
        private final AtomicBoolean cancelled = new AtomicBoolean();
        private final AtomicBoolean cancellationSettled = new AtomicBoolean();
        private final AtomicReference<Runnable> cancellation = new AtomicReference<>();

        ScheduleCompletion(StreamObserver<?> observer) {
            transportCancellation = observer instanceof ServerCallStreamObserver<?>;
            // Install during the initial method invocation: gRPC freezes this handler
            // after schedule() returns, before asynchronous forwarding may finish.
            if (observer instanceof ServerCallStreamObserver<?> transport) {
                transport.setOnCancelHandler(this::cancel);
                if (transport.isCancelled()) { cancel(); }
            }
        }

        boolean tryRespond() {
            return responseClaimed.compareAndSet(false, true);
        }

        void bindCancellation(Runnable action) {
            if (!cancellation.compareAndSet(null, action)) {
                throw new IllegalStateException("schedule cancellation owner already bound");
            }
            settleCancellation();
        }

        void cancel() {
            cancelled.set(true);
            responseClaimed.set(true);
            settleCancellation();
        }

        private void settleCancellation() {
            Runnable action = cancellation.get();
            if (cancelled.get() && action != null && cancellationSettled.compareAndSet(false, true)) {
                action.run();
            }
        }
    }

    private static String failureName(Throwable error) {
        Throwable cause = unwrapCompletion(error);
        Status status = Status.fromThrowable(cause);
        return status.getCode() == Status.Code.UNKNOWN
                ? cause.getClass().getSimpleName() : status.getCode().name();
    }

    @Override
    public void getRequestState(FlexlbScheduleProtocol.GetRequestStateRequestPB request,
                                StreamObserver<FlexlbScheduleProtocol.GetRequestStateResponsePB> responseObserver) {
        if (request.getPhase() == FlexlbScheduleProtocol.RequestPhasePB.UNRECOGNIZED) {
            responseObserver.onError(Status.INVALID_ARGUMENT.withDescription("Unknown request phase").asRuntimeException());
            return;
        }
        if (request.getPhase() == FlexlbScheduleProtocol.RequestPhasePB.REQUEST_PHASE_ENCODER) {
            responseObserver.onNext(FlexlbScheduleProtocol.GetRequestStateResponsePB.newBuilder().setFound(false).build());
            responseObserver.onCompleted();
            return;
        }
        FlexlbTrace.setRequestAttributes(Span.fromContext(entryTraceContext()), RequestId.parse(request));
        RequestState snapshot = routeService.getRequestState(RequestId.parse(request), request.getBatchId());
        if (snapshot == null && shouldForwardToMaster()) {
            // A caller-runs callback can be a Netty event loop. Never wait here for a remote RPC.
            grpcForwarder.forwardGetRequestStateToMasterAsync(request).whenComplete((forwarded, error) -> {
                var result = error == null && forwarded != null && forwarded.getFound()
                        ? forwarded : FlexlbScheduleProtocol.GetRequestStateResponsePB.newBuilder().setFound(false).build();
                responseObserver.onNext(result);
                responseObserver.onCompleted();
            });
            return;
        }
        FlexlbScheduleProtocol.GetRequestStateResponsePB.Builder response =
                FlexlbScheduleProtocol.GetRequestStateResponsePB.newBuilder().setFound(snapshot != null);
        if (snapshot != null) {
            response.setLifecycle(toLifecycleProto(snapshot));
        }
        responseObserver.onNext(response.build());
        responseObserver.onCompleted();
    }

    /**
     * Reduce one request generation into its cancellation lifecycle.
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
    public void cancel(FlexlbScheduleProtocol.FlexlbCancelRequestPB request,
                       StreamObserver<FlexlbScheduleProtocol.FlexlbCancelResponsePB> responseObserver) {
        if (request.getPhase() == FlexlbScheduleProtocol.RequestPhasePB.UNRECOGNIZED) {
            responseObserver.onError(Status.INVALID_ARGUMENT.withDescription("Unknown request phase").asRuntimeException());
            return;
        }
        if (request.getPhase() == FlexlbScheduleProtocol.RequestPhasePB.REQUEST_PHASE_ENCODER) {
            responseObserver.onNext(FlexlbScheduleProtocol.FlexlbCancelResponsePB.newBuilder().setFound(false).build());
            responseObserver.onCompleted();
            return;
        }
        FlexlbTrace.setRequestAttributes(Span.fromContext(entryTraceContext()), RequestId.parse(request));
        FlexlbScheduleProtocol.FlexlbCancelResponsePB localResponse;
        try {
            localResponse = cancelLocally(request);
        } catch (Exception error) {
            Logger.error("FlexlbService.cancel error, request_id={}",
                    RequestId.parse(request), error);
            try {
                failCancel(
                        Status.INTERNAL
                                .withDescription("Cancellation reducer failed")
                                .withCause(error),
                        responseObserver);
            } catch (Exception completionError) {
                Logger.warn("FlexlbService.cancel error completion failed, request_id={}",
                        RequestId.parse(request), completionError);
            }
            return;
        }

        if (localResponse.getFound()
                || request.getForwardHop() != 0
                || !shouldForwardToMaster()) {
            try {
                completeCancel(localResponse, responseObserver);
            } catch (Exception completionError) {
                Logger.warn("FlexlbService.cancel response completion error, request_id={}",
                        RequestId.parse(request), completionError);
            }
            return;
        }

        AtomicBoolean completionClaimed = new AtomicBoolean(false);
        try {
            grpcForwarder.forwardCancelToMaster(request).whenComplete(
                    (forwardResult, forwardError) -> handleCancelForwardCompletion(
                            request,
                            localResponse,
                            responseObserver,
                            completionClaimed,
                            forwardResult,
                            forwardError));
        } catch (Exception error) {
            failCancelOnce(
                    RequestId.parse(request),
                    cancelForwardStatus(failureName(error), "", error),
                    responseObserver,
                    completionClaimed);
        }
    }

    private void handleCancelForwardCompletion(
            FlexlbScheduleProtocol.FlexlbCancelRequestPB request,
            FlexlbScheduleProtocol.FlexlbCancelResponsePB localResponse,
            StreamObserver<FlexlbScheduleProtocol.FlexlbCancelResponsePB> responseObserver,
            AtomicBoolean completionClaimed,
            FlexlbGrpcForwarder.CancelForwardResult forwardResult,
            Throwable forwardError) {
        try {
            if (forwardError != null) {
                failCancelOnce(
                        RequestId.parse(request),
                        cancelForwardStatus(failureName(forwardError), "", forwardError),
                        responseObserver,
                        completionClaimed);
                return;
            }

            FlexlbScheduleProtocol.FlexlbCancelResponsePB response =
                    forwardResult == null ? null : forwardResult.response();
            if (response != null) {
                completeCancelOnce(
                        RequestId.parse(request), response, responseObserver, completionClaimed);
                return;
            }

            if (forwardResult != null && !forwardResult.masterFound()) {
                // No Master address was selected and no RPC was attempted.
                completeCancelOnce(
                        RequestId.parse(request),
                        localResponse,
                        responseObserver,
                        completionClaimed);
                return;
            }

            // An attempted cancellation may already be committed by the
            // Master. Never run the reducer locally after this point.
            failCancelOnce(
                    RequestId.parse(request),
                    cancelForwardStatus(
                            forwardResult == null
                                    ? "MISSING_RESULT"
                                    : forwardResult.failure(),
                            forwardResult == null
                                    ? ""
                                    : forwardResult.masterHost(),
                            null),
                    responseObserver,
                    completionClaimed);
        } catch (Exception error) {
            failCancelOnce(
                    RequestId.parse(request),
                    cancelForwardStatus(failureName(error), "", error),
                    responseObserver,
                    completionClaimed);
        }
    }

    private FlexlbScheduleProtocol.FlexlbCancelResponsePB cancelLocally(
            FlexlbScheduleProtocol.FlexlbCancelRequestPB request) {
        RequestState snapshot = routeService.cancelRequest(
                RequestId.parse(request),
                request.getBatchId(),
                toCancelReason(request.getReason()));
        FlexlbScheduleProtocol.FlexlbCancelResponsePB.Builder response =
                FlexlbScheduleProtocol.FlexlbCancelResponsePB.newBuilder()
                        .setFound(snapshot != null);
        if (snapshot != null) {
            response.setLifecycle(toLifecycleProto(snapshot));
        }
        return response.build();
    }

    private static CancelReason toCancelReason(
            FlexlbScheduleProtocol.CancelReasonPB reason) {
        return reason == FlexlbScheduleProtocol.CancelReasonPB
                .CANCEL_REASON_DEADLINE_EXCEEDED
                ? CancelReason.DEADLINE_EXCEEDED
                : CancelReason.CLIENT_CANCELLED;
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
            Logger.warn("FlexlbService.cancel response completion error, request_id={}",
                    requestId, error);
        }
    }

    private static void completeCancel(
            FlexlbScheduleProtocol.FlexlbCancelResponsePB response,
            StreamObserver<FlexlbScheduleProtocol.FlexlbCancelResponsePB> responseObserver) {
        responseObserver.onNext(response);
        responseObserver.onCompleted();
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
            Logger.warn("FlexlbService.cancel error completion failed, request_id={}",
                    requestId, error);
        }
    }

    private static void failCancel(
            Status status,
            StreamObserver<FlexlbScheduleProtocol.FlexlbCancelResponsePB> responseObserver) {
        responseObserver.onError(status.asRuntimeException());
    }

    private static Status cancelForwardStatus(
            String failure,
            String masterHost,
            Throwable error) {
        Status source = error == null ? Status.UNAVAILABLE : Status.fromThrowable(error);
        Status status = source.getCode() == Status.Code.UNKNOWN
                || source.getCode() == Status.Code.OK
                ? Status.UNAVAILABLE
                : source;
        String target = masterHost == null || masterHost.isBlank()
                ? ""
                : " at " + masterHost;
        return status
                .withDescription("Master cancellation failed" + target
                        + " (" + failure + "); not retried locally")
                .withCause(error);
    }

    private CompletableFuture<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> routeLocally(BalanceContext ctx) {
        return routeService.route(ctx).thenApply(response -> {
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB.Builder builder =
                    toProtoResponse(response).toBuilder();
            RequestState lifecycle = isAdmissionRequest(ctx) ? routeService.getRequestState(ctx.getRequestId(), 0) : null;
            if (lifecycle != null) {
                builder.setLifecycle(toLifecycleProto(lifecycle));
            }
            return builder.build();
        });
    }

    private void completeSchedule(BalanceContext ctx,
                                  FlexlbScheduleProtocol.FlexlbScheduleResponsePB response,
                                  StreamObserver<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> observer,
                                  ScheduleOrigin origin,
                                  String masterHost,
                                  ScheduleCompletion completion) {
        Throwable observationFailure = null;
        try {
            recordScheduleTrace(ctx, response, origin);
            // Report ACK-to-response time for BATCH path (only when engine ACK was received)
            if (ctx != null && ctx.getAckAtMs() > 0) {
                long ackToResponseMs = System.currentTimeMillis() - ctx.getAckAtMs();
                String prefillIp = "";
                if (ctx.getResponse() != null && ctx.getResponse().getServerStatus() != null) {
                    for (ServerStatus ss : ctx.getResponse().getServerStatus()) {
                        if (ss.getRole() == RoleType.PREFILL) {
                            prefillIp = ss.getServerIp() != null ? ss.getServerIp() : "";
                            break;
                        }
                    }
                }
                batchSchedulerReporter.reportAckToResponseTimeMs(
                        RoleType.PREFILL.name(), prefillIp, ackToResponseMs);
            }
        } catch (RuntimeException | Error failure) {
            // Preserve fatal propagation, after closing the RPC rather than orphaning it.
            observationFailure = failure;
        }
        if (ctx != null) {
            ctx.setSuccess(response.getSuccess());
            if (!response.getSuccess()) {
                ctx.setErrorMessage(response.getErrorMessage());
            }
        }
        Throwable deliveryFailure = null;
        try {
            observer.onNext(response);
            observer.onCompleted();
        } catch (RuntimeException | Error deliveryError) {
            deliveryFailure = deliveryError;
            if (response.getSuccess() && ctx != null && isAdmissionRequest(ctx)) {
                try { completion.cancel(); }
                catch (RuntimeException | Error cleanupError) {
                    if (cleanupError != deliveryError) { deliveryError.addSuppressed(cleanupError); }
                }
            }
            throw deliveryError;
        } finally {
            Throwable reportingFailure = observationFailure;
            try { serverLatencyRecorder.recordCompletion(ctx, System.nanoTime()); }
            catch (RuntimeException | Error failure) { reportingFailure = appendCompletionFailure(reportingFailure, failure); }
            try { if (ctx != null) { logPvRecord(ctx, response, origin); } }
            catch (RuntimeException | Error failure) { reportingFailure = appendCompletionFailure(reportingFailure, failure); }
            if (deliveryFailure != null) {
                appendCompletionFailure(deliveryFailure, reportingFailure);
            } else {
                if (reportingFailure instanceof Error fatal) { throw fatal; }
                if (reportingFailure instanceof RuntimeException failure) { throw failure; }
            }
        }
        if (ctx != null) {
            engineHealthReporter.reportBalancingService(ctx);
            if (!ctx.getRequest().isVitRouteOnly()) {
                reportPrioritySchedule(ctx, response);
            }
        }
    }

    private static Throwable appendCompletionFailure(Throwable first, Throwable next) {
        if (first == null) { return next; }
        if (next != null && first != next) { first.addSuppressed(next); }
        return first;
    }

    private void cancelUndeliveredRoute(String requestId) {
        try {
            routeService.cancelRequest(requestId, 0L, CancelReason.CLIENT_CANCELLED);
        } catch (Exception error) {
            Logger.warn("FlexlbService.schedule cancellation failed, request_id={}",
                    requestId, error);
        }
    }

    private static boolean isAdmissionRequest(BalanceContext ctx) {
        return ctx == null || ctx.getRequest() == null || !ctx.getRequest().isVitRouteOnly();
    }

    private static boolean ownsLocalRoute(ScheduleOrigin origin) {
        return origin == ScheduleOrigin.LOCAL_MASTER
                || origin == ScheduleOrigin.LOCAL_FALLBACK
                || origin == ScheduleOrigin.LOCAL_STANDALONE;
    }

    /** Write one PV record on the node that made the scheduling decision. */
    private void logPvRecord(BalanceContext ctx,
                             FlexlbScheduleProtocol.FlexlbScheduleResponsePB response,
                             ScheduleOrigin origin) {
        if (origin == ScheduleOrigin.FORWARDED_TO_MASTER) {
            return;
        }
        try {
            FlexlbScheduleProtocol.RequestLifecyclePB lifecycle = response.hasLifecycle()
                    ? response.getLifecycle()
                    : FlexlbScheduleProtocol.RequestLifecyclePB.getDefaultInstance();
            PvLogData data = new PvLogData(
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
    private void reportPrioritySchedule(BalanceContext ctx,
                                       FlexlbScheduleProtocol.FlexlbScheduleResponsePB response) {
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
            if (ctx.getResponse() != null && ctx.getResponse().getServerStatus() != null) {
                for (ServerStatus ss : ctx.getResponse().getServerStatus()) {
                    if (ss.getRole() != null && ss.getRole().supportsPrefill()) {
                        selectedPrefill = ss.getServerIp() != null ? ss.getServerIp() : "";
                    } else if (ss.getRole() == RoleType.DECODE) {
                        selectedDecode = ss.getServerIp() != null ? ss.getServerIp() : "";
                    }
                }
            }
            // Keep request summaries at DEBUG while metrics remain always-on.
            String logFormat = "[request-scheduler] request_id={} priority={} seq_len={} max_new_tokens={} "
                    + "request_expires_at_ms={} plan_type={} plan_cost={} "
                    + "victim_count={} selected_prefill={} selected_decode={} failure_reason={} commit_result={}";
            Object[] logArgs = {
                    ctx.getRequestId(), ctx.getPriority(), ctx.getRequest().getSeqLen(),
                    ctx.getRequest().getMaxNewTokens(),
                    ctx.getRequestExpiresAtMs(),
                    ctx.getPlanType(), ctx.getPlanCost(), ctx.getVictimCount(),
                    selectedPrefill, selectedDecode,
                    success ? "" : response.getErrorMessage(),
                    result};
            Logger.debug(logFormat, logArgs);
        } catch (Exception e) {
            Logger.debug("[request-scheduler] schedule observability report failed, request_id={}",
                    ctx.getRequestId(), e);
        }
    }

    private static Throwable unwrapCompletion(Throwable error) {
        while ((error instanceof CompletionException || error instanceof ExecutionException)
                && error.getCause() != null) {
            error = error.getCause();
        }
        return error;
    }

    private FlexlbScheduleProtocol.FlexlbScheduleResponsePB buildErrorResponse(Throwable error) {
        if (error instanceof IllegalArgumentException) {
            return buildErrorResponse(StrategyErrorType.INVALID_REQUEST.getErrorCode(), error.getMessage());
        }
        Throwable cause = unwrapCompletion(error);
        if (cause instanceof TimeoutException
                || Status.fromThrowable(cause).getCode() == Status.Code.DEADLINE_EXCEEDED) {
            return buildErrorResponse(StrategyErrorType.BATCH_SLO_EXPIRED.getErrorCode(),
                    "request scheduling deadline exceeded");
        }
        return buildErrorResponse(StrategyErrorType.DISPATCH_FAILED.getErrorCode(),
                cause.getMessage() != null ? cause.getMessage() : "internal scheduling error");
    }

    private FlexlbScheduleProtocol.FlexlbScheduleResponsePB buildErrorResponse(int code, String message) {
        return FlexlbScheduleProtocol.FlexlbScheduleResponsePB.newBuilder()
                .setSuccess(false)
                .setCode(code)
                .setErrorMessage(message)
                .build();
    }

    private FlexlbScheduleProtocol.FlexlbScheduleResponsePB
    buildMasterForwardFailureResponse(String failure, String masterHost) {
        StrategyErrorType errorType = StrategyErrorType.BATCH_SLO_EXPIRED;
        String detail = "Master scheduling failed (" + failure
                + "); do not retry or route locally";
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

    private BalanceContext buildContext(FlexlbScheduleProtocol.FlexlbScheduleRequestPB pb) {
        var config = configService.loadBalanceConfig();
        BalanceContext ctx = new BalanceContext(config);
        ctx.setTraceContext(entryTraceContext());
        Span span = Span.fromContext(ctx.getTraceContext());
        FlexlbTrace.setRequestAttributes(span, RequestId.parse(pb));
        FlexlbTrace.setAttribute(span, FlexlbTrace.SCHEDULE_PRIORITY, (long) pb.getPriority());

        Request request = new Request();
        request.setRequestId(RequestId.parse(pb));
        for (var role : pb.getScheduleRolesList()) {
            switch (role) {
                case SCHEDULE_ROLE_PREFILL -> request.getRequestedRoles().add(RoleType.PREFILL);
                case SCHEDULE_ROLE_DECODE -> request.getRequestedRoles().add(RoleType.DECODE);
                case SCHEDULE_ROLE_PDFUSION -> request.getRequestedRoles().add(RoleType.PDFUSION);
                default -> throw new IllegalArgumentException("Unsupported schedule role: " + role);
            }
        }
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
            request.setSelectedVit(vit);
        }
        request.setSeqLen(pb.getSeqLen());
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

        // QUEUE owns one absolute scheduling deadline, measured from FlexLB
        // admission through delivery acknowledgement. DIRECT never queues and
        // therefore has no scheduling timeout. RequestRegistry separately installs
        // inactivity tracking from requestLifecycle.request.timeoutMs in both modes.
        long requestExpiresAtMs = config.isQueue()
                ? config.queueScheduler().resolveExpiresAtMs(ctx.getStartTime())
                : Long.MAX_VALUE;
        int defaultPriority = config.isPriorityOrdering()
                ? config.priorityOrdering().getDefaultPriority()
                : PriorityNormalizer.DEFAULT_PRIORITY;
        SchedulingMetadata schedulingMetadata = SchedulingMetadata.of(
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

        if (config.getDispatcher().requiresGenerateInput() && !pb.getGenerateInput().isEmpty()) {
            RequestId.requireMatchingGenerateInput(RequestId.parse(pb), pb.getGenerateInput());
            ctx.setGenerateInputPb(pb.getGenerateInput());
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
        builder.setAdmissionRejectReason(toProtoAdmissionRejectReason(
                response.getAdmissionRejectReason()));
        if (response.getCode() == StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode()
                && response.getExhaustedRole() != null) {
            builder.setExhaustedRole(switch (response.getExhaustedRole()) {
                case VIT -> ScheduleRolePB.SCHEDULE_ROLE_ENCODER;
                case PREFILL -> ScheduleRolePB.SCHEDULE_ROLE_PREFILL;
                case DECODE -> ScheduleRolePB.SCHEDULE_ROLE_DECODE;
                case PDFUSION -> ScheduleRolePB.SCHEDULE_ROLE_PDFUSION;
                case FRONTEND -> ScheduleRolePB.SCHEDULE_ROLE_UNSPECIFIED;
            });
        }

        if (response.getServerStatus() != null) {
            for (ServerStatus ss : response.getServerStatus()) {
                var status = FlexlbScheduleProtocol.FlexlbServerStatusPB.newBuilder()
                        .setRole(ss.getRole().getCode())
                        .setServerIp(ss.getServerIp() != null ? ss.getServerIp() : "")
                        .setHttpPort(ss.getHttpPort())
                        .setGrpcPort(ss.getGrpcPort())
                        .setGroup(ss.getGroup() != null ? ss.getGroup() : "")
                        .setWorkerGeneration(ss.getWorkerGeneration());
                if (ss.getEngineIndex() != null) {
                    status.setEngineIndex(ss.getEngineIndex());
                }
                builder.addServerStatus(status);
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
            case UNSPECIFIED -> FlexlbScheduleProtocol.ScheduleFailureReasonPB
                    .SCHEDULE_FAILURE_REASON_UNSPECIFIED;
        };
    }

    private static io.opentelemetry.context.Context entryTraceContext() {
        io.opentelemetry.context.Context context = GrpcTraceInterceptor.getOtelContext();
        return context != null ? context : io.opentelemetry.context.Context.current();
    }

    private static void recordScheduleTrace(BalanceContext ctx,
            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response, ScheduleOrigin origin) {
        try {
            // Forwarded responses need not populate ctx.response. The wire
            // response is the result actually delivered to this caller.
            io.opentelemetry.context.Context traceContext = ctx == null
                    ? entryTraceContext() : ctx.getTraceContext();
            FlexlbTrace.recordScheduleResponse(traceContext, response.getSuccess(), response.getCode(),
                    origin.name(), response.getErrorMessage());
            FlexlbTrace.setScheduleAttribute(traceContext, FlexlbTrace.SCHEDULE_CODE,
                    (long) response.getCode());
            FlexlbTrace.setScheduleAttribute(traceContext, FlexlbTrace.ENQUEUED_BY_MASTER,
                    response.getEnqueuedByMaster());
            if (response.getSuccess()) {
                for (var server : response.getServerStatusList()) {
                    String address = server.getServerIp() + ":" + server.getHttpPort()
                            + (server.hasEngineIndex() ? "@" + server.getEngineIndex() : "");
                    if (RoleType.PREFILL.getCode().equals(server.getRole())
                            || RoleType.PDFUSION.getCode().equals(server.getRole())) {
                        FlexlbTrace.setScheduleAttribute(traceContext, FlexlbTrace.PREFILL_ADDRESS, address);
                    } else if (RoleType.DECODE.getCode().equals(server.getRole())) {
                        FlexlbTrace.setScheduleAttribute(traceContext, FlexlbTrace.DECODE_ADDRESS, address);
                    } else if (RoleType.VIT.getCode().equals(server.getRole()) && !isAdmissionRequest(ctx)) {
                        FlexlbTrace.setScheduleAttribute(traceContext, FlexlbTrace.VIT_ADDRESS,
                                server.getServerIp() + ":" + server.getGrpcPort());
                    }
                }
            } else {
                String errorType = switch (origin) {
                    case ENTRY_ERROR -> "FLEXLB_INTERNAL_ERROR";
                    case FORWARD_FAILED -> "FLEXLB_FORWARD_FAILED";
                    default -> FlexlbTrace.scheduleFailureType(response.getCode());
                };
                FlexlbTrace.markBusinessError(traceContext, response.getCode(), errorType);
                FlexlbTrace.recordScheduleFailure(traceContext, response.getCode(), errorType,
                        ctx == null ? null : ctx.getSchedulingDiagnostics());
            }
            if (ctx != null && ownsLocalRoute(origin)) {
                FlexlbTrace.setScheduleDuration(traceContext, FlexlbTrace.ROUTE_SUBMIT_MS,
                        ctx.getServiceStartNanos(), ctx.getRouteSubmittedNanos());
                FlexlbTrace.setScheduleDuration(traceContext, FlexlbTrace.BATCH_WAIT_MS,
                        ctx.getRouteSubmittedNanos(), ctx.getBatchDispatchedNanos());
                FlexlbTrace.setScheduleDuration(traceContext, FlexlbTrace.ACK_TO_RESPONSE_MS,
                        ctx.getAckAtNanos(), System.nanoTime());
            }
        } catch (Throwable ignored) {
            // Telemetry must not suppress response publication or cancellation reconciliation.
        }
    }

    private boolean shouldForwardToMaster() {
        return masterElectService.isNeedConsistency()
                && !masterElectService.isMaster();
    }

    private enum ScheduleOrigin {
        FORWARDED_TO_MASTER,
        FORWARD_FAILED,
        LOCAL_MASTER,
        LOCAL_FALLBACK,
        LOCAL_STANDALONE,
        ENTRY_ERROR
    }

    private static FlexlbScheduleProtocol.RequestLifecyclePB toLifecycleProto(
            RequestState snapshot) {
        FlexlbScheduleProtocol.RequestLifecyclePB.Builder lifecycle =
                FlexlbScheduleProtocol.RequestLifecyclePB.newBuilder()
                        .setRequestIdStr(snapshot.requestId())
                        .setState(switch (snapshot.state()) {
                            case QUEUED -> FlexlbScheduleProtocol.RequestStatePB.REQUEST_STATE_QUEUED;
                            case DISPATCHING -> FlexlbScheduleProtocol.RequestStatePB.REQUEST_STATE_DISPATCHING;
                            case ACKNOWLEDGED -> FlexlbScheduleProtocol.RequestStatePB.REQUEST_STATE_ACKNOWLEDGED;
                            case CANCEL_REQUESTED -> FlexlbScheduleProtocol.RequestStatePB.REQUEST_STATE_CANCEL_REQUESTED;
                            case CANCELLED -> FlexlbScheduleProtocol.RequestStatePB.REQUEST_STATE_CANCELLED;
                            case TIMED_OUT -> FlexlbScheduleProtocol.RequestStatePB.REQUEST_STATE_TIMED_OUT;
                            case FAILED -> FlexlbScheduleProtocol.RequestStatePB.REQUEST_STATE_FAILED;
                            case COMPLETED -> FlexlbScheduleProtocol.RequestStatePB.REQUEST_STATE_COMPLETED;
                        });
        RequestId.canonicalEngineId(snapshot.requestId()).ifPresent(lifecycle::setRequestId);
        if (snapshot.batchId() > 0) {
            lifecycle.setBatchId(snapshot.batchId());
        }
        return lifecycle.build();
    }
}
