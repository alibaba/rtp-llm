package org.flexlb.balance.schedule;

import lombok.AccessLevel;
import lombok.Getter;
import lombok.Setter;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.schedule.ResponseDispatcher.RequestFuture;
import org.flexlb.balance.schedule.RouteExecutionTracker.ActiveExecution;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.AdmissionRejectReason;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerRequest;
import org.flexlb.worker.endpoint.WorkerRequestEvent;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Function;

import static com.google.common.base.Preconditions.checkState;

/**
 * Holds one request's immutable inputs, telemetry, and single mutually exclusive lifecycle stage.
 * Stages advance one way under this monitor: unregistered -> Pending -> ActiveExecution -> Archived
 * (or Pending -> Archived when ended before route commit).
 */
public final class RequestContext implements WorkerRequest {
    private static final AtomicLong SELECTION_IDS = new AtomicLong();

    @Getter private final FlexlbConfig config;
    private final RequestTelemetry telemetry = new RequestTelemetry();

    @Getter private volatile Request request;

    @Getter private long originalNumericRequestId;

    @Getter private RequestPhase phase = RequestPhase.GENERATION;
    @Getter private List<RoleType> requestedRoles = List.of();
    @Getter private volatile SchedulingMetadata schedulingMetadata;
    @Getter private volatile CompletableFuture<Response> future;

    @Getter @Setter private volatile long placementSequence;
    @Getter @Setter private long lastProbeRound;

    @Getter(AccessLevel.PACKAGE)
    @Setter(AccessLevel.PACKAGE)
    private volatile String routingGroup;

    private long inactivityTimeoutMs;

    private volatile Stage stage;
    private ExpirationTimer.Plan deadlines = new ExpirationTimer.Plan(0L, null, null, null);

    public RequestContext(FlexlbConfig config) {
        this.config = Objects.requireNonNull(config, "config");
    }

    public RequestTelemetry telemetry() {
        return telemetry;
    }

    public synchronized void setOriginalNumericRequestId(long id) {
        checkState(!isRegistered(), "registered request identity is immutable");
        originalNumericRequestId = id;
    }

    public synchronized void setPhase(RequestPhase value) {
        checkState(!isRegistered(), "registered request phase is immutable");
        phase = Objects.requireNonNull(value);
    }

    public synchronized void setRequestedRoles(List<RoleType> roles) {
        checkState(!isRegistered(), "registered requested roles are immutable");
        requestedRoles = List.copyOf(roles);
    }

    public synchronized void setRequest(Request value) {
        checkState(
                !(future instanceof RequestFuture) || request == value,
                "registered request inputs are immutable");
        request = Objects.requireNonNull(value, "request");
    }

    public synchronized void setSchedulingMetadata(SchedulingMetadata value) {
        checkState(
                !(future instanceof RequestFuture) || schedulingMetadata == value,
                "registered scheduling metadata is immutable");
        schedulingMetadata = value;
    }

    public synchronized void setFuture(CompletableFuture<Response> value) {
        checkState(
                !(future instanceof RequestFuture) && !(value instanceof RequestFuture)
                        || future == value,
                "registered request future cannot be replaced or rebound");
        future = value;
    }

    public String getRequestId() {
        return request.getRequestId();
    }

    public int getPriority() {
        return schedulingMetadata == null
                ? (request == null ? 0 : request.getRawPriority())
                : schedulingMetadata.priority();
    }

    public long getRequestExpiresAtMs() {
        return Objects.requireNonNull(schedulingMetadata, "scheduling metadata required")
                .expiresAtMs();
    }

    public Response getResponse() {
        var response = future;
        if (response == null) return null;
        try {
            return response.getNow(null);
        } catch (CompletionException | CancellationException failed) {
            return null;
        }
    }

    public boolean isResponseDone() {
        return future != null && future.isDone();
    }

    public synchronized SelectionAttempt currentSelectionAttempt() {
        return stage instanceof Pending p && p.activeSelectionId != 0L
                ? new SelectionAttempt(this, p.activeSelectionId)
                : null;
    }

    public synchronized RequestRoute committedRoute() {
        return stage instanceof ActiveExecution e ? e.route() : null;
    }

    public Phase phase() {
        var current = stage;
        if (current instanceof Archived) return Phase.CLOSED;
        if (current instanceof Pending p)
            return p.pendingEndState != null ? Phase.ENDING : Phase.OPEN;
        if (current instanceof ActiveExecution e) return e.isEnding() ? Phase.ENDING : Phase.OPEN;
        return Phase.OPEN;
    }

    public boolean isCancelled() {
        var current = stage;
        if (current instanceof Pending p) return p.cancelDuringSelection != null;
        if (current instanceof ActiveExecution e) return e.cancellationReason() != null;
        return current instanceof Archived a
                && (a.state().state() == RequestState.State.CANCELLED
                        || a.state().state() == RequestState.State.TIMED_OUT);
    }

    boolean isOpenForPlanning() {
        return stage instanceof Pending p
                && p.pendingEndState == null
                && p.cancelDuringSelection == null;
    }

    synchronized RequestState toRequestState() {
        if (stage instanceof Archived a) return a.state();
        if (stage instanceof Pending p) {
            var state =
                    p.cancelDuringSelection != null
                            ? RequestState.State.CANCEL_REQUESTED
                            : p.pendingEndState != null
                                    ? p.pendingEndState
                                    : RequestState.State.QUEUED;
            String detail =
                    p.pendingEndState != null || p.cancelDuringSelection != null
                            ? nonNullDetail(p.pendingEndDetail, "queued")
                            : "queued";
            return buildState(state, p.updatedAtMs, detail);
        }
        if (stage instanceof ActiveExecution e) {
            return buildState(e.queryState(), e.updatedAtMs(), e.queryDetail());
        }
        return null;
    }

    static String nonNullDetail(String detail, String fallback) {
        return detail == null || detail.isBlank() ? fallback : detail;
    }

    RequestFuture requestFuture() {
        return (RequestFuture) future;
    }

    synchronized ExpirationTimer.Plan deadlines() {
        return deadlines;
    }

    synchronized ActiveExecution activeExecution() {
        return stage instanceof ActiveExecution e ? e : null;
    }

    synchronized CancelReason cancellationReason() {
        if (stage instanceof ActiveExecution e) return e.cancellationReason();
        if (stage instanceof Pending p) return p.cancelDuringSelection;
        if (stage instanceof Archived a) return a.cancellationReason();
        return null;
    }

    synchronized boolean isRemoteReleased(RequestRoute expected) {
        return !(stage instanceof ActiveExecution e) || e.isRemoteReleased(expected);
    }

    synchronized StrategyErrorType schedulingTimeoutError() {
        return stage instanceof Pending p
                ? p.schedulingTimeoutError
                : StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED;
    }

    synchronized void register(
            RequestFuture response,
            long nowMs,
            long inactivityTimeoutMs,
            StrategyErrorType schedulingTimeoutError) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(schedulingMetadata, "scheduling metadata required");
        if (inactivityTimeoutMs <= 0L)
            throw new IllegalArgumentException("positive inactivity timeout required");
        Objects.requireNonNull(getRequestId(), "requestId");
        checkState(!isRegistered(), "request already registered");
        future = response;
        this.inactivityTimeoutMs = inactivityTimeoutMs;
        telemetry.recordRegistered(nowMs);
        stage =
                new Pending(
                        nowMs,
                        schedulingTimeoutError == null
                                ? StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED
                                : schedulingTimeoutError);
        refreshDeadlines();
    }

    boolean isRegistered() {
        return stage != null;
    }

    synchronized void refreshDeadlines() {
        if (stage instanceof Pending p) {
            long requestAt =
                    p.pendingEndState == null && p.cancelDuringSelection == null
                            ? getRequestExpiresAtMs()
                            : 0L;
            deadlines = deadlines.schedule(this, requestAt, 0L, 0L);
        } else if (stage instanceof ActiveExecution e) {
            deadlines =
                    deadlines.schedule(
                            this, 0L, e.visibilityDeadlineMs(), e.inactivityDeadlineMs());
        } else if (stage instanceof Archived) {
            deadlines = deadlines.schedule(this, 0L, 0L, 0L);
        }
    }

    synchronized SelectionAttempt beginRouteSelection() {
        if (!canBeginRouteSelection()) return null;
        long id = SELECTION_IDS.incrementAndGet();
        checkState(id > 0L, "selection id exhausted");
        ((Pending) stage).activeSelectionId = id;
        telemetry.setSchedulingDiagnostics(null);
        return new SelectionAttempt(this, id);
    }

    synchronized boolean canBeginRouteSelection() {
        return stage instanceof Pending p
                && p.activeSelectionId == 0L
                && p.pendingEndState == null
                && p.cancelDuringSelection == null;
    }

    synchronized boolean bindResourceWait(
            SelectionAttempt exact, DecodeEndpoint.ResourceWait wait) {
        if (!(stage instanceof Pending p)
                || !canPublishRoute(exact)
                || isResponseDone()
                || p.resourceWait != null) return false;
        checkState(
                wait.request() == this && wait.selectionId() == exact.id(),
                "foreign resource wait");
        p.resourceWait = wait;
        return true;
    }

    synchronized boolean canPublishRoute(SelectionAttempt exact) {
        return stage instanceof Pending p
                && p.pendingEndState == null
                && p.cancelDuringSelection == null
                && matchesSelection(p, exact);
    }

    synchronized boolean clearResourceWait(DecodeEndpoint.ResourceWait exact) {
        if (!(stage instanceof Pending p) || p.resourceWait != exact) return false;
        p.revokeResourceWait();
        return true;
    }

    synchronized void recordRoutingDiagnostics(
            SelectionAttempt exact, Map<String, Object> diagnostics) {
        if (stage instanceof Pending p
                && matchesSelection(p, exact)
                && p.cancelDuringSelection == null) {
            telemetry.setSchedulingDiagnostics(
                    diagnostics == null ? null : Map.copyOf(diagnostics));
        }
    }

    synchronized boolean beginRoutePublication(SelectionAttempt exact, RequestRoute route) {
        if (!(stage instanceof Pending p) || !canPublishRoute(exact)) return false;
        p.publishingRoute = route;
        p.earlyEvents = null;
        return true;
    }

    synchronized boolean recordEarlyWorkerEvent(RequestRoute route, WorkerRequestEvent event) {
        if (!(stage instanceof Pending p) || p.publishingRoute != route) return false;
        if (p.earlyEvents == null) p.earlyEvents = new ArrayList<>(2);
        p.earlyEvents.add(event);
        return true;
    }

    synchronized boolean tryCommitRoute(
            SelectionAttempt exact,
            RequestRoute acquired,
            long nowMs,
            long predictedVisibilityAtMs,
            StrategyErrorType timeoutError) {
        checkState(Objects.equals(acquired.requestId(), getRequestId()), "foreign route");
        if (!(stage instanceof Pending p) || !canPublishRoute(exact) || p.responseDispatched)
            return false;
        if (getRequestExpiresAtMs() > 0L && nowMs >= getRequestExpiresAtMs()) {
            p.recordPendingEnd(
                    CancelReason.DEADLINE_EXCEEDED,
                    RequestState.State.TIMED_OUT,
                    null,
                    timeoutError == null
                            ? StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED
                            : timeoutError,
                    "request expired before route commit",
                    nowMs);
            p.clearTransientSelectionState();
            refreshDeadlines();
            return false;
        }
        var earlyEvents = p.publishingRoute == acquired ? p.earlyEvents : null;
        p.clearTransientSelectionState();
        var execution =
                new ActiveExecution(acquired, nowMs, inactivityTimeoutMs, predictedVisibilityAtMs);
        if (earlyEvents != null) {
            for (var event : earlyEvents) {
                if (execution.matches(acquired, event)) {
                    execution.applyWorkerEvent(event);
                }
            }
        }
        stage = execution;
        refreshDeadlines();
        return true;
    }

    synchronized PendingOutcome finishSelectionWithoutCommit(
            SelectionAttempt exact, Response failure, long nowMs) {
        if (!(stage instanceof Pending p) || !matchesSelection(p, exact)) return null;
        p.activeSelectionId = 0L;
        p.clearTransientSelectionState();
        if (failure != null && p.pendingEndState == null && p.cancelDuringSelection == null) {
            p.recordPendingEnd(
                    null,
                    RequestState.State.FAILED,
                    failure,
                    null,
                    nonNullDetail(failure.getErrorMessage(), "route publication did not commit"),
                    nowMs);
        }
        if (p.pendingEndState == null) {
            p.updatedAtMs = Math.max(p.updatedAtMs, nowMs);
            refreshDeadlines();
            return PendingOutcome.CLEARED;
        }
        Response toDispatch = p.responseToDispatch();
        return new PendingOutcome(archiveFromPending(p, nowMs), toDispatch, true);
    }

    synchronized PendingOutcome recordSchedulingTimeout(
            ExpirationTimer.Token exact,
            long nowMs,
            Function<Boolean, String> detailProvider,
            StrategyErrorType timeoutError) {
        if (!consumeDeadlineToken(exact) || !(stage instanceof Pending p)) return null;
        if (nowMs < exact.atMs()) {
            refreshDeadlines();
            return PendingOutcome.RESCHEDULE;
        }
        String detail =
                detailProvider != null
                        ? detailProvider.apply(p.activeSelectionId != 0L)
                        : CancelReason.DEADLINE_EXCEEDED.getMessage();
        return endPending(
                CancelReason.DEADLINE_EXCEEDED,
                RequestState.State.TIMED_OUT,
                null,
                timeoutError,
                nonNullDetail(detail, CancelReason.DEADLINE_EXCEEDED.getMessage()),
                nowMs);
    }

    synchronized boolean consumeDeadlineToken(ExpirationTimer.Token exact) {
        if (exact.owner() != this
                || deadlines.token(exact.kind()) != exact
                || stage instanceof Archived) return false;
        deadlines = deadlines.without(exact.kind());
        return true;
    }

    synchronized PendingOutcome endPending(
            CancelReason cancelReason,
            RequestState.State endState,
            Response explicitFailure,
            StrategyErrorType errorType,
            String detail,
            long nowMs) {
        if (!(stage instanceof Pending p)) return null;
        p.revokeResourceWait();
        if (p.pendingEndState == null) {
            p.recordPendingEnd(cancelReason, endState, explicitFailure, errorType, detail, nowMs);
        }
        if (p.activeSelectionId != 0L) {
            refreshDeadlines();
            return new PendingOutcome(null, null, false);
        }
        Response toDispatch = p.responseToDispatch();
        return new PendingOutcome(archiveFromPending(p, nowMs), toDispatch, true);
    }

    /**
     * Records an external caller mutation (cancel, failure, or error response) on the pending
     * future; returns a winning outcome only when no prior end or response dispatch occurred.
     */
    synchronized PendingOutcome endPendingExternal(
            CancelReason cancelReason,
            RequestState.State endState,
            StrategyErrorType errorType,
            String detail,
            long nowMs) {
        if (!(stage instanceof Pending p)) return null;
        if (p.activeSelectionId != 0L && cancelReason == null) return null;
        if (p.responseDispatched || p.pendingEndState != null) return null;
        p.revokeResourceWait();
        p.recordPendingEnd(cancelReason, endState, null, errorType, detail, nowMs);
        if (p.activeSelectionId != 0L) {
            p.responseDispatched = true;
            refreshDeadlines();
            return new PendingOutcome(null, null, true);
        }
        return new PendingOutcome(archiveFromPending(p, nowMs), null, true);
    }

    synchronized RequestState archiveExecution(ActiveExecution execution, long nowMs) {
        if (stage != execution || !execution.isReadyToArchive()) return null;
        var archived =
                buildState(
                        execution.endState(),
                        Math.max(execution.updatedAtMs(), nowMs),
                        nonNullDetail(execution.endDetail(), "request ended"));
        stage = new Archived(archived, execution.cancellationReason());
        refreshDeadlines();
        return archived;
    }

    synchronized void releaseSchedulingInput() {
        if (request != null
                && (!request.getBlockCacheKeys().isEmpty()
                        || !request.getCacheAffinityKeys().isEmpty())) {
            request =
                    request.toBuilder()
                            .blockCacheKeys(List.of())
                            .cacheAffinityKeys(List.of())
                            .build();
        }
    }

    private RequestState archiveFromPending(Pending p, long nowMs) {
        p.responseDispatched = true;
        var archived =
                buildState(
                        p.pendingEndState,
                        Math.max(p.updatedAtMs, nowMs),
                        nonNullDetail(p.pendingEndDetail, "request ended"));
        stage = new Archived(archived, p.cancelDuringSelection);
        refreshDeadlines();
        return archived;
    }

    private RequestState buildState(RequestState.State state, long updatedAtMs, String detail) {
        return new RequestState(
                getRequestId(),
                originalNumericRequestId,
                phase,
                state,
                telemetry.timing().registeredAtMs(),
                updatedAtMs,
                detail);
    }

    private boolean matchesSelection(Pending p, SelectionAttempt exact) {
        return exact != null
                && exact.requestContext() == this
                && p.activeSelectionId != 0L
                && p.activeSelectionId == exact.id();
    }

    private static Response buildErrorResponse(StrategyErrorType error, String detail) {
        var resolved = error == null ? StrategyErrorType.DISPATCH_FAILED : error;
        return resolved == StrategyErrorType.RESOURCE_EXHAUSTED
                ? Response.error(resolved, AdmissionRejectReason.RESOURCE_EXHAUSTED, detail)
                : Response.buildErrorResponse(resolved, detail);
    }

    public enum Phase {
        OPEN,
        ENDING,
        CLOSED
    }

    /**
     * Read-only token identifying one selection attempt on this request.
     */
    public record SelectionAttempt(RequestContext requestContext, long id) {
        public SelectionAttempt {
            Objects.requireNonNull(requestContext, "requestContext");
            if (id <= 0L) throw new IllegalArgumentException("positive selection id required");
        }
    }

    /**
     * Mutually exclusive lifecycle stage owned by {@link RequestContext}: pending selection,
     * committed route execution, or archived end state.
     */
    sealed interface Stage permits Pending, ActiveExecution, Archived {}

    /**
     * Result of a pending-stage end transition indicating the archived state and response to
     * dispatch off the request monitor.
     */
    record PendingOutcome(RequestState archived, Response responseToDispatch, boolean won) {
        static final PendingOutcome RESCHEDULE = new PendingOutcome(null, null, false);
        static final PendingOutcome CLEARED = new PendingOutcome(null, null, true);
    }

    /**
     * Pre-commit request stage tracking the active selection attempt, preemption wait, and
     * deferred cancellation until selection completes or archives.
     */
    private static final class Pending implements Stage {
        private final StrategyErrorType schedulingTimeoutError;

        private long activeSelectionId;
        private DecodeEndpoint.ResourceWait resourceWait;
        private RequestRoute publishingRoute;
        private List<WorkerRequestEvent> earlyEvents;
        private volatile CancelReason cancelDuringSelection;
        private volatile RequestState.State pendingEndState;
        private Response pendingExplicitFailure;
        private StrategyErrorType pendingEndError;
        private String pendingEndDetail;
        private boolean responseDispatched;
        private long updatedAtMs;

        private Pending(long nowMs, StrategyErrorType schedulingTimeoutError) {
            this.updatedAtMs = nowMs;
            this.schedulingTimeoutError = schedulingTimeoutError;
        }

        private void recordPendingEnd(
                CancelReason cancelReason,
                RequestState.State endState,
                Response explicitFailure,
                StrategyErrorType errorType,
                String detail,
                long nowMs) {
            this.cancelDuringSelection = cancelReason;
            this.pendingEndState = endState;
            this.pendingExplicitFailure = explicitFailure;
            this.pendingEndError = errorType;
            this.pendingEndDetail = detail;
            this.updatedAtMs = Math.max(this.updatedAtMs, nowMs);
        }

        private Response responseToDispatch() {
            if (responseDispatched) return null;
            if (cancelDuringSelection == null && pendingExplicitFailure != null) {
                return pendingExplicitFailure;
            }
            return buildErrorResponse(pendingEndError, pendingEndDetail);
        }

        private void clearTransientSelectionState() {
            revokeResourceWait();
            publishingRoute = null;
            earlyEvents = null;
        }

        private void revokeResourceWait() {
            if (resourceWait != null) {
                resourceWait.revoke();
                resourceWait = null;
            }
        }
    }

    private record Archived(RequestState state, CancelReason cancellationReason) implements Stage {}
}
