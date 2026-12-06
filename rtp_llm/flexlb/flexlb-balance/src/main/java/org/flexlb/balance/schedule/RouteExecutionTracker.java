package org.flexlb.balance.schedule;

import org.flexlb.config.service.RoleType;
import org.flexlb.util.Failures;
import org.flexlb.util.Logger;
import org.flexlb.worker.endpoint.RequestEventType;
import org.flexlb.worker.endpoint.WorkerRequestEvent;
import org.flexlb.worker.rpc.EngineGrpcClient;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.StampedLock;
import java.util.function.Predicate;

import static com.google.common.base.Preconditions.checkState;
import static com.google.common.math.LongMath.saturatedAdd;

/**
 * Tracks committed routes after handoff, owning post-commit execution state, worker reports,
 * inactivity/visibility deadlines, remote engine cancellation, and idempotent endpoint release.
 */
public final class RouteExecutionTracker {
    private static final long PREFILL_TO_DECODE_VISIBILITY_WINDOW_MS = 10_000L;

    private final RequestRepository repository;
    private final ExpirationTimer expirationTimer;
    private final EngineRequestCanceller engineRequestCanceller;
    private final ExecutorService requestWork;
    private final StampedLock workLock = new StampedLock();
    private final ThreadLocal<Boolean> executingWork = new ThreadLocal<>();

    private Throwable processingFailure;

    public RouteExecutionTracker(
            RequestRepository repository,
            ExpirationTimer expirationTimer,
            EngineRequestCanceller engineRequestCanceller,
            ExecutorService requestWork) {
        this.repository = Objects.requireNonNull(repository, "repository");
        this.expirationTimer = Objects.requireNonNull(expirationTimer, "expirationTimer");
        this.engineRequestCanceller =
                Objects.requireNonNull(engineRequestCanceller, "engineRequestCanceller");
        this.requestWork = Objects.requireNonNull(requestWork, "requestWork");
    }

    public void awaitWork() {
        checkState(!isExecutingWorkOnCurrentThread(), "execution work cannot wait for itself");
        long stamp = workLock.writeLock();
        workLock.unlockWrite(stamp);
    }

    void onWorkerRequestEvent(RequestContext ctx, RequestRoute route, WorkerRequestEvent event) {
        if (!repository.isCurrent(ctx)) return;
        try {
            RequestState archived = null;
            boolean needsCleanup = false;
            boolean deadlinesChanged = false;
            synchronized (ctx) {
                var e = ctx.activeExecution();
                if (e == null) {
                    ctx.recordEarlyWorkerEvent(route, event);
                    return;
                }
                if (!e.matches(route, event)) return;
                var prevDeadlines = ctx.deadlines();
                e.applyWorkerEvent(event);
                archived = ctx.archiveExecution(e, event.nowMs());
                ctx.refreshDeadlines();
                deadlinesChanged = prevDeadlines != ctx.deadlines();
                needsCleanup = archived == null && e.endState != null;
            }
            boolean async = event.type() == RequestEventType.ENDPOINT_CLOSED;
            if (archived != null) {
                var completedState = archived;
                if (async) submitWork(() -> finishArchive(ctx, route, completedState));
                else runWork(() -> finishArchive(ctx, route, completedState));
            } else if (needsCleanup) {
                if (async) submitWork(() -> reconcileEndingExecution(ctx));
                else runWork(() -> reconcileEndingExecution(ctx));
            } else if (deadlinesChanged) {
                syncDeadlineTimers(ctx);
            }
        } catch (Throwable failure) {
            recordFailure(failure);
            Logger.error("Worker request event processing failed", failure);
        }
    }

    synchronized void throwIfFailed() {
        Failures.rethrow(processingFailure, "request execution tracking failed");
    }

    void onRouteCommitted(RequestContext ctx) {
        if (ctx.phase() == RequestContext.Phase.OPEN) {
            syncDeadlineTimers(ctx);
        } else {
            runWork(() -> reconcileEndingExecution(ctx));
        }
    }

    void checkShutdownThread() {
        checkState(
                !isExecutingWorkOnCurrentThread(),
                "scheduler shutdown cannot wait for its own request work or response callback");
        engineRequestCanceller.checkShutdownThread();
    }

    void cancel(RequestContext ctx, CancelReason reason) {
        transitionExecution(ctx, e -> e.recordCancel(reason, System.currentTimeMillis()));
    }

    void failCommittedRoute(RequestContext ctx, RequestRoute route, String detail) {
        transitionExecution(
                ctx, e -> e.route == route && e.recordFailure(detail, System.currentTimeMillis()));
    }

    void onExecutionDeadline(ExpirationTimer.Token token, long nowMs) {
        var ctx = token.owner();
        if (!repository.isCurrent(ctx)) return;
        boolean reconcile = false;
        synchronized (ctx) {
            var e = ctx.activeExecution();
            if (e == null || !ctx.consumeDeadlineToken(token)) return;
            if (nowMs < token.atMs()) {
                ctx.refreshDeadlines();
            } else if (token.kind() == ExpirationTimer.Kind.VISIBILITY) {
                e.markVisibilityOverdue(nowMs);
                ctx.refreshDeadlines();
            } else if (token.kind() == ExpirationTimer.Kind.INACTIVITY) {
                if (nowMs >= e.inactivityExpiresAtMs()) {
                    String message =
                            "REQUEST_INACTIVE: no matching Engine request status before inactivity"
                                    + " timeout";
                    var evidence = buildDeliveryTimeoutDiagnostics(message);
                    ctx.telemetry().setSchedulingDiagnostics(evidence);
                    e.markInactivityTimeout(String.valueOf(evidence.get("cause")), nowMs);
                    reconcile = true;
                }
                ctx.refreshDeadlines();
            }
        }
        boolean shouldReconcile = reconcile;
        submitWork(
                () -> {
                    if (shouldReconcile) reconcileEndingExecution(ctx);
                    else syncDeadlineTimers(ctx);
                });
    }

    void onEngineCancelReply(
            RequestContext ctx, RequestRoute route, EngineGrpcClient.CancelReply reply) {
        if (reply != EngineGrpcClient.CancelReply.REQUEST_CLEANED) return;
        try {
            transitionExecution(
                    ctx, e -> e.route == route && e.markRemoteCleaned(System.currentTimeMillis()));
        } catch (Throwable failure) {
            recordFailure(failure);
            Logger.error("Remote cleanup reply processing failed", failure);
        }
    }

    void closeRemainingOnShutdown(RequestLifecycle owner) {
        Throwable failure = null;
        for (var ctx :
                repository.snapshotActiveForOwner(
                        owner, request -> request.committedRoute() != null)) {
            failure =
                    Failures.run(
                            failure,
                            () ->
                                    transitionExecution(
                                            ctx,
                                            e -> e.forceEndOnShutdown(System.currentTimeMillis())));
        }
        Failures.rethrow(failure, "execution shutdown finalization failed");
    }

    private void transitionExecution(RequestContext ctx, Predicate<ActiveExecution> transition) {
        if (!repository.isCurrent(ctx)) return;
        boolean changed;
        synchronized (ctx) {
            var e = ctx.activeExecution();
            changed = e != null && transition.test(e);
            if (changed) ctx.refreshDeadlines();
        }
        if (changed) runWork(() -> reconcileEndingExecution(ctx));
    }

    private void runWork(Runnable work) {
        runWithLock(acquireWorkLock(), work);
    }

    private void runWithLock(long stamp, Runnable work) {
        var previous = executingWork.get();
        executingWork.set(Boolean.TRUE);
        try {
            work.run();
        } finally {
            if (previous == null) executingWork.remove();
            else executingWork.set(previous);
            workLock.unlockRead(stamp);
        }
    }

    private long acquireWorkLock() {
        long stamp = workLock.tryReadLock();
        return stamp != 0L ? stamp : workLock.readLock();
    }

    private void reconcileEndingExecution(RequestContext ctx) {
        checkState(!Thread.holdsLock(ctx), "execution cleanup requires Context lock released");
        if (!repository.isCurrent(ctx)) return;
        final RequestRoute route;
        boolean needsCancel = false;
        boolean releaseEncoder = false;
        boolean releasePrefill = false;
        boolean releaseDecode = false;
        synchronized (ctx) {
            var e = ctx.activeExecution();
            if (e == null || e.endState == null) {
                route = null;
            } else {
                route = e.route;
                needsCancel = e.needsEngineCancel();
                releaseEncoder = !e.encoderLocalReleased && route.encoderEndpoint() != null;
                releasePrefill =
                        !e.prefillLocalReleased
                                && route.prefillEndpoint() != null
                                && e.prefillWorkerReleased;
                releaseDecode =
                        !e.decodeLocalReleased
                                && route.decodeEndpoint() != null
                                && route.decodeRegistration() != null
                                && e.prefillWorkerReleased
                                && e.decodeWorkerReleased;
            }
        }
        if (route == null) {
            syncDeadlineTimers(ctx);
            return;
        }
        var targetRoute = route;
        Throwable failure = null;
        if (needsCancel) {
            failure =
                    Failures.run(
                            null,
                            () ->
                                    engineRequestCanceller.cancelRequest(
                                            ctx,
                                            targetRoute,
                                            (r, reply) -> onEngineCancelReply(ctx, r, reply),
                                            this::recordFailure));
        }
        Throwable encoderFailure =
                releaseEncoder
                        ? Failures.run(
                                null,
                                () ->
                                        targetRoute
                                                .encoderEndpoint()
                                                .releaseRequest(targetRoute.encoderRegistration()))
                        : null;
        Throwable prefillFailure =
                releasePrefill
                        ? Failures.run(
                                null,
                                () ->
                                        targetRoute
                                                .prefillEndpoint()
                                                .releaseRequest(targetRoute.prefillRegistration()))
                        : null;
        Throwable decodeFailure =
                releaseDecode
                        ? Failures.run(
                                null,
                                () ->
                                        targetRoute
                                                .decodeEndpoint()
                                                .releaseRequest(targetRoute.decodeRegistration()))
                        : null;
        failure = Failures.append(failure, encoderFailure);
        failure = Failures.append(failure, prefillFailure);
        failure = Failures.append(failure, decodeFailure);

        RequestState archived;
        synchronized (ctx) {
            var e = ctx.activeExecution();
            if (e != null && e.route == targetRoute) {
                e.encoderLocalReleased |= encoderFailure == null && releaseEncoder;
                e.prefillLocalReleased |= prefillFailure == null && releasePrefill;
                e.decodeLocalReleased |= decodeFailure == null && releaseDecode;
                e.updatedAtMs = Math.max(e.updatedAtMs, System.currentTimeMillis());
                archived = ctx.archiveExecution(e, System.currentTimeMillis());
                if (archived == null) ctx.refreshDeadlines();
            } else {
                archived = null;
            }
        }
        if (archived != null) {
            failure = Failures.run(failure, () -> finishArchive(ctx, targetRoute, archived));
        } else {
            failure = Failures.run(failure, () -> expirationTimer.update(ctx, ctx.deadlines()));
        }
        if (failure != null) {
            recordFailure(failure);
            Failures.rethrow(failure, "committed route cleanup failed");
        }
    }

    private void syncDeadlineTimers(RequestContext ctx) {
        Failures.recover(this::recordFailure, () -> expirationTimer.update(ctx, ctx.deadlines()));
    }

    private void finishArchive(RequestContext ctx, RequestRoute route, RequestState archived) {
        Throwable failure = Failures.run(null, () -> engineRequestCanceller.remove(route));
        failure = Failures.run(failure, () -> repository.archive(ctx, archived));
        failure = Failures.run(failure, () -> expirationTimer.remove(ctx));
        Failures.rethrow(failure, "request archive failed");
    }

    private synchronized void recordFailure(Throwable failure) {
        processingFailure = Failures.append(processingFailure, failure);
    }

    private void submitWork(Runnable work) {
        long stamp = acquireWorkLock();
        var claimed = new AtomicBoolean();
        try {
            requestWork.execute(
                    () -> {
                        if (!claimed.compareAndSet(false, true)) return;
                        try {
                            runWithLock(stamp, work);
                        } catch (RuntimeException | Error failure) {
                            recordFailure(failure);
                            Logger.error("Async request work failed", failure);
                        }
                    });
        } catch (RuntimeException | Error failure) {
            if (claimed.compareAndSet(false, true)) workLock.unlockRead(stamp);
            recordFailure(failure);
            throw failure;
        }
    }

    private boolean isExecutingWorkOnCurrentThread() {
        return Boolean.TRUE.equals(executingWork.get());
    }

    private static Map<String, Object> buildDeliveryTimeoutDiagnostics(String message) {
        Map<String, Object> details = new LinkedHashMap<>();
        details.put("stage", "DELIVERY");
        details.put("capturedAtMs", System.currentTimeMillis());
        details.put("cause", message + "; " + details);
        return Collections.unmodifiableMap(details);
    }

    /**
     * Post-commit execution state owned by {@link RouteExecutionTracker} under the request monitor.
     */
    static final class ActiveExecution implements RequestContext.Stage {
        private final RequestRoute route;

        private final long committedAtMs;
        private final long inactivityTimeoutMs;

        private long lastWorkerAtMs;
        private boolean prefillCompleted;
        private boolean decodeAccepted;
        private long visibilityAtMs;
        private boolean visibilityOverdue;
        private boolean inactivityTimedOut;
        private boolean encoderLocalReleased;
        private boolean prefillWorkerReleased;
        private boolean prefillLocalReleased;
        private boolean decodeWorkerReleased;
        private boolean decodeLocalReleased;

        private volatile CancelReason cancellationReason;
        private volatile RequestState.State endState;
        private String endDetail;

        private long updatedAtMs;

        ActiveExecution(
                RequestRoute route,
                long committedAtMs,
                long inactivityTimeoutMs,
                long visibilityAtMs) {
            this.route = route;
            this.committedAtMs = committedAtMs;
            this.inactivityTimeoutMs = inactivityTimeoutMs;
            this.lastWorkerAtMs = committedAtMs;
            this.visibilityAtMs = visibilityAtMs;
            this.updatedAtMs = committedAtMs;
            this.encoderLocalReleased = route.encoderEndpoint() == null;
            this.prefillWorkerReleased = route.prefillEndpoint() == null;
            this.prefillLocalReleased = route.prefillEndpoint() == null;
            this.decodeWorkerReleased = route.decodeRegistration() == null;
            this.decodeLocalReleased = route.decodeRegistration() == null;
        }

        RequestRoute route() {
            return route;
        }

        boolean isEnding() {
            return endState != null;
        }

        CancelReason cancellationReason() {
            return cancellationReason;
        }

        RequestState.State endState() {
            return endState;
        }

        String endDetail() {
            return endDetail;
        }

        long updatedAtMs() {
            return updatedAtMs;
        }

        RequestState.State queryState() {
            return endState != null ? endState : RequestState.State.ACKNOWLEDGED;
        }

        String queryDetail() {
            if (endState != null) return RequestContext.nonNullDetail(endDetail, "request ended");
            return visibilityOverdue
                    ? "SUSPECTED_LOST: request not visible before its deadline"
                    : "delivery acknowledged";
        }

        long visibilityDeadlineMs() {
            return endState == null ? visibilityAtMs : 0L;
        }

        long inactivityDeadlineMs() {
            return inactivityTimedOut ? 0L : inactivityExpiresAtMs();
        }

        long inactivityExpiresAtMs() {
            return saturatedAdd(Math.max(lastWorkerAtMs, committedAtMs), inactivityTimeoutMs);
        }

        boolean isRemoteReleased(RequestRoute expected) {
            return route != expected || (prefillWorkerReleased && decodeWorkerReleased);
        }

        boolean isReadyToArchive() {
            return endState != null
                    && encoderLocalReleased
                    && prefillLocalReleased
                    && decodeLocalReleased;
        }

        boolean needsEngineCancel() {
            return cancellationReason != null
                    && (route.decodeEndpoint() != null || route.prefillEndpoint() != null)
                    && (!prefillWorkerReleased || !decodeWorkerReleased);
        }

        boolean matches(RequestRoute expected, WorkerRequestEvent event) {
            if (route != expected || event.role() == null) return false;
            var type = event.type();
            if (type == RequestEventType.REMOTE_CLEANED || type == RequestEventType.REMOTE_FENCED) {
                return false;
            }
            var selected = route.role(event.role());
            return selected != null
                    && selected.registration() == event.registration()
                    && selected.endpoint() == event.endpoint();
        }

        void applyWorkerEvent(WorkerRequestEvent event) {
            var type = event.type();
            var role = event.role();
            long nowMs = event.nowMs();
            boolean decode = role == RoleType.DECODE;
            if (type != RequestEventType.ENDPOINT_CLOSED) {
                if (decode && !decodeAccepted) {
                    decodeAccepted = true;
                    visibilityAtMs = 0L;
                    visibilityOverdue = false;
                }
                if (role == RoleType.PREFILL
                        && type == RequestEventType.COMPLETED
                        && !prefillCompleted) {
                    prefillCompleted = true;
                    if (!decodeAccepted && route.decodeEndpoint() != null) {
                        visibilityAtMs =
                                saturatedAdd(nowMs, PREFILL_TO_DECODE_VISIBILITY_WINDOW_MS);
                    }
                    visibilityOverdue = false;
                }
                if (nowMs > lastWorkerAtMs) lastWorkerAtMs = nowMs;
            }
            if (type == RequestEventType.COMPLETED
                    || type == RequestEventType.FAILED
                    || type == RequestEventType.PRIORITY_CANCELLED
                    || type == RequestEventType.ENDPOINT_CLOSED) {
                if (decode) {
                    decodeWorkerReleased = true;
                    decodeLocalReleased = true;
                } else if (role == RoleType.ENCODER) {
                    encoderLocalReleased = true;
                } else {
                    prefillWorkerReleased = true;
                    prefillLocalReleased = true;
                }
            }
            boolean finalRole =
                    switch (role) {
                        case DECODE -> true;
                        case PDFUSION, PREFILL -> route.decodeEndpoint() == null;
                        case ENCODER ->
                                route.prefillEndpoint() == null && route.decodeEndpoint() == null;
                        default -> false;
                    };
            if (endState == null) {
                switch (type) {
                    case COMPLETED -> {
                        if (finalRole) {
                            endState = RequestState.State.COMPLETED;
                            endDetail =
                                    RequestContext.nonNullDetail(
                                            event.detail(), "request completed");
                        }
                    }
                    case FAILED -> {
                        endState = RequestState.State.FAILED;
                        endDetail =
                                RequestContext.nonNullDetail(
                                        event.detail(), "worker error code " + event.errorCode());
                    }
                    case PRIORITY_CANCELLED -> {
                        endState = RequestState.State.CANCELLED;
                        endDetail =
                                RequestContext.nonNullDetail(
                                        event.detail(), "preempted request canceled by worker");
                    }
                    case ENDPOINT_CLOSED -> {
                        if (finalRole) {
                            endState = RequestState.State.FAILED;
                            endDetail =
                                    RequestContext.nonNullDetail(event.detail(), "request ended");
                        }
                    }
                    default -> {}
                }
            }
            updatedAtMs = Math.max(updatedAtMs, nowMs);
        }

        boolean recordCancel(CancelReason reason, long nowMs) {
            if (endState != null
                    || cancellationReason != null
                    || reason == CancelReason.DEADLINE_EXCEEDED) {
                return false;
            }
            cancellationReason = reason;
            endState = RequestState.State.CANCELLED;
            endDetail = reason.getMessage();
            updatedAtMs = Math.max(updatedAtMs, nowMs);
            return true;
        }

        boolean recordFailure(String detail, long nowMs) {
            if (endState == null) {
                endState = RequestState.State.FAILED;
                endDetail = RequestContext.nonNullDetail(detail, "request ended");
            }
            if (cancellationReason == null) cancellationReason = CancelReason.SHUTDOWN;
            updatedAtMs = Math.max(updatedAtMs, nowMs);
            return true;
        }

        void markInactivityTimeout(String detail, long nowMs) {
            inactivityTimedOut = true;
            if (cancellationReason == null) cancellationReason = CancelReason.DEADLINE_EXCEEDED;
            if (endState == null) {
                endState = RequestState.State.TIMED_OUT;
                endDetail = RequestContext.nonNullDetail(detail, "request inactive");
            }
            updatedAtMs = Math.max(updatedAtMs, nowMs);
        }

        boolean markRemoteCleaned(long nowMs) {
            boolean changed = !prefillWorkerReleased || !decodeWorkerReleased;
            prefillWorkerReleased = true;
            decodeWorkerReleased = true;
            updatedAtMs = Math.max(updatedAtMs, nowMs);
            return changed && endState != null;
        }

        private boolean forceEndOnShutdown(long nowMs) {
            if (endState == null) {
                endState = RequestState.State.FAILED;
                endDetail = "request scheduler is shutting down";
            }
            prefillWorkerReleased = true;
            decodeWorkerReleased = true;
            updatedAtMs = Math.max(updatedAtMs, nowMs);
            return true;
        }

        private void markVisibilityOverdue(long nowMs) {
            visibilityAtMs = 0L;
            visibilityOverdue = true;
            updatedAtMs = Math.max(updatedAtMs, nowMs);
        }
    }
}
