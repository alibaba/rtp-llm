package org.flexlb.balance.schedule;

import org.flexlb.balance.request.Response;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.schedule.RequestContext.SelectionAttempt;
import org.flexlb.balance.schedule.ResponseDispatcher.RequestFuture;
import org.flexlb.balance.strategy.SelectionResult;
import org.flexlb.balance.trace.FlexlbTrace;
import org.flexlb.util.Failures;
import org.flexlb.util.Logger;
import org.flexlb.worker.endpoint.CapacityKey;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint.CommitStatus;
import org.flexlb.worker.endpoint.WorkerEventSink;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.Supplier;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkState;

/**
 * Owns pre-commit request registration, scheduling deadlines, selection attempt gating, atomic
 * route commit/rollback, and pre-commit cancellation. Committed routes hand off one-way to
 * {@link RouteExecutionTracker}; scheduling triggers remain with {@link RequestRoutingService} and
 * {@link RequestScheduler}.
 */
public final class RequestLifecycle {
    private final RequestRepository repository;
    private final ExpirationTimer expirationTimer;
    private final ResponseDispatcher responseDispatcher;
    private final RouteExecutionTracker executionTracker;
    private final TheoryCacheHitReporter cacheTrace;
    private final CopyOnWriteArrayList<Consumer<RequestContext>> pendingEndListeners =
            new CopyOnWriteArrayList<>();

    private Throwable processingFailure;

    public RequestLifecycle(
            RequestRepository repository,
            ExpirationTimer expirationTimer,
            ResponseDispatcher responseDispatcher,
            RouteExecutionTracker executionTracker,
            TheoryCacheHitReporter cacheTrace) {
        this.repository = Objects.requireNonNull(repository, "repository");
        this.expirationTimer = Objects.requireNonNull(expirationTimer, "expirationTimer");
        this.responseDispatcher = Objects.requireNonNull(responseDispatcher, "responseDispatcher");
        this.executionTracker = Objects.requireNonNull(executionTracker, "executionTracker");
        this.cacheTrace = Objects.requireNonNull(cacheTrace, "cacheTrace");
    }

    public void addPendingEndListener(Consumer<RequestContext> listener) {
        Objects.requireNonNull(listener, "listener");
        pendingEndListeners.addIfAbsent(listener);
    }

    public void removePendingEndListener(Consumer<RequestContext> listener) {
        if (listener != null) pendingEndListeners.remove(listener);
    }

    public CompletableFuture<Response> register(
            RequestContext request, StrategyErrorType timeoutError, Runnable onRegistered) {
        Objects.requireNonNull(timeoutError, "timeoutError");
        Objects.requireNonNull(onRegistered, "onRegistered");
        boolean registered = false;
        try {
            Response rejection = admissionRejection(request);
            if (rejection != null) return CompletableFuture.completedFuture(rejection);
            if (request.getRequestExpiresAtMs() <= 0L
                    || System.currentTimeMillis() >= request.getRequestExpiresAtMs()) {
                var expired =
                        CompletableFuture.completedFuture(
                                Response.buildErrorResponse(
                                        timeoutError,
                                        "request scheduling deadline has expired before selection"));
                request.setFuture(expired);
                return expired;
            }
            var config = request.getConfig();
            var future =
                    new RequestFuture(
                            responseDispatcher,
                            (kind, response, failure) ->
                                    tryEndPendingRequest(request, kind, response, failure));
            var registration =
                    repository.register(
                            request,
                            this,
                            future,
                            config.getRequestLifecycle().getInactivityTimeoutMs(),
                            timeoutError);
            if (registration != RequestRepository.RegistrationResult.REGISTERED) {
                var error =
                        registration == RequestRepository.RegistrationResult.CLOSED
                                ? StrategyErrorType.SCHEDULER_UNAVAILABLE
                                : StrategyErrorType.INVALID_REQUEST;
                String detail =
                        registration == RequestRepository.RegistrationResult.DUPLICATE_ID
                                ? "duplicate request_id: " + request.getRequestId()
                                : "request registration rejected: " + registration;
                return CompletableFuture.completedFuture(
                        Response.buildErrorResponse(error, detail));
            }
            registered = true;
            FlexlbTrace.setScheduleAttribute(
                    request.telemetry().traceContext(),
                    FlexlbTrace.SCHEDULE_MODE,
                    config.getScheduler().getType().name());
            future.whenComplete(
                    (response, failure) -> {
                        try {
                            if (failure == null && response != null && response.isSuccess()) {
                                cacheTrace.report(request);
                            }
                        } catch (RuntimeException error) {
                            Logger.warn("Route tracing failed", error);
                        } finally {
                            request.releaseSchedulingInput();
                        }
                    });
            expirationTimer.update(request, request.deadlines());
            onRegistered.run();
            if (repository.isClosed()) cancel(request, CancelReason.SHUTDOWN);
            else if (System.currentTimeMillis() >= request.getRequestExpiresAtMs())
                cancel(request, CancelReason.DEADLINE_EXCEEDED);
            return future;
        } catch (RuntimeException failure) {
            var response =
                    Response.buildErrorResponse(
                            StrategyErrorType.DISPATCH_FAILED, failure.getMessage());
            if (registered) {
                failBeforeCommit(request, response);
                return request.getFuture();
            }
            return CompletableFuture.completedFuture(response);
        }
    }

    public RequestState cancel(String id, CancelReason reason) {
        return cancel(id, reason, RequestPhase.GENERATION);
    }

    public RequestState cancel(String id, CancelReason reason, RequestPhase phase) {
        Objects.requireNonNull(reason, "reason");
        var ctx = repository.findActive(id, phase);
        if (repository.isOwnedBy(ctx, this)) {
            var result = cancel(ctx, reason);
            if (result != null) return result;
        }
        return repository.findArchived(id, phase, this);
    }

    public RequestState cancel(RequestContext ctx, CancelReason reason) {
        Objects.requireNonNull(reason, "reason");
        if (ctx == null || !isCurrentRequest(ctx)) return null;
        RequestContext.PendingOutcome pendingOutcome = null;
        boolean delegateToExecution = false;
        synchronized (ctx) {
            if (ctx.phase() == RequestContext.Phase.CLOSED) return ctx.toRequestState();
            if (ctx.activeExecution() != null) {
                delegateToExecution = true;
            } else {
                var diagnostics = buildPendingTimeoutDiagnostics(ctx, reason, reason.getMessage());
                String detail =
                        diagnostics == null
                                ? reason.getMessage()
                                : String.valueOf(diagnostics.get("cause"));
                var endState =
                        reason == CancelReason.DEADLINE_EXCEEDED
                                ? RequestState.State.TIMED_OUT
                                : RequestState.State.CANCELLED;
                pendingOutcome =
                        ctx.endPending(
                                reason,
                                endState,
                                null,
                                errorForCancel(ctx, reason),
                                detail,
                                System.currentTimeMillis());
                if (pendingOutcome != null && diagnostics != null) {
                    ctx.telemetry().setSchedulingDiagnostics(diagnostics);
                }
            }
        }
        if (delegateToExecution) executionTracker.cancel(ctx, reason);
        else applyPendingOutcome(ctx, pendingOutcome);
        return ctx.toRequestState();
    }

    public boolean failBeforeCommit(RequestContext ctx, Response failure) {
        Objects.requireNonNull(failure, "failure");
        checkArgument(!failure.isSuccess(), "failure requires an error response");
        if (!isCurrentRequest(ctx)) return false;
        var outcome =
                ctx.endPending(
                        null,
                        RequestState.State.FAILED,
                        failure,
                        null,
                        failure.getErrorMessage(),
                        System.currentTimeMillis());
        if (outcome == null) return false;
        applyPendingOutcome(ctx, outcome);
        return outcome.won();
    }

    public SelectionAttempt tryBeginSelection(RequestContext request) {
        if (repository.isClosed() || !repository.isOwnedBy(request, this)) return null;
        synchronized (request) {
            return repository.isCurrent(request) ? request.beginRouteSelection() : null;
        }
    }

    /**
     * Confirms endpoint registrations for a selected route and atomically transitions the request
     * to {@link RouteExecutionTracker}. Rolls back the route's endpoint registrations and closes
     * the selection attempt whenever commit does not succeed.
     */
    public RouteCommitResult commitRoute(SelectionAttempt exact, RequestRoute route) {
        Objects.requireNonNull(exact, "exact");
        Objects.requireNonNull(route, "route");
        var request = exact.requestContext();
        checkState(
                Objects.equals(request.currentSelectionAttempt(), exact),
                "route commit requires its current selection");
        checkState(
                Objects.equals(route.requestId(), request.getRequestId()),
                "route belongs to another request");
        boolean committed = false;
        Throwable failure = null;
        try {
            request.telemetry().recordRouteCommitStart(System.nanoTime());
            boolean opened;
            synchronized (request) {
                opened =
                        !repository.isClosed()
                                && repository.isOwnedBy(request, this)
                                && !request.isResponseDone()
                                && request.beginRoutePublication(exact, route);
            }
            if (!opened) {
                return RouteCommitResult.closed();
            }
            WorkerEventSink events =
                    event -> executionTracker.onWorkerRequestEvent(request, route, event);
            if (route.decodeEndpoint() != null) {
                var decodeStatus =
                        route.decodeEndpoint().confirmSelection(route.decodeRegistration(), events);
                if (decodeStatus == CommitStatus.UNAVAILABLE) {
                    return RouteCommitResult.retry(
                            Response.error(StrategyErrorType.NO_DECODE_WORKER));
                }
                if (decodeStatus == CommitStatus.INVALID_REGISTRATION) {
                    return !route.decodeEndpoint().acceptsNewRequests()
                            ? RouteCommitResult.retry(
                                    Response.error(StrategyErrorType.NO_DECODE_WORKER))
                            : RouteCommitResult.rejected(
                                    Response.buildErrorResponse(
                                            StrategyErrorType.DISPATCH_FAILED,
                                            "Selected Decode registration was not valid for"
                                                    + " commit"));
                }
            }
            if (route.encoderEndpoint() != null) {
                var encoderStatus =
                        route.encoderEndpoint()
                                .confirmSelection(route.encoderRegistration(), events);
                if (request.isResponseDone() || request.isCancelled()) {
                    return RouteCommitResult.closed();
                }
                if (encoderStatus == CommitStatus.UNAVAILABLE) {
                    return RouteCommitResult.retry(
                            Response.error(StrategyErrorType.NO_ENCODER_WORKER));
                }
                if (encoderStatus == CommitStatus.INVALID_REGISTRATION) {
                    return RouteCommitResult.rejected(
                            Response.buildErrorResponse(
                                    StrategyErrorType.DISPATCH_FAILED,
                                    "Selected Encoder registration was not valid for commit"));
                }
            }
            if (route.prefillEndpoint() != null) {
                var prefillEndpoint = route.prefillEndpoint();
                var prefillStatus =
                        prefillEndpoint.confirmSelection(
                                route.prefillRegistration(),
                                events,
                                request.getPlacementSequence());
                if (request.isResponseDone() || request.isCancelled()) {
                    return RouteCommitResult.closed();
                }
                if (prefillStatus == CommitStatus.UNAVAILABLE) {
                    return RouteCommitResult.retry(
                            Response.error(
                                    StrategyErrorType.forRole(
                                            prefillEndpoint.getStatus().getRole())));
                }
                if (prefillStatus == CommitStatus.INVALID_REGISTRATION) {
                    return RouteCommitResult.rejected(
                            Response.buildErrorResponse(
                                    StrategyErrorType.DISPATCH_FAILED,
                                    "Selected Prefill registration was not valid for commit"));
                }
            }
            long visibilityAtMs = route.predictedVisibilityAtMs(System.currentTimeMillis());
            synchronized (request) {
                if (!repository.isCurrent(request)
                        || request.isResponseDone()
                        || request.isCancelled()) {
                    return RouteCommitResult.closed();
                }
                var unavailable = RequestRoute.firstUnavailableEndpoint(route.roles());
                if (unavailable != null) {
                    return RouteCommitResult.retry(
                            Response.error(
                                    StrategyErrorType.forRole(unavailable.getStatus().getRole())));
                }
                if (route.decodeEndpoint() != null
                        && !route.decodeEndpoint()
                                .registrationState(route.decodeRegistration())
                                .registered()) {
                    return RouteCommitResult.retry(
                            Response.error(StrategyErrorType.NO_DECODE_WORKER));
                }
                committed =
                        request.tryCommitRoute(
                                exact,
                                route,
                                System.currentTimeMillis(),
                                visibilityAtMs,
                                request.schedulingTimeoutError());
                if (!committed) return RouteCommitResult.closed();
            }
            boolean responseDispatched = false;
            try {
                responseDispatcher.dispatchResponse(
                        request.requestFuture(), route.successResponse());
                responseDispatched = true;
                executionTracker.onRouteCommitted(request);
            } catch (RuntimeException | Error dispatchFailure) {
                if (responseDispatched) {
                    recordFailure(dispatchFailure);
                } else {
                    handlePostCommitDispatchFailure(request, route, dispatchFailure);
                }
            }
            return RouteCommitResult.committed();
        } catch (RuntimeException | Error problem) {
            failure = problem;
            throw problem;
        } finally {
            if (!committed) {
                Throwable cleanup = rollbackRouteAndEndSelection(route, exact);
                if (cleanup != null) recordFailure(cleanup);
                if (failure != null) Failures.append(failure, cleanup);
                else Failures.rethrow(cleanup, "route commit rollback failed");
            }
        }
    }

    public void endSelection(SelectionAttempt exact) {
        endSelection(exact, null);
    }

    public void endSelection(SelectionAttempt exact, Response failure) {
        Objects.requireNonNull(exact, "exact");
        checkArgument(
                failure == null || !failure.isSuccess(),
                "selection failure requires an error response");
        var ctx = exact.requestContext();
        var owner = repository.ownerOf(ctx);
        checkState(
                owner == this || (owner == null && ctx.phase() == RequestContext.Phase.CLOSED),
                "foreign selection");
        var outcome = ctx.finishSelectionWithoutCommit(exact, failure, System.currentTimeMillis());
        if (outcome == RequestContext.PendingOutcome.CLEARED) syncDeadlineTimers(ctx);
        else applyPendingOutcome(ctx, outcome);
    }

    public void cancelActiveRequestsOnShutdown() {
        Throwable failure = null;
        for (var context : repository.snapshotActiveForOwner(this, request -> true)) {
            failure = Failures.run(failure, () -> cancel(context, CancelReason.SHUTDOWN));
        }
        Failures.rethrow(failure, "request shutdown cancellation failed");
    }

    public void closeRemainingRequestsOnShutdown() {
        Throwable failure = null;
        for (var ctx :
                repository.snapshotActiveForOwner(
                        this, request -> request.committedRoute() == null)) {
            failure = Failures.run(failure, () -> shutdownPendingRequest(ctx));
        }
        failure = Failures.run(failure, () -> executionTracker.closeRemainingOnShutdown(this));
        Failures.rethrow(failure, "request shutdown finalization failed");
    }

    public void checkShutdownThread() {
        responseDispatcher.checkShutdownThread();
        executionTracker.checkShutdownThread();
    }

    public synchronized void throwIfRequestFailed() {
        Throwable combined = processingFailure;
        try {
            executionTracker.throwIfFailed();
        } catch (Throwable executionFailure) {
            combined = Failures.append(combined, executionFailure);
        }
        Failures.rethrow(combined, "request processing failed");
    }

    /**
     * Runs one route selection inside {@code attempt}, records routing diagnostics, commits a
     * selected route via {@link #commitRoute}, and rolls back uncommitted selections on abort or
     * failure. Static so mocked lifecycles in tests still execute the shared transaction protocol.
     */
    static SelectionOutcome executeSelection(
            RequestLifecycle lifecycle,
            SelectionAttempt attempt,
            BooleanSupplier stopped,
            Supplier<SelectionResult<RequestRoute, CapacityKey>> select) {
        var request = attempt.requestContext();
        RequestRoute acquired = null;
        Throwable failure = null;
        try {
            var selected = Objects.requireNonNull(select.get(), "routing result");
            if (selected.status() == SelectionResult.Status.SUCCESS) {
                acquired = selected.value();
            }
            request.recordRoutingDiagnostics(attempt, selected.diagnostics());
            if ((stopped != null && stopped.getAsBoolean())
                    || request.isResponseDone()
                    || !request.canPublishRoute(attempt)) {
                return new SelectionOutcome(SelectionResult.closed(), false);
            }
            if (acquired == null) {
                return new SelectionOutcome(selected, false);
            }
            var route = acquired;
            acquired = null;
            var commit = lifecycle.commitRoute(attempt, route);
            var mapped =
                    switch (commit.status()) {
                        case COMMITTED -> SelectionResult.<RequestRoute, CapacityKey>success(route);
                        case RETRY ->
                                SelectionResult.<RequestRoute, CapacityKey>retry(commit.failure());
                        case REJECTED ->
                                SelectionResult.<RequestRoute, CapacityKey>rejected(
                                        commit.failure());
                        case CLOSED -> SelectionResult.<RequestRoute, CapacityKey>closed();
                    };
            return new SelectionOutcome(mapped, true);
        } catch (RuntimeException | Error problem) {
            failure = problem;
            throw problem;
        } finally {
            if (acquired != null) {
                Throwable rollbackFailure = Failures.run(null, acquired::rollbackSelections);
                if (rollbackFailure != null) {
                    var rollbackError =
                            Response.buildErrorResponse(
                                    StrategyErrorType.DISPATCH_FAILED, "route rollback failed");
                    Throwable cleanup =
                            Failures.run(
                                    rollbackFailure,
                                    () -> lifecycle.endSelection(attempt, rollbackError));
                    if (failure != null) Failures.append(failure, cleanup);
                    else Failures.rethrow(cleanup, "selection rollback failed");
                }
            }
        }
    }

    /**
     * Ends an unfinished selection attempt on scope exit, attaching any cleanup failure onto
     * {@code primary} when present.
     */
    static void endSelectionOnExit(
            RequestLifecycle lifecycle,
            SelectionAttempt attempt,
            Throwable primary,
            boolean recordCleanupFailure) {
        Throwable cleanup = Failures.run(null, () -> lifecycle.endSelection(attempt));
        if (recordCleanupFailure && cleanup != null) lifecycle.recordFailure(cleanup);
        if (primary != null) Failures.append(primary, cleanup);
        else Failures.rethrow(cleanup, "selection exit failed");
    }

    synchronized void recordFailure(Throwable failure) {
        processingFailure = Failures.append(processingFailure, failure);
    }

    void onDeadline(ExpirationTimer.Token token, long nowMs) {
        var ctx = token.owner();
        if (!repository.isOwnedBy(ctx, this)) return;
        if (token.kind() != ExpirationTimer.Kind.REQUEST) {
            executionTracker.onExecutionDeadline(token, nowMs);
            return;
        }
        var outcome =
                ctx.recordSchedulingTimeout(
                        token,
                        nowMs,
                        selecting -> {
                            String message =
                                    selecting
                                            ? "request scheduling deadline exceeded during"
                                                    + " admission"
                                            : CancelReason.DEADLINE_EXCEEDED.getMessage();
                            var evidence =
                                    buildPendingTimeoutDiagnostics(
                                            ctx, CancelReason.DEADLINE_EXCEEDED, message);
                            if (evidence != null)
                                ctx.telemetry().setSchedulingDiagnostics(evidence);
                            return evidence == null
                                    ? message
                                    : String.valueOf(evidence.get("cause"));
                        },
                        ctx.schedulingTimeoutError());
        if (outcome == RequestContext.PendingOutcome.RESCHEDULE) {
            syncDeadlineTimers(ctx);
        } else {
            applyPendingOutcome(ctx, outcome);
        }
    }

    void shutdownPendingRequest(RequestContext ctx) {
        if (!isCurrentRequest(ctx)) return;
        var outcome =
                ctx.endPending(
                        null,
                        RequestState.State.FAILED,
                        null,
                        StrategyErrorType.DISPATCH_FAILED,
                        "request scheduler is shutting down",
                        System.currentTimeMillis());
        if (outcome != null && outcome.archived() != null) completePendingArchive(ctx, outcome);
    }

    private void handlePostCommitDispatchFailure(
            RequestContext ctx, RequestRoute route, Throwable failure) {
        recordFailure(failure);
        if (!ctx.isResponseDone()) {
            var errorResponse =
                    Response.buildErrorResponse(
                            StrategyErrorType.DISPATCH_FAILED,
                            "route response failed: " + failure.getMessage());
            var dispatchFailure =
                    Failures.run(
                            null,
                            () ->
                                    responseDispatcher.dispatchResponse(
                                            ctx.requestFuture(), errorResponse));
            if (dispatchFailure != null) {
                recordFailure(dispatchFailure);
                ctx.requestFuture().completeExceptionallyOwned(failure);
            }
        }
        var cleanupFailure =
                Failures.run(
                        null,
                        () ->
                                executionTracker.failCommittedRoute(
                                        ctx, route, "route response failed"));
        if (cleanupFailure != null) recordFailure(cleanupFailure);
    }

    private Throwable rollbackRouteAndEndSelection(RequestRoute route, SelectionAttempt exact) {
        Throwable failure = rollbackSelectedRouteResources(route);
        var rollbackError =
                failure == null
                        ? null
                        : Response.buildErrorResponse(
                                StrategyErrorType.DISPATCH_FAILED, "route rollback failed");
        return Failures.run(failure, () -> endSelection(exact, rollbackError));
    }

    private static Throwable rollbackSelectedRouteResources(RequestRoute route) {
        Throwable failure = null;
        if (route.encoderEndpoint() != null) {
            failure =
                    Failures.run(
                            null,
                            () ->
                                    route.encoderEndpoint()
                                            .releaseRequest(route.encoderRegistration()));
        }
        if (route.prefillEndpoint() != null) {
            failure =
                    Failures.run(
                            failure,
                            () ->
                                    route.prefillEndpoint()
                                            .releaseRequest(route.prefillRegistration()));
        }
        if (route.decodeEndpoint() != null && route.decodeRegistration() != null) {
            failure =
                    Failures.run(
                            failure,
                            () ->
                                    route.decodeEndpoint()
                                            .rollbackSelection(route.decodeRegistration()));
        }
        return failure;
    }

    private boolean tryEndPendingRequest(
            RequestContext ctx,
            RequestFuture.Completion kind,
            Response response,
            Throwable failure) {
        checkState(
                !Thread.holdsLock(ctx), "Future callbacks require the Context lock to be released");
        if (!isCurrentRequest(ctx)) return false;
        boolean cancelled = kind == RequestFuture.Completion.CANCELLATION;
        if (kind == RequestFuture.Completion.RESPONSE
                && (response == null || response.isSuccess())) {
            return false;
        }
        var outcome =
                ctx.endPendingExternal(
                        cancelled ? CancelReason.CLIENT_CANCELLED : null,
                        cancelled ? RequestState.State.CANCELLED : RequestState.State.FAILED,
                        cancelled
                                ? StrategyErrorType.REQUEST_CANCELLED
                                : StrategyErrorType.DISPATCH_FAILED,
                        externalDetail(cancelled, response, failure),
                        System.currentTimeMillis());
        if (outcome == null || !outcome.won()) return false;
        Throwable cleanupFailure;
        if (outcome.archived() != null) {
            cleanupFailure =
                    Failures.run(null, () -> removeAndArchivePending(ctx, outcome.archived()));
        } else {
            cleanupFailure = notifyPendingEnded(ctx, null);
            cleanupFailure = Failures.run(cleanupFailure, () -> syncDeadlineTimers(ctx));
        }
        var future = ctx.requestFuture();
        boolean settled =
                switch (kind) {
                    case RESPONSE -> future.completeOwned(response);
                    case FAILURE -> future.completeExceptionallyOwned(failure);
                    case CANCELLATION -> future.cancelOwned();
                };
        Failures.rethrow(cleanupFailure, "external future cleanup failed");
        return settled;
    }

    private boolean isCurrentRequest(RequestContext ctx) {
        return repository.isOwnedBy(ctx, this);
    }

    private static String externalDetail(boolean cancelled, Response response, Throwable error) {
        if (cancelled) return CancelReason.CLIENT_CANCELLED.getMessage();
        if (error != null) return "external future failure: " + error.getMessage();
        if (response != null && response.getErrorMessage() != null) {
            return response.getErrorMessage();
        }
        return "external future completion";
    }

    private void removeAndArchivePending(RequestContext ctx, RequestState archived) {
        Throwable failure = notifyPendingEnded(ctx, null);
        failure = Failures.run(failure, () -> repository.archive(ctx, archived));
        failure = Failures.run(failure, () -> expirationTimer.remove(ctx));
        Failures.rethrow(failure, "pending request cleanup failed");
    }

    private Throwable notifyPendingEnded(RequestContext ctx, Throwable failure) {
        for (var listener : pendingEndListeners) {
            failure = Failures.run(failure, () -> listener.accept(ctx));
        }
        return failure;
    }

    private void syncDeadlineTimers(RequestContext ctx) {
        Failures.recover(this::recordFailure, () -> expirationTimer.update(ctx, ctx.deadlines()));
    }

    private void applyPendingOutcome(RequestContext ctx, RequestContext.PendingOutcome outcome) {
        if (outcome == null) return;
        if (outcome.archived() != null) {
            completePendingArchive(ctx, outcome);
        } else {
            Throwable failure = notifyPendingEnded(ctx, null);
            syncDeadlineTimers(ctx);
            Failures.rethrow(failure, "pending request removal failed");
        }
    }

    private void completePendingArchive(RequestContext ctx, RequestContext.PendingOutcome outcome) {
        Throwable failure =
                Failures.run(null, () -> removeAndArchivePending(ctx, outcome.archived()));
        if (outcome.responseToDispatch() != null) {
            failure =
                    Failures.run(
                            failure,
                            () ->
                                    responseDispatcher.dispatchResponse(
                                            ctx.requestFuture(), outcome.responseToDispatch()));
        }
        if (failure != null) {
            recordFailure(failure);
            Failures.rethrow(failure, "pending request completion failed");
        }
    }

    private Response admissionRejection(RequestContext request) {
        if (request == null || request.getRequest() == null) {
            return Response.error(StrategyErrorType.INVALID_REQUEST);
        }
        if (repository.isStopping() || repository.isClosed()) {
            return Response.buildErrorResponse(
                    StrategyErrorType.SCHEDULER_UNAVAILABLE,
                    "request scheduler is shutting down and no longer accepts new requests");
        }
        if (request.isRegistered()) {
            return Response.buildErrorResponse(
                    StrategyErrorType.INVALID_REQUEST, "request context is already registered");
        }
        if (request.getSchedulingMetadata() == null) {
            return Response.buildErrorResponse(
                    StrategyErrorType.INVALID_REQUEST, "missing scheduling metadata");
        }
        return null;
    }

    private static StrategyErrorType errorForCancel(RequestContext ctx, CancelReason reason) {
        return switch (reason) {
            case DEADLINE_EXCEEDED -> ctx.schedulingTimeoutError();
            case PRIORITY_PREEMPTED -> StrategyErrorType.PRIORITY_PREEMPTED;
            default -> StrategyErrorType.REQUEST_CANCELLED;
        };
    }

    private static Map<String, Object> buildPendingTimeoutDiagnostics(
            RequestContext request, CancelReason reason, String message) {
        if (reason != CancelReason.DEADLINE_EXCEEDED) return null;
        Map<String, Object> details = new LinkedHashMap<>();
        boolean selecting = request.currentSelectionAttempt() != null;
        details.put("stage", selecting ? "PLACEMENT" : "WAITING_FOR_PLACEMENT");
        details.put("capturedAtMs", System.currentTimeMillis());
        if (selecting) details.put("routingPhase", "SELECTING");
        if (request.telemetry().schedulingDiagnostics() != null) {
            details.put("lastPlacementObservation", request.telemetry().schedulingDiagnostics());
        }
        details.put("cause", message + "; " + details);
        return Collections.unmodifiableMap(details);
    }

    /**
     * Result of {@link #executeSelection}: mapped routing outcome and whether the selection
     * attempt was closed by commit.
     */
    record SelectionOutcome(
            SelectionResult<RequestRoute, CapacityKey> result, boolean selectionClosed) {}

    /**
     * Outcome of committing a selected route into the request lifecycle.
     */
    public record RouteCommitResult(Status status, Response failure) {
        public RouteCommitResult {
            Objects.requireNonNull(status, "status");
        }

        public static RouteCommitResult committed() {
            return new RouteCommitResult(Status.COMMITTED, null);
        }

        public static RouteCommitResult retry(Response failure) {
            return new RouteCommitResult(Status.RETRY, failure);
        }

        public static RouteCommitResult rejected(Response failure) {
            return new RouteCommitResult(
                    Status.REJECTED, Objects.requireNonNull(failure, "failure"));
        }

        public static RouteCommitResult closed() {
            return new RouteCommitResult(Status.CLOSED, null);
        }

        public enum Status {
            COMMITTED,
            RETRY,
            REJECTED,
            CLOSED
        }
    }
}
