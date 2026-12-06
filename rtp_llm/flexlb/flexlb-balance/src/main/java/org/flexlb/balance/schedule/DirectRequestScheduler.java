package org.flexlb.balance.schedule;

import org.flexlb.balance.request.Response;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.SelectionResult;
import org.flexlb.util.Logger;
import org.flexlb.worker.endpoint.CapacityKey;
import org.flexlb.worker.endpoint.StrategyErrorType;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.Consumer;
import java.util.function.Supplier;

import static com.google.common.base.Preconditions.checkState;

/**
 * Accepts DIRECT requests and runs endpoint selection and handoff on a bounded fixed pool of
 * daemon platform threads. Pending requests stay with the scheduler until a worker slot opens.
 */
public class DirectRequestScheduler implements RequestScheduler {
    private static final int MAX_SELECTIONS =
            Math.clamp(Runtime.getRuntime().availableProcessors(), 2, 8);
    private static final int MAX_HANDOFF_RETRIES = 1;
    private static final int MAX_PLAN_CONFLICT_RETRIES = 4;

    private final RequestRouteSelector router;
    private final RequestLifecycle lifecycle;
    private final ExecutorService selections =
            Executors.newFixedThreadPool(
                    MAX_SELECTIONS,
                    Thread.ofPlatform().daemon().name("flexlb-direct-", 1).factory());
    private final ThreadLocal<Boolean> selecting = new ThreadLocal<>();
    private final ThreadLocal<RequestContext> activeRequest = new ThreadLocal<>();
    private final LinkedHashSet<RequestContext> pending = new LinkedHashSet<>();
    private final Consumer<RequestContext> pendingEndListener = this::removeRequest;

    private int activeSelections;
    private volatile boolean started;
    private volatile boolean stopped;

    public DirectRequestScheduler(RequestRouteSelector router, RequestLifecycle lifecycle) {
        this.router = Objects.requireNonNull(router, "router");
        this.lifecycle = Objects.requireNonNull(lifecycle, "lifecycle");
        this.lifecycle.addPendingEndListener(pendingEndListener);
    }

    @Override
    public void start() {
        List<RequestContext> batch = null;
        synchronized (pending) {
            if (stopped || started) return;
            started = true;
            while (!pending.isEmpty() && activeSelections < MAX_SELECTIONS) {
                if (batch == null) {
                    batch = new ArrayList<>(Math.min(pending.size(), MAX_SELECTIONS));
                }
                batch.add(pending.removeFirst());
                activeSelections++;
            }
        }
        if (batch != null) {
            for (var request : batch) submitWorker(request);
        }
    }

    @Override
    public void close() {
        stop();
        checkState(awaitStopped(Long.MAX_VALUE), "scheduler cannot wait for its own work");
        selections.close();
    }

    @Override
    public void stop() {
        lifecycle.removePendingEndListener(pendingEndListener);
        synchronized (pending) {
            stopped = true;
            pending.clear();
            if (isIdleLocked()) pending.notifyAll();
        }
    }

    @Override
    public boolean awaitStopped(long deadlineNanos) {
        if (Boolean.TRUE.equals(selecting.get())) return false;
        boolean interrupted = false;
        synchronized (pending) {
            while (!isIdleLocked()) {
                if (deadlineNanos == Long.MAX_VALUE) {
                    try {
                        pending.wait();
                    } catch (InterruptedException e) {
                        interrupted = true;
                    }
                } else {
                    long remaining = deadlineNanos - System.nanoTime();
                    if (remaining <= 0L) {
                        if (interrupted) Thread.currentThread().interrupt();
                        return false;
                    }
                    long millis = remaining / 1_000_000L;
                    int nanos = (int) (remaining % 1_000_000L);
                    try {
                        pending.wait(millis, nanos);
                    } catch (InterruptedException e) {
                        interrupted = true;
                    }
                }
            }
        }
        if (interrupted) Thread.currentThread().interrupt();
        return true;
    }

    @Override
    public void scheduleRequest(RequestContext context) {
        if (context.getConfig().isQueue()) {
            lifecycle.failBeforeCommit(
                    context,
                    Response.buildErrorResponse(
                            StrategyErrorType.DISPATCH_FAILED,
                            "request configuration does not match scheduler mode"));
            return;
        }
        boolean cancelOnShutdown = false;
        boolean dispatchNow = false;
        synchronized (pending) {
            if (!context.canBeginRouteSelection()) return;
            if (stopped) {
                cancelOnShutdown = true;
            } else if (started && pending.isEmpty() && activeSelections < MAX_SELECTIONS) {
                activeSelections++;
                dispatchNow = true;
            } else {
                pending.add(context);
            }
        }
        if (cancelOnShutdown) {
            lifecycle.cancel(context, CancelReason.SHUTDOWN);
        } else if (dispatchNow) {
            submitWorker(context);
        }
    }

    @Override
    public void removeRequest(RequestContext request) {
        if (activeRequest.get() == request) return;
        synchronized (pending) {
            if (pending.remove(request) && isIdleLocked()) pending.notifyAll();
        }
    }

    @Override
    public StrategyErrorType schedulingTimeoutError() {
        return StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED;
    }

    @Override
    public void checkShutdownThread() {
        checkState(
                !Boolean.TRUE.equals(selecting.get()),
                "scheduler shutdown cannot wait for its own routing work");
    }

    protected SelectionResult<RequestRoute, CapacityKey> selectAndPublish(
            RequestContext context,
            Supplier<SelectionResult<RequestRoute, CapacityKey>> selection) {
        var attempt = lifecycle.tryBeginSelection(context);
        if (attempt == null) return SelectionResult.closed();
        boolean selectionClosed = false;
        Throwable failure = null;
        try {
            var outcome = RequestLifecycle.executeSelection(lifecycle, attempt, null, selection);
            selectionClosed = outcome.selectionClosed();
            return normalizeResult(outcome.result());
        } catch (RuntimeException | Error problem) {
            failure = problem;
            throw problem;
        } finally {
            if (!selectionClosed && Objects.equals(context.currentSelectionAttempt(), attempt)) {
                RequestLifecycle.endSelectionOnExit(lifecycle, attempt, failure, true);
            }
        }
    }

    private static SelectionResult<RequestRoute, CapacityKey> normalizeResult(
            SelectionResult<RequestRoute, CapacityKey> result) {
        if (result.status() != SelectionResult.Status.BLOCKED) return result;
        return SelectionResult.rejected(
                result.failure() == null
                        ? Response.buildErrorResponse(
                                StrategyErrorType.forRole(result.blocker().role()),
                                "Selected endpoint rejected route publication: " + result.blocker())
                        : result.failure(),
                result.diagnostics());
    }

    private static boolean isPlanConflict(SelectionResult<RequestRoute, CapacityKey> result) {
        return result.failure() != null
                && result.failure().getCode()
                        == StrategyErrorType.SCHEDULER_PLAN_CONFLICT.getErrorCode();
    }

    private boolean isIdleLocked() {
        return activeSelections == 0 && (!started || stopped || pending.isEmpty());
    }

    private void submitWorker(RequestContext initial) {
        try {
            selections.execute(() -> runWorker(initial));
        } catch (RuntimeException | Error failure) {
            synchronized (pending) {
                activeSelections--;
                if (isIdleLocked()) pending.notifyAll();
            }
            lifecycle.recordFailure(failure);
            lifecycle.failBeforeCommit(initial, Response.error(StrategyErrorType.DISPATCH_FAILED));
            if (failure instanceof Error fatal) throw fatal;
        }
    }

    private void runWorker(RequestContext initial) {
        selecting.set(true);
        RequestContext current = initial;
        try {
            while (current != null) {
                activeRequest.set(current);
                try {
                    dispatchRegistered(current);
                } catch (RuntimeException | Error failure) {
                    lifecycle.recordFailure(failure);
                    throw failure;
                } finally {
                    activeRequest.remove();
                }
                current = pollNextOrReleaseSlot();
            }
        } finally {
            if (current != null) releaseSlotOnAbort();
            selecting.remove();
        }
    }

    private void dispatchRegistered(RequestContext context) {
        Response failure = Response.error(StrategyErrorType.DISPATCH_FAILED);
        try {
            var committed = normalizeResult(selectAndCommit(context));
            failure =
                    switch (committed.status()) {
                        case SUCCESS -> null;
                        case REJECTED, BLOCKED -> committed.failure();
                        case CLOSED -> Response.error(StrategyErrorType.REQUEST_CANCELLED);
                        case RETRY ->
                                committed.failure() != null
                                        ? committed.failure()
                                        : Response.buildErrorResponse(
                                                StrategyErrorType.SCHEDULER_PLAN_CONFLICT,
                                                "Selection requires retry; no detailed failure was"
                                                        + " recorded");
                    };
        } catch (RuntimeException problem) {
            failure =
                    Response.buildErrorResponse(
                            StrategyErrorType.DISPATCH_FAILED,
                            "Selection or publication failed: "
                                    + problem.getClass().getSimpleName()
                                    + ": "
                                    + problem.getMessage());
            Logger.warn("DIRECT admission failed: request_id={}", context.getRequestId(), problem);
        } finally {
            if (failure != null) lifecycle.failBeforeCommit(context, failure);
        }
    }

    private SelectionResult<RequestRoute, CapacityKey> selectAndCommit(RequestContext context) {
        var group = router.resolvePolicyGroup(context);
        int handoffRetries = 0;
        int conflictRetries = 0;
        while (true) {
            var result = selectAndPublish(context, () -> router.selectAndRegister(context, group));
            if (result.status() != SelectionResult.Status.RETRY) return result;
            if (isPlanConflict(result)) {
                if (++conflictRetries <= MAX_PLAN_CONFLICT_RETRIES) continue;
            } else if (++handoffRetries <= MAX_HANDOFF_RETRIES) {
                continue;
            }
            return result;
        }
    }

    private RequestContext pollNextOrReleaseSlot() {
        synchronized (pending) {
            if (!stopped && started && !pending.isEmpty()) {
                return pending.removeFirst();
            }
            activeSelections--;
            if (isIdleLocked()) pending.notifyAll();
            return null;
        }
    }

    private void releaseSlotOnAbort() {
        RequestContext next = null;
        synchronized (pending) {
            if (!stopped && started && !pending.isEmpty()) {
                next = pending.removeFirst();
            } else {
                activeSelections--;
                if (isIdleLocked()) pending.notifyAll();
            }
        }
        if (next != null) submitWorker(next);
    }
}
