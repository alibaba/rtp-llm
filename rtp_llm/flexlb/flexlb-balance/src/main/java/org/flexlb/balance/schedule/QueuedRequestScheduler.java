package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.queue.RouteDispatcher;
import org.flexlb.balance.queue.RouteDispatcher.DispatchCandidate;
import org.flexlb.balance.queue.RouteDispatcher.RemovedEntry;
import org.flexlb.balance.queue.SchedulingQueue;
import org.flexlb.balance.queue.SchedulingQueue.WaitScope;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.schedule.RequestContext.SelectionAttempt;
import org.flexlb.balance.strategy.PrefillSelectionStrategy;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.RoleSelection;
import org.flexlb.balance.strategy.SelectionResult;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.util.Failures;
import org.flexlb.util.Logger;
import org.flexlb.worker.endpoint.CapacityKey;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint;

import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.Consumer;
import java.util.function.Predicate;
import java.util.function.Supplier;
import java.util.function.ToIntFunction;

import static com.google.common.base.Preconditions.checkState;
import static org.flexlb.balance.schedule.ScopeThrottleTable.canPlan;
import static org.flexlb.balance.schedule.ScopeThrottleTable.groupMatches;

/**
 * Single-thread, single-lock event loop and request assignment coordinator across the global model
 * queue, {@link RouteDispatcher} dispatch stage, and Decode preemption. Saturated role/group scopes
 * are governed by {@link ScopeThrottleTable} slot budgets and {@link RouteDispatcher} buffer
 * backpressure.
 */
public class QueuedRequestScheduler implements RequestScheduler {
    private static final int MAX_WAKE_CAP = 8;

    private final RequestLifecycle lifecycle;
    private final RequestRepository repository;
    private final RequestRouteSelector router;
    private final RequestPreemption preemption;
    private final SchedulingQueue orderedQueue;
    private final RouteDispatcher dispatcher;
    private final CapacityNotifier capacityNotifier;
    private final ScopeThrottleTable throttles;

    private final int plannerCount;
    private final int decisionBatchSize;
    private final int prefillBufferCap;
    private final double scanBudgetMultiplier;
    private final long capacityCheckIntervalNanos;
    private final boolean priorityOrdering;

    private final ReentrantLock lock = new ReentrantLock();
    private final Condition changed = lock.newCondition();
    private final Map<RequestContext, SchedulingTask> executing = new IdentityHashMap<>();
    private final Map<String, Integer> groupBarrierCache = new HashMap<>();
    private final Set<String> backpressuredGroups = new HashSet<>();
    private final ThreadLocal<Boolean> planningThread = new ThreadLocal<>();
    private final ExecutorService planners;
    private final Thread schedulerThread;
    private final CapacityNotifier.Listener capacityListener = this::onEndpointCapacityChanged;
    private final Consumer<RequestContext> pendingEndListener = this::removeRequest;

    private boolean started;
    private int planExecuting;
    private long preemptionVersion;
    private volatile boolean stopped;

    public QueuedRequestScheduler(
            FlexlbConfig config,
            RequestLifecycle lifecycle,
            RequestRepository repository,
            RequestRouteSelector router,
            RequestPreemption preemption,
            CapacityNotifier capacityNotifier,
            SchedulingQueue queue) {
        this.lifecycle = Objects.requireNonNull(lifecycle, "lifecycle");
        this.repository = Objects.requireNonNull(repository, "repository");
        this.router = router;
        this.preemption = preemption;
        this.orderedQueue = queue;
        var dispatchConfig = config.queueScheduler().getPrefillDispatch();
        this.priorityOrdering = config.isPriorityOrdering();
        this.plannerCount = Math.max(1, config.getInternalRuntime().getQueuePlannerThreads());
        this.decisionBatchSize = Math.max(1, dispatchConfig.getDecisionBatchSize());
        this.throttles =
                new ScopeThrottleTable(
                        queue, priorityOrdering, Math.min(plannerCount, MAX_WAKE_CAP));
        int dispatchMaxConcurrency = Math.min(plannerCount, Math.max(16, decisionBatchSize * 2));
        this.prefillBufferCap = dispatchMaxConcurrency + decisionBatchSize;
        this.dispatcher =
                new RouteDispatcher(dispatchConfig, priorityOrdering, dispatchMaxConcurrency);
        this.capacityNotifier = capacityNotifier;
        this.scanBudgetMultiplier = config.queueScheduler().getScanBudgetMultiplier();
        this.capacityCheckIntervalNanos =
                TimeUnit.MILLISECONDS.toNanos(config.queueScheduler().getCapacityCheckIntervalMs());
        this.planners =
                Executors.newFixedThreadPool(
                        plannerCount,
                        Thread.ofPlatform().daemon().name("flexlb-global-planner-", 1).factory());
        this.schedulerThread =
                Thread.ofPlatform().daemon().name("flexlb-scheduling").unstarted(this::run);
        preemption.setWakeup(this::requestRun);
        capacityNotifier.addListener(capacityListener);
        lifecycle.addPendingEndListener(pendingEndListener);
    }

    @Override
    public void start() {
        lock.lock();
        try {
            if (started || stopped) return;
            started = true;
            schedulerThread.start();
        } finally {
            lock.unlock();
        }
    }

    @Override
    public void scheduleRequest(RequestContext request) {
        if (!request.getConfig().isQueue()) {
            lifecycle.failBeforeCommit(
                    request,
                    Response.buildErrorResponse(
                            StrategyErrorType.DISPATCH_FAILED,
                            "request configuration does not match scheduler mode"));
            return;
        }
        if (request.isResponseDone()) return;
        if (request.getPlacementSequence() == 0L) {
            request.setRoutingGroup(router.resolvePolicyGroup(request));
        }
        boolean accepted;
        lock.lock();
        try {
            accepted = !stopped;
            if (accepted && !request.isResponseDone() && request.isOpenForPlanning()) {
                addOrRestoreLocked(request);
                changed.signal();
            }
        } finally {
            lock.unlock();
        }
        if (!accepted) lifecycle.shutdownPendingRequest(request);
    }

    @Override
    public int queuedRequestCount() {
        return repository.pendingRequestCount();
    }

    @Override
    public int blockedRequestCount() {
        lock.lock();
        try {
            int count = orderedQueue.size() + dispatcher.size();
            for (var req : executing.keySet()) if (orderedQueue.contains(req)) count--;
            for (var work : preemption.pendingWork()) {
                var req = work.selection().requestContext();
                if (!executing.containsKey(req) && orderedQueue.contains(req)) count--;
            }
            return count;
        } finally {
            lock.unlock();
        }
    }

    @Override
    public void close() {
        stop();
        checkState(awaitStopped(Long.MAX_VALUE), "scheduler cannot wait for its own task");
        preemption.close();
    }

    @Override
    public void stop() {
        lifecycle.removePendingEndListener(pendingEndListener);
        capacityNotifier.removeListener(capacityListener);
        Set<RequestContext> abandoned = Collections.newSetFromMap(new IdentityHashMap<>());
        lock.lock();
        try {
            stopped = true;
            abandoned.addAll(orderedQueue.drain());
            abandoned.addAll(dispatcher.drain());
            abandoned.addAll(executing.keySet());
            for (var w : preemption.pendingWork()) abandoned.add(w.selection().requestContext());
            throttles.clear();
            backpressuredGroups.clear();
            changed.signalAll();
            if (!started) planners.shutdown();
        } finally {
            lock.unlock();
        }
        preemption.stopAdmission();
        Throwable failure = null;
        for (var req : abandoned)
            failure = Failures.run(failure, () -> lifecycle.shutdownPendingRequest(req));
        if (failure != null) lifecycle.recordFailure(failure);
    }

    @Override
    public boolean awaitStopped(long deadlineNanos) {
        if (isOnSchedulingThread()) return false;
        boolean interrupted = false;
        try {
            while (schedulerThread.isAlive() || !planners.isTerminated()) {
                long remaining =
                        deadlineNanos == Long.MAX_VALUE
                                ? Long.MAX_VALUE
                                : deadlineNanos - System.nanoTime();
                if (remaining <= 0) return false;
                try {
                    boolean done =
                            schedulerThread.isAlive()
                                    ? schedulerThread.join(Duration.ofNanos(remaining))
                                    : planners.awaitTermination(remaining, TimeUnit.NANOSECONDS);
                    if (!done) return false;
                } catch (InterruptedException ignored) {
                    interrupted = true;
                }
            }
            return true;
        } finally {
            if (interrupted) Thread.currentThread().interrupt();
        }
    }

    @Override
    public void checkShutdownThread() {
        checkState(
                !isOnSchedulingThread(),
                "scheduler shutdown cannot wait for its own scheduling work");
    }

    @Override
    public StrategyErrorType schedulingTimeoutError() {
        return StrategyErrorType.QUEUE_TIMEOUT;
    }

    @Override
    public void removeRequest(RequestContext request) {
        preemption.cancel(request);
        lock.lock();
        try {
            removeQueuedRequestLocked(request);
            changed.signal();
        } finally {
            lock.unlock();
        }
    }

    private void onEndpointCapacityChanged(WorkerEndpoint endpoint) {
        preemption.onCapacityChanged(endpoint);
        var status = endpoint.getStatus();
        RoleType role = status == null ? null : status.getRole();
        String group = status == null ? null : status.topologySnapshot().group();
        PrefillEndpoint.SelectionSnapshot snapshot =
                endpoint instanceof PrefillEndpoint prefill ? prefill.selectionSnapshot() : null;
        boolean closed = !endpoint.acceptsNewRequests();
        int freeSlots =
                role == null || closed ? 0 : ScopeThrottleTable.freeSlotsHint(endpoint, snapshot);
        lock.lock();
        try {
            if (stopped) return;
            int depth = orderedQueue.size() + dispatcher.size();
            boolean wake =
                    role != null
                            && (freeSlots > 0 || closed)
                            && throttles.notifyCapacity(role, group, freeSlots, closed, depth);
            if (snapshot != null) {
                var removed = dispatcher.updateSnapshot(snapshot);
                handleRemovedDispatchEntriesLocked(removed, System.currentTimeMillis());
                wake |= !removed.isEmpty() || dispatcher.hasQueuedWithinConcurrency();
            }
            if (wake || preemption.isChanged(preemptionVersion)) changed.signal();
        } finally {
            lock.unlock();
        }
    }

    private void handleRemovedDispatchEntriesLocked(List<RemovedEntry> removedEntries, long nowMs) {
        for (var removed : removedEntries) {
            var request = removed.request();
            onDispatcherEntryRemovedLocked(removed.group(), SchedulingQueue.priority(request));
            if (!stopped && canPlan(request, nowMs)) addOrRestoreLocked(request);
            else releaseBarrierForDepartedLocked(request, nowMs);
        }
    }

    private void onDispatcherEntryRemovedLocked(String entryGroup, int removedPriority) {
        if (backpressuredGroups.isEmpty()) return;
        boolean rewind = false;
        for (int i = 0; i < (entryGroup == null ? 1 : 2); i++) {
            String g = i == 0 ? null : entryGroup;
            if (backpressuredGroups.contains(g)
                    && (dispatcher.queuedCount(g) < prefillBufferCap
                            || (priorityOrdering
                                    && removedPriority > dispatcher.highestPriority(g)))) {
                backpressuredGroups.remove(g);
                rewind = true;
            }
        }
        if (rewind) orderedQueue.beginScan();
    }

    private void addOrRestoreLocked(RequestContext request) {
        if (orderedQueue.contains(request) || dispatcher.contains(request)) return;
        if (request.getPlacementSequence() == 0L) orderedQueue.add(request);
        else orderedQueue.restore(request);
    }

    private void releaseBarrierForDepartedLocked(RequestContext departed, long nowMs) {
        if (stopped || departed == null) return;
        String group = departed.getRoutingGroup();
        if (router.requiresDecode(departed)) {
            throttles.releaseBarrierForDeparted(RoleType.DECODE, group, departed, nowMs);
        }
        if (departed.getRequest() != null && departed.getRequest().getSelectedVit() != null) {
            throttles.releaseBarrierForDeparted(RoleType.VIT, group, departed, nowMs);
        }
    }

    private void run() {
        long nextCheck = System.nanoTime();
        var checksToSchedule = new ArrayList<RequestPreemption.Work>();
        try {
            while (true) {
                try {
                    long now = System.nanoTime();
                    boolean periodicCheck = now - nextCheck >= 0;
                    List<PrefillEndpoint.SelectionSnapshot> refreshed = List.of();
                    if (periodicCheck) {
                        nextCheck = now + capacityCheckIntervalNanos;
                        refreshed = sampleActiveDispatchSnapshots();
                    }
                    List<SchedulingTask> tasks;
                    lock.lock();
                    try {
                        if (stopped && executing.isEmpty() && preemption.isIdle()) return;
                        if (periodicCheck && !stopped) runPeriodicCheckLocked(refreshed);
                        tasks = chooseTasks(periodicCheck, checksToSchedule);
                        if (tasks.isEmpty()) {
                            boolean hasSlots = !stopped && executing.size() < plannerCount;
                            if (hasSlots
                                    && planExecuting < decisionBatchSize
                                    && orderedQueue.hasUnscannedRequests()) {
                                continue;
                            }
                            long waitUntil =
                                    hasSlots && dispatcher.hasQueuedWithinConcurrency()
                                            ? dispatcher.earliestWakeupNanos(nextCheck)
                                            : nextCheck;
                            long remaining = waitUntil - System.nanoTime();
                            if (remaining > 0) changed.awaitNanos(remaining);
                            continue;
                        }
                    } finally {
                        lock.unlock();
                    }
                    for (var task : tasks) submit(task);
                } catch (InterruptedException ignored) {
                    // Check shutdown and newly ready work after interruption.
                } catch (RuntimeException | Error failure) {
                    Logger.error("Queue scheduling failed", failure);
                    lifecycle.recordFailure(failure);
                    stop();
                }
            }
        } finally {
            planners.shutdown();
        }
    }

    private List<PrefillEndpoint.SelectionSnapshot> sampleActiveDispatchSnapshots() {
        List<PrefillEndpoint> active;
        lock.lock();
        try {
            active = stopped ? List.of() : dispatcher.activeEndpoints();
        } finally {
            lock.unlock();
        }
        if (active.isEmpty()) return List.of();
        var snapshots = new ArrayList<PrefillEndpoint.SelectionSnapshot>(active.size());
        for (var prefill : active) snapshots.add(prefill.selectionSnapshot());
        return snapshots;
    }

    private void runPeriodicCheckLocked(List<PrefillEndpoint.SelectionSnapshot> refreshed) {
        long nowNanos = System.nanoTime();
        long nowMs = System.currentTimeMillis();
        handleRemovedDispatchEntriesLocked(dispatcher.drainExpired(nowNanos), nowMs);
        for (var snap : refreshed) {
            handleRemovedDispatchEntriesLocked(dispatcher.updateSnapshot(snap), nowMs);
        }
        backpressuredGroups.clear();
        orderedQueue.beginScan();
        var preemptionWork = preemption.pendingWork();
        throttles.preparePeriodicProbes(
                w -> canScheduleLocked(w, preemptionWork, nowMs),
                s -> countExecutingForScopeLocked(s) > 0,
                s -> scopeBarrierLocked(s, preemptionWork, nowMs));
    }

    private boolean canScheduleLocked(
            RequestContext request, List<RequestPreemption.Work> preemptionWork, long nowMs) {
        return !executing.containsKey(request)
                && !hasPendingPreemption(request, preemptionWork)
                && canPlan(request, nowMs);
    }

    private static boolean hasPendingPreemption(
            RequestContext request, List<RequestPreemption.Work> preemptionWork) {
        for (var w : preemptionWork) if (w.selection().requestContext() == request) return true;
        return false;
    }

    private int countExecutingForScopeLocked(WaitScope scope) {
        int count = 0;
        for (var task : executing.values()) if (scope.equals(task.wokenScope)) count++;
        return count;
    }

    private int scopeBarrierLocked(
            WaitScope scope, List<RequestPreemption.Work> preemptionWork, long nowMs) {
        if (!priorityOrdering) return Integer.MIN_VALUE;
        String group = scope.group();
        int unpinned =
                group == null
                        ? Integer.MIN_VALUE
                        : orderedQueue.highestParkedPriority(
                                new WaitScope(scope.role(), null), w -> canPlan(w, nowMs));
        var roleWork = scope.role() == RoleType.DECODE ? preemptionWork : null;
        int active = activePriorityLocked(group, null, roleWork, nowMs, true);
        return Math.max(Math.max(unpinned, active), mainPriorityLocked(group, null, null, nowMs));
    }

    private int activePriorityLocked(
            String group,
            RequestContext excluded,
            List<RequestPreemption.Work> work,
            long nowMs,
            boolean includeExec) {
        int max = Integer.MIN_VALUE;
        if (work != null) {
            for (var w : work) {
                max =
                        maxMatchingPriority(
                                max, w.selection().requestContext(), excluded, group, nowMs);
            }
        }
        if (includeExec) {
            for (var t : executing.values()) {
                max = maxMatchingPriority(max, t.request, excluded, group, nowMs);
            }
        }
        return max;
    }

    private static int maxMatchingPriority(
            int cur, RequestContext r, RequestContext excluded, String group, long nowMs) {
        return r != excluded && canPlan(r, nowMs) && groupMatches(group, r.getRoutingGroup())
                ? Math.max(cur, SchedulingQueue.priority(r))
                : cur;
    }

    private int mainPriorityLocked(
            String group, RequestContext excluded, List<RequestPreemption.Work> work, long nowMs) {
        return orderedQueue.highestEligiblePriority(
                r ->
                        r != excluded
                                && (work != null
                                        ? canScheduleLocked(r, work, nowMs)
                                        : canPlan(r, nowMs))
                                && groupMatches(group, r.getRoutingGroup()));
    }

    private List<SchedulingTask> chooseTasks(
            boolean periodicCheck, List<RequestPreemption.Work> checksToSchedule) {
        long nowNanos = System.nanoTime();
        int slots = plannerCount - executing.size();
        if (slots == 0 && !periodicCheck) return List.of();

        boolean checkPreemption = periodicCheck || preemption.isChanged(preemptionVersion);
        if (checkPreemption) preemptionVersion = preemption.snapshotVersion();
        var preemptionWork = preemption.pendingWork();
        if (checkPreemption) {
            checksToSchedule.clear();
            checksToSchedule.addAll(preemptionWork);
        } else {
            checksToSchedule.retainAll(preemptionWork);
        }

        List<SchedulingTask> tasks = List.of();
        long attemptSeq = throttles.capacitySequence();
        for (var w : preemptionWork) {
            if (tasks.size() == slots) break;
            var req = w.selection().requestContext();
            if (!executing.containsKey(req) && (checksToSchedule.remove(w) || w.isResultReady())) {
                tasks =
                        addTask(
                                tasks,
                                new SchedulingTask(
                                        req, w.action(), w.selection(), null, null, attemptSeq));
            }
        }

        long nowMs = System.currentTimeMillis();
        Predicate<RequestContext> schedulable = r -> canScheduleLocked(r, preemptionWork, nowMs);
        if (!stopped && dispatcher.hasQueuedWithinConcurrency()) {
            handleRemovedDispatchEntriesLocked(dispatcher.drainExpired(nowNanos), nowMs);
        }
        int planLimit = Math.min(slots - tasks.size(), decisionBatchSize - planExecuting);
        List<RequestContext> candidates = List.of();
        if (!stopped && planLimit > 0) {
            int budget = (int) Math.ceil(planLimit * scanBudgetMultiplier);
            var scanned =
                    orderedQueue.scanForPlanningCandidates(
                            planLimit,
                            budget,
                            r -> schedulable.test(r) && canAdmitToStage1Locked(r));
            candidates = fastParkClosedDecodeGroupLocked(scanned, preemptionWork, nowMs);
        }
        int remainingSlots = slots - tasks.size();
        if (!stopped && remainingSlots > 0 && dispatcher.hasQueuedWithinConcurrency()) {
            var scanned = candidates;
            int pl = planLimit;
            groupBarrierCache.clear();
            ToIntFunction<String> barrier =
                    priorityOrdering
                            ? g -> dispatchGroupBarrierLocked(g, scanned, pl, preemptionWork, nowMs)
                            : null;
            var poll =
                    dispatcher.pollReady(
                            remainingSlots, nowNanos, barrier, c -> schedulable.test(c.request()));
            handleRemovedDispatchEntriesLocked(poll.expired(), nowMs);
            for (var c : poll.ready()) {
                onDispatcherEntryRemovedLocked(
                        c.assignment().group(), SchedulingQueue.priority(c.request()));
                tasks =
                        addTask(
                                tasks,
                                new SchedulingTask(c.request(), null, null, c, null, attemptSeq));
            }
        }

        for (var req : candidates) {
            if (tasks.size() == slots) orderedQueue.retry(req);
            else tasks = addPlanTaskLocked(tasks, req, null, attemptSeq);
        }

        int maxPumps = Math.min(slots - tasks.size(), decisionBatchSize - planExecuting);
        if (!stopped && !throttles.isEmpty() && maxPumps > 0) {
            var pumped = tasks.isEmpty() ? new ArrayList<SchedulingTask>() : tasks;
            throttles.pumpReadyScopes(
                    maxPumps,
                    schedulable,
                    w -> schedulable.test(w) && canAdmitToStage1Locked(w),
                    s -> scopeBarrierLocked(s, preemptionWork, nowMs),
                    this::countExecutingForScopeLocked,
                    (parked, scope) -> addPlanTaskLocked(pumped, parked, scope, attemptSeq));
            return pumped.isEmpty() ? List.of() : pumped;
        }
        return tasks;
    }

    private List<SchedulingTask> addTask(List<SchedulingTask> tasks, SchedulingTask task) {
        executing.put(task.request, task);
        var list =
                tasks instanceof ArrayList<SchedulingTask>
                        ? tasks
                        : new ArrayList<SchedulingTask>(4);
        list.add(task);
        return list;
    }

    private boolean canAdmitToStage1Locked(RequestContext request) {
        if (!router.usesDispatcher(request)) return true;
        String group = request.getRoutingGroup();
        if (dispatcher.queuedCount(group) < prefillBufferCap
                || (priorityOrdering
                        && SchedulingQueue.priority(request) > dispatcher.highestPriority(group))) {
            return true;
        }
        backpressuredGroups.add(group);
        return false;
    }

    private List<RequestContext> fastParkClosedDecodeGroupLocked(
            List<RequestContext> scanned, List<RequestPreemption.Work> preemptionWork, long nowMs) {
        if (!priorityOrdering || scanned.isEmpty() || throttles.isEmpty()) return scanned;
        List<RequestContext> ready = null;
        for (int i = 0; i < scanned.size(); i++) {
            var req = scanned.get(i);
            String group = req.getRoutingGroup();
            var scope =
                    group != null && router.requiresDecode(req)
                            ? new WaitScope(RoleType.DECODE, group)
                            : null;
            if (scope != null
                    && throttles.contains(scope)
                    && SchedulingQueue.priority(req)
                            <= decodeBarrierLocked(group, req, preemptionWork, nowMs)) {
                orderedQueue.park(req, scope);
                if (ready == null) ready = new ArrayList<>(scanned.subList(0, i));
                continue;
            }
            if (ready != null) ready.add(req);
        }
        return ready == null ? scanned : ready;
    }

    private int decodeBarrierLocked(
            String group,
            RequestContext excluded,
            List<RequestPreemption.Work> preemptionWork,
            long nowMs) {
        if (!priorityOrdering) return Integer.MIN_VALUE;
        Predicate<RequestContext> ok = w -> w != excluded && canPlan(w, nowMs);
        int max = activePriorityLocked(group, excluded, preemptionWork, nowMs, false);
        if (group == null) {
            for (var s : orderedQueue.parkedScopes(RoleType.DECODE)) {
                max = Math.max(max, orderedQueue.highestParkedPriority(s, ok));
            }
            return max;
        }
        int p = orderedQueue.highestParkedPriority(new WaitScope(RoleType.DECODE, group), ok);
        int u = orderedQueue.highestParkedPriority(new WaitScope(RoleType.DECODE, null), ok);
        return Math.max(max, Math.max(p, u));
    }

    private int dispatchGroupBarrierLocked(
            String group,
            List<RequestContext> candidates,
            int planLimit,
            List<RequestPreemption.Work> work,
            long nowMs) {
        Integer cached = groupBarrierCache.get(group);
        if (cached != null) return cached;
        int barrier =
                Math.max(
                        decodeBarrierLocked(group, null, work, nowMs),
                        activePriorityLocked(group, null, null, nowMs, true));
        for (var c : candidates) {
            if (groupMatches(group, c.getRoutingGroup())) {
                barrier = Math.max(barrier, SchedulingQueue.priority(c));
            }
        }
        boolean includeMain =
                (planLimit == 0
                                || backpressuredGroups.contains(group)
                                || backpressuredGroups.contains(null))
                        && orderedQueue.size() > 0;
        if (includeMain) barrier = Math.max(barrier, mainPriorityLocked(group, null, work, nowMs));
        groupBarrierCache.put(group, barrier);
        return barrier;
    }

    private List<SchedulingTask> addPlanTaskLocked(
            List<SchedulingTask> tasks, RequestContext req, WaitScope scope, long attemptSeq) {
        planExecuting++;
        return addTask(tasks, new SchedulingTask(req, null, null, null, scope, attemptSeq));
    }

    private void submit(SchedulingTask task) {
        try {
            planners.execute(() -> runTask(task));
        } catch (RuntimeException | Error failure) {
            if (!stopped) lifecycle.recordFailure(failure);
            var stoppingFailure = Failures.run(null, this::stop);
            if (stoppingFailure != null) lifecycle.recordFailure(stoppingFailure);
            runTask(task);
        }
    }

    private void runTask(SchedulingTask task) {
        planningThread.set(true);
        var req = task.request;
        DispatchCandidate activeDispatch = task.dispatch;
        SelectionResult<?, CapacityKey> pendingResult = null;
        WaitMetrics waitMetrics = null;
        try {
            if (task.action != null) {
                task.action.run();
            } else if (task.dispatch != null || !router.usesDispatcher(req)) {
                var assignment = task.dispatch == null ? null : task.dispatch.assignment();
                pendingResult = selectRoute(req, assignment, task.attemptSeq);
            } else if (!abortBeforeSelection(req)) {
                var chosen = router.choosePrefill(req, req.getRoutingGroup());
                pendingResult =
                        switch (chosen.status()) {
                            case BLOCKED -> handleBlocked(req, null, chosen, true, task.attemptSeq);
                            case REJECTED -> {
                                lifecycle.failBeforeCommit(req, chosen.failure());
                                yield chosen;
                            }
                            case CLOSED, RETRY -> chosen;
                            case SUCCESS -> {
                                activeDispatch = admitAssignment(req, chosen.value());
                                yield activeDispatch == null
                                        ? null
                                        : selectRoute(
                                                req, activeDispatch.assignment(), task.attemptSeq);
                            }
                        };
            }
        } catch (Throwable failure) {
            Logger.error("Request routing failed: request_id={}", req.getRequestId(), failure);
            lifecycle.recordFailure(failure);
            var resp =
                    Response.buildErrorResponse(
                            StrategyErrorType.DISPATCH_FAILED,
                            "Routing failed: " + failure.getMessage());
            if (task.selection != null) lifecycle.endSelection(task.selection, resp);
            lifecycle.failBeforeCommit(req, resp);
            removeRequest(req);
        } finally {
            var refreshed =
                    capturePrefillSnapshot(
                            activeDispatch == null ? null : activeDispatch.assignment());
            lock.lock();
            try {
                if (executing.remove(req, task) && task.dispatch == null && task.action == null) {
                    planExecuting--;
                }
                if (activeDispatch != null) {
                    handleRemovedDispatchEntriesLocked(
                            dispatcher.finishDispatch(activeDispatch, refreshed),
                            System.currentTimeMillis());
                }
                if (pendingResult != null) {
                    waitMetrics =
                            applySelectionResultLocked(
                                    req,
                                    pendingResult,
                                    task.attemptSeq,
                                    activeDispatch != null,
                                    task.wokenScope);
                } else if (!stopped
                        && task.wokenScope != null
                        && !dispatcher.contains(req)
                        && !orderedQueue.isParked(req)
                        && !hasPendingPreemption(req, preemption.pendingWork())) {
                    throttles.creditSingleProbeIfZero(task.wokenScope);
                }
                if (!orderedQueue.isParked(req)) orderedQueue.retry(req);
                changed.signal();
            } finally {
                lock.unlock();
                planningThread.remove();
            }
        }
        recordCapacityWait(req, pendingResult, waitMetrics);
    }

    private SelectionResult<RequestRoute, CapacityKey> selectRoute(
            RequestContext request,
            PrefillSelectionStrategy.Assignment assignment,
            long attemptSeq) {
        if (abortBeforeSelection(request)) return null;
        var selection = lifecycle.tryBeginSelection(request);
        if (selection == null) {
            if (!request.isOpenForPlanning()) removeRequest(request);
            return null;
        }
        boolean waiting = false;
        boolean selectionClosed = false;
        Throwable failure = null;
        String group = request.getRoutingGroup();
        try {
            Supplier<SelectionResult<RequestRoute, CapacityKey>> selector =
                    assignment == null
                            ? () -> router.selectAndRegister(request, group)
                            : () -> router.selectAndRegister(request, group, assignment);
            var outcome = executeAndHandleRejected(request, selection, selector);
            var result = outcome.result();
            selectionClosed = outcome.selectionClosed();
            if (result.status() == SelectionResult.Status.BLOCKED) {
                boolean allowPreemption =
                        assignment == null || result.blocker().role() == RoleType.DECODE;
                result = handleBlocked(request, selection, result, allowPreemption, attemptSeq);
                if (result == null) {
                    waiting = true;
                    return null;
                }
            }
            return result;
        } catch (RuntimeException | Error problem) {
            failure = problem;
            throw problem;
        } finally {
            if (!waiting
                    && !selectionClosed
                    && Objects.equals(request.currentSelectionAttempt(), selection)) {
                RequestLifecycle.endSelectionOnExit(lifecycle, selection, failure, false);
            }
        }
    }

    private boolean abortBeforeSelection(RequestContext request) {
        if (stopped || request.isResponseDone()) {
            removeRequest(request);
            return true;
        }
        if (System.currentTimeMillis() >= request.getRequestExpiresAtMs()) {
            lifecycle.cancel(request, CancelReason.DEADLINE_EXCEEDED);
            return true;
        }
        return false;
    }

    private RequestLifecycle.SelectionOutcome executeAndHandleRejected(
            RequestContext request,
            SelectionAttempt selection,
            Supplier<SelectionResult<RequestRoute, CapacityKey>> selector) {
        var outcome =
                RequestLifecycle.executeSelection(lifecycle, selection, () -> stopped, selector);
        if (outcome.result().status() == SelectionResult.Status.REJECTED) {
            lifecycle.failBeforeCommit(request, outcome.result().failure());
        }
        return outcome;
    }

    private <T> SelectionResult<T, CapacityKey> handleBlocked(
            RequestContext request,
            SelectionAttempt existingSelection,
            SelectionResult<T, CapacityKey> result,
            boolean allowPreemption,
            long attemptSeq) {
        if (!allowPreemption) return result;
        var endpoint = router.blockedEndpoint(result.blocker());
        if (endpoint == null
                || (endpoint instanceof DecodeEndpoint decode
                        && !decode.allowsPriority(
                                SchedulingQueue.priority(request), System.currentTimeMillis()))) {
            return result;
        }
        var selection =
                existingSelection != null
                        ? existingSelection
                        : lifecycle.tryBeginSelection(request);
        if (selection == null) return result;
        boolean waiting = false;
        try {
            if (!preemption.start(
                    selection, endpoint, acquired -> resumeSelection(selection, acquired))) {
                return result;
            }
            var scope = waitScope(request, result.blocker());
            WaitMetrics metrics;
            lock.lock();
            try {
                removeFromDispatcherLocked(request);
                orderedQueue.unpark(request);
                throttles.brakeOnBlocked(scope, attemptSeq, false);
                metrics = captureWaitMetricsLocked();
            } finally {
                lock.unlock();
            }
            recordCapacityWait(request, result, metrics);
            waiting = true;
            return null;
        } finally {
            if (existingSelection == null && !waiting) lifecycle.endSelection(selection);
        }
    }

    private void resumeSelection(SelectionAttempt selection, RoleSelection acquired) {
        var request = selection.requestContext();
        boolean selectionEnded = false;
        Throwable failure = null;
        try {
            if (stopped || request.isResponseDone() || !request.canPublishRoute(selection)) {
                if (acquired != null) acquired.rollback();
                if (!stopped) {
                    long nowMs = System.currentTimeMillis();
                    lock.lock();
                    try {
                        if (!canPlan(request, nowMs)) {
                            throttles.releaseBarrierForDeparted(
                                    RoleType.DECODE, request.getRoutingGroup(), request, nowMs);
                            changed.signal();
                        }
                    } finally {
                        lock.unlock();
                    }
                }
                return;
            }
            long attemptSeq = 0L;
            SelectionResult<RequestRoute, CapacityKey> result;
            if (acquired == null && router.usesDispatcher(request)) {
                result = SelectionResult.closed();
            } else {
                attemptSeq = throttles.capacitySequence();
                String group = request.getRoutingGroup();
                Supplier<SelectionResult<RequestRoute, CapacityKey>> selector =
                        acquired == null
                                ? () -> router.selectAndRegister(request, group)
                                : () -> router.selectAndRegister(request, group, acquired);
                var outcome = executeAndHandleRejected(request, selection, selector);
                result = outcome.result();
                selectionEnded = outcome.selectionClosed();
            }
            if (!selectionEnded) {
                lifecycle.endSelection(selection);
                selectionEnded = true;
            }
            WaitMetrics metrics;
            lock.lock();
            try {
                metrics = applySelectionResultLocked(request, result, attemptSeq, false, null);
                long nowMs = System.currentTimeMillis();
                if (!stopped && !canPlan(request, nowMs)) {
                    throttles.releaseBarrierForDeparted(
                            RoleType.DECODE, request.getRoutingGroup(), request, nowMs);
                }
                changed.signal();
            } finally {
                lock.unlock();
            }
            recordCapacityWait(request, result, metrics);
        } catch (RuntimeException | Error problem) {
            failure = problem;
            throw problem;
        } finally {
            if (!selectionEnded) {
                RequestLifecycle.endSelectionOnExit(lifecycle, selection, failure, false);
            }
        }
    }

    private WaitMetrics applySelectionResultLocked(
            RequestContext request,
            SelectionResult<?, CapacityKey> result,
            long attemptSeq,
            boolean fromDispatcher,
            WaitScope wokenScope) {
        long nowMs = System.currentTimeMillis();
        var status = result.status();
        if (status == SelectionResult.Status.SUCCESS) {
            orderedQueue.remove(request);
            removeFromDispatcherLocked(request);
            throttles.creditSingleProbeIfZero(wokenScope);
            releaseBarrierForDepartedLocked(request, nowMs);
            return null;
        }
        if (status == SelectionResult.Status.REJECTED || stopped || !canPlan(request, nowMs)) {
            removeQueuedRequestLocked(request);
            if (!stopped) throttles.creditSingleProbeIfZero(wokenScope);
            return null;
        }
        removeFromDispatcherLocked(request);
        var blocker = result.blocker();
        boolean blocked = status == SelectionResult.Status.BLOCKED;
        boolean transientPrefill =
                fromDispatcher
                        && blocker != null
                        && (blocker.role() == RoleType.PREFILL
                                || blocker.role() == RoleType.PDFUSION);
        if (!blocked || transientPrefill) {
            restoreUnparkedLocked(request, nowMs);
            if (status == SelectionResult.Status.RETRY)
                throttles.creditSingleProbeIfZero(wokenScope);
            return null;
        }
        addOrRestoreLocked(request);
        var scope = waitScope(request, blocker);
        if (orderedQueue.contains(request)) {
            orderedQueue.park(request, scope);
            throttles.brakeOnBlocked(scope, attemptSeq, true);
        }
        return captureWaitMetricsLocked();
    }

    private RemovedEntry removeFromDispatcherLocked(RequestContext request) {
        var removed = dispatcher.remove(request);
        if (removed != null) {
            onDispatcherEntryRemovedLocked(removed.group(), SchedulingQueue.priority(request));
        }
        return removed;
    }

    private void removeQueuedRequestLocked(RequestContext request) {
        long nowMs = System.currentTimeMillis();
        var scope = orderedQueue.parkedScope(request);
        orderedQueue.remove(request);
        var removed = removeFromDispatcherLocked(request);
        if (scope != null) {
            if (!stopped)
                throttles.releaseBarrierForDeparted(scope.role(), scope.group(), request, nowMs);
            throttles.removeIfEmpty(scope);
            return;
        }
        releaseBarrierForDepartedLocked(request, nowMs);
        if (removed != null && !stopped && router.requiresDecode(request)) {
            throttles.creditSingleProbeIfZero(new WaitScope(RoleType.DECODE, removed.group()));
            if (removed.group() != null) {
                throttles.creditSingleProbeIfZero(new WaitScope(RoleType.DECODE, null));
            }
        }
    }

    private void restoreUnparkedLocked(RequestContext request, long nowMs) {
        if (!stopped && canPlan(request, nowMs)) addOrRestoreLocked(request);
        orderedQueue.unpark(request);
        orderedQueue.retry(request);
    }

    private static WaitScope waitScope(RequestContext request, CapacityKey blocker) {
        boolean pinned =
                request.getRoutingGroup() != null || request.getRequest().getSelectedVit() != null;
        String group =
                pinned
                        ? (blocker.group() != null ? blocker.group() : request.getRoutingGroup())
                        : null;
        return new WaitScope(blocker.role(), group);
    }

    private WaitMetrics captureWaitMetricsLocked() {
        int[] counts = orderedQueue.priorityCounts();
        dispatcher.addPriorityCounts(counts);
        return new WaitMetrics(orderedQueue.size() + dispatcher.size(), counts);
    }

    private static void recordCapacityWait(
            RequestContext request, SelectionResult<?, CapacityKey> result, WaitMetrics metrics) {
        if (metrics == null || result == null) return;
        var key = result.blocker();
        String error = result.failure() == null ? null : result.failure().getErrorMessage();
        request.telemetry()
                .setSchedulingDiagnostics(
                        RequestSchedulerReporter.placementWait(
                                key.role().name(),
                                key.group(),
                                key.endpoint(),
                                metrics.depth(),
                                metrics.counts(),
                                error,
                                result.diagnostics()));
    }

    private DispatchCandidate admitAssignment(
            RequestContext request, PrefillSelectionStrategy.Assignment assignment) {
        var prefillSnap = assignment.endpoint().selectionSnapshot();
        long nowNanos = System.nanoTime();
        long nowMs = System.currentTimeMillis();
        SelectionResult<?, CapacityKey> parkedResult = null;
        WaitMetrics parkedMetrics = null;
        lock.lock();
        try {
            if (stopped || !orderedQueue.contains(request) || !canPlan(request, nowMs)) {
                orderedQueue.remove(request);
                return null;
            }
            boolean allowImmediate = true;
            if (priorityOrdering) {
                int priority = SchedulingQueue.priority(request);
                var work = preemption.pendingWork();
                String group = assignment.group();
                if (decodeBarrierLocked(group, request, work, nowMs) > priority) {
                    var key = new CapacityKey(RoleType.DECODE, group, null);
                    var scope = waitScope(request, key);
                    orderedQueue.park(request, scope);
                    throttles.ensureTracked(scope);
                    parkedResult = SelectionResult.blocked(key);
                    parkedMetrics = captureWaitMetricsLocked();
                } else {
                    allowImmediate =
                            priority
                                    >= Math.max(
                                            activePriorityLocked(group, request, null, nowMs, true),
                                            mainPriorityLocked(group, request, work, nowMs));
                }
            }
            if (parkedResult == null) {
                var admission =
                        dispatcher.admitAssignment(
                                request, assignment, prefillSnap, allowImmediate, nowNanos);
                if (admission.status() == RouteDispatcher.Admission.Status.TARGET_UNAVAILABLE) {
                    orderedQueue.retry(request);
                    return null;
                }
                orderedQueue.remove(request);
                return admission.immediateDispatch();
            }
        } finally {
            lock.unlock();
        }
        recordCapacityWait(request, parkedResult, parkedMetrics);
        return null;
    }

    private PrefillEndpoint.SelectionSnapshot capturePrefillSnapshot(
            PrefillSelectionStrategy.Assignment assignment) {
        if (assignment == null) return null;
        try {
            return assignment.endpoint().selectionSnapshot();
        } catch (Throwable failure) {
            lifecycle.recordFailure(failure);
            return null;
        }
    }

    private boolean isOnSchedulingThread() {
        return Thread.currentThread() == schedulerThread
                || Boolean.TRUE.equals(planningThread.get());
    }

    private void requestRun() {
        lock.lock();
        try {
            changed.signal();
        } finally {
            lock.unlock();
        }
    }

    private record WaitMetrics(int depth, int[] counts) {}

    private record SchedulingTask(
            RequestContext request,
            Runnable action,
            SelectionAttempt selection,
            DispatchCandidate dispatch,
            WaitScope wokenScope,
            long attemptSeq) {}
}
