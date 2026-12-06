package org.flexlb.balance.queue;

import org.flexlb.balance.schedule.RequestContext;
import org.flexlb.balance.strategy.PrefillSelectionStrategy.Assignment;
import org.flexlb.config.scheduler.PrefillDispatchConfig;
import org.flexlb.worker.endpoint.PrefillEndpoint;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.PriorityQueue;
import java.util.TreeSet;
import java.util.concurrent.TimeUnit;
import java.util.function.LongSupplier;
import java.util.function.Predicate;
import java.util.function.ToIntFunction;

import static com.google.common.base.Preconditions.checkState;
import static com.google.common.math.LongMath.saturatedAdd;

/**
 * Per-Prefill-generation dispatch stage coordinating backend pacing, dispatch concurrency limits,
 * Prefill soft planned-load accounting, exact assignment TTL expiration, and lightweight per-group
 * queue depth / top-priority metrics under the scheduler lock. All capacity-blocked waiting lives
 * exclusively in {@link OrderedRequestQueue}.
 */
public final class RouteDispatcher {
    private static final long NO_WAKEUP = PrefillDispatchPolicy.NO_WAKEUP;

    private static final Comparator<RequestContext> SEQUENCE_ORDER =
            Comparator.comparingLong(RequestContext::getPlacementSequence);
    private static final Comparator<RemovedEntry> REMOVED_SEQUENCE_ORDER =
            Comparator.comparing(RemovedEntry::request, SEQUENCE_ORDER);
    private static final Comparator<DispatchCandidate> FIFO_ORDER =
            Comparator.comparingLong(c -> c.request().getPlacementSequence());
    private static final Comparator<DispatchCandidate> MIN_COMPUTE_ORDER =
            Comparator.comparingLong((DispatchCandidate c) -> c.assignment().computeTokens())
                    .thenComparing(
                            Comparator.comparingLong(
                                            (DispatchCandidate c) ->
                                                    c.assignment().cacheHitTokens())
                                    .reversed())
                    .thenComparing(FIFO_ORDER);

    private final PrefillDispatchPolicy policy;
    private final Comparator<Entry> entryOrder;
    private final LongSupplier nanoClock;

    private final boolean priorityOrdering;
    private final int maxConcurrency;

    private final Map<Long, WorkerQueue> queuesByGeneration = new HashMap<>();
    private final Map<RequestContext, Entry> queuedEntriesByRequest = new IdentityHashMap<>();
    private final LinkedHashSet<WorkerQueue> readyQueues = new LinkedHashSet<>();
    private final PriorityQueue<WorkerQueue> timedQueues =
            new PriorityQueue<>(
                    (a, b) -> Long.compare(a.nextCheckAtNanos - b.nextCheckAtNanos, 0L));
    private final AssignmentExpiryTracker expiryTracker;

    private long nextEntryId;
    private int activeDispatches;
    private volatile long nextWakeupAtNanos = NO_WAKEUP;

    public RouteDispatcher(
            PrefillDispatchConfig config, boolean priorityOrdering, int maxConcurrency) {
        this(
                PrefillDispatchPolicy.fromConfig(config, priorityOrdering),
                orderFromConfig(config, priorityOrdering),
                System::nanoTime,
                priorityOrdering,
                maxConcurrency,
                config == null || config.getAssignmentTtlMs() <= 0L
                        ? 0L
                        : TimeUnit.MILLISECONDS.toNanos(config.getAssignmentTtlMs()));
    }

    RouteDispatcher(
            PrefillDispatchPolicy policy,
            Comparator<DispatchCandidate> candidateOrder,
            LongSupplier nanoClock,
            boolean priorityOrdering,
            int maxConcurrency,
            long assignmentTtlNanos) {
        this.policy = Objects.requireNonNull(policy, "policy");
        this.entryOrder =
                Comparator.comparing(
                                Entry::candidate,
                                Objects.requireNonNull(candidateOrder, "candidateOrder"))
                        .thenComparingLong(Entry::entryId);
        this.nanoClock = Objects.requireNonNull(nanoClock, "nanoClock");
        this.priorityOrdering = priorityOrdering;
        this.maxConcurrency = Math.max(1, maxConcurrency);
        this.expiryTracker = new AssignmentExpiryTracker(Math.max(0L, assignmentTtlNanos));
    }

    public int size() {
        return queuedEntriesByRequest.size();
    }

    public int queuedCount(String group) {
        if (group == null) return queuedEntriesByRequest.size();
        int total = 0;
        for (var workerQueue : queuesByGeneration.values()) {
            if (group.equals(workerQueue.group)) total += workerQueue.entries.size();
        }
        return total;
    }

    public int highestPriority(String group) {
        if (!priorityOrdering || queuedEntriesByRequest.isEmpty()) return Integer.MIN_VALUE;
        int highest = Integer.MIN_VALUE;
        for (var workerQueue : queuesByGeneration.values()) {
            if (!workerQueue.entries.isEmpty()
                    && (group == null || group.equals(workerQueue.group))) {
                highest = Math.max(highest, workerQueue.entries.first().priority());
            }
        }
        return highest;
    }

    /**
     * Reports whether at least one request is queued and dispatch concurrency has remaining
     * headroom. Does not guarantee that a queue is immediately dispatchable.
     */
    public boolean hasQueuedWithinConcurrency() {
        return !queuedEntriesByRequest.isEmpty() && activeDispatches < maxConcurrency;
    }

    public boolean contains(RequestContext request) {
        return queuedEntriesByRequest.containsKey(request);
    }

    /**
     * Returns the earlier of {@code fallbackDeadlineNanos} and the next timed pacing or assignment
     * TTL wakeup timestamp. Safe to read without the scheduler lock.
     */
    public long earliestWakeupNanos(long fallbackDeadlineNanos) {
        long next = nextWakeupAtNanos;
        return next != NO_WAKEUP && next - fallbackDeadlineNanos < 0L
                ? next
                : fallbackDeadlineNanos;
    }

    public void addPriorityCounts(int[] counts) {
        for (var entry : queuedEntriesByRequest.values()) counts[entry.priority()]++;
    }

    public List<PrefillEndpoint> activeEndpoints() {
        if (queuesByGeneration.isEmpty()) return List.of();
        var endpoints = new ArrayList<PrefillEndpoint>(queuesByGeneration.size());
        for (var workerQueue : queuesByGeneration.values()) {
            if (!workerQueue.entries.isEmpty()) endpoints.add(workerQueue.endpoint);
        }
        return endpoints;
    }

    /**
     * Admits a Stage-1 Prefill assignment under the scheduler lock after confirming live Prefill
     * availability, either reserving a 1-hop immediate dispatch or enqueueing the assignment for
     * pacing.
     */
    public Admission admitAssignment(
            RequestContext request,
            Assignment assignment,
            PrefillEndpoint.SelectionSnapshot prefillSnapshot,
            boolean allowImmediate,
            long nowNanos) {
        long genId = assignment.endpointGenerationId();
        var endpoint = assignment.endpoint();
        if (prefillSnapshot == null
                || !prefillSnapshot.acceptingRequests()
                || prefillSnapshot.generationId() != genId
                || !endpoint.acceptsNewRequests()
                || endpoint.getStatus().getGenerationId() != genId) {
            return Admission.TARGET_UNAVAILABLE;
        }
        if (allowImmediate) {
            var immediate = tryReserveImmediate(request, assignment, prefillSnapshot, nowNanos);
            if (immediate != null) return Admission.immediate(immediate);
        }
        checkState(
                !queuedEntriesByRequest.containsKey(request),
                "request is already in RouteDispatcher");
        var workerQueue = getOrCreateQueue(assignment, prefillSnapshot);
        var entry = new Entry(DispatchCandidate.attached(request, assignment), ++nextEntryId);
        checkState(workerQueue.entries.add(entry), "duplicate RouteDispatcher entry");
        queuedEntriesByRequest.put(request, entry);
        if (expiryTracker.recordAdded(entry)) updateNextWakeupAt();
        refreshWorkerState(workerQueue, nowNanos);
        return Admission.QUEUED;
    }

    /**
     * Pops dispatch-ready entries from Prefill queues whose policy allows dispatch, bounded by
     * both {@code limit} and the remaining dispatch concurrency budget. When assignment TTL is
     * enabled, expired entries are swept and returned.
     */
    public PollResult pollReady(
            int limit,
            long nowNanos,
            ToIntFunction<String> groupMinPriority,
            Predicate<DispatchCandidate> eligible) {
        List<RemovedEntry> expired =
                !queuedEntriesByRequest.isEmpty() && expiryTracker.hasDueExpiry(nowNanos)
                        ? drainExpired(nowNanos)
                        : List.of();
        int effectiveLimit = Math.min(limit, Math.max(0, maxConcurrency - activeDispatches));
        if (effectiveLimit <= 0 || queuedEntriesByRequest.isEmpty()) {
            updateNextWakeupAt();
            return pollResult(List.of(), expired);
        }
        wakeReadyPacingQueues(nowNanos);
        if (readyQueues.isEmpty()) {
            updateNextWakeupAt();
            return pollResult(List.of(), expired);
        }

        int singleReadyTop = Integer.MIN_VALUE;
        String singleReadyGroup = null;
        Map<String, Integer> multiGroupReadyTop = null;
        if (priorityOrdering) {
            for (var wq : readyQueues) {
                if (wq.readyPriority == Integer.MIN_VALUE) continue;
                if (multiGroupReadyTop == null
                        && (singleReadyTop == Integer.MIN_VALUE
                                || Objects.equals(singleReadyGroup, wq.group))) {
                    singleReadyGroup = wq.group;
                    singleReadyTop = Math.max(singleReadyTop, wq.readyPriority);
                } else {
                    if (multiGroupReadyTop == null) {
                        multiGroupReadyTop = new HashMap<>();
                        multiGroupReadyTop.put(singleReadyGroup, singleReadyTop);
                    }
                    multiGroupReadyTop.merge(wq.group, wq.readyPriority, Math::max);
                }
            }
        }

        var selected =
                new ArrayList<DispatchCandidate>(
                        Math.min(effectiveLimit, queuedEntriesByRequest.size()));
        int readyCount = readyQueues.size();
        for (int i = 0; i < readyCount && selected.size() < effectiveLimit; i++) {
            var workerQueue = pollFirstReady();
            if (workerQueue == null) break;
            int minPriority =
                    multiGroupReadyTop != null
                            ? multiGroupReadyTop.getOrDefault(workerQueue.group, Integer.MIN_VALUE)
                            : singleReadyTop;
            if (groupMinPriority != null) {
                minPriority = Math.max(minPriority, groupMinPriority.applyAsInt(workerQueue.group));
            }
            pollFromWorker(workerQueue, effectiveLimit, nowNanos, minPriority, eligible, selected);
        }
        updateNextWakeupAt();
        return pollResult(selected.isEmpty() ? List.of() : selected, expired);
    }

    /**
     * Sweeps and removes all queued entries whose assignment TTL has expired at {@code nowNanos}.
     */
    public List<RemovedEntry> drainExpired(long nowNanos) {
        if (!expiryTracker.hasDueExpiry(nowNanos)) return List.of();
        var expiredEntries = expiryTracker.pollExpired(nowNanos);
        if (expiredEntries.isEmpty()) {
            updateNextWakeupAt();
            return List.of();
        }
        var removed = new ArrayList<RemovedEntry>(expiredEntries.size());
        var affected = new LinkedHashSet<WorkerQueue>();
        for (var entry : expiredEntries) {
            queuedEntriesByRequest.remove(entry.request());
            removed.add(detachCancelledEntry(entry, false));
            var workerQueue = queuesByGeneration.get(entry.assignment().endpointGenerationId());
            if (workerQueue != null && workerQueue.entries.remove(entry)) affected.add(workerQueue);
        }
        for (var workerQueue : affected) refreshWorkerState(workerQueue, nowNanos);
        updateNextWakeupAt();
        if (removed.size() > 1) removed.sort(REMOVED_SEQUENCE_ORDER);
        return removed;
    }

    /**
     * Releases dispatch concurrency, in-flight tracking, and any unconsumed Prefill planned load
     * for a finished dispatch, updates the Prefill snapshot, and returns any removed entries if
     * the Prefill stopped accepting.
     */
    public List<RemovedEntry> finishDispatch(
            DispatchCandidate dispatch, PrefillEndpoint.SelectionSnapshot refreshedSnapshot) {
        activeDispatches = Math.max(0, activeDispatches - 1);
        dispatch.releaseRemainingPlannedLoad();
        var assignment = dispatch.assignment();
        var workerQueue = queuesByGeneration.get(assignment.endpointGenerationId());
        if (workerQueue == null) return List.of();
        workerQueue.inflightDispatches = Math.max(0, workerQueue.inflightDispatches - 1);
        workerQueue.inflightComputeTokens =
                Math.max(0L, workerQueue.inflightComputeTokens - assignment.computeTokens());
        return applySnapshot(workerQueue, refreshedSnapshot);
    }

    public List<RemovedEntry> updateSnapshot(PrefillEndpoint.SelectionSnapshot snapshot) {
        if (snapshot == null) return List.of();
        var workerQueue = queuesByGeneration.get(snapshot.generationId());
        return workerQueue == null ? List.of() : applySnapshot(workerQueue, snapshot);
    }

    /**
     * Removes {@code request} from the dispatcher, releasing its Prefill planned load and
     * returning its removed-entry metadata.
     */
    public RemovedEntry remove(RequestContext request) {
        var entry = queuedEntriesByRequest.remove(request);
        if (entry == null) return null;
        var removed = detachCancelledEntry(entry, true);
        var workerQueue = queuesByGeneration.get(entry.assignment().endpointGenerationId());
        if (workerQueue != null && workerQueue.entries.remove(entry)) {
            refreshWorkerState(workerQueue, nanoClock.getAsLong());
        } else {
            updateNextWakeupAt();
        }
        return removed;
    }

    public List<RequestContext> drain() {
        var drained = new ArrayList<RequestContext>(queuedEntriesByRequest.keySet());
        for (var entry : queuedEntriesByRequest.values()) {
            entry.candidate.releaseRemainingPlannedLoad();
        }
        queuedEntriesByRequest.clear();
        queuesByGeneration.clear();
        readyQueues.clear();
        timedQueues.clear();
        expiryTracker.clear();
        nextWakeupAtNanos = NO_WAKEUP;
        drained.sort(SEQUENCE_ORDER);
        return drained;
    }

    private List<RemovedEntry> applySnapshot(
            WorkerQueue workerQueue, PrefillEndpoint.SelectionSnapshot snapshot) {
        if (snapshot != null) {
            if (!snapshot.acceptingRequests()) return removeUnavailableWorker(workerQueue);
            workerQueue.updateSnapshot(snapshot);
        }
        refreshWorkerState(workerQueue, nanoClock.getAsLong());
        return List.of();
    }

    private List<RemovedEntry> removeUnavailableWorker(WorkerQueue workerQueue) {
        var removed = new ArrayList<RemovedEntry>(workerQueue.entries.size());
        for (var entry : workerQueue.entries) {
            queuedEntriesByRequest.remove(entry.request());
            removed.add(detachCancelledEntry(entry, true));
        }
        workerQueue.entries.clear();
        deactivateEmptyWorker(workerQueue);
        if (removed.size() > 1) removed.sort(REMOVED_SEQUENCE_ORDER);
        return removed;
    }

    private RemovedEntry detachCancelledEntry(Entry entry, boolean removeFromExpiryIndex) {
        if (removeFromExpiryIndex) expiryTracker.recordRemoved(entry);
        entry.candidate.releaseRemainingPlannedLoad();
        return new RemovedEntry(entry.request(), entry.assignment().group());
    }

    private void deactivateEmptyWorker(WorkerQueue workerQueue) {
        setQueueState(workerQueue, QueueState.UNSCHEDULED, NO_WAKEUP, Integer.MIN_VALUE);
        if (workerQueue.entries.isEmpty() && workerQueue.inflightDispatches == 0) {
            queuesByGeneration.remove(workerQueue.generationId, workerQueue);
        }
    }

    private void setQueueState(
            WorkerQueue workerQueue, QueueState target, long nextCheckAtNanos, int readyPriority) {
        if (workerQueue.state == QueueState.READY && target != QueueState.READY) {
            readyQueues.remove(workerQueue);
        } else if (workerQueue.state == QueueState.TIMED) {
            if (target == QueueState.TIMED && workerQueue.nextCheckAtNanos == nextCheckAtNanos) {
                return;
            }
            timedQueues.remove(workerQueue);
        }
        workerQueue.state = target;
        workerQueue.nextCheckAtNanos = target == QueueState.TIMED ? nextCheckAtNanos : NO_WAKEUP;
        workerQueue.readyPriority = target == QueueState.READY ? readyPriority : Integer.MIN_VALUE;
        if (target == QueueState.READY) readyQueues.add(workerQueue);
        else if (target == QueueState.TIMED) timedQueues.add(workerQueue);
        updateNextWakeupAt();
    }

    private void updateNextWakeupAt() {
        var next = timedQueues.peek();
        long timed = next == null ? NO_WAKEUP : next.nextCheckAtNanos;
        long expiry = expiryTracker.earliestExpiryNanos();
        nextWakeupAtNanos =
                timed == NO_WAKEUP
                        ? expiry
                        : (expiry == NO_WAKEUP || timed - expiry <= 0L ? timed : expiry);
    }

    private void refreshWorkerState(WorkerQueue workerQueue, long nowNanos) {
        if (workerQueue.entries.isEmpty()) {
            deactivateEmptyWorker(workerQueue);
            return;
        }
        var readiness =
                policy.evaluateQueueState(
                        workerQueue.effectiveSnapshot(), nowNanos, workerQueue.entries);
        var target =
                readiness.readyNow()
                        ? QueueState.READY
                        : readiness.isTimed() ? QueueState.TIMED : QueueState.UNSCHEDULED;
        setQueueState(workerQueue, target, readiness.nextCheckAtNanos(), readiness.readyPriority());
    }

    /**
     * Attempts a 1-hop immediate dispatch reservation when dispatch concurrency allows, the target
     * Prefill has no queued waiters, and its policy allows dispatching {@code assignment}
     * immediately.
     */
    private DispatchCandidate tryReserveImmediate(
            RequestContext request,
            Assignment assignment,
            PrefillEndpoint.SelectionSnapshot snapshot,
            long nowNanos) {
        if (activeDispatches >= maxConcurrency) return null;
        var workerQueue = queuesByGeneration.get(assignment.endpointGenerationId());
        if (workerQueue != null && !workerQueue.entries.isEmpty()) return null;
        var effectiveBase =
                workerQueue != null
                        ? newerSnapshot(workerQueue.latestSnapshot, snapshot)
                        : snapshot;
        if (!effectiveBase.acceptingRequests()) return null;
        var effective =
                workerQueue == null
                        ? effectiveBase
                        : effectiveBase.withInflight(
                                workerQueue.inflightDispatches, workerQueue.inflightComputeTokens);
        if (!policy.allowsImmediate(effective, nowNanos, assignment.computeTokens())) return null;
        reserveDispatch(getOrCreateQueue(assignment, effectiveBase), assignment.computeTokens());
        return DispatchCandidate.attached(request, assignment);
    }

    private static PrefillEndpoint.SelectionSnapshot newerSnapshot(
            PrefillEndpoint.SelectionSnapshot current, PrefillEndpoint.SelectionSnapshot incoming) {
        if (current == null || incoming == null) return incoming != null ? incoming : current;
        if (incoming.generationId() != current.generationId() || !incoming.acceptingRequests()) {
            return incoming;
        }
        long versionDiff = incoming.resourceVersion() - current.resourceVersion();
        return versionDiff > 0L
                        || (versionDiff == 0L
                                && incoming.capturedAtNanos() - current.capturedAtNanos() >= 0L)
                ? incoming
                : current;
    }

    private void reserveDispatch(WorkerQueue workerQueue, long computeTokens) {
        workerQueue.inflightDispatches++;
        workerQueue.inflightComputeTokens =
                saturatedAdd(workerQueue.inflightComputeTokens, computeTokens);
        activeDispatches++;
    }

    private WorkerQueue getOrCreateQueue(
            Assignment assignment, PrefillEndpoint.SelectionSnapshot snapshot) {
        var workerQueue =
                queuesByGeneration.computeIfAbsent(
                        assignment.endpointGenerationId(),
                        ignored ->
                                new WorkerQueue(
                                        assignment.endpoint(),
                                        assignment.group(),
                                        snapshot,
                                        entryOrder));
        workerQueue.updateSnapshot(snapshot);
        return workerQueue;
    }

    private void wakeReadyPacingQueues(long nowNanos) {
        while (!timedQueues.isEmpty() && timedQueues.peek().nextCheckAtNanos - nowNanos <= 0L) {
            var due = timedQueues.poll();
            due.state = QueueState.UNSCHEDULED;
            due.nextCheckAtNanos = NO_WAKEUP;
            if (!due.entries.isEmpty()) refreshWorkerState(due, nowNanos);
        }
    }

    private static PollResult pollResult(
            List<DispatchCandidate> ready, List<RemovedEntry> expired) {
        return ready.isEmpty() && expired.isEmpty()
                ? PollResult.EMPTY
                : new PollResult(ready, expired);
    }

    private void pollFromWorker(
            WorkerQueue workerQueue,
            int limit,
            long nowNanos,
            int workerMinPriority,
            Predicate<DispatchCandidate> eligible,
            List<DispatchCandidate> selected) {
        if (workerQueue.entries.isEmpty()) {
            deactivateEmptyWorker(workerQueue);
            return;
        }
        int before = selected.size();
        boolean stoppedByIneligible = false;
        while (!workerQueue.entries.isEmpty() && selected.size() < limit) {
            var selection =
                    policy.selectNext(
                            workerQueue.effectiveSnapshot(),
                            nowNanos,
                            workerQueue.entries,
                            workerMinPriority,
                            entry -> eligible.test(entry.candidate));
            var entry = selection.candidate();
            if (entry == null) {
                stoppedByIneligible = selection.deferredByEligibility();
                break;
            }
            workerQueue.entries.remove(entry);
            queuedEntriesByRequest.remove(entry.request());
            expiryTracker.recordRemoved(entry);
            reserveDispatch(workerQueue, entry.assignment().computeTokens());
            selected.add(entry.candidate);
        }
        if (workerQueue.entries.isEmpty()) {
            deactivateEmptyWorker(workerQueue);
        } else if (selected.size() > before || selected.size() >= limit || !stoppedByIneligible) {
            refreshWorkerState(workerQueue, nowNanos);
        } else {
            setQueueState(workerQueue, QueueState.READY, NO_WAKEUP, workerQueue.readyPriority);
        }
    }

    private static Comparator<DispatchCandidate> orderFromConfig(
            PrefillDispatchConfig config, boolean priorityOrdering) {
        var withinPriority =
                config != null
                                && config.getQueueOrder()
                                        == PrefillDispatchConfig.QueueOrder.MIN_COMPUTE
                        ? MIN_COMPUTE_ORDER
                        : FIFO_ORDER;
        return priorityOrdering
                ? Comparator.comparingInt(
                                (DispatchCandidate c) -> SchedulingQueue.priority(c.request()))
                        .reversed()
                        .thenComparing(withinPriority)
                : withinPriority;
    }

    private WorkerQueue pollFirstReady() {
        var it = readyQueues.iterator();
        if (!it.hasNext()) return null;
        var first = it.next();
        it.remove();
        first.state = QueueState.UNSCHEDULED;
        return first;
    }

    /**
     * Immutable dispatch handle pairing a request with its Prefill {@link Assignment} and
     * planned-load token.
     */
    public static final class DispatchCandidate {
        private final RequestContext request;
        private final Assignment assignment;
        private final PrefillEndpoint.PlannedLoad prefillPlanned;

        private DispatchCandidate(
                RequestContext request,
                Assignment assignment,
                PrefillEndpoint.PlannedLoad prefillPlanned) {
            this.request = request;
            this.assignment = assignment;
            this.prefillPlanned = prefillPlanned;
        }

        public RequestContext request() {
            return request;
        }

        public Assignment assignment() {
            return assignment;
        }

        private void releaseRemainingPlannedLoad() {
            if (prefillPlanned != null) {
                assignment.endpoint().releasePlannedLoad(prefillPlanned);
            }
        }

        private static DispatchCandidate attached(RequestContext request, Assignment assignment) {
            var planned =
                    assignment
                            .endpoint()
                            .addPlannedLoad(request.getRequestId(), assignment.computeTokens());
            return new DispatchCandidate(request, assignment, planned);
        }
    }

    /**
     * Entry removed from {@link RouteDispatcher} via cancellation, TTL expiration, or worker
     * unavailability, carrying its worker group.
     */
    public record RemovedEntry(RequestContext request, String group) {}

    /**
     * Batch outcome from {@link RouteDispatcher#pollReady}: candidates reserved for immediate
     * dispatch plus queued entries whose Prefill assignment TTL expired.
     */
    public record PollResult(List<DispatchCandidate> ready, List<RemovedEntry> expired) {
        private static final PollResult EMPTY = new PollResult(List.of(), List.of());
    }

    /**
     * Atomic outcome of admitting a Prefill assignment into the dispatch stage.
     */
    public record Admission(Status status, DispatchCandidate immediateDispatch) {
        private static final Admission TARGET_UNAVAILABLE =
                new Admission(Status.TARGET_UNAVAILABLE, null);
        private static final Admission QUEUED = new Admission(Status.QUEUED, null);

        private static Admission immediate(DispatchCandidate dispatch) {
            return new Admission(Status.IMMEDIATE, dispatch);
        }

        /**
         * Result states for {@link RouteDispatcher#admitAssignment}.
         */
        public enum Status {
            TARGET_UNAVAILABLE,
            IMMEDIATE,
            QUEUED
        }
    }

    private enum QueueState {
        READY,
        TIMED,
        UNSCHEDULED
    }

    /**
     * Tracks optional Prefill assignment TTL expiration via an exact-removal {@link TreeSet}
     * keeping {@code index.size() == queuedEntriesByRequest.size()}.
     */
    private static final class AssignmentExpiryTracker {
        private static final Comparator<Entry> EXPIRY_ORDER =
                (a, b) -> {
                    int cmp =
                            Long.compare(
                                    a.assignment().chosenAtNanos() - b.assignment().chosenAtNanos(),
                                    0L);
                    return cmp != 0 ? cmp : Long.compare(a.entryId, b.entryId);
                };

        private final long assignmentTtlNanos;

        private final TreeSet<Entry> index;

        private long earliestExpiryNanos = NO_WAKEUP;

        private AssignmentExpiryTracker(long assignmentTtlNanos) {
            this.assignmentTtlNanos = assignmentTtlNanos;
            this.index = assignmentTtlNanos > 0L ? new TreeSet<>(EXPIRY_ORDER) : null;
        }

        private long earliestExpiryNanos() {
            return earliestExpiryNanos;
        }

        private boolean hasDueExpiry(long nowNanos) {
            return earliestExpiryNanos != NO_WAKEUP && nowNanos - earliestExpiryNanos >= 0L;
        }

        private boolean recordAdded(Entry entry) {
            if (index == null) return false;
            index.add(entry);
            long previous = earliestExpiryNanos;
            refreshEarliest();
            return earliestExpiryNanos != previous;
        }

        private void refreshEarliest() {
            if (index.isEmpty()) {
                earliestExpiryNanos = NO_WAKEUP;
            } else {
                long expiry = index.first().assignment().chosenAtNanos() + assignmentTtlNanos;
                earliestExpiryNanos = expiry == NO_WAKEUP ? NO_WAKEUP + 1L : expiry;
            }
        }

        private void recordRemoved(Entry entry) {
            if (index != null && index.remove(entry)) refreshEarliest();
        }

        private List<Entry> pollExpired(long nowNanos) {
            if (index == null || index.isEmpty()) return List.of();
            List<Entry> expired = null;
            while (!index.isEmpty()) {
                var first = index.first();
                if (!first.assignment().isExpired(nowNanos, assignmentTtlNanos)) break;
                index.remove(first);
                if (expired == null) expired = new ArrayList<>();
                expired.add(first);
            }
            refreshEarliest();
            return expired == null ? List.of() : expired;
        }

        private void clear() {
            if (index != null) index.clear();
            earliestExpiryNanos = NO_WAKEUP;
        }
    }

    /**
     * Queued per-worker dispatch entry ordered by priority and admission sequence.
     */
    private record Entry(DispatchCandidate candidate, long entryId)
            implements PrefillDispatchPolicy.Candidate {
        @Override
        public long computeTokens() {
            return candidate.assignment().computeTokens();
        }

        @Override
        public int priority() {
            return SchedulingQueue.priority(candidate.request());
        }

        private RequestContext request() {
            return candidate.request();
        }

        private Assignment assignment() {
            return candidate.assignment();
        }
    }

    /**
     * Per-Prefill-worker dispatch queue and latest smoothed load state.
     */
    private static final class WorkerQueue {
        private final long generationId;
        private final PrefillEndpoint endpoint;
        private final String group;
        private final TreeSet<Entry> entries;

        private PrefillEndpoint.SelectionSnapshot latestSnapshot;
        private QueueState state = QueueState.UNSCHEDULED;
        private long nextCheckAtNanos = NO_WAKEUP;
        private int readyPriority = Integer.MIN_VALUE;
        private int inflightDispatches;
        private long inflightComputeTokens;

        private WorkerQueue(
                PrefillEndpoint endpoint,
                String group,
                PrefillEndpoint.SelectionSnapshot initialSnapshot,
                Comparator<Entry> entryOrder) {
            this.generationId = initialSnapshot.generationId();
            this.endpoint = endpoint;
            this.group = group;
            this.latestSnapshot = initialSnapshot;
            this.entries = new TreeSet<>(entryOrder);
        }

        private void updateSnapshot(PrefillEndpoint.SelectionSnapshot snapshot) {
            this.latestSnapshot = newerSnapshot(this.latestSnapshot, snapshot);
        }

        private PrefillEndpoint.SelectionSnapshot effectiveSnapshot() {
            return latestSnapshot.withInflight(inflightDispatches, inflightComputeTokens);
        }
    }
}
