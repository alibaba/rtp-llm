package org.flexlb.worker.endpoint;

import org.flexlb.config.FlexlbConfig;
import org.flexlb.util.Failures;
import org.flexlb.util.formula.PrefillTimePredictor;
import org.flexlb.worker.status.PriorityPreemptionProgress;
import org.flexlb.worker.status.WorkerStatus;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.OptionalLong;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.LongSupplier;
import java.util.function.Predicate;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkState;
import static com.google.common.math.LongMath.saturatedAdd;

/**
 * Maintains per-request compute tokens and resource capacity for one worker generation.
 * Reconciles worker reports under the state lock, then publishes scheduler notifications outside it.
 */
public class PrefillEndpoint extends WorkerEndpoint
        implements EndpointStats.Prefill, SelectionRollback {
    private static final Logger logger = LoggerFactory.getLogger("syncLogger");

    private final Map<String, RequestRegistration> requests = new HashMap<>();
    private final LongSupplier clock = System::currentTimeMillis;
    private final int maxInflightRequests;
    private final Long maxPendingComputeTokens;
    private final double ewmaAlpha;
    private final PrefillTimePredictor predictor = new PrefillTimePredictor();
    private final CapacityNotifier capacityNotifier;
    private final AtomicLong plannedComputeTokens = new AtomicLong();
    private final Map<String, PlannedLoad> plannedLoads = new ConcurrentHashMap<>();

    private long registeredComputeTokens;
    private long reportedUnknownComputeTokens;
    private long reportedUnknownPendingComputeTokens;
    private long reportedExtraComputeTokens;
    private long resourceVersion;
    private long reportedUnknownRequests;
    private long reportedUnknownPendingRequests;
    private long reportedUnknownDurationMs;
    private long engineRunningRequests;
    private long engineMaxBatchTokens;
    private long runningMaxElapsedMs;
    private long runningObservedAtMs;
    private double ewmaBatchDurationMs;
    private SelectionSnapshot selectionSnapshotCache;

    PrefillEndpoint(WorkerStatus status, FlexlbConfig config, CapacityNotifier capacityNotifier) {
        super(status);
        this.capacityNotifier = Objects.requireNonNull(capacityNotifier);
        var admission = config.getRouter().getRoles().getPrefill().getAdmission();
        maxInflightRequests = admission.getMaxInflightRequests();
        maxPendingComputeTokens = admission.getMaxPendingComputeTokens();
        var scheduler = config.getScheduler();
        ewmaAlpha =
                scheduler != null
                                && scheduler.getPrefillDispatch() != null
                                && scheduler.getPrefillDispatch().getSmooth() != null
                        ? scheduler.getPrefillDispatch().getSmooth().getEwmaAlpha()
                        : 0.2;
    }

    public long plannedComputeTokens() {
        return Math.max(0L, plannedComputeTokens.get());
    }

    /**
     * Records soft selector-phase compute tokens planned for {@code requestId} on this endpoint
     * prior to final dispatch registration. Returns an idempotent token that is automatically
     * consumed under the endpoint lock when {@code requestId} registers or released explicitly via
     * {@link #releasePlannedLoad(PlannedLoad)} on cancellation, route removal, or failure.
     */
    public PlannedLoad addPlannedLoad(String requestId, long tokens) {
        Objects.requireNonNull(requestId, "requestId");
        if (tokens <= 0L || !acceptsNewRequests()) return PlannedLoad.NONE;
        var token = new PlannedLoad(getStatus().getGenerationId(), requestId, tokens, true);
        plannedComputeTokens.updateAndGet(current -> saturatedAdd(current, tokens));
        var previous = plannedLoads.put(requestId, token);
        if (previous != null) releasePlannedLoad(previous);
        if (!acceptsNewRequests()) {
            releasePlannedLoad(token);
            return PlannedLoad.NONE;
        }
        return token;
    }

    /**
     * Releases a planned compute-token charge if it has not already been consumed by registration,
     * endpoint close, or an earlier release call.
     */
    public boolean releasePlannedLoad(PlannedLoad token) {
        if (token == null || token == PlannedLoad.NONE) return false;
        checkArgument(
                token.endpointGenerationId == getStatus().getGenerationId(),
                "planned load token belongs to another PrefillEndpoint generation");
        if (!token.deactivate()) return false;
        if (token.requestId != null) plannedLoads.remove(token.requestId, token);
        plannedComputeTokens.updateAndGet(current -> Math.max(0L, current - token.computeTokens));
        return true;
    }

    public PrefillEndpoint.SelectionSnapshot selectionSnapshot() {
        stateLock().lock();
        try {
            long generationId = getStatus().getGenerationId();
            boolean accepting = acceptsNewRequests();
            if (selectionSnapshotCache == null
                    || selectionSnapshotCache.generationId() != generationId
                    || selectionSnapshotCache.resourceVersion() != resourceVersion
                    || selectionSnapshotCache.acceptingRequests() != accepting) {
                long elapsedMs =
                        runningObservedAtMs > 0L
                                ? saturatedAdd(
                                        runningMaxElapsedMs,
                                        Math.max(0L, clock.getAsLong() - runningObservedAtMs))
                                : 0L;
                long pendingRequests = reportedUnknownPendingRequests;
                long pendingTokens = reportedUnknownPendingComputeTokens;
                for (var entry : requests.values()) {
                    if (entry.running) continue;
                    pendingRequests++;
                    pendingTokens =
                            saturatedAdd(
                                    pendingTokens,
                                    saturatedAdd(
                                            entry.computeTokens, entry.reportedExtraComputeTokens));
                }
                selectionSnapshotCache =
                        new SelectionSnapshot(
                                generationId,
                                resourceVersion,
                                currentComputeTokensLocked(),
                                saturatedAdd(requests.size(), reportedUnknownRequests),
                                maxInflightRequests,
                                accepting,
                                pendingRequests,
                                pendingTokens,
                                maxPendingComputeTokens,
                                engineRunningRequests,
                                elapsedMs,
                                Math.round(ewmaBatchDurationMs),
                                engineMaxBatchTokens,
                                System.nanoTime());
            }
            return selectionSnapshotCache;
        } finally {
            stateLock().unlock();
        }
    }

    public Registration<RequestRegistration> tryRegisterSelection(
            String requestId,
            SelectionSnapshot expected,
            long computeTokens,
            long predictedDurationMs) {
        Objects.requireNonNull(expected, "work snapshot");
        return tryRegisterLocked(
                requestId,
                expected.generationId(),
                expected.computeTokens(),
                computeTokens,
                predictedDurationMs);
    }

    /**
     * Atomically registers a Stage-2 assigned request against this exact generation without
     * rejecting concurrent registrations on the same worker.
     */
    public Registration<RequestRegistration> tryRegisterAssignedSelection(
            String requestId,
            long expectedGenerationId,
            long computeTokens,
            long predictedDurationMs) {
        return tryRegisterLocked(
                requestId, expectedGenerationId, null, computeTokens, predictedDurationMs);
    }

    public CommitStatus confirmSelection(
            RequestRegistration entry, WorkerEventSink events, long sequence) {
        stateLock().lock();
        try {
            if (!acceptsNewRequests()) return CommitStatus.UNAVAILABLE;
            if (entry == null
                    || requests.get(entry.requestId()) != entry
                    || entry.phase != RegistrationPhase.REGISTERED)
                return CommitStatus.INVALID_REGISTRATION;
            entry.events = Objects.requireNonNull(events, "events");
            entry.sequence = sequence;
            entry.commit(clock.getAsLong());
            return CommitStatus.COMMITTED;
        } finally {
            stateLock().unlock();
        }
    }

    /**
     * Estimates remaining duration from preceding registered work and the selected request.
     * Missing Engine work or an unknown duration suppresses the estimate.
     */
    public OptionalLong estimatedCompletionDurationMs(RequestRegistration exact, long nowMs) {
        stateLock().lock();
        try {
            if (requests.get(exact.requestId()) != exact || reportedUnknownDurationMs < 0)
                return OptionalLong.empty();
            long duration = reportedUnknownDurationMs;
            for (var entry : requests.values()) {
                if (entry.registrationOrder > exact.registrationOrder) continue;
                if (entry.predictedDurationMs < 0) return OptionalLong.empty();
                long remaining =
                        entry.runningObservedAtMs > 0
                                ? Math.max(
                                        0L,
                                        entry.predictedDurationMs
                                                - entry.observedExecutionMs
                                                - Math.max(0L, nowMs - entry.runningObservedAtMs))
                                : entry.predictedDurationMs;
                duration = saturatedAdd(duration, remaining);
            }
            return OptionalLong.of(duration);
        } finally {
            stateLock().unlock();
        }
    }

    @Override
    public OptionalLong tryGetLoadMetric() {
        if (!stateLock().tryLock()) return OptionalLong.empty();
        try {
            return OptionalLong.of(currentComputeTokensLocked());
        } finally {
            stateLock().unlock();
        }
    }

    @Override
    public int evictExpiredRequests(long ttlMs, Predicate<String> retained) {
        var candidates = new HashSet<RequestRegistration>();
        for (var route : captureCommittedRegistrations())
            if (!retained.test(route.requestId())) candidates.add(route);
        return removeExpiredOrphanRequests(ttlMs, candidates);
    }

    @Override
    public boolean rollbackSelection(WorkerEndpoint.RequestRegistration registration) {
        checkArgument(
                registration.endpointGenerationId() == getStatus().getGenerationId(),
                "request belongs to another endpoint");
        stateLock().lock();
        try {
            var request = requests.get(registration.requestId());
            if (request != registration || request.phase != RegistrationPhase.REGISTERED)
                return false;
            removeRequestRecordLocked(request);
        } finally {
            stateLock().unlock();
        }
        notifyCapacityChanged();
        return true;
    }

    public boolean releaseRequest(RequestRegistration registration) {
        Objects.requireNonNull(registration, "registration");
        stateLock().lock();
        try {
            RequestRegistration entry = requests.get(registration.requestId());
            if (entry != registration) return false;

            removeRequestRecordLocked(entry);
        } finally {
            stateLock().unlock();
        }
        notifyCapacityChanged();
        return true;
    }

    @Override
    public void publishStatus(StatusChange change) {
        if (change instanceof StatusChange.None) {
            return;
        }
        var reconciliation = (StatusChange.Prefill) change;
        if (reconciliation.capacityReleased() || reconciliation.schedulingInputsChanged()) {
            notifyCapacityChanged();
        }
        for (var status : reconciliation.requestStatuses()) {
            var registration = status.registration();
            publishWorkerRequest(
                    registration,
                    registration.events,
                    getStatus().getRole(),
                    status.eventType(),
                    status.errorCode(),
                    "");
        }
    }

    public EndpointStats.PrefillCounts stats() {
        int locallyOwned = 0;
        long maxAgeMs = 0L;
        long nowMs = clock.getAsLong();
        stateLock().lock();
        try {
            for (RequestRegistration entry : requests.values()) {
                locallyOwned++;
                maxAgeMs = Math.max(maxAgeMs, Math.max(0L, nowMs - entry.lastObservedAtMs));
            }

            return new EndpointStats.PrefillCounts(locallyOwned, maxAgeMs);
        } finally {
            stateLock().unlock();
        }
    }

    @Override
    protected StatusChange updateStatusLocked(WorkerStatus.StatusObservation observation) {
        var changes = updateRequestStatusLocked(observation);
        return changes;
    }

    /**
     * Clears request records once and publishes cleanup notifications outside the state lock.
     */
    @Override
    protected void closeEndpoint() {
        Throwable cleanupFailure = null;
        try {
            for (var registration : removeRequestsOnClose()) {
                try {
                    publishWorkerRequest(
                            registration,
                            registration.events,
                            getStatus().getRole(),
                            RequestEventType.ENDPOINT_CLOSED,
                            0L,
                            "Prefill endpoint closed: " + ipPort());
                } catch (Throwable notificationFailure) {
                    cleanupFailure = Failures.append(cleanupFailure, notificationFailure);
                }
            }

        } catch (Throwable committedCleanupFailure) {
            cleanupFailure = Failures.append(cleanupFailure, committedCleanupFailure);
        }
        notifyCapacityChanged();
        Failures.rethrow(cleanupFailure, "Prefill endpoint close failed");
    }

    /**
     * Captures cleanup notifications and clears all records in one Endpoint lock.
     */
    private List<RequestRegistration> removeRequestsOnClose() {
        List<RequestRegistration> ownedItems = new ArrayList<>();

        stateLock().lock();
        try {
            for (var entry : requests.values()) {
                if (entry.events != null) ownedItems.add(entry);
            }

            requests.clear();
            for (var planned : List.copyOf(plannedLoads.values())) {
                releasePlannedLoad(planned);
            }
            plannedLoads.clear();
            plannedComputeTokens.set(0L);

            registeredComputeTokens = 0L;
            reportedUnknownComputeTokens = 0L;
            reportedUnknownPendingComputeTokens = 0L;
            reportedExtraComputeTokens = 0L;
            reportedUnknownRequests = 0L;
            reportedUnknownPendingRequests = 0L;
            reportedUnknownDurationMs = 0L;
            engineRunningRequests = 0L;
            runningMaxElapsedMs = 0L;
            runningObservedAtMs = 0L;
            resourceVersion++;
        } finally {
            stateLock().unlock();
        }
        ownedItems.sort(
                Comparator.comparingLong((RequestRegistration entry) -> entry.sequence)
                        .thenComparing(RequestRegistration::requestId));

        return ownedItems;
    }

    /**
     * Captures committed registrations before querying Scheduler retention outside the state lock.
     */
    private List<RequestRegistration> captureCommittedRegistrations() {
        stateLock().lock();
        try {
            return requests.values().stream()
                    .filter(entry -> entry.phase == RegistrationPhase.COMMITTED)
                    .toList();
        } finally {
            stateLock().unlock();
        }
    }

    private int removeExpiredOrphanRequests(long ttlMs, Set<RequestRegistration> candidates) {
        int removed = 0;
        stateLock().lock();
        try {
            for (var entry : List.copyOf(requests.values())) {
                if (entry.phase == RegistrationPhase.COMMITTED
                        && candidates.contains(entry)
                        && clock.getAsLong() - entry.lastObservedAtMs >= Math.max(0L, ttlMs)) {
                    removeRequestRecordLocked(entry);
                    removed++;
                }
            }
        } finally {
            stateLock().unlock();
        }
        if (removed > 0) notifyCapacityChanged();
        return removed;
    }

    /**
     * Removes the exact request and releases its capacity while advancing the resource version.
     */
    private void removeRequestRecordLocked(RequestRegistration entry) {
        if (!requests.remove(entry.requestId, entry)) return;
        checkState(
                registeredComputeTokens >= entry.computeTokens,
                "Prefill compute-token count underflow");
        registeredComputeTokens -= entry.computeTokens;
        reportedExtraComputeTokens -= entry.reportedExtraComputeTokens;
        resourceVersion++;
    }

    private void notifyCapacityChanged() {
        try {
            capacityNotifier.notifyChanged(this);
        } catch (RuntimeException failure) {
            logger.error("Prefill capacity notification failed", failure);
        }
    }

    private Registration<RequestRegistration> tryRegisterLocked(
            String requestId,
            long expectedGenerationId,
            Long expectedComputeTokens,
            long computeTokens,
            long predictedDurationMs) {
        checkArgument(predictedDurationMs >= -1L, "invalid predicted duration");
        Objects.requireNonNull(requestId, "requestId");
        checkArgument(computeTokens >= 0L, "computeTokens must be non-negative");
        stateLock().lock();
        try {
            if (!acceptsNewRequests())
                return new Registration<>(WorkerEndpoint.RegistrationStatus.UNAVAILABLE, null);
            if (getStatus().getGenerationId() != expectedGenerationId)
                return new Registration<>(WorkerEndpoint.RegistrationStatus.VERSION_CONFLICT, null);
            if (saturatedAdd(requests.size(), reportedUnknownRequests) >= maxInflightRequests
                    || isPendingTokenCapacityBlockedLocked(computeTokens))
                return Registration.rejected(RegistrationStatus.CAPACITY_FULL);
            if (expectedComputeTokens != null
                    && currentComputeTokensLocked() != expectedComputeTokens)
                return Registration.rejected(RegistrationStatus.VERSION_CONFLICT);
            if (requests.containsKey(requestId))
                return Registration.rejected(RegistrationStatus.ALREADY_REGISTERED);
            var record =
                    new RequestRegistration(
                            expectedGenerationId,
                            requestId,
                            RegistrationPhase.REGISTERED,
                            clock.getAsLong());
            record.computeTokens = computeTokens;
            record.predictedDurationMs = predictedDurationMs;
            record.registrationOrder = resourceVersion;
            requests.put(requestId, record);
            registeredComputeTokens += computeTokens;
            resourceVersion++;
            var planned = plannedLoads.remove(requestId);
            if (planned != null) releasePlannedLoad(planned);
            return new Registration<>(WorkerEndpoint.RegistrationStatus.REGISTERED, record);
        } finally {
            stateLock().unlock();
        }
    }

    private boolean isPendingTokenCapacityBlockedLocked(long incomingComputeTokens) {
        if (maxPendingComputeTokens == null || engineRunningRequests == 0L) return false;
        long pendingRequests = reportedUnknownPendingRequests;
        long pendingTokens = reportedUnknownPendingComputeTokens;
        for (var entry : requests.values()) {
            if (entry.running) continue;
            pendingRequests++;
            pendingTokens =
                    saturatedAdd(
                            pendingTokens,
                            saturatedAdd(entry.computeTokens, entry.reportedExtraComputeTokens));
        }
        return pendingRequests > 0L
                && (pendingTokens >= maxPendingComputeTokens
                        || saturatedAdd(pendingTokens, incomingComputeTokens)
                                > maxPendingComputeTokens);
    }

    private long currentComputeTokensLocked() {
        return saturatedAdd(
                saturatedAdd(registeredComputeTokens, reportedExtraComputeTokens),
                reportedUnknownComputeTokens);
    }

    /**
     * Matches Worker reports to registered requests and removes completed resource records.
     */
    private StatusChange.Prefill updateRequestStatusLocked(
            WorkerStatus.StatusObservation observation) {
        long nowMs = clock.getAsLong();
        var finishedRequests = matchFinishedRequests(observation.finishedTasks());
        var engine = observation.engine();
        var statuses =
                new ArrayList<PrefillRequestStatus>(
                        finishedRequests.size() + engine.runningTaskList().size());

        for (var finished : finishedRequests.values()) {
            RequestEventType kind;
            if (finished.errorCode() == 0L) {
                kind = RequestEventType.COMPLETED;
            } else if (finished.preemptionProgress() == PriorityPreemptionProgress.CANCELED
                    && finished.errorCode()
                            == StrategyErrorType.PRIORITY_PREEMPTED.getErrorCode()) {
                kind = RequestEventType.PRIORITY_CANCELLED;
            } else {
                kind = RequestEventType.FAILED;
            }
            var entry = finished.owner();
            recordBatchDurationSampleLocked(finished, entry, nowMs);
            statuses.add(new PrefillRequestStatus(entry, kind, finished.errorCode()));
        }

        for (var finished : finishedRequests.values()) {
            removeRequestRecordLocked(finished.owner());
        }

        boolean changed = !finishedRequests.isEmpty();
        long previousExtraComputeTokens = reportedExtraComputeTokens;
        long previousEngineRunningRequests = engineRunningRequests;
        long previousEngineMaxBatchTokens = engineMaxBatchTokens;
        Set<String> previouslyRunning = null;
        reportedExtraComputeTokens = 0L;
        for (var entry : requests.values()) {
            entry.reportedExtraComputeTokens = 0L;
            if (entry.running) {
                if (previouslyRunning == null) previouslyRunning = new HashSet<>();
                previouslyRunning.add(entry.requestId);
                entry.running = false;
            }
        }
        Set<String> unknown = new HashSet<>(), known = new HashSet<>();
        long unknownComputeTokens = 0L;
        long unknownPendingComputeTokens = 0L;
        long unknownPendingRequests = 0L;
        long unknownDurationMs = 0L;
        long runningCountFromTasks = 0L;
        long maxRunningElapsed = 0L;
        boolean hasRunningTask = false;
        boolean unknownDuration = false;
        for (var task : engine.runningTaskList().values()) {
            if (finishedRequests.containsKey(task.requestId())) continue;
            var entry = requests.get(task.requestId());
            if (entry == null) {
                if (!task.isPriorityCancelOverlayOnly()) {
                    unknown.add(task.requestId());
                    long tokens =
                            task.inputLength() <= 0
                                    ? Long.MAX_VALUE
                                    : predictor.computeTokens(
                                            task.inputLength(),
                                            task.telemetry().prefixLengthValid()
                                                    ? task.prefixLength()
                                                    : 0L);
                    unknownComputeTokens = saturatedAdd(unknownComputeTokens, tokens);
                    if (task.phase() == org.flexlb.worker.status.TaskPhase.RUNNING) {
                        runningCountFromTasks++;
                        hasRunningTask = true;
                        maxRunningElapsed =
                                Math.max(maxRunningElapsed, Math.max(0L, task.executionTimeMs()));
                    } else {
                        unknownPendingRequests++;
                        unknownPendingComputeTokens =
                                saturatedAdd(unknownPendingComputeTokens, tokens);
                    }
                    if (task.inputLength() <= 0) unknownDuration = true;
                    else {
                        long duration =
                                PrefillTimePredictor.estimateDurationMs(
                                        task.inputLength(),
                                        task.telemetry().prefixLengthValid()
                                                ? task.prefixLength()
                                                : 0);
                        unknownDurationMs =
                                saturatedAdd(
                                        unknownDurationMs,
                                        Math.max(
                                                0L,
                                                duration - Math.max(0L, task.executionTimeMs())));
                    }
                }
                continue;
            }
            if (!task.isPriorityCancelOverlayOnly()) {
                known.add(task.requestId());
                if (task.inputLength() > 0) {
                    long actual =
                            predictor.computeTokens(
                                    task.inputLength(),
                                    task.telemetry().prefixLengthValid()
                                            ? task.prefixLength()
                                            : 0L);
                    entry.reportedExtraComputeTokens = Math.max(0L, actual - entry.computeTokens);
                    reportedExtraComputeTokens += entry.reportedExtraComputeTokens;
                }
                if (entry.phase == RegistrationPhase.COMMITTED) {
                    statuses.add(new PrefillRequestStatus(entry, RequestEventType.ACTIVE, 0L));
                }
            }
            if (entry.phase != RegistrationPhase.COMMITTED) continue;
            entry.lastObservedAtMs = Math.max(entry.lastObservedAtMs, nowMs);
            if (task.phase() == org.flexlb.worker.status.TaskPhase.RUNNING) {
                entry.running = true;
                if (entry.runningStartedAtMs == 0L) entry.runningStartedAtMs = nowMs;
                entry.runningObservedAtMs = nowMs;
                long reportedExecMs = Math.max(0L, task.executionTimeMs());
                entry.observedExecutionMs = reportedExecMs;
                long elapsedMs =
                        reportedExecMs > 0L
                                ? reportedExecMs
                                : Math.max(0L, nowMs - entry.runningStartedAtMs);
                runningCountFromTasks++;
                hasRunningTask = true;
                maxRunningElapsed = Math.max(maxRunningElapsed, elapsedMs);
            }
        }

        boolean runningStateChanged = false;
        for (var entry : requests.values()) {
            if (!entry.running) entry.runningStartedAtMs = 0L;
            boolean wasRunning =
                    previouslyRunning != null && previouslyRunning.contains(entry.requestId);
            if (entry.running != wasRunning) {
                runningStateChanged = true;
            }
        }

        long total =
                saturatedAdd(
                        Math.max(0L, engine.waitingQueryLen()),
                        Math.max(0L, engine.runningQueryLen()));
        long unknownCount = Math.max(unknown.size(), Math.max(0L, total - known.size()));
        if (unknownCount > unknown.size()) {
            unknownComputeTokens = Long.MAX_VALUE;
            unknownPendingRequests =
                    saturatedAdd(unknownPendingRequests, unknownCount - unknown.size());
            unknownPendingComputeTokens = Long.MAX_VALUE;
            unknownDuration = true;
        }
        reportedUnknownDurationMs = unknownDuration ? -1L : unknownDurationMs;
        long nextEngineRunningRequests =
                Math.max(Math.max(0L, engine.runningQueryLen()), runningCountFromTasks);
        long nextEngineMaxBatchTokens = Math.max(0L, engine.maxBatchTokensSize());
        boolean released =
                !finishedRequests.isEmpty()
                        || runningStateChanged
                        || unknownComputeTokens < reportedUnknownComputeTokens
                        || unknownPendingComputeTokens < reportedUnknownPendingComputeTokens
                        || reportedExtraComputeTokens < previousExtraComputeTokens
                        || nextEngineRunningRequests < previousEngineRunningRequests;
        changed |=
                runningStateChanged
                        || unknownComputeTokens != reportedUnknownComputeTokens
                        || unknownPendingComputeTokens != reportedUnknownPendingComputeTokens
                        || unknownPendingRequests != reportedUnknownPendingRequests
                        || reportedExtraComputeTokens != previousExtraComputeTokens
                        || unknownCount != reportedUnknownRequests
                        || nextEngineRunningRequests != previousEngineRunningRequests
                        || nextEngineMaxBatchTokens != previousEngineMaxBatchTokens;
        released |= unknownCount < reportedUnknownRequests;
        boolean previousHasRunningTask = runningObservedAtMs > 0L;
        long previousRunningMaxElapsedMs = runningMaxElapsedMs;
        reportedUnknownRequests = unknownCount;
        reportedUnknownPendingRequests = unknownPendingRequests;
        reportedUnknownComputeTokens = unknownComputeTokens;
        reportedUnknownPendingComputeTokens = unknownPendingComputeTokens;
        engineRunningRequests = nextEngineRunningRequests;
        engineMaxBatchTokens = nextEngineMaxBatchTokens;
        runningMaxElapsedMs = hasRunningTask ? maxRunningElapsed : 0L;
        runningObservedAtMs = hasRunningTask ? nowMs : 0L;
        if (changed) {
            resourceVersion++;
        } else if (hasRunningTask != previousHasRunningTask
                || (hasRunningTask && maxRunningElapsed < previousRunningMaxElapsedMs)) {
            selectionSnapshotCache = null;
        }
        return new StatusChange.Prefill(statuses, changed, released);
    }

    private Map<String, FinishedTaskObservation> matchFinishedRequests(
            Map<String, WorkerStatus.TaskObservation> finishedTasks) {
        // Both maps are keyed by request ID; worker history may outnumber local requests.
        var candidateIds =
                requests.size() < finishedTasks.size() ? requests.keySet() : finishedTasks.keySet();
        Map<String, FinishedTaskObservation> matched = new HashMap<>();
        for (String requestId : candidateIds) {
            var entry = requests.get(requestId);
            var task = finishedTasks.get(requestId);
            if (entry == null || task == null || entry.phase != RegistrationPhase.COMMITTED) {
                continue;
            }

            var next =
                    new FinishedTaskObservation(
                            entry,
                            task.errorCode(),
                            task.priorityPreemptionProgress(),
                            task.executionTimeMs());
            matched.put(requestId, next);
        }
        return matched;
    }

    private void recordBatchDurationSampleLocked(
            FinishedTaskObservation finished, RequestRegistration entry, long nowMs) {
        long sampleMs = finished.executionTimeMs();
        if (sampleMs <= 0L) {
            sampleMs =
                    entry.observedExecutionMs > 0L
                            ? entry.observedExecutionMs
                            : entry.runningStartedAtMs > 0L
                                    ? Math.max(0L, nowMs - entry.runningStartedAtMs)
                                    : 0L;
        }
        if (sampleMs <= 0L) return;
        ewmaBatchDurationMs =
                ewmaBatchDurationMs <= 0.0
                        ? sampleMs
                        : ewmaAlpha * sampleMs + (1.0 - ewmaAlpha) * ewmaBatchDurationMs;
    }

    /**
     * Request status matched to its exact Prefill registration, published after ledger reconciliation.
     */
    public record PrefillRequestStatus(
            RequestRegistration registration, RequestEventType eventType, long errorCode) {
        public PrefillRequestStatus {
            Objects.requireNonNull(registration, "registration");
            Objects.requireNonNull(eventType, "eventType");
            checkArgument(
                    eventType != RequestEventType.ALLOCATED,
                    "Prefill status must describe execution or completion");
            checkArgument(
                    eventType != RequestEventType.ACTIVE || errorCode == 0L,
                    "an active Prefill request status cannot carry an error code");
        }
    }

    /**
     * Freezes work estimates, request capacity, and engine pacing observations for selection and
     * Stage-2 dispatch.
     */
    public record SelectionSnapshot(
            long generationId,
            long resourceVersion,
            long computeTokens,
            long outstandingRequests,
            int maxInflightRequests,
            boolean acceptingRequests,
            long pendingRequests,
            long pendingComputeTokens,
            Long maxPendingComputeTokens,
            long runningRequests,
            long runningElapsedMs,
            long ewmaBatchDurationMs,
            long engineMaxBatchTokens,
            long capturedAtNanos) {
        public boolean admissionBlocked() {
            return outstandingRequests >= maxInflightRequests
                    || (maxPendingComputeTokens != null
                            && runningRequests > 0L
                            && pendingRequests > 0L
                            && pendingComputeTokens >= maxPendingComputeTokens);
        }

        public SelectionSnapshot withInflight(int inflightRequests, long inflightComputeTokens) {
            if (inflightRequests == 0) return this;
            return new SelectionSnapshot(
                    generationId,
                    resourceVersion,
                    computeTokens,
                    saturatedAdd(outstandingRequests, inflightRequests),
                    maxInflightRequests,
                    acceptingRequests,
                    saturatedAdd(pendingRequests, inflightRequests),
                    saturatedAdd(pendingComputeTokens, inflightComputeTokens),
                    maxPendingComputeTokens,
                    runningRequests,
                    runningElapsedMs,
                    ewmaBatchDurationMs,
                    engineMaxBatchTokens,
                    capturedAtNanos);
        }
    }

    /**
     * Retains one Prefill selection and its compute-token charge; event association and updates
     * require the endpoint lock.
     */
    public static final class RequestRegistration implements WorkerEndpoint.RequestRegistration {
        private final long endpointGenerationId;

        private RegistrationPhase phase;

        private final String requestId;

        private volatile WorkerEventSink events;
        // Keeps retry notifications in submission order when this endpoint closes.
        private long sequence;

        /**
         * Input tokens requiring computation after cache reuse; charged until this record is removed.
         */
        private long computeTokens;

        // Engine work exceeding the cache estimate, replaced on each full status report.
        private long reportedExtraComputeTokens;

        private long lastObservedAtMs;
        private long predictedDurationMs = -1L;
        private long registrationOrder;
        private long runningStartedAtMs;
        private long runningObservedAtMs;
        private long observedExecutionMs;
        private boolean running;

        private RequestRegistration(
                long endpointGenerationId, String requestId, RegistrationPhase phase, long nowMs) {
            this.endpointGenerationId = endpointGenerationId;
            this.phase = phase;
            this.requestId = Objects.requireNonNull(requestId);
            this.lastObservedAtMs = nowMs;
        }

        @Override
        public String requestId() {
            return requestId;
        }

        @Override
        public long endpointGenerationId() {
            return endpointGenerationId;
        }

        private void commit(long nowMs) {
            lastObservedAtMs = nowMs;
            phase = RegistrationPhase.COMMITTED;
        }
    }

    /**
     * Idempotent token representing one request's soft planned compute-token charge on a specific
     * Prefill endpoint generation.
     */
    public static final class PlannedLoad {
        public static final PlannedLoad NONE = new PlannedLoad(0L, null, 0L, false);

        private final long endpointGenerationId;
        private final String requestId;
        private final long computeTokens;
        private final AtomicBoolean active;

        private PlannedLoad(
                long endpointGenerationId, String requestId, long computeTokens, boolean active) {
            this.endpointGenerationId = endpointGenerationId;
            this.requestId = requestId;
            this.computeTokens = computeTokens;
            this.active = new AtomicBoolean(active);
        }

        private boolean deactivate() {
            return active.compareAndSet(true, false);
        }
    }

    private record FinishedTaskObservation(
            RequestRegistration owner,
            long errorCode,
            PriorityPreemptionProgress preemptionProgress,
            long executionTimeMs) {}
}
