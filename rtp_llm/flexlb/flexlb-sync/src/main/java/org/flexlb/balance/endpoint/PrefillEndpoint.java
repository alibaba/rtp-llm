package org.flexlb.balance.endpoint;

import io.grpc.Status;
import org.flexlb.balance.AdmissionVersion;
import org.flexlb.balance.delivery.CapacityBoundary;
import org.flexlb.balance.delivery.DeliveryStrategy;
import org.flexlb.balance.prediction.FormulaPredictor;
import org.flexlb.balance.prediction.LearningPredictor;
import org.flexlb.balance.prediction.PrefillBatchFeatures;
import org.flexlb.balance.prediction.PrefillPredictionBoundary;
import org.flexlb.balance.prediction.PrefillTimePredictor;
import org.flexlb.balance.projection.RouteProjection;
import org.flexlb.balance.scheduler.EndpointEventProjector;
import org.flexlb.balance.scheduler.PlacementAvailability;
import org.flexlb.balance.scheduler.PrefillQueueFlow;
import org.flexlb.balance.scheduler.RequestExecution;
import org.flexlb.balance.scheduler.ScheduledRequest;
import org.flexlb.balance.scheduler.WorkerBatcher;
import org.flexlb.balance.strategy.PrefillTokenWorkload;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.RoutingConfig;
import org.flexlb.dao.loadbalance.AdmissionRejectReason;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.engine.grpc.EngineRpcService;
import org.flexlb.service.grpc.EngineGrpcService;
import org.flexlb.service.monitor.BatchSchedulerReporter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.List;
import java.util.Map;
import java.util.OptionalLong;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.function.LongPredicate;

public class PrefillEndpoint extends WorkerEndpoint {

    /**
     * Generation capability for preparing and committing one NON_BATCH route
     * group. Queued requests keep their canonical identity without keeping an
     * endpoint generation alive while waiting for delivery.
     */
    public final class RouteCommitAdmission implements AutoCloseable {
        private EndpointGenerationLifecycle.HandoffPermit generationHandoff;

        private RouteCommitAdmission(
                EndpointGenerationLifecycle.HandoffPermit generationHandoff) {
            this.generationHandoff = generationHandoff;
        }

        /** Reserve one send slot while this transaction pins the worker generation. */
        public PrefillState.ReservationResult<PrefillState.RouteReservation> reserve(
                ScheduledRequest item, long predictedMs) {
            if (generationHandoff == null) {
                throw new IllegalStateException("route admission is already closed or committed");
            }
            return prefillState.reserveRoute(item, predictedMs, inflightRequestLimit);
        }

        public PrefillState.CommittedHandoff commit(
                List<ScheduledRequest> exactItems,
                List<PrefillState.RouteReservation> exactReservations) {
            EndpointGenerationLifecycle.HandoffPermit exact = generationHandoff;
            if (exact == null) {
                throw new IllegalStateException(
                        "route commit no longer owns its generation handoff");
            }
            PrefillState.CommittedHandoff committed =
                    prefillState.commitRouteGroup(
                            exactItems, exactReservations, exact);
            generationHandoff = null;
            return committed;
        }

        @Override
        public void close() {
            EndpointGenerationLifecycle.HandoffPermit exact = generationHandoff;
            generationHandoff = null;
            if (exact != null) {
                exact.close();
            }
        }
    }

    private static final Logger logger = LoggerFactory.getLogger("syncLogger");
    private static final long REFILL_WATCH_TIMEOUT_MS = 5_000L;
    private static final long REFILL_RETRY_NANOS = TimeUnit.MILLISECONDS.toNanos(250L);
    private static final PrefillTimePredictor.Evaluator DEFAULT_BATCH_PREDICTOR = new FormulaPredictor(
            new RoutingConfig.ExecutionTimeEstimatorConfig().getExpression());
    private final PrefillTimePredictor predictor;
    private final long inflightRequestLimit;
    private final boolean reportPendingTokenWork;

    /** Engine waiting-queue admission gate; null when tokenBalance disables the gate. */
    private final EngineQueueAdmission engineQueueAdmission;
    private final WorkerBatcher runtime;
    private final PrefillState prefillState;
    private final EndpointEventProjector endpointEvents;
    private final BatchSchedulerReporter reporter;
    private final PlacementAvailability placementAvailability;
    private final boolean predictiveRefill;
    private final PrefillReleaseForecast directRefillForecast;
    private final long statusPollIntervalNanos;
    private final int maxWaitingStreams;
    private final Object refillWatchLock = new Object();
    private volatile EngineGrpcService refillClient;
    private volatile CompletableFuture<EngineRpcService.PrefillRefillGrantPB> refillWatch;
    private volatile boolean refillWatchClosed;
    private long refillFailureNanos;
    private boolean refillRetryPending;

    PrefillEndpoint(WorkerStatus status,
                    FlexlbConfig config,
                    DeliveryStrategy deliveryStrategy,
                    EndpointEventProjector endpointEvents,
                    BatchSchedulerReporter reporter) {
        this(status, config, deliveryStrategy,
                endpointEvents, reporter,
                new PlacementAvailability());
    }

    PrefillEndpoint(WorkerStatus status,
                    FlexlbConfig config,
                    DeliveryStrategy deliveryStrategy,
                    EndpointEventProjector endpointEvents,
                    BatchSchedulerReporter reporter,
                    PlacementAvailability placementAvailability) {
        super(status);
        this.reporter = java.util.Objects.requireNonNull(reporter, "reporter");
        this.endpointEvents = java.util.Objects.requireNonNull(
                endpointEvents, "endpointEvents");
        this.placementAvailability = java.util.Objects.requireNonNull(
                placementAvailability, "placementAvailability");
        this.predictor = createPredictor(config);
        boolean refillEnabled = status.getRole() == RoleType.PREFILL
                && config.getDispatcher().isPredictivePrefillRefill();
        this.predictiveRefill = refillEnabled && config.getDispatcher().requiresGenerateInput();
        this.directRefillForecast = refillEnabled && !predictiveRefill
                ? new PrefillReleaseForecast() : null;
        this.statusPollIntervalNanos = directRefillForecast == null ? 0L
                : TimeUnit.MILLISECONDS.toNanos(
                        config.getWorkerRegistry().getHealth().getStatusPollIntervalMs());
        this.maxWaitingStreams = config.getDispatcher().getMaxWaitingSizePrefillWorker();
        this.inflightRequestLimit = config.getDispatcher().getType() == DispatcherConfig.Type.NON_BATCH
                ? config.getDispatcher().getMaxInflightPerPrefillWorker() : 0L;
        this.runtime = new WorkerBatcher(
                status.getIpPort(), this, config,
                deliveryStrategy, endpointEvents);
        this.prefillState = runtime.ownedState();
        RoutingConfig.PrefillConfig prefillRouting = config.getRouter()
                .getRoles().getPrefill();
        RoutingConfig.TokenBalanceConfig tokenBalance =
                prefillRouting == null ? null : prefillRouting.getTokenBalance();
        this.engineQueueAdmission = tokenBalance == null
                || tokenBalance.getEngineQueueAdmissionThreshold() == null
                ? null
                : new EngineQueueAdmission(
                        tokenBalance.getEngineQueueAdmissionThreshold(),
                        tokenBalance.getEngineQueueOverloadDurationMs());
        if (engineQueueAdmission != null) {
            prefillState.configureEngineQueueAdmission(engineQueueAdmission);
        }
        RoutingConfig.HotspotReleaseConfig hotspotRelease =
                prefillRouting == null ? null : prefillRouting.getHotspotRelease();
        this.reportPendingTokenWork = tokenBalance != null || hotspotRelease != null && hotspotRelease.isEnabled();
    }

    /** Sustained Engine waiting-queue congestion verdict; UNKNOWN before the first status. */
    public EngineQueueAdmission.State engineQueueAdmissionState() {
        EngineQueueAdmission admission = engineQueueAdmission;
        return admission == null
                ? EngineQueueAdmission.State.UNKNOWN : admission.state();
    }

    /** Whether the Engine waiting-queue gate blocks new work on this endpoint. */
    public boolean engineQueueAdmissionBlocked() {
        EngineQueueAdmission admission = engineQueueAdmission;
        return admission != null
                && admission.state() != EngineQueueAdmission.State.UNKNOWN
                && (admission.state() == EngineQueueAdmission.State.CONGESTED
                        || admission.dispatchBlocked());
    }

    /** Start the attached generation exactly once before routing publication. */
    void startGeneration() {
        runtime.start();
    }

    /** Capture the canonical queue/work inputs for one pure route projection. */
    public RouteProjection.Inputs captureRouteProjectionInputs() {
        return runtime.captureRouteProjectionInputs();
    }

    /** Stable delivery semantics selected once for this endpoint generation. */
    public RouteProjection.DeliveryProjection deliveryProjection() {
        return runtime.deliveryProjection();
    }

    /** Publish one exact route after validating its generation pin. */
    public boolean offerPinned(
            GenerationPin exactPin,
            ScheduledRequest exactItem) {
        return offerPinned(exactPin, exactItem, PrefillQueueFlow.Event.ENQUEUE);
    }

    public boolean offerPinned(GenerationPin exactPin, ScheduledRequest exactItem, PrefillQueueFlow.Event event) {
        requirePinnedGeneration(exactPin);
        return runtime.offer(exactItem, event);
    }

    /** Publish a role/group-scoped edge after real queue or status progress. */
    public void signalPlacementCapacityChanged() {
        WorkerStatus.TopologySnapshot topology =
                getStatus().topologySnapshot();
        placementAvailability.capacityChanged(
                getStatus().getRole(), topology.group(), ipPort());
    }

    public boolean takeWaitingForMigration(GenerationPin pin, ScheduledRequest item) {
        requirePinnedGeneration(pin);
        return runtime.takeWaitingForMigration(item);
    }

    /** Remove only the supplied canonical ACTIVE queue identity. */
    public boolean removeQueued(
            ScheduledRequest exactItem,
            String reason) {
        return runtime.removeQueued(exactItem, reason);
    }

    public boolean removeQueued(ScheduledRequest exactItem, String reason, PrefillQueueFlow.Event event) {
        return runtime.removeQueued(exactItem, reason, event);
    }

    public WorkerBatcher.QueueMetrics queueMetricsSnapshot() {
        return runtime.queueMetricsSnapshot();
    }

    /** Read the last scheduling decision without traversing or locking the queue. */
    public Map<String, Object> queueWaitDiagnostics() {
        return runtime.waitDiagnostics();
    }

    /** Capture exact queued identities for eviction planning. */
    public WorkerBatcher.QueueSnapshot captureQueueSnapshot() {
        return runtime.captureQueueSnapshot();
    }

    public int queuedRequestCount() {
        return runtime.queueSize();
    }

    /** A forecast may request a fresher status, never change the admission limit. */
    public long nextDirectRefillStatusDelayNanos(
            WorkerStatus.EngineObservation observation, long rpcStartedNanos) {
        if (directRefillForecast == null || !getStatus().isActiveGeneration()) {
            return -1L;
        }
        return directRefillForecast.nextProbeDelayNanos(
                observation, rpcStartedNanos, statusPollIntervalNanos, predictor,
                runtime.needsDirectRefillStatusRefresh());
    }

    public boolean shouldRefreshDirectRefillStatus(WorkerStatus.EngineObservation observation) {
        return directRefillForecast != null && getStatus().isActiveGeneration()
                && directRefillForecast.isCurrent(observation)
                && runtime.needsDirectRefillStatusRefresh();
    }

    /** Start or recover the worker's independent grant stream once discovery knows this generation. */
    public void watchPrefillRefill(EngineGrpcService client) {
        if (!predictiveRefill || !getStatus().isActiveGeneration()) {
            return;
        }
        if (getStatus().getDpSize() > 1) {
            stopRefillWatch();
            runtime.disablePrefillRefillForGeneration();
            return;
        }
        synchronized (refillWatchLock) {
            if (refillWatchClosed) {
                return;
            }
            refillClient = client;
        }
        ensureRefillWatch(client);
    }

    public void requestPrefillRefill() {
        EngineGrpcService client = refillClient;
        if (client != null) { ensureRefillWatch(client); }
    }

    private void ensureRefillWatch(EngineGrpcService client) {
        if (refillWatchClosed || refillWatch != null || !getStatus().isActiveGeneration()
                || !runtime.needsPrefillRefill()) {
            return;
        }
        CompletableFuture<EngineRpcService.PrefillRefillGrantPB> watch;
        long startedNanos = System.nanoTime();
        synchronized (refillWatchLock) {
            if (refillWatchClosed || refillWatch != null
                    || refillRetryPending && startedNanos - refillFailureNanos < REFILL_RETRY_NANOS) {
                return;
            }
            refillRetryPending = false;
            try {
                watch = java.util.Objects.requireNonNull(client.awaitPrefillRefillAsync(
                        getIp(), getGrpcPort(), maxWaitingStreams, -1, REFILL_WATCH_TIMEOUT_MS));
            } catch (RuntimeException failure) {
                refillRetryPending = true;
                refillFailureNanos = System.nanoTime();
                // A control connection failure does not undo an accepted Master queue entry.
                logger.warn("Failed to start Prefill refill watch for {}", ipPort(), failure);
                return;
            }
            refillWatch = watch;
        }
        watch.whenCompleteAsync((grant, failure) -> {
            boolean transientControlFailure = failure != null || grant == null
                    || (grant.getGrantId() == 0 && System.nanoTime() - startedNanos < REFILL_RETRY_NANOS);
            synchronized (refillWatchLock) {
                if (refillWatchClosed || refillWatch != watch) {
                    return;
                }
                refillWatch = null;
                if (transientControlFailure) {
                    refillRetryPending = true;
                    refillFailureNanos = System.nanoTime();
                }
            }
            if (!getStatus().isActiveGeneration()) {
                return;
            }
            if (failure != null) {
                if (Status.fromThrowable(failure).getCode() == Status.Code.UNIMPLEMENTED) {
                    stopRefillWatch();
                    runtime.disablePrefillRefillForGeneration();
                }
                // Discovery/status retries transient control errors at its normal cadence.
                return;
            }
            if (!transientControlFailure && grant.getGrantId() != 0 && grant.getMaxRequests() > 0) {
                runtime.applyPrefillRefillGrant(
                        grant.getGrantId(), grant.getMaxRequests(), grant.getComputeTokens());
            }
            if (!transientControlFailure) {
                ensureRefillWatch(client);
            }
        });
    }

    private void stopRefillWatch() {
        CompletableFuture<EngineRpcService.PrefillRefillGrantPB> cancelled;
        synchronized (refillWatchLock) {
            refillWatchClosed = true;
            refillClient = null;
            cancelled = refillWatch;
            refillWatch = null;
        }
        if (cancelled != null) {
            cancelled.cancel(false);
        }
    }

    /** Runs once, after every accepted generation handoff has released its pin. */
    @Override
    protected void closeEndpoint() {
        stopRefillWatch();
        // A self-await invariant escapes here before ledger mutation/event
        // publication. Ordinary stop cleanup failures are returned only after
        // the exact worker has exited, and are aggregated below.
        Throwable retirementFailure = runtime.stopAndAwait();
        int retiredWaitingRequests = 0;
        long retiredWaitingComputeTokens = 0L;
        try {
            PrefillState.Retirement retirement =
                    prefillState.retireGenerationOwnership();
            retiredWaitingRequests = retirement.retiredWaitingRequests();
            retiredWaitingComputeTokens = retirement.retiredWaitingComputeTokens();
            if (!retirement.ownedItems().isEmpty()) {
                try {
                    endpointEvents.onPrefillGenerationRetired(
                            this, retirement.ownedItems());
                } catch (Throwable callbackFailure) {
                    retirementFailure = appendRetirementFailure(
                            retirementFailure, callbackFailure);
                }
            }
            retirementFailure = appendRetirementFailure(
                    retirementFailure, retirement.invariantFailure());
            List<PrefillState.BatchCompletion> completions =
                    retirement.batchCompletions();
            for (int index = 0; index < completions.size(); index++) {
                PrefillState.BatchCompletion completion =
                        completions.get(index);
                try {
                    reportBatchCompletion(completion);
                } catch (Throwable reportingFailure) {
                    retirementFailure = appendRetirementFailure(
                            retirementFailure, reportingFailure);
                }
            }
        } catch (Throwable committedRetirementFailure) {
            retirementFailure = appendRetirementFailure(
                    retirementFailure, committedRetirementFailure);
        }
        try {
            var flow = runtime.drainRetiredQueueFlow(retiredWaitingRequests, retiredWaitingComputeTokens);
            if (!flow.entries().isEmpty()) {
                reporter.reportPrefillQueueFlow(getStatus().getRole(), getIp(), flow);
            }
        } catch (Throwable reportingFailure) {
            try {
                logger.warn("Failed to report retired Prefill queue flow: engine={}", ipPort(), reportingFailure);
            } catch (Throwable ignoredLoggingFailure) {
                // Telemetry cannot prevent endpoint retirement.
            }
        }
        rethrowEndpointRetirementFailure(retirementFailure);
    }

    private static Throwable appendRetirementFailure(
            Throwable first,
            Throwable next) {
        if (next == null) {
            return first;
        }
        if (first == null) {
            return next;
        }
        // Cleanup is total even under allocation failure. Preserve the first
        // causal failure; later leaf failures must not escape aggregation.
        return first;
    }

    private static void rethrowEndpointRetirementFailure(Throwable failure) {
        if (failure instanceof RuntimeException runtimeFailure) {
            throw runtimeFailure;
        }
        if (failure instanceof Error error) {
            throw error;
        }
        if (failure != null) {
            throw new IllegalStateException(
                    "Prefill endpoint retirement failed", failure);
        }
    }

    private static PrefillTimePredictor createPredictor(FlexlbConfig config) {
        RoutingConfig.ExecutionTimeEstimatorConfig estimator = config.getRouter()
                .getRoles().getPrefill().getExecutionTimeEstimator();
        if (estimator.getType() == RoutingConfig.EstimatorType.LEARNING) {
            return new LearningPredictor();
        }
        return new FormulaPredictor(estimator.getExpression());
    }

    public PrefillState.ReservationResult<PrefillState.BatchReservation> reserveBatch(
            ScheduledRequest exactHead,
            long batchId,
            int maximumInflightBatches) {
        return reserveBatch(exactHead, batchId, maximumInflightBatches, 0L);
    }

    public PrefillState.ReservationResult<PrefillState.BatchReservation> reserveBatch(
            ScheduledRequest exactHead,
            long batchId,
            int maximumInflightBatches,
            long prefillRefillGrantId) {
        if (!hasAvailableSchedulingStatus()) {
            return new PrefillState.ReservationResult<>(PrefillState.CapacityStatus.CAPACITY_FULL, null);
        }
        EndpointGenerationLifecycle.HandoffPermit handoffPermit =
                tryAcquireGenerationHandoff();
        if (handoffPermit == null) {
            return new PrefillState.ReservationResult<>(
                    PrefillState.CapacityStatus.ENDPOINT_RETIRED, null);
        }
        PrefillState.ReservationResult<PrefillState.BatchReservation> result;
        try {
            result = prefillState.reserveBatch(
                    exactHead,
                    batchId,
                    maximumInflightBatches,
                    prefillRefillGrantId,
                    handoffPermit);
        } catch (Throwable failure) {
            handoffPermit.close();
            throw failure;
        }
        if (result.reservation() == null) {
            handoffPermit.close();
        }
        return result;
    }

    /** Pin the generation through route preparation, commit, or rollback. */
    public RouteCommitAdmission tryBeginRouteCommitAdmission() {
        if (!hasAvailableSchedulingStatus()) { return null; }
        EndpointGenerationLifecycle.HandoffPermit handoffPermit =
                tryAcquireGenerationHandoff();
        return handoffPermit == null
                ? null : new RouteCommitAdmission(handoffPermit);
    }

    /** Exact wake source for this generation's batch admission capacity. */
    public CapacityBoundary.Availability batchAdmissionAvailability(
            int maximumInflightBatches) {
        return prefillState.batchAvailability(maximumInflightBatches, getStatus());
    }

    public CapacityBoundary.Availability batchAdmissionAvailability(
            int maximumInflightBatches, long prefillRefillGrantId) {
        return prefillState.batchAvailability(maximumInflightBatches, getStatus(), prefillRefillGrantId);
    }

    /** Explain a failed admission using the current owner-priority summary. */
    public AdmissionRejectReason admissionRejectReason(int priority) {
        return prefillState.admissionRejectReason(priority, inflightRequestLimit);
    }

    /** Advisory immediate-send capacity; reservation repeats the check under the ownership lock. */
    public boolean canAcceptRequest() {
        return prefillState.canDispatchRoute(inflightRequestLimit);
    }

    public CapacityBoundary.Availability routeAdmissionAvailability() {
        return prefillState.routeAvailability(inflightRequestLimit, getStatus());
    }

    /** Advisory endpoint ownership revision captured by queue placement. */
    public long placementVersion() {
        return prefillState.mutationVersion();
    }

    /** Soft scoring reservation of outstanding uncached work; closes exactly once on commit or abandoned planning. */
    public PrefillTokenWorkload.Reservation planTokenWork(long tokens) {
        return tryPlanTokenWork(AdmissionVersion.ANY, tokens, 0L);
    }

    public PrefillTokenWorkload.Snapshot tokenWorkloadSnapshot() {
        return prefillState.tokenWorkloadSnapshot();
    }

    /** Reserve once on the selected generation, rejecting a changed ranking input. */
    public PrefillTokenWorkload.Reservation tryPlanTokenWork(
            long expectedVersion, long tokens, long durationMs) {
        return prefillState.tryPlanTokenWork(expectedVersion, tokens, durationMs);
    }

    /** Advisory outstanding uncached work for token-balanced ranking. */
    public double tokenWorkloadScore() {
        return tokenWorkloadSnapshot().score();
    }

    /** Advisory outstanding pending uncached work for pool occupancy snapshots. */
    public long pendingTokenWork() {
        return reportPendingTokenWork ? prefillState.pendingTokenWork() : 0L;
    }

    /** Sample queued and in-flight Prefill compute using the latest Engine task observation. */
    public OptionalLong queuedComputeTokens() {
        return prefillState.queuedComputeTokens();
    }

    /**
     * Admit on the selected generation using its current canonical occupancy
     * and bound dispatcher policy. The pin preserves generation identity while
     * PrefillState checks and occupies capacity under its ownership lock.
     */
    public PrefillState.ReservationResult<PrefillState.RouteReservation> reserveUnqueuedRoute(
            GenerationPin pin, ScheduledRequest item, long predictedMs) {
        requirePinnedGeneration(pin);
        return prefillState.reserveUnqueuedRoute(item, predictedMs, inflightRequestLimit);
    }

    /** Exact counterpart cleanup; stale item generations are a no-op. */
    public boolean releaseCommittedItem(RequestExecution exactItem) {
        return prefillState.terminalizeCommittedItem(exactItem);
    }

    /** End the exact failed committed member; queued items are removed by their scheduler owner. */
    public void settleFailedRequest(RequestExecution exactItem) {
        releaseCommittedItem(exactItem);
    }

    /** Expire an exact local committed lease without claiming Engine completion. */
    public boolean expireCommittedItem(RequestExecution exactItem) {
        return prefillState.terminalizeCommittedItem(exactItem);
    }

    /**
     * Requests owned by a local Prefill lifecycle: admitted QUEUE batch members
     * plus individually tracked DIRECT and QUEUE_ROUTE requests.
     */
    public int getLocallyOwnedRequestCount() {
        PrefillState.Stats stats = prefillState.stats();
        return stats.locallyOwnedRequests();
    }

    /** Individually-accounted DIRECT and QUEUE_ROUTE requests. */
    public int getIndividuallyTrackedRequestCount() {
        PrefillState.Stats stats = prefillState.stats();
        return stats.individuallyOwnedRequests();
    }

    @Override
    public Runnable applyPreparedStatus(
            WorkerStatus ws,
            WorkerStatus.PreparedStatus prepared) {
        requireStatusGeneration(ws);
        WorkerStatus.StatusObservation observation = prepared.observation();
        PrefillState.StatusReconciliation reconciliation =
                prefillState.reconcileWorkerStatus(
                        observation,
                        this::predictRepackedBatchMs,
                        () -> {
                            if (!observation.alive()) {
                                beginRetirement();
                            }
                            runtime.signalSchedulingInputsChanged();
                            ws.publishPreparedStatus(prepared);
                        },
                        this::beginRetirement);
        reportBatchCompletionsNoFail(reconciliation.batchCompletions());
        rethrowPublicationFailure(reconciliation.publicationFailure());
        List<PrefillState.WorkerStatusFact> facts =
                reconciliation.schedulerFacts();
        return () -> endpointEvents.onPrefillStatus(
                this, observation.role(), facts);
    }

    @Override
    public Runnable initializeFromPreparedStatus(
            WorkerStatus ws,
            WorkerStatus.StatusObservation observation) {
        requireStatusGeneration(ws);
        PrefillState.StatusReconciliation reconciliation =
                prefillState.reconcileWorkerStatus(
                        observation,
                        this::predictRepackedBatchMs,
                        runtime::signalSchedulingInputsChanged,
                        this::beginRetirement);
        if (!reconciliation.schedulerFacts().isEmpty()
                || !reconciliation.batchCompletions().isEmpty()) {
            throw new IllegalStateException(
                    "Private Prefill candidate produced locally-owned status facts");
        }
        rethrowPublicationFailure(reconciliation.publicationFailure());
        return () -> { };
    }

    @Override
    public Runnable observeStatusHeartbeat(
            WorkerStatus ws,
            WorkerStatus.StatusObservation observation) {
        requireStatusGeneration(ws);
        if (observation.owner() != ws) {
            throw new IllegalArgumentException(
                    "Status observation belongs to another Prefill generation");
        }
        PrefillState.HeartbeatReconciliation reconciliation =
                prefillState.reconcileHeartbeat(observation);
        if (reconciliation.schedulingInputsChanged()) {
            runtime.signalSchedulingInputsChanged();
        }
        return () -> endpointEvents.onPrefillStatus(
                this, observation.role(), reconciliation.schedulerFacts());
    }

    private static void rethrowPublicationFailure(Throwable failure) {
        if (failure instanceof RuntimeException runtime) {
            throw runtime;
        }
        if (failure instanceof Error error) {
            throw error;
        }
        if (failure != null) {
            throw new IllegalStateException(
                    "Prefill status publication failed", failure);
        }
    }

    private void reportBatchCompletionsNoFail(
            List<PrefillState.BatchCompletion> completions) {
        try {
            reportBatchCompletions(completions);
        } catch (Throwable reportingFailure) {
            try {
                logger.warn("Prefill status committed but completion reporting failed: engine={}",
                        getIp(), reportingFailure);
            } catch (Throwable ignoredLoggingFailure) {
                // Status facts must still reach the exact scheduler projection.
            }
        }
    }

    /** Re-estimate surviving members, using the default formula if the configured predictor fails. */
    private long predictRepackedBatchMs(List<RequestExecution> survivingRequests) {
        PrefillBatchFeatures features = PrefillBatchFeatures.from(
                survivingRequests,
                item -> Math.max(0L, item.seqLen()),
                item -> Math.max(0L, Math.min(item.hitCache(), item.seqLen())));
        try {
            return PrefillPredictionBoundary.predictCommittedBatchMs(predictor.evaluator(), features);
        } catch (RuntimeException predictionFailure) {
            try {
                logger.error("Prefill batch repack prediction failed; using default formula "
                                + "engine={} surviving_requests={}",
                        getIp(), survivingRequests.size(), predictionFailure);
            } catch (RuntimeException ignoredLoggingFailure) {
                // Prediction logging cannot block membership settlement.
            }
            return PrefillPredictionBoundary.predictCommittedBatchMs(DEFAULT_BATCH_PREDICTOR, features);
        }
    }

    // ==================== Ownership diagnostics ====================

    /** Queued and in-flight local requests plus worker load not matched to those owners. */
    public long observedRequestCount() {
        return prefillState.observedRequestCount();
    }

    public int getInflightBatchCount() {
        PrefillState.Stats stats = prefillState.stats();
        return stats.batchCount();
    }

    /**
     * Evict inflight batches not observed for longer than {@code ttlMs}.
     * Called periodically by the scheduler to clean up stale prefill entries.
     *
     * @return number of batches evicted
     */
    public int evictExpiredBatches(long ttlMs) {
        return evictExpiredBatches(ttlMs, ignored -> false);
    }

    /** Evict only batches whose member IDs are absent from the scheduler directory. */
    public int evictExpiredBatches(long ttlMs,
                                   LongPredicate retainForSchedulerCleanup) {
        return prefillState.evictExpiredBatches(
                ttlMs, retainForSchedulerCleanup);
    }

    /** Evict stale individual requests whose IDs are absent from the scheduler directory. */
    public int evictExpiredRequests(long ttlMs,
                                    LongPredicate retainForSchedulerCleanup) {
        return prefillState.evictExpiredIndividuals(
                ttlMs, retainForSchedulerCleanup);
    }

    /** Evict endpoint orphans while retaining IDs still registered by the scheduler. */
    public int evictExpiredInflight(long ttlMs,
                                    LongPredicate retainForSchedulerCleanup) {
        return evictExpiredBatches(ttlMs, retainForSchedulerCleanup)
                + evictExpiredRequests(ttlMs, retainForSchedulerCleanup);
    }

    @Override
    public OptionalLong getLoadMetric() {
        return prefillState.committedSnapshot()
                .totalRemainingWorkMs();
    }

    public PrefillTimePredictor getPredictor() {
        return predictor;
    }

    // ==================== Metrics ====================

    /**
     * Report per-worker batch metrics via the given reporter.
     * Called periodically by {@link org.flexlb.balance.scheduler.RequestScheduler}.
     */
    public void reportBatchMetrics(BatchSchedulerReporter reporter) {
        int queueSize = runtime.queueSize();
        reporter.reportBatcherQueueSize(RoleType.PREFILL.name(), getIp(), queueSize);
        // Priority-bucketed batch queue length — single-report with priority tag.
        // Empty queue fallback: report priority=0 depth=0 so tagged panels don't gap.
        Map<Integer, Integer> sizeByPriority =
                runtime.queueSizeByPriority();
        if (sizeByPriority.isEmpty()) {
            reporter.reportBatcherQueueDepthByPriority(RoleType.PREFILL.name(), getIp(), 0, 0);
        } else {
            sizeByPriority.forEach((priority, size) ->
                    reporter.reportBatcherQueueDepthByPriority(RoleType.PREFILL.name(), getIp(), priority, size));
        }
        reporter.reportInflightBatchCount(RoleType.PREFILL.name(), getIp(), getInflightBatchCount());
        reporter.reportInflightRequestCount(RoleType.PREFILL.name(), getIp(), getLocallyOwnedRequestCount());
        reporter.reportInflightMaxAgeMs(
                RoleType.PREFILL.name(),
                getIp(),
                prefillState.stats().maxObservedAgeMs());
    }

    /**
     * On batch completion, compare the formula-predicted execution time against the
     * engine-reported actual execution time (max across the batch's finished tasks),
     * then log and emit prediction-accuracy metrics.
     */
    private void reportBatchCompletions(
            List<PrefillState.BatchCompletion> completions) {
        completions.forEach(this::reportBatchCompletion);
    }

    private void reportBatchCompletion(
            PrefillState.BatchCompletion completion) {
        long batchId = completion.batchId();
        long actualMs = completion.actualWorkMs();
        if (!completion.successfulCompletion() || actualMs <= 0) {
            logger.debug("batch completion not reportable: batchId={} success={} actualMs={}",
                    batchId, completion.successfulCompletion(), actualMs);
            return;
        }

        long predictedMs = completion.predictedWorkMs();
        long gapMs = actualMs - predictedMs;
        org.flexlb.util.Logger.debug(
                "flexlb_batch_complete batch_id={} predicted_ms={} actual_ms={} gap_ms={} batch_size={} engine={}",
                batchId, predictedMs, actualMs, gapMs,
                completion.originalFeatures().batchSize(), getIp());

        // A failed/removed member makes the original batch an invalid learning
        // sample even if another member completed successfully.
        if (completion.learningEligible()) {
            try {
                PrefillTimePredictor.LearningResult learningResult = predictor.learn(
                        completion.originalFeatures(), predictedMs, actualMs);
                if (learningResult
                        == PrefillTimePredictor.LearningResult.MODEL_UPDATED) {
                    runtime.signalSchedulingInputsChanged();
                }
            } catch (RuntimeException learningFailure) {
                logger.warn("batch predictor learning failed after settlement: batchId={} engine={}",
                        batchId, getIp(), learningFailure);
            }
        }

        // These are post-settlement observers. Isolate them individually so
        // a metrics outage cannot suppress the scheduler's WorkerStatus
        // reducer or prevent the remaining observations.
        try {
            reporter.reportBatchPredictedTimeMs(RoleType.PREFILL.name(), getIp(), predictedMs);
        } catch (RuntimeException telemetryFailure) {
            logger.warn("batch predicted-time metric failed: batchId={} engine={}",
                    batchId, getIp(), telemetryFailure);
        }
        try {
            reporter.reportBatchActualTimeMs(RoleType.PREFILL.name(), getIp(), actualMs);
        } catch (RuntimeException telemetryFailure) {
            logger.warn("batch actual-time metric failed: batchId={} engine={}",
                    batchId, getIp(), telemetryFailure);
        }
        try {
            reporter.reportBatchPredictGapMs(RoleType.PREFILL.name(), getIp(), gapMs);
        } catch (RuntimeException telemetryFailure) {
            logger.warn("batch prediction-gap metric failed: batchId={} engine={}",
                    batchId, getIp(), telemetryFailure);
        }
    }

}
