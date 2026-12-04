package org.flexlb.balance.strategy;

import org.flexlb.balance.AdmissionVersion;
import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.endpoint.WorkerEndpoint;
import org.flexlb.balance.planner.GroupPlanner;
import org.flexlb.balance.prediction.PrefillPredictionBoundary;
import org.flexlb.balance.prediction.PrefillTimePredictor;
import org.flexlb.balance.projection.RouteProjection;
import org.flexlb.balance.scheduler.PlacementKey;
import org.flexlb.balance.scheduler.PrefillQueueShedding;
import org.flexlb.cache.service.CacheAwareService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.RoutingConfig.HotspotReleaseConfig;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.loadbalance.AdmissionRejectReason;
import org.flexlb.dao.loadbalance.DebugInfo;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.dao.master.CacheStatus;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.sync.status.WorkerDirectory;
import org.flexlb.util.CommonUtils;
import org.flexlb.util.Logger;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

import java.util.AbstractList;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;

/**
 * Prefill 池的候选排序与端点选择：默认按建模 TTFT，可选按未缓存 token 工作量均衡。
 * 热点逃逸开关在两种排序下都能释放被钉住的缓存亲和，避免单个缓存热点持续过载。
 * 同时向队列丢弃策略提供池占用快照、过载证据与单请求工作量估计。
 */
@Component
public class CostBasedPrefillStrategy {

    private static final ThreadLocal<PrefillCandidateSet> CANDIDATES =
            ThreadLocal.withInitial(PrefillCandidateSet::new);

    private final HotspotRedirectLimiter redirectLimiter;
    private final WorkerDirectory workerDirectory;
    private final CacheAwareService cacheAwareService;
    private final EngineHealthReporter engineHealthReporter;
    @org.springframework.beans.factory.annotation.Autowired
    private KvcmRoutingCache kvcmCache;
    @org.springframework.beans.factory.annotation.Autowired(required = false)
    private LocalGlobalRoutingCache localGlobalCache;
    private final PrefillCandidateRanking ranking;
    /** Pool-wide sustained-pressure evidence for global shedding admission. */
    private final PrefillQueuePressure queuePressure = new PrefillQueuePressure();
    private final PrefillHotspots hotspots;

    void setLocalGlobalCache(LocalGlobalRoutingCache localGlobalCache) {
        this.localGlobalCache = localGlobalCache;
    }

    @Autowired
    public CostBasedPrefillStrategy(WorkerDirectory workerDirectory,
                                    CacheAwareService cacheAwareService,
                                    EngineHealthReporter engineHealthReporter) {
        this(workerDirectory, cacheAwareService, engineHealthReporter,
                new HotspotRedirectLimiter(), new PrefillHotspots(System::nanoTime));
    }

    CostBasedPrefillStrategy(WorkerDirectory workerDirectory,
                             CacheAwareService cacheAwareService,
                             EngineHealthReporter engineHealthReporter,
                             HotspotRedirectLimiter redirectLimiter, PrefillHotspots hotspots) {
        this.hotspots = hotspots;
        this.redirectLimiter = redirectLimiter;
        this.ranking = new PrefillCandidateRanking(engineHealthReporter);
        this.workerDirectory = workerDirectory;
        this.cacheAwareService = cacheAwareService;
        this.engineHealthReporter = engineHealthReporter;
    }

    public PlacementResult<SelectedRole, PlacementKey> select(
            BalanceContext balanceContext,
            RoleType roleType,
            String group) {
        return select(balanceContext, roleType, group, null);
    }

    /** A queued request can be routed across the whole role or inside its original policy group. */
    public List<PrefillEndpoint> queuedMigrationSources(RoleType role, HotspotReleaseConfig config) {
        if (!config.isEnabled()) { return List.of(); }
        var fleet = workerDirectory.prefillRoutingSnapshot(role);
        if (fleet.size() < 2) { return List.of(); }
        var groups = new LinkedHashMap<String, List<EndpointRegistry.PrefillRoutingEntry>>();
        var sources = new LinkedHashSet<PrefillEndpoint>();
        var all = hotspots.sample(role, null, fleet, config);
        for (var entry : fleet) {
            var endpoint = entry.endpoint();
            if (all.isRedirectSource(endpoint)) { sources.add(endpoint); }
            String group = endpoint.getStatus().topologySnapshot().group();
            if (group != null) { groups.computeIfAbsent(group, ignored -> new ArrayList<>()).add(entry); }
        }
        groups.forEach((group, members) -> {
            if (members.size() < 2) { return; }
            var local = hotspots.sample(role, group, members, config);
            for (var entry : members) {
                if (local.isRedirectSource(entry.endpoint())) { sources.add(entry.endpoint()); }
            }
        });
        return List.copyOf(sources);
    }

    public PlacementResult<SelectedRole, PlacementKey> selectQueuedMigration(
            BalanceContext context, RoleType role, String group, PrefillEndpoint source) {
        return select(context, role, group == null || group.isBlank() ? null : group,
                java.util.Objects.requireNonNull(source, "source"));
    }

    private PlacementResult<SelectedRole, PlacementKey> select(BalanceContext balanceContext, RoleType roleType,
                                                               String group, PrefillEndpoint migrationSource) {
        // Cache matching sees every live Prefill, including busy or blocked workers.
        EndpointDiscovery discovery = discoverEndpoints(roleType, group);
        var release = balanceContext.getConfig().getRouter().getRoles().getPrefill().getHotspotRelease();
        if (migrationSource != null && (!release.isEnabled() || !hotspots.sample(roleType, group,
                discovery.candidates(), release).hasQueuedMigrationReceiver(migrationSource, discovery.candidates()))) {
            return PlacementResult.blocked(new PlacementKey(roleType, group));
        }
        PrefillCacheMatches cacheMatchResults = discovery.directory().isEmpty() ? PrefillCacheMatches.NONE
                : getCacheMatchResults(balanceContext, roleType, group, discovery);
        if (discovery.candidates().isEmpty()) {
            return blockedWithDiagnostics(Response.error(roleType.getErrorType()),
                    new PlacementKey(roleType, group), 0, Map.of());
        }
        return AdmissionVersion.retryConflicts(() -> {
            Map<String, Integer> rejections = new java.util.HashMap<>();
            PrefillCandidateSet candidates = evaluateCandidates(discovery, balanceContext, cacheMatchResults,
                    rejections, migrationSource);
            if (candidates.size() == 0) {
                return blockedWithDiagnostics(Response.error(StrategyErrorType.RESOURCE_EXHAUSTED).withExhaustedRole(roleType),
                        new PlacementKey(roleType, group), discovery.candidates().size(), rejections);
            }
            if (release.isEnabled()) {
                if (migrationSource == null) { redirectLimiter.recordPlacement(balanceContext, candidates.maximumCacheHit); }
                candidates.setHotspots(hotspots.sample(roleType, group, discovery.candidates(), release));
            }
            PrefillCandidateRanking.Choice choice;
            if (migrationSource == null) {
                choice = ranking.select(candidates, roleType, group, balanceContext);
            } else {
                int source = candidates.indexOf(migrationSource);
                if (source < 0 || !candidates.isHotspot(source)) { return PlacementResult.blocked(new PlacementKey(roleType, group)); }
                choice = ranking.selectQueuedMigration(candidates, roleType, group, balanceContext, source);
            }
            HotspotRedirect redirect = release.isEnabled()
                    ? HotspotRedirect.observe(engineHealthReporter, candidates, choice, migrationSource != null) : null;
            return registerChoice(balanceContext, roleType, group, candidates, choice, discovery.candidates(), redirect, migrationSource, cacheMatchResults);
        }, attempt -> attempt.status() == PlacementResult.Status.REPLAN);
    }

    private PlacementResult<SelectedRole, PlacementKey> registerChoice(
            BalanceContext context, RoleType role, String group, PrefillCandidateSet candidates,
            PrefillCandidateRanking.Choice choice, List<EndpointRegistry.PrefillRoutingEntry> pool,
            HotspotRedirect redirect, PrefillEndpoint migrationSource, PrefillCacheMatches matches) {
        long seqLen = context.getRequest().getSeqLen();
        FlexlbConfig config = context.getConfig();
        while (choice.index() >= 0) {
            int index = choice.index();
            WorkerEndpoint.GenerationPin pin = null;
            PrefillTokenWorkload.Reservation work = null;
            boolean transferred = false;
            try {
                PrefillEndpoint endpoint = candidates.endpoint(index);
                String address = candidates.endpointAddress(index);
                var block = candidates.admissionBlock(index);
                boolean directCapacityFull = block == null && config.isDirect() && !endpoint.canAcceptRequest();
                pin = workerDirectory.captureEndpoint(role, address);
                if (pin == null || pin.endpoint() != endpoint) {
                    if (redirect != null) { redirect.onAbandon("TARGET_GENERATION_CHANGED"); }
                    return PlacementResult.blocked(new PlacementKey(role, group));
                }
                if (migrationSource != null && (endpoint.engineQueueAdmissionBlocked()
                        || !hotspots.sample(role, group, pool, config.getRouter().getRoles().getPrefill().getHotspotRelease())
                                .mayMoveQueuedRequest(migrationSource, endpoint))) {
                    redirect.onAbandon("NO_ELIGIBLE_TARGET");
                    return PlacementResult.blocked(new PlacementKey(role, group));
                }
                if (block != null || directCapacityFull) {
                    if (redirect != null) { redirect.onAbandon("TARGET_ADMISSION_BLOCKED"); }
                    Response failure = block == null ? admissionFailure(endpoint, context.getPriority()).withExhaustedRole(role)
                            : Response.error(StrategyErrorType.RESOURCE_EXHAUSTED).withExhaustedRole(block.exhaustedRole());
                    return PlacementResult.blocked(PlacementKey.exact(role,
                            endpoint.getStatus().topologySnapshot().group(), address), failure, Map.of(
                            "role", role.name(), "workers", pool.size(), "observedAtMs", System.currentTimeMillis(),
                            "selectedEndpoint", address, "cacheHitTokens", candidates.cacheHit(index),
                            "projectedTtftMs", RouteProjection.Candidate.UNKNOWN,
                            "reason", block == null ? "PREFILL_CAPACITY" : block.reason()));
                }

                long hit = candidates.cacheHit(index);
                long duration = candidates.prefillMs(index);
                work = endpoint.tryPlanTokenWork(choice.expectedVersion(candidates),
                        Math.max(0L, seqLen - hit), duration);
                if (work == null) {
                    if (redirect != null) { redirect.onAbandon("TARGET_VERSION_CHANGED"); }
                    return PlacementResult.replan();
                }
                if (choice.redirect()) {
                    var release = config.getRouter().getRoles().getPrefill().getHotspotRelease();
                    long baselineHit = migrationSource == null ? candidates.maximumCacheHit : candidates.cacheHit(choice.hotspotSource());
                    var acquisition = redirectLimiter.tryAcquire(Math.max(0L, baselineHit - hit), release.getMaxExtraComputePermille());
                    if (acquisition instanceof HotspotRedirectLimiter.Rejection denied) {
                        redirect.onAbandon(denied.name());
                        choice = choice.rateLimited();
                        continue;
                    }
                    redirect.attach((HotspotRedirectLimiter.Ticket) acquisition);
                }

                long ttft = candidates.projectedTtftMs(index);
                var status = prefillStatus(endpoint, role, context.getRequestId(), ttft, hit);
                long version = candidates.ownershipVersion(index);
                transferred = true; // The factory consumes the pin, work and redirect even on failure.
                SelectedRole selected = SelectedRole.prefill(pin, status, duration, version, work, redirect);
                try {
                    if (migrationSource == null) {
                        try {
                            matches.reportSelected(engineHealthReporter, role, address, seqLen);
                        } catch (RuntimeException metricFailure) {
                            Logger.debug("Failed to report selected cache source for {}", address, metricFailure);
                        }
                        ranking.report(candidates, role, group, index, choice.reason());
                        reportSelectedEstimates(role, endpoint, config, ttft, duration);
                        reportCacheHitMetrics(role, hit, seqLen);
                        reportRoutingCacheMatchMetrics(role, candidates.routingCacheMatchTokens(index),
                                candidates.maximumRoutingCacheMatchTokens, seqLen);
                    }
                    return PlacementResult.success(selected);
                } catch (RuntimeException | Error failure) {
                    try (selected) { throw failure; }
                }
            } finally {
                if (!transferred) {
                    try (var ownedPin = pin; var ownedWork = work; var ownedRedirect = redirect) {
                        redirect = null;
                    }
                }
            }
        }
        return PlacementResult.blocked(new PlacementKey(role, group));
    }

    private static Response admissionFailure(PrefillEndpoint endpoint, int priority) {
        AdmissionRejectReason reason = endpoint.admissionRejectReason(priority);
        return switch (reason) {
            case HIGHER_PRIORITY_AHEAD, SAME_PRIORITY_AHEAD ->
                    Response.error(StrategyErrorType.PRIORITY_ADMISSION_REJECTED, reason);
            case RESOURCE_EXHAUSTED -> Response.error(StrategyErrorType.RESOURCE_EXHAUSTED);
            case UNSPECIFIED -> Response.error(StrategyErrorType.ADMISSION_UNAVAILABLE);
        };
    }

    /** Occupancy snapshot of one Prefill pool, used by queue shedding decisions. */
    public record PrefillPoolSnapshot(int workers, int accepting, long pendingTokens) { }

    /** Queue shedding measures Engine admission independently of local delivery slots. */
    public PrefillPoolSnapshot prefillPoolSnapshot(RoleType roleType, String group) {
        List<EndpointRegistry.PrefillRoutingEntry> candidates =
                discoverEndpoints(roleType, group).candidates();
        if (candidates.isEmpty()) {
            return null;
        }
        int accepting = 0;
        long pendingTokens = 0L;
        for (EndpointRegistry.PrefillRoutingEntry routingEntry : candidates) {
            PrefillEndpoint endpoint = routingEntry.endpoint();
            if (!endpoint.engineQueueAdmissionBlocked()) {
                accepting++;
            }
            pendingTokens += Math.max(0L, endpoint.pendingTokenWork());
        }
        return new PrefillPoolSnapshot(candidates.size(), accepting, pendingTokens);
    }

    /** True when more than half of the pool reports deep Engine waiting queues for a sustained period. */
    public boolean isPrefillClusterOverloaded(RoleType roleType, String group, long nowMs) {
        List<EndpointRegistry.PrefillRoutingEntry> candidates =
                discoverEndpoints(roleType, group).candidates();
        int waiting = 0;
        for (EndpointRegistry.PrefillRoutingEntry routingEntry : candidates) {
            if (routingEntry.endpoint().getStatus()
                    .committedEngineObservation().waitingQueryLen() > 10) {
                waiting++;
            }
        }
        return queuePressure.observe(roleType, group, candidates.size(), waiting, nowMs);
    }

    /** Compare resident prefixes on the same cache-index snapshot after waiting for Decode. */
    public boolean hasBetterResidentPrefix(BalanceContext context, RoleType role, String group,
                                           PrefillEndpoint provisional) {
        Request request = context.getRequest();
        if (request.getBlockCacheKeys() == null || request.getBlockCacheKeys().isEmpty()) { return false; }
        EndpointDiscovery discovery = discoverEndpoints(role, group);
        if (discovery.candidates().size() < 2 || discovery.directory().isEmpty()) { return false; }
        var matches = getCacheMatchResults(context, role, group, discovery);
        long current = calculateCacheMatch(provisional, provisional.ipPort(), matches, request).routingHitTokens();
        for (var candidate : discovery.candidates()) {
            if (candidate.endpoint() != provisional && calculateCacheMatch(candidate.endpoint(), candidate.address(),
                    matches, request).routingHitTokens() > current) {
                return true;
            }
        }
        return false;
    }

    /**
     * Advisory fleet estimate for one queued request: the best reachable cache
     * hit, the best modeled service time across the pool, and the pool size.
     * Returns null when the pool is empty or no estimator produced a value.
     */
    public PrefillQueueShedding.Estimate estimateQueuedWork(
            BalanceContext balanceContext, RoleType roleType, String group) {
        EndpointDiscovery discovery = discoverEndpoints(roleType, group);
        int workers = discovery.candidates().size();
        if (workers <= 0) {
            return null;
        }
        Request request = balanceContext.getRequest();
        long seqLen = Math.max(0L, request.getSeqLen());
        PrefillCacheMatches cacheMatchResults = discovery.directory().isEmpty() ? PrefillCacheMatches.NONE
                : getCacheMatchResults(balanceContext, roleType, group, discovery);
        long bestHit = 0L;
        long bestWorkMs = -1L;
        for (EndpointRegistry.PrefillRoutingEntry routingEntry : discovery.candidates()) {
            PrefillEndpoint endpoint = routingEntry.endpoint();
            CacheTokenMatch cacheMatch = calculateCacheMatch(
                    endpoint, routingEntry.address(), cacheMatchResults, request);
            long hit = Math.max(0L, cacheMatch.effectiveHitTokens());
            bestHit = Math.max(bestHit, hit);
            PrefillTimePredictor predictor = endpoint.getPredictor();
            if (predictor == null) {
                continue;
            }
            try {
                long workMs = PrefillPredictionBoundary.predictSingleRequestMs(
                        predictor.evaluator(), seqLen, hit);
                if (bestWorkMs < 0L || workMs < bestWorkMs) {
                    bestWorkMs = workMs;
                }
            } catch (RuntimeException predictionFailure) {
                // A broken estimator only removes its own candidate from the estimate.
            }
        }
        if (bestWorkMs < 0L) {
            return null;
        }
        return new PrefillQueueShedding.Estimate(seqLen, bestHit, bestWorkMs, workers);
    }

    private static PlacementResult<SelectedRole, PlacementKey> blockedWithDiagnostics(
            Response failure, PlacementKey key, int workerCount, Map<String, ?> details) {
        return PlacementResult.blocked(key, failure, Map.of("role", key.role().name(), "workers", workerCount,
                "observedAtMs", System.currentTimeMillis(), "details", Map.copyOf(details)));
    }

    private record EndpointDiscovery(
            List<EndpointRegistry.PrefillRoutingEntry> directory,
            List<EndpointRegistry.PrefillRoutingEntry> candidates) {

        private EndpointDiscovery {
            candidates = java.util.Objects.requireNonNull(
                    candidates, "candidates");
        }

        /** All live endpoints participate in cache matching, including other routing groups. */
        private List<String> addresses() {
            return new AbstractList<>() {
                @Override
                public String get(int index) {
                    return directory.get(index).address();
                }

                @Override
                public int size() {
                    return directory.size();
                }
            };
        }
    }

    private PrefillCandidateSet evaluateCandidates(
            EndpointDiscovery discovery,
            BalanceContext balanceContext,
            PrefillCacheMatches cacheMatchResults,
            Map<String, Integer> rejections,
            PrefillEndpoint migrationSource) {
        Request request = balanceContext.getRequest();
        int eligibleSize = discovery.candidates().size();
        PrefillCandidateSet candidates = CANDIDATES.get();
        candidates.reset(eligibleSize);
        long planningAtMs = System.currentTimeMillis();
        long enqueueSeq = balanceContext.getWorkerEnqueueSequence();
        long enqueuedAtMs = balanceContext.getFirstWorkerEnqueueTime();
        if (enqueuedAtMs == 0L) {
            enqueuedAtMs = planningAtMs;
        }
        if (enqueueSeq == 0L) {
            enqueueSeq = Long.MAX_VALUE;
        }
        RouteProjection.Session projectionSession = RouteProjection.session();

        // Use one endpoint snapshot for both service prediction and decision-group planning.
        for (int i = 0; i < discovery.candidates().size(); i++) {
            EndpointRegistry.PrefillRoutingEntry routingEntry =
                    discovery.candidates().get(i);
            PrefillEndpoint ep = routingEntry.endpoint();
            String endpointAddress = routingEntry.address();
            CacheTokenMatch cacheMatch =
                    calculateCacheMatch(ep, endpointAddress, cacheMatchResults, request);
            long cacheHit = cacheMatch.effectiveHitTokens();
            long routingCacheMatchTokens = cacheMatch.routingHitTokens();
            if (ep == migrationSource) {
                candidates.addQueuedSource(endpointAddress, ep, cacheHit, routingCacheMatchTokens);
                continue;
            }
            var workload = ep.tokenWorkloadSnapshot();
            RouteProjection.Inputs projectionInputs =
                    ep.captureRouteProjectionInputs();
            PrefillTimePredictor predictor = ep.getPredictor();
            RouteProjection.CandidateView projection =
                    projectionSession.projectView(
                            projectionInputs,
                            request.getRequestId(),
                            balanceContext.getPriority(),
                            enqueueSeq,
                            enqueuedAtMs,
                            // RequestRegistry owns terminal deadlines.
                            // Selection scores endpoint work only; an expiry race
                            // must not be reported as a capacity blocker.
                            Long.MAX_VALUE,
                            request.getSeqLen(),
                            cacheHit,
                            routingCacheMatchTokens,
                            predictor == null
                                    ? null : predictor.evaluator(),
                            ep.deliveryProjection(),
                            planningAtMs);
            if (!projection.hasPrediction()) {
                rejections.merge(
                        "PROJECTION_" + projection.detail(),
                        1,
                        Integer::sum);
                continue;
            }

            PrefillCandidateSet.AdmissionBlock admissionBlock = null;
            var observedBlock = projectionInputs.queue().admissionBlock();
            if (observedBlock != null) {
                GroupPlanner.Item admissionProbe = new GroupPlanner.Item(request.getRequestId(),
                        balanceContext.getPriority(), enqueueSeq, enqueuedAtMs,
                        Long.MAX_VALUE, request.getSeqLen(), cacheHit);
                String reason = RouteProjection.admissionBlockReason(
                        projectionInputs.queue(), projection, admissionProbe, planningAtMs);
                if (reason != null) {
                    admissionBlock = new PrefillCandidateSet.AdmissionBlock(reason, observedBlock.exhaustedRole());
                }
            }
            candidates.addCandidate(endpointAddress, ep, projection, admissionBlock,
                    projectionInputs.ownershipVersion(), workload);
            if (Logger.isTraceEnabled()) {
                Logger.trace("Prefill ranking - ip: {}, order: {}, hitCache: {}, modeledWorkMs: {}",
                        endpointAddress, balanceContext.getConfig().isPriorityOrdering() ? "PRIORITY" : "FIFO",
                        cacheHit, projection.projectedTtftMsValue());
            }
        }

        return candidates;
    }

    private EndpointDiscovery discoverEndpoints(
            RoleType roleType,
            String group) {
        List<EndpointRegistry.PrefillRoutingEntry> directory =
                workerDirectory.prefillRoutingSnapshot(roleType);
        List<EndpointRegistry.PrefillRoutingEntry> matching = new ArrayList<>();
        for (EndpointRegistry.PrefillRoutingEntry entry : directory) {
            PrefillEndpoint endpoint = entry.endpoint();
            if (group != null && !group.equals(endpoint.getStatus().topologySnapshot().group())) {
                continue;
            }
            matching.add(entry);
        }
        return new EndpointDiscovery(directory, matching);
    }

    private PrefillCacheMatches getCacheMatchResults(
            BalanceContext balanceContext,
            RoleType roleType,
            String group,
            EndpointDiscovery discovery) {
        var keys = balanceContext.getRequest().getBlockCacheKeys();
        if (kvcmCache != null && kvcmCache.enabled()) {
            return kvcmCache.match(balanceContext, roleType, group, discovery.candidates());
        }
        if (localGlobalCache != null && localGlobalCache.enabled()) {
            return PrefillCacheMatches.scored(keys == null || keys.isEmpty() ? PrefillCacheMatches.Source.NONE
                    : PrefillCacheMatches.Source.LOCAL_GLOBAL_CACHE,
                    localGlobalCache.match(balanceContext, roleType, discovery.candidates()));
        }
        return PrefillCacheMatches.scored(keys == null || keys.isEmpty() ? PrefillCacheMatches.Source.NONE
                : PrefillCacheMatches.Source.LOCAL_SYNC,
                cacheAwareService.findMatchingEngines(keys, roleType, discovery.addresses()));
    }

    private CacheTokenMatch calculateCacheMatch(
            PrefillEndpoint ep,
            String endpointAddress,
            PrefillCacheMatches cacheMatchResults,
            Request request) {
        if (request == null) {
            return CacheTokenMatch.NONE;
        }
        long seqLen = request.getSeqLen();
        if (seqLen <= 0L) {
            return CacheTokenMatch.NONE;
        }
        Number prefixMatchLength = cacheMatchResults.score(endpointAddress);
        if (prefixMatchLength == null || prefixMatchLength.doubleValue() <= 0) {
            return CacheTokenMatch.NONE;
        }
        long blockSize = request.getCacheKeyBlockSize();
        WorkerStatus status = ep.getStatus();
        CacheStatus cacheStatus = status == null ? null : status.getCacheStatus();
        if (blockSize <= 0L && status != null) {
            blockSize = status.getBlockSize();
        }
        if (blockSize <= 0L && cacheStatus != null) {
            blockSize = cacheStatus.getBlockSize();
        }
        if (blockSize <= 0L) {
            return CacheTokenMatch.NONE;
        }
        long rawHit;
        if (prefixMatchLength instanceof Integer localBlocks) {
            try {
                rawHit = Math.multiplyExact(blockSize, localBlocks.longValue());
            } catch (ArithmeticException overflow) {
                rawHit = seqLen;
            }
        } else {
            rawHit = (long) (blockSize * prefixMatchLength.doubleValue());
        }
        long routingHit = Math.min(seqLen, Math.max(0L, rawHit));
        long effectiveHit = rawHit >= seqLen
                ? Math.max(0L, seqLen - blockSize)
                : routingHit;
        return new CacheTokenMatch(effectiveHit, routingHit);
    }

    private void reportCacheHitMetrics(RoleType roleType, long hitCacheTokens, long seqLen) {
        double hitRate = seqLen > 0 ? hitCacheTokens / (double) seqLen : 0.0;
        engineHealthReporter.reportCacheHitMetrics(roleType, hitCacheTokens, hitRate);
    }

    private void reportSelectedEstimates(
            RoleType roleType,
            PrefillEndpoint endpoint,
            FlexlbConfig config,
            long projectedTtftMs,
            long executionTimeMs) {
        String deliveryMode = config.getDispatcher().typeName();
        try {
            engineHealthReporter.reportPrefillSelectedEstimates(
                    roleType,
                    endpoint.getIp(),
                    deliveryMode,
                    projectedTtftMs,
                    executionTimeMs);
        } catch (RuntimeException telemetryFailure) {
            Logger.warn(
                    "Prefill selected-estimate metric failed: engine={}, delivery_mode={}",
                    endpoint.ipPort(), deliveryMode, telemetryFailure);
        }
    }

    private void reportRoutingCacheMatchMetrics(
            RoleType roleType,
            long selectedHitTokens,
            long candidateMaxHitTokens,
            long totalTokens) {
        engineHealthReporter.reportRoutingSelectedCacheMatchMetrics(
                roleType, selectedHitTokens, totalTokens);
        engineHealthReporter.reportRoutingCandidateMaxCacheMatchMetrics(
                roleType, candidateMaxHitTokens);
    }

    private static ServerStatus prefillStatus(PrefillEndpoint ep, RoleType roleType, String requestId,
                                              long projectedTtftMs, long bestCacheHit) {
        DebugInfo debugInfo = new DebugInfo();
        debugInfo.setHitCacheLen(bestCacheHit);
        WorkerStatus workerStatus = ep.getStatus();
        WorkerStatus.TopologySnapshot topology = workerStatus.topologySnapshot();
        WorkerStatus.EngineObservation status = workerStatus.committedEngineObservation();
        ServerStatus result = new ServerStatus();
        result.setRole(roleType);
        result.setRequestId(requestId);
        result.setPrefillTime(projectedTtftMs);
        result.setGroup(topology.group());
        result.setServerIp(topology.ip());
        result.setHttpPort(topology.port());
        if (topology.multiEngineNum() > 1) { result.setEngineIndex(topology.engineIndex()); }
        result.setGrpcPort(CommonUtils.toGrpcPort(topology.port()));
        result.setDpRank(status.dpRank());
        result.setDebugInfo(debugInfo);
        result.setSuccess(true);
        return result;
    }
}
