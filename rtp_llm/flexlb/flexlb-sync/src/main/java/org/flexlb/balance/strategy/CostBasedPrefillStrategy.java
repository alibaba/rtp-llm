package org.flexlb.balance.strategy;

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
import org.flexlb.config.RoutingConfig;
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
import org.springframework.stereotype.Component;

import java.util.AbstractList;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;
import java.util.Map;

/**
 * Prefill 池的候选排序与端点选择：默认按建模 TTFT，可选按未缓存 token 工作量均衡。
 * 同时向队列丢弃策略提供池占用快照、过载证据与单请求工作量估计。
 */
@Component
public class CostBasedPrefillStrategy {

    private static final ThreadLocal<PrefillCandidateSet> CANDIDATES =
            ThreadLocal.withInitial(PrefillCandidateSet::new);

    private final WorkerDirectory workerDirectory;
    private final CacheAwareService cacheAwareService;
    private final EngineHealthReporter engineHealthReporter;
    @org.springframework.beans.factory.annotation.Autowired
    private KvcmRoutingCache kvcmCache;
    @org.springframework.beans.factory.annotation.Autowired(required = false)
    private LocalGlobalRoutingCache localGlobalCache;
    private final EndpointRoundRobin tieRotation = new EndpointRoundRobin();
    /** Pool-wide sustained-pressure evidence for global shedding admission. */
    private final PrefillQueuePressure queuePressure = new PrefillQueuePressure();

    void setLocalGlobalCache(LocalGlobalRoutingCache localGlobalCache) {
        this.localGlobalCache = localGlobalCache;
    }

    public CostBasedPrefillStrategy(WorkerDirectory workerDirectory,
                                    CacheAwareService cacheAwareService,
                                    EngineHealthReporter engineHealthReporter) {
        this.workerDirectory = workerDirectory;
        this.cacheAwareService = cacheAwareService;
        this.engineHealthReporter = engineHealthReporter;
    }

    public PlacementResult<SelectedRole, PlacementKey> select(
            BalanceContext balanceContext,
            RoleType roleType,
            String group) {
        String requestId = balanceContext.getRequestId();
        long seqLen = balanceContext.getRequest().getSeqLen();
        FlexlbConfig config = balanceContext.getConfig();

        // Cache matching sees every live Prefill, including busy or blocked workers.
        EndpointDiscovery discovery = discoverEndpoints(roleType, group);
        Map<String, ? extends Number> cacheMatchResults = discovery.directory().isEmpty() ? Map.of()
                : getCacheMatchResults(balanceContext, roleType, group, discovery);
        if (discovery.candidates().isEmpty()) {
            return blockedWithDiagnostics(Response.error(roleType.getErrorType()),
                    new PlacementKey(roleType, group), 0, Map.of());
        }
        Map<String, Integer> rejections = new java.util.HashMap<>();
        PrefillCandidateSet survivors = evaluateCandidates(
                discovery, balanceContext, cacheMatchResults, rejections);
        if (survivors.size() == 0) {
            return blockedWithDiagnostics(Response.error(StrategyErrorType.RESOURCE_EXHAUSTED).withExhaustedRole(roleType),
                    new PlacementKey(roleType, group), discovery.candidates().size(), rejections);
        }

        // Rank known work and cache hits without excluding admission-blocked candidates.
        RoutingConfig.TokenBalanceConfig tokenBalance = config.getRouter()
                .getRoles().getPrefill().getTokenBalance();
        RoutingConfig.HotspotRescueConfig hotspotRescue = tokenBalance == null
                ? null : tokenBalance.getHotspotRescue();
        // A rescued request only moves to a cache-eligible idle worker and never
        // back to the congested worker it was withdrawn from.
        String migrationSource = hotspotRescue == null
                ? null : balanceContext.getPrefillMigrationSource();
        int selectedIndex = tokenBalance != null
                ? selectTokenBalancedCandidate(
                        survivors, roleType, group, seqLen, tokenBalance,
                        migrationSource, hotspotRescue)
                : selectBestCandidate(
                        survivors, survivors.minimumProjectedTtftMs,
                        roleType, group, seqLen, config);

        if (selectedIndex < 0) {
            Logger.debug(
                    "Prefill select failed: all filtered out, request_id={}, rejections={}",
                    requestId,
                    rejections);
            return PlacementResult.blocked(new PlacementKey(roleType, group));
        }

        PrefillEndpoint best = survivors.endpoint(selectedIndex);
        long bestCacheHit = survivors.cacheHit(selectedIndex);
        long selectedPrefillMs = survivors.prefillMs(selectedIndex);
        // Check only the winner: temporary pressure must not send B to a colder Prefill.
        var admissionBlock = survivors.admissionBlock(selectedIndex);
        boolean directCapacityFull = admissionBlock == null
                && config.isDirect() && !best.canAcceptRequest();
        WorkerEndpoint.GenerationPin selectedPin =
                workerDirectory.captureEndpoint(
                        roleType,
                        survivors.endpointAddress(selectedIndex));
        if (selectedPin == null || selectedPin.endpoint() != best) {
            if (selectedPin != null) {
                selectedPin.close();
            }
            // The planning endpoint retired or was replaced after the
            // full-fleet snapshot. Re-enter the queue rather than
            // transferring ownership for a stale generation.
            return PlacementResult.blocked(new PlacementKey(roleType, group));
        }
        if (admissionBlock != null || directCapacityFull) {
            try (selectedPin) {
                Response failure = admissionBlock == null
                        ? admissionFailure(best, balanceContext.getPriority()).withExhaustedRole(roleType)
                        : Response.error(StrategyErrorType.RESOURCE_EXHAUSTED).withExhaustedRole(admissionBlock.exhaustedRole());
                // The selected P owns queue progress, including head removal and Decode wakeups.
                return PlacementResult.blocked(PlacementKey.exact(roleType,
                        best.getStatus().topologySnapshot().group(), survivors.endpointAddress(selectedIndex)), failure, Map.of(
                        "role", roleType.name(), "workers", discovery.candidates().size(),
                        "observedAtMs", System.currentTimeMillis(),
                        "selectedEndpoint", survivors.endpointAddress(selectedIndex),
                        "cacheHitTokens", bestCacheHit,
                        "projectedTtftMs", RouteProjection.Candidate.UNKNOWN,
                        "reason", admissionBlock == null ? "PREFILL_CAPACITY" : admissionBlock.reason()));
            }
        }
        long selectedTtft = survivors.projectedTtftMs(selectedIndex);
        // Reserve outstanding uncached work before handing the pin to the route
        // owner; blocked and stale-generation paths return before this point.
        PrefillTokenWorkload.Reservation tokenReservation =
                tokenBalance == null ? null : best.planTokenWork(
                        Math.max(0L, seqLen - bestCacheHit));
        SelectedRole selectedRole = buildSelectedRole(
                best,
                roleType,
                requestId,
                selectedTtft,
                selectedPrefillMs,
                bestCacheHit,
                survivors.ownershipVersion(selectedIndex),
                selectedPin,
                tokenReservation);
        try {
            reportSelectedEstimates(
                    roleType,
                    best,
                    config,
                    selectedTtft,
                    selectedPrefillMs);
            reportCacheHitMetrics(roleType, bestCacheHit, seqLen);
            reportRoutingCacheMatchMetrics(
                    roleType,
                    survivors.routingCacheMatchTokens(selectedIndex),
                    survivors.maximumRoutingCacheMatchTokens,
                    seqLen);
            return PlacementResult.success(selectedRole);
        } catch (RuntimeException | Error failure) {
            try {
                selectedRole.close();
            } catch (RuntimeException | Error cleanupFailure) {
                failure.addSuppressed(cleanupFailure);
            }
            throw failure;
        }
    }

    /**
     * Rank outstanding uncached token work instead of modeled TTFT. Cold
     * requests go to the least-loaded worker; hot requests only rotate among
     * cache leaders so their prefix reuse is not discarded. A rescued request
     * additionally excludes its migration source and only accepts idle,
     * admission-open targets within the rescue watermark.
     */
    private int selectTokenBalancedCandidate(PrefillCandidateSet survivors,
            RoleType roleType, String group, long seqLen,
            RoutingConfig.TokenBalanceConfig tokenBalance,
            String migrationSource, RoutingConfig.HotspotRescueConfig hotspotRescue) {
        boolean cacheFirst = PrefillTokenBalance.cacheFirst(
                survivors.maximumCacheHit, seqLen, tokenBalance.getMinPrefixHitPercent());
        long maxPendingComputeTokens = tokenBalance.getMaxPendingComputeTokens();
        double[] scores = new double[survivors.size()];
        double minimumScore = Double.MAX_VALUE;
        int eligibleCount = 0;
        for (int index = 0; index < survivors.size(); index++) {
            long cacheHit = survivors.cacheHit(index);
            PrefillEndpoint endpoint = survivors.endpoint(index);
            if (!PrefillTokenBalance.eligible(cacheHit, survivors.maximumCacheHit, cacheFirst)
                    || !cacheFirst && !PrefillTokenBalance.hasCapacity(
                            endpoint.pendingTokenWork(), maxPendingComputeTokens)) {
                scores[index] = Double.MAX_VALUE;
                continue;
            }
            if (migrationSource != null && hotspotRescue != null
                    && !rescueTargetAllows(survivors, index, migrationSource, hotspotRescue)) {
                scores[index] = Double.MAX_VALUE;
                continue;
            }
            double score = cacheFirst
                    ? 0.0
                    : endpoint.tokenWorkloadScore() + Math.max(0L, seqLen);
            scores[index] = score;
            minimumScore = Math.min(minimumScore, score);
            eligibleCount++;
        }
        if (eligibleCount == 0) {
            return -1;
        }
        double selectedScore = minimumScore;
        return tieRotation.next(roleType, group, survivors.size(),
                index -> scores[index] == selectedScore,
                survivors::endpointAddress);
    }

    /** Rescue placement keeps the ordinary cache eligibility and only relaxes the target's load. */
    private boolean rescueTargetAllows(PrefillCandidateSet survivors, int index,
            String migrationSource, RoutingConfig.HotspotRescueConfig hotspotRescue) {
        PrefillEndpoint endpoint = survivors.endpoint(index);
        if (migrationSource.equals(survivors.endpointAddress(index))) {
            return false;
        }
        if (survivors.admissionBlock(index) != null || endpoint.engineQueueAdmissionBlocked()) {
            return false;
        }
        return endpoint.outstandingTokenWork() <= hotspotRescue.getMaxIdlePendingTokens();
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

    /** Worker count, accepting share and outstanding uncached tokens of one pool. */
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
            if (endpoint.canAcceptRequest()) {
                accepting++;
            }
            pendingTokens += Math.max(0L, endpoint.pendingTokenWork());
        }
        return new PrefillPoolSnapshot(candidates.size(), accepting, pendingTokens);
    }

    /**
     * Rescue facts of one Prefill pool: congested source workers whose committed
     * Engine status reports more waiting streams than the migration threshold,
     * and whether at least one idle, admission-open target exists.
     */
    public record HotspotRescuePool(String group, List<PrefillEndpoint> sources, boolean idleTarget) { }

    /** Read-only pool facts for one rescue round; empty when rescue is disabled. */
    public List<HotspotRescuePool> hotspotRescuePools(
            RoleType roleType, RoutingConfig.HotspotRescueConfig rescue) {
        if (rescue == null) {
            return List.of();
        }
        Map<String, List<PrefillEndpoint>> sourcesByGroup = new java.util.LinkedHashMap<>();
        Map<String, Boolean> idleByGroup = new java.util.LinkedHashMap<>();
        for (EndpointRegistry.PrefillRoutingEntry routingEntry
                : discoverEndpoints(roleType, null).candidates()) {
            PrefillEndpoint endpoint = routingEntry.endpoint();
            String group = endpoint.getStatus().topologySnapshot().group();
            WorkerStatus.CommittedWorkerStatus engineStatus =
                    endpoint.getStatus().committedWorkerStatus();
            if (engineStatus.cursor().statusVersion() >= 0L
                    && engineStatus.fields().waitingQueryLen() > rescue.getEngineQueueMigrationThreshold()) {
                sourcesByGroup.computeIfAbsent(group, ignored -> new ArrayList<>()).add(endpoint);
            }
            boolean idle = !endpoint.engineQueueAdmissionBlocked()
                    && endpoint.outstandingTokenWork() <= rescue.getMaxIdlePendingTokens();
            idleByGroup.merge(group, idle, Boolean::logicalOr);
        }
        List<HotspotRescuePool> pools = new ArrayList<>();
        for (Map.Entry<String, List<PrefillEndpoint>> pool : sourcesByGroup.entrySet()) {
            pools.add(new HotspotRescuePool(
                    pool.getKey(), List.copyOf(pool.getValue()),
                    idleByGroup.getOrDefault(pool.getKey(), false)));
        }
        return pools;
    }

    /**
     * Whether one migrated request still has a target in its pool that keeps
     * the ordinary cache eligibility, is not the source, is admission-open and
     * within the rescue idle watermark. Read-only; final placement rechecks
     * the current fleet.
     */
    public boolean hasCacheEligibleRescueTarget(
            BalanceContext balanceContext, RoleType roleType, String group,
            PrefillEndpoint source) {
        RoutingConfig.TokenBalanceConfig tokenBalance = balanceContext.getConfig()
                .getRouter().getRoles().getPrefill().getTokenBalance();
        RoutingConfig.HotspotRescueConfig rescue = tokenBalance == null
                ? null : tokenBalance.getHotspotRescue();
        if (rescue == null) {
            return false;
        }
        Request request = balanceContext.getRequest();
        if (request == null) {
            return false;
        }
        EndpointDiscovery discovery = discoverEndpoints(roleType, group);
        List<EndpointRegistry.PrefillRoutingEntry> candidates = discovery.candidates();
        if (candidates.isEmpty()) {
            return false;
        }
        Map<String, Integer> cacheMatchResults = discovery.directory().isEmpty() ? Map.of()
                : getCacheMatchResults(balanceContext, roleType, discovery);
        long seqLen = Math.max(0L, request.getSeqLen());
        long[] hits = new long[candidates.size()];
        long maxHit = 0L;
        for (int index = 0; index < candidates.size(); index++) {
            EndpointRegistry.PrefillRoutingEntry routingEntry = candidates.get(index);
            long hit = Math.max(0L, calculateCacheMatch(
                    routingEntry.endpoint(), routingEntry.address(),
                    cacheMatchResults, request).effectiveHitTokens());
            hits[index] = hit;
            maxHit = Math.max(maxHit, hit);
        }
        boolean cacheFirst = PrefillTokenBalance.cacheFirst(
                maxHit, seqLen, tokenBalance.getMinPrefixHitPercent());
        for (int index = 0; index < candidates.size(); index++) {
            PrefillEndpoint endpoint = candidates.get(index).endpoint();
            if (endpoint == source
                    || !PrefillTokenBalance.eligible(hits[index], maxHit, cacheFirst)
                    || endpoint.engineQueueAdmissionBlocked()
                    || endpoint.outstandingTokenWork() > rescue.getMaxIdlePendingTokens()) {
                continue;
            }
            return true;
        }
        return false;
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

    /** Payload-free token estimate for benefit ordering; no time predictor or capacity reservation. */
    public record TokenEstimate(long inputTokens, long hitTokens) {
        public TokenEstimate {
            if (inputTokens < 0 || hitTokens < 0 || hitTokens > inputTokens) {
                throw new IllegalArgumentException("invalid Prefill token estimate");
            }
        }
        public long computeTokens() { return inputTokens - hitTokens; }
    }

    /** Best reachable cached-input benefit for one queued request; null without a Prefill pool. */
    public TokenEstimate estimateQueuedTokens(
            BalanceContext balanceContext, RoleType roleType, String group) {
        EndpointDiscovery discovery = discoverEndpoints(roleType, group);
        if (discovery.candidates().isEmpty()) {
            return null;
        }
        Request request = balanceContext.getRequest();
        long seqLen = Math.max(0L, request.getSeqLen());
        Map<String, Integer> cacheMatchResults = discovery.directory().isEmpty() ? Map.of()
                : getCacheMatchResults(balanceContext, roleType, discovery);
        long hit = 0L;
        for (EndpointRegistry.PrefillRoutingEntry routingEntry : discovery.candidates()) {
            hit = Math.max(hit, Math.max(0L, calculateCacheMatch(
                    routingEntry.endpoint(), routingEntry.address(),
                    cacheMatchResults, request).effectiveHitTokens()));
        }
        RoutingConfig.TokenBalanceConfig tokenBalance = balanceContext.getConfig().getRouter()
                .getRoles().getPrefill().getTokenBalance();
        if (tokenBalance != null && !PrefillTokenBalance.cacheFirst(
                hit, seqLen, tokenBalance.getMinPrefixHitPercent())) {
            hit = 0L;
        }
        return new TokenEstimate(seqLen, hit);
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
        Map<String, Integer> cacheMatchResults = discovery.directory().isEmpty() ? Map.of()
                : getCacheMatchResults(balanceContext, roleType, discovery);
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

    /** Rank modeled work and cache hits before checking the selected endpoint admission. */
    int selectBestCandidate(PrefillCandidateSet survivors,
                            long minProjectedTtftMs,
                            RoleType roleType,
                            String group,
                            long seqLen,
                            FlexlbConfig config) {
        if (survivors.size() == 0) {
            return -1;
        }

        RoutingConfig.CacheAffinityConfig cacheAffinity = config.getRouter()
                .getRoles().getPrefill().getCacheAffinity();
        BitSet preferredCandidates = new BitSet(survivors.size());
        long affinityCutoffMs = 0L;
        String affinityReason = null;
        if (cacheAffinity != null) {
            long referenceHitTokens = 0L;
            long maxHitTokens = survivors.maximumCacheHit;
            affinityCutoffMs = saturatingAdd(
                    minProjectedTtftMs,
                    Math.max(0L, cacheAffinity.getMaxExtraTtftMs()));
            affinityReason = "NO_CACHE_LEAD";
            for (int i = 0; i < survivors.size(); i++) {
                if (survivors.projectedTtftMs(i)
                        == minProjectedTtftMs) {
                    referenceHitTokens = Math.max(
                            referenceHitTokens,
                            survivors.cacheHit(i));
                }
            }
            if (maxHitTokens > referenceHitTokens) {
                boolean minimumHitRateMet = false;
                double minimumHitRate = normalizedHitRate(
                        cacheAffinity.getMinPrefixHitPercent());
                for (int i = 0; i < survivors.size(); i++) {
                    long hitTokens = survivors.cacheHit(i);
                    if (hitTokens <= referenceHitTokens
                            || minimumHitRate > 0.0
                                    && (seqLen <= 0L
                                        || hitTokens
                                                * RoutingConfig.PERCENTAGE_SCALE
                                                / seqLen
                                                < minimumHitRate)) {
                        continue;
                    }
                    minimumHitRateMet = true;
                    if (survivors.projectedTtftMs(i) <= affinityCutoffMs) {
                        preferredCandidates.set(i);
                    }
                }
                affinityReason = !preferredCandidates.isEmpty()
                        ? "CACHE_LEADER"
                        : minimumHitRateMet ? "OVER_CAP" : "LOW_CACHE_HIT";
            }
        }

        int selectedIndex;
        if (!preferredCandidates.isEmpty()) {
            selectedIndex = selectCacheLeader(survivors, preferredCandidates, roleType, group);
        } else {
            selectedIndex = selectBaselineCandidate(
                    survivors, minProjectedTtftMs, roleType, group,
                    cacheAffinity != null);
        }

        if (selectedIndex >= 0 && affinityReason != null) {
            reportCacheAffinityDecision(
                    roleType, survivors.endpoint(selectedIndex).getIp(),
                    affinityReason);
            if (Logger.isDebugEnabled()) {
                Logger.debug(
                        "CostBasedPrefill cache-affinity decision - role: {}, group: {}, "
                                + "selected: {}, minProjectedTtftMs: {}, "
                                + "selectedProjectedTtftMs: {}, ttftCutoffMs: {}, "
                                + "hitTokens: {}, reason: {}",
                        roleType,
                        group,
                        survivors.endpointAddress(selectedIndex),
                        minProjectedTtftMs,
                        survivors.projectedTtftMs(selectedIndex),
                        affinityCutoffMs,
                        survivors.cacheHit(selectedIndex),
                        affinityReason);
            }
        }
        return selectedIndex;
    }

    private static double normalizedHitRate(double configuredRate) {
        if (Double.isNaN(configuredRate)
                || configuredRate == Double.POSITIVE_INFINITY) {
            return RoutingConfig.PERCENTAGE_SCALE;
        }
        if (configuredRate == Double.NEGATIVE_INFINITY) {
            return 0.0;
        }
        return Math.min(
                RoutingConfig.PERCENTAGE_SCALE,
                Math.max(0.0, configuredRate));
    }

    /** Lowest TTFT first; when affinity is enabled, highest cache hit breaks TTFT ties. */
    private int selectBaselineCandidate(PrefillCandidateSet survivors, long minimumTtftMs,
                                        RoleType role, String group, boolean preferCache) {
        long bestCacheHit = 0L;
        if (preferCache) {
            for (int i = 0; i < survivors.size(); i++) {
                if (survivors.projectedTtftMs(i) == minimumTtftMs) {
                    bestCacheHit = Math.max(bestCacheHit, survivors.cacheHit(i));
                }
            }
        }
        long selectedCacheHit = bestCacheHit;
        return tieRotation.next(role, group, survivors.size(),
                i -> survivors.projectedTtftMs(i) == minimumTtftMs
                        && (!preferCache || survivors.cacheHit(i) == selectedCacheHit),
                survivors::endpointAddress);
    }

    /** Fairly rotate only endpoints with the same best cache hit and projected TTFT. */
    private int selectCacheLeader(
            PrefillCandidateSet survivors, BitSet preferredCandidates, RoleType role, String group) {
        long bestHit = Long.MIN_VALUE;
        long bestProjectedTtftMs = Long.MAX_VALUE;
        int tiedCount = 0;
        for (int candidateIndex = 0;
                candidateIndex < survivors.size(); candidateIndex++) {
            if (!contains(preferredCandidates, candidateIndex)) {
                continue;
            }
            long hit = survivors.cacheHit(candidateIndex);
            long projectedTtftMs = survivors.projectedTtftMs(candidateIndex);
            if (hit > bestHit
                    || hit == bestHit && projectedTtftMs < bestProjectedTtftMs) {
                bestHit = hit;
                bestProjectedTtftMs = projectedTtftMs;
                tiedCount = 1;
            } else if (hit == bestHit
                    && projectedTtftMs == bestProjectedTtftMs) {
                tiedCount++;
            }
        }
        if (tiedCount == 0) {
            return -1;
        }
        long selectedHit = bestHit;
        long selectedTtft = bestProjectedTtftMs;
        return tieRotation.next(role, group, survivors.size(),
                i -> contains(preferredCandidates, i) && survivors.cacheHit(i) == selectedHit
                        && survivors.projectedTtftMs(i) == selectedTtft,
                survivors::endpointAddress);
    }

    private static boolean contains(BitSet candidates, int index) {
        return candidates.get(index);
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
            Map<String, ? extends Number> cacheMatchResults,
            Map<String, Integer> rejections) {
        Request request = balanceContext.getRequest();
        int eligibleSize = discovery.candidates().size();
        PrefillCandidateSet candidates = CANDIDATES.get();
        candidates.reset(eligibleSize);
        long planningAtMs = System.currentTimeMillis();
        long enqueueSeq = balanceContext.getWorkerEnqueueSequence();
        long enqueuedAtMs = enqueueSeq == 0L
                ? planningAtMs : balanceContext.getFirstWorkerEnqueueTime();
        if (enqueueSeq == 0L) {
            enqueueSeq = Long.MAX_VALUE;
        }
        RouteProjection.Session projectionSession = RouteProjection.session();
        GroupPlanner.Item admissionProbe = null;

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
                // Ordering is cache-independent. Reuse one probe across blocked endpoints.
                if (admissionProbe == null) {
                    admissionProbe = new GroupPlanner.Item(request.getRequestId(),
                            balanceContext.getPriority(), enqueueSeq, enqueuedAtMs,
                            Long.MAX_VALUE, request.getSeqLen(), 0L);
                }
                String reason = RouteProjection.admissionBlockReason(
                        projectionInputs.queue(), projection, admissionProbe, planningAtMs);
                if (reason != null) {
                    admissionBlock = new PrefillCandidateSet.AdmissionBlock(reason, observedBlock.exhaustedRole());
                }
            }
            candidates.addCandidate(endpointAddress, ep, projection, admissionBlock,
                    projectionInputs.ownershipVersion());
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

    private Map<String, ? extends Number> getCacheMatchResults(
            BalanceContext balanceContext,
            RoleType roleType,
            String group,
            EndpointDiscovery discovery) {
        if (kvcmCache != null && kvcmCache.enabled()) {
            return kvcmCache.match(balanceContext, roleType, group, discovery.candidates());
        }
        if (localGlobalCache != null && localGlobalCache.enabled()) {
            return localGlobalCache.match(balanceContext, roleType, discovery.candidates());
        }
        List<Long> blockCacheKeys = balanceContext.getRequest().getBlockCacheKeys();
        return cacheAwareService.findMatchingEngines(
                blockCacheKeys, roleType, discovery.addresses());
    }

    private record CacheTokenMatch(
            long effectiveHitTokens,
            long routingHitTokens) {
        private static final CacheTokenMatch NONE =
                new CacheTokenMatch(0L, 0L);
    }

    private CacheTokenMatch calculateCacheMatch(
            PrefillEndpoint ep,
            String endpointAddress,
            Map<String, ? extends Number> cacheMatchResults,
            Request request) {
        if (cacheMatchResults == null || cacheMatchResults.isEmpty() || request == null) {
            return CacheTokenMatch.NONE;
        }
        long seqLen = request.getSeqLen();
        if (seqLen <= 0L) {
            return CacheTokenMatch.NONE;
        }
        Number prefixMatchLength = cacheMatchResults.get(endpointAddress);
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

    private SelectedRole buildSelectedRole(
            PrefillEndpoint ep,
            RoleType roleType,
            String requestId,
            long projectedTtftMs,
            long selectedPrefillMs,
            long bestCacheHit,
            long placementVersion,
            WorkerEndpoint.GenerationPin selectedPin) {
        return buildSelectedRole(
                ep, roleType, requestId, projectedTtftMs, selectedPrefillMs,
                bestCacheHit, placementVersion, selectedPin, null);
    }

    private SelectedRole buildSelectedRole(
            PrefillEndpoint ep,
            RoleType roleType,
            long requestId,
            long projectedTtftMs,
            long selectedPrefillMs,
            long bestCacheHit,
            long placementVersion,
            WorkerEndpoint.GenerationPin selectedPin,
            PrefillTokenWorkload.Reservation tokenReservation) {
        try {
            // Populate DebugInfo so ScheduledRequest.hitCache() can read
            // hitCacheLen for batch metrics.
            DebugInfo debugInfo = new DebugInfo();
            debugInfo.setHitCacheLen(bestCacheHit);

            if (selectedPin == null || selectedPin.endpoint() != ep) {
                throw new IllegalStateException(
                        "selected Prefill endpoint generation changed before handoff");
            }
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
            if (topology.multiEngineNum() > 1) {
                result.setEngineIndex(topology.engineIndex());
            }
            result.setGrpcPort(CommonUtils.toGrpcPort(topology.port()));
            result.setDpRank(status.dpRank());
            result.setDebugInfo(debugInfo);
            result.setSuccess(true);
            WorkerEndpoint.GenerationPin ownedPin = selectedPin;
            selectedPin = null;
            PrefillTokenWorkload.Reservation ownedReservation = tokenReservation;
            tokenReservation = null;
            return SelectedRole.prefill(
                    ownedPin, result, selectedPrefillMs, placementVersion, ownedReservation);
        } finally {
            if (selectedPin != null) {
                selectedPin.close();
            }
            if (tokenReservation != null) {
                tokenReservation.close();
            }
        }
    }

    private void reportCacheAffinityDecision(
            RoleType roleType, String engineIp, String decision) {
        engineHealthReporter.reportCacheAffinityDecision(roleType, engineIp, decision);
    }

    private static long saturatingAdd(long left, long right) {
        if (right > 0L && left > Long.MAX_VALUE - right) {
            return Long.MAX_VALUE;
        }
        if (right < 0L && left < Long.MIN_VALUE - right) {
            return Long.MIN_VALUE;
        }
        return left + right;
    }

}
