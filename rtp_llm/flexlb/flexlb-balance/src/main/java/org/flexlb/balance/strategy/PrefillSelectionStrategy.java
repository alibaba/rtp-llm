package org.flexlb.balance.strategy;

import org.flexlb.balance.request.Request;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.schedule.RequestContext;
import org.flexlb.cache.CacheMatchResult;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.cache.metrics.CacheMetricsReporter;
import org.flexlb.config.ConfigService;
import org.flexlb.config.service.RoleType;
import org.flexlb.util.Failures;
import org.flexlb.util.Logger;
import org.flexlb.util.formula.PrefillTimePredictor;
import org.flexlb.worker.endpoint.CapacityKey;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint;

import java.util.List;
import java.util.Objects;
import java.util.function.Predicate;

/**
 * Shares Prefill cache estimates, exact registration and rollback across node-ranking policies.
 * Candidate ranking is supplied by each policy; a successful result owns one registration.
 */
public abstract class PrefillSelectionStrategy
        extends AbstractWorkerSelectionStrategy<
                PrefillEndpoint, PrefillSelectionStrategy.Selection> {
    private final EndpointRegistry endpoints;
    private final CacheAwareService cacheService;
    private final CacheMetricsReporter cacheReporter;

    private final double remoteDiscount;

    protected PrefillSelectionStrategy(
            ConfigService configService,
            EndpointRegistry endpoints,
            CacheAwareService cacheService,
            CacheMetricsReporter cacheReporter) {
        this.endpoints = Objects.requireNonNull(endpoints);
        this.cacheService = Objects.requireNonNull(cacheService);
        this.cacheReporter = Objects.requireNonNull(cacheReporter);
        var prefill = configService.loadBalanceConfig().getRouter().getRoles().getPrefill();
        remoteDiscount = prefill.getRemoteDiscount();
    }

    @Override
    public SelectionResult<RoleSelection, CapacityKey> selectAndRegister(
            RequestContext context, String group) {
        return selectPrefill(context, RoleType.PREFILL, group);
    }

    public abstract java.util.Optional<Selection> chooseBest(
            Request request, String group, List<PrefillEndpoint> inputs, CacheMatchResult matches);

    protected java.util.Optional<Selection> chooseBestForAssignment(
            Request request,
            String group,
            List<PrefillEndpoint> inputs,
            CacheMatchResult matches,
            Predicate<String> skipGroup) {
        return chooseBest(request, group, inputs, matches);
    }

    protected CacheEstimate estimate(
            Request request, PrefillEndpoint endpoint, CacheMatchResult matches) {
        var match =
                matches == null
                        ? null
                        : matches.hostMatch(
                                endpoint.ipPort(),
                                endpoint.getStatus().getPhysicalIpPort(),
                                endpoint.getStatus().getMultiEngineNum());
        double blocks =
                match == null
                        ? 0.0
                        : Math.max(0, match.localMatchBlocks())
                                + Math.max(0, match.globalMatchBlocks() - match.localMatchBlocks())
                                        * remoteDiscount;
        long input = Math.max(0L, request.getSeqLen());
        long blockSize = matchingBlockSize(request, endpoint, matches);
        long routingHit = CacheMatchResult.matchedTokens(blocks, blockSize, input);
        long hit = routingHit >= input ? Math.max(0L, input - blockSize) : routingHit;
        return new CacheEstimate(input, input - hit, hit, routingHit);
    }

    @Override
    protected WorkerEndpoint.Registration<RoleSelection> register(
            RequestContext context,
            RoleType role,
            String group,
            PrefillSelectionStrategy.Selection selected) {
        var request = context.getRequest();
        var candidate = endpoints.getEndpoint(role, selected.address());
        if (!(candidate instanceof PrefillEndpoint endpoint)
                || !endpoint.acceptsNewRequests()
                || endpoint.getStatus().getGenerationId() != selected.generationId()) {
            return WorkerEndpoint.Registration.rejected(
                    WorkerEndpoint.RegistrationStatus.UNAVAILABLE);
        }
        var accepted =
                endpoint.tryRegisterSelection(
                        context.getRequestId(),
                        selected.selectionSnapshot(),
                        selected.computeTokens(),
                        PrefillTimePredictor.estimateDurationMs(
                                request.getSeqLen(), selected.cacheHitTokens()));
        if (accepted.status() != WorkerEndpoint.RegistrationStatus.REGISTERED) {
            return WorkerEndpoint.Registration.rejected(accepted.status());
        }
        return new WorkerEndpoint.Registration<>(
                WorkerEndpoint.RegistrationStatus.REGISTERED,
                completeRegistration(context, role, group, endpoint, accepted.value(), selected));
    }

    @Override
    protected PrefillEndpoint candidate(Selection selected) {
        return selected.input();
    }

    SelectionResult<RoleSelection, CapacityKey> selectAndRegisterFusion(
            RequestContext context, String group) {
        return selectPrefill(context, RoleType.PDFUSION, group);
    }

    SelectionResult<Assignment, CapacityKey> chooseAssignment(
            RequestContext context,
            RoleType role,
            String policyGroup,
            String group,
            Predicate<String> skipGroup) {
        var candidates = endpoints.<PrefillEndpoint>endpoints(role, null);
        if (!hasAdmissibleCandidate(candidates, group, skipGroup)) {
            return SelectionResult.blocked(
                    new CapacityKey(role, group, null),
                    Response.error(StrategyErrorType.forRole(role)),
                    null);
        }
        var request = context.getRequest();
        var matches = queryMatches(request, role, group, candidates);
        var selected = chooseBestForAssignment(request, group, candidates, matches, skipGroup);
        if (selected.isEmpty()) {
            return SelectionResult.blocked(
                    new CapacityKey(role, group, null),
                    Response.error(StrategyErrorType.forRole(role)),
                    null);
        }
        var chosen = selected.get();
        String workerGroup = chosen.input().getStatus().topologySnapshot().group();
        return SelectionResult.success(
                new Assignment(role, policyGroup, workerGroup, chosen, System.nanoTime()));
    }

    SelectionResult<RoleSelection, CapacityKey> registerAssigned(
            RequestContext context, Assignment assignment) {
        var role = assignment.role();
        var selected = assignment.selection();
        var candidate = endpoints.getEndpoint(role, selected.address());
        if (candidate != selected.input()
                || !(candidate instanceof PrefillEndpoint endpoint)
                || !endpoint.acceptsNewRequests()
                || endpoint.getStatus().getGenerationId() != selected.generationId()) {
            return SelectionResult.retry(Response.error(StrategyErrorType.forRole(role)));
        }
        long predictedDurationMs =
                PrefillTimePredictor.estimateDurationMs(
                        context.getRequest().getSeqLen(), selected.cacheHitTokens());
        var accepted =
                endpoint.tryRegisterAssignedSelection(
                        context.getRequestId(),
                        selected.generationId(),
                        selected.computeTokens(),
                        predictedDurationMs);
        return switch (accepted.status()) {
            case REGISTERED ->
                    SelectionResult.success(
                            completeRegistration(
                                    context,
                                    role,
                                    assignment.group(),
                                    endpoint,
                                    accepted.value(),
                                    selected));
            case CAPACITY_FULL ->
                    SelectionResult.blocked(
                            CapacityKey.exact(role, assignment.group(), endpoint.ipPort()),
                            Response.error(StrategyErrorType.forRole(role)),
                            null);
            case UNAVAILABLE, VERSION_CONFLICT ->
                    SelectionResult.retry(Response.error(StrategyErrorType.forRole(role)));
            case ALREADY_REGISTERED ->
                    SelectionResult.rejected(Response.error(StrategyErrorType.INVALID_REQUEST));
        };
    }

    private SelectionResult<RoleSelection, CapacityKey> selectPrefill(
            RequestContext context, RoleType role, String group) {
        var candidates = endpoints.<PrefillEndpoint>endpoints(role, null);
        var request = context.getRequest();
        var matches = queryMatches(request, role, group, candidates);
        var scope = new CapacityKey(role, group, null);
        return selectCandidates(
                context,
                scope,
                new RegistrationCandidates<>(candidates),
                current -> {
                    var selected = chooseBest(request, group, current, matches);
                    return selected.isPresent()
                            ? SelectionResult.success(selected.get())
                            : SelectionResult.blocked(
                                    scope, Response.error(StrategyErrorType.forRole(role)), null);
                });
    }

    private CacheMatchResult queryMatches(
            Request request, RoleType role, String group, List<PrefillEndpoint> candidates) {
        return candidates.isEmpty()
                ? null
                : cacheService.findMatchingEngines(
                        new org.flexlb.cache.CacheMatchQuery(
                                request.getRequestId(),
                                request.getBlockCacheKeys(),
                                request.getBlockSize(),
                                role,
                                group));
    }

    private RoleSelection completeRegistration(
            RequestContext context,
            RoleType role,
            String group,
            PrefillEndpoint endpoint,
            PrefillEndpoint.RequestRegistration registration,
            Selection selected) {
        var request = context.getRequest();
        try {
            var status = endpoint.getStatus();
            var result =
                    RoleSelection.prefill(
                            endpoint,
                            status.topologySnapshot(),
                            selected.cacheHitTokens(),
                            selected.computeTokens(),
                            registration);
            reportCacheAffinity(role, endpoint.getIp(), selected.affinityReason());
            context.telemetry()
                    .recordCacheSelection(role, endpoint.getIp(), selected.cacheHitTokens());
            reportSelection(role, request.getSeqLen(), selected);
            if (selected.cacheMatches() != null) {
                try {
                    cacheService.trackRoutingPrediction(
                            request.getRequestId(),
                            role,
                            group,
                            status,
                            request.getSeqLen(),
                            selected.cacheHitTokens(),
                            selected.cacheMatches());
                } catch (RuntimeException failure) {
                    Logger.warn("Cache prediction observation failed", failure);
                }
            }
            return result;
        } catch (RuntimeException | Error failure) {
            Failures.append(
                    failure, Failures.run(null, () -> endpoint.rollbackSelection(registration)));
            throw failure;
        }
    }

    private void reportCacheAffinity(RoleType role, String ip, String reason) {
        if (reason == null) return;
        try {
            cacheReporter.reportCacheAffinityDecision(role, ip, reason);
        } catch (Throwable telemetryFailure) {
            Logger.warn("Cache affinity telemetry failed", telemetryFailure);
        }
    }

    private void reportSelection(RoleType role, long seqLen, Selection selected) {
        try {
            cacheReporter.reportSelectionCache(
                    role,
                    seqLen,
                    selected.cacheHitTokens(),
                    selected.routingCacheMatchTokens(),
                    selected.maximumRoutingCacheMatchTokens());
        } catch (Throwable telemetryFailure) {
            Logger.warn("Prefill cache telemetry failed", telemetryFailure);
        }
    }

    private static boolean hasAdmissibleCandidate(
            List<PrefillEndpoint> candidates, String group, Predicate<String> skipGroup) {
        for (var candidate : candidates) {
            String workerGroup = candidate.getStatus().getGroup();
            if (group != null && !group.equals(workerGroup)) continue;
            if (group == null && skipGroup != null && skipGroup.test(workerGroup)) continue;
            var snapshot = candidate.selectionSnapshot();
            if (!snapshot.acceptingRequests() || snapshot.admissionBlocked()) continue;
            return true;
        }
        return false;
    }

    private static long matchingBlockSize(
            Request request, PrefillEndpoint input, CacheMatchResult matches) {
        if (matches != null && matches.blockSize() > 0) return matches.blockSize();
        if (request.getBlockSize() > 0) return request.getBlockSize();
        if (request.getCacheKeyBlockSize() > 0) return request.getCacheKeyBlockSize();
        var cache = input.getStatus().getCacheStatus();
        return cache == null ? 0L : Math.max(0L, cache.getBlockSize());
    }

    protected record CacheEstimate(
            long inputTokens, long computeTokens, long hitTokens, long routingHitTokens) {}

    /**
     * Frozen scores; input must be the original candidate object, never a reconstructed identity.
     * The selection snapshot supplies the generation and capacity version checked during registration.
     */
    public record Selection(
            String address,
            long generationId,
            long computeTokens,
            long cacheHitTokens,
            long routingCacheMatchTokens,
            long maximumRoutingCacheMatchTokens,
            String affinityReason,
            PrefillEndpoint input,
            org.flexlb.cache.CacheMatchResult cacheMatches,
            PrefillEndpoint.SelectionSnapshot selectionSnapshot) {}

    /**
     * Stage-1 Prefill assignment reusing the frozen {@link Selection}, worker group, and monotonic
     * selection timestamp.
     */
    public record Assignment(
            RoleType role,
            String policyGroup,
            String group,
            Selection selection,
            long chosenAtNanos) {
        public PrefillEndpoint endpoint() {
            return selection.input();
        }

        public long endpointGenerationId() {
            return selection.generationId();
        }

        public long computeTokens() {
            return selection.computeTokens();
        }

        public long cacheHitTokens() {
            return selection.cacheHitTokens();
        }

        public boolean isExpired(long nowNanos, long ttlNanos) {
            return ttlNanos > 0L && nowNanos - chosenAtNanos >= ttlNanos;
        }
    }
}
