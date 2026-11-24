package org.flexlb.balance.scheduler;

import org.apache.commons.lang3.StringUtils;
import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.scheduler.ScheduledRequest.DecodeBinding;
import org.flexlb.balance.strategy.CostBasedPrefillStrategy;
import org.flexlb.balance.strategy.CostBasedPrefillStrategy.PrefillPoolSnapshot;
import org.flexlb.balance.strategy.DecodeSelector;
import org.flexlb.balance.strategy.RandomStrategy;
import org.flexlb.balance.strategy.SelectedRole;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.ModelMetaConfig;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.dao.route.RoleType;
import org.flexlb.service.VitCacheSelector;
import org.flexlb.util.Logger;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * 角色路由门面：按模型必需角色分派到各选择器，并组合成一条可提交的路由。
 * 另向 QUEUE 调度器暴露 Prefill 池证据接口，供丢弃策略使用。
 */
@Component
public class DefaultRouter {

    private final CostBasedPrefillStrategy prefillSelector;
    private final DecodeSelector decodeSelector;
    private final RandomStrategy vitSelector;
    private final ConfigService configService;
    private final List<RoleType> requiredRoles;
    private final List<RoleType> queuePlacementRoles;
    @Autowired
    private VitCacheSelector vitCacheSelector;

    @Autowired
    public DefaultRouter(
            CostBasedPrefillStrategy prefillSelector,
            DecodeSelector decodeSelector,
            RandomStrategy vitSelector,
            ConfigService configService,
            ModelMetaConfig modelMetaConfig) {
        this.prefillSelector = Objects.requireNonNull(
                prefillSelector, "prefillSelector");
        this.decodeSelector = Objects.requireNonNull(
                decodeSelector, "decodeSelector");
        this.vitSelector = Objects.requireNonNull(
                vitSelector, "vitSelector");
        this.configService = Objects.requireNonNull(
                configService, "configService");
        this.requiredRoles = List.copyOf(
                Objects.requireNonNull(
                        modelMetaConfig, "modelMetaConfig").requiredRoles());
        this.queuePlacementRoles = requiredRoles.contains(RoleType.DECODE) && prefillRole() != null
                ? requiredRoles.stream().filter(role -> role != RoleType.DECODE).toList()
                : requiredRoles;
    }

    public PlacementResult<RouteAdmission, PlacementKey> select(BalanceContext context) {
        return select(context, resolvePolicyGroup(context));
    }

    /** The Prefill-capable role this model actually routes through, or null. */
    public RoleType prefillRole() {
        for (RoleType role : requiredRoles) {
            if (role.supportsPrefill()) {
                return role;
            }
        }
        return null;
    }

    /** Fleet-side work estimate for one queued request; null without a Prefill pool. */
    public PrefillQueueShedding.Estimate estimateQueuedWork(BalanceContext context, String policyGroup) {
        RoleType role = prefillRole();
        return role == null ? null
                : prefillSelector.estimateQueuedWork(context, role, policyGroup);
    }

    /** Cached-input token estimate for one queued request; null without a Prefill pool. */
    public CostBasedPrefillStrategy.TokenEstimate estimateQueuedTokens(
            BalanceContext context, String policyGroup) {
        RoleType role = prefillRole();
        return role == null ? null
                : prefillSelector.estimateQueuedTokens(context, role, policyGroup);
    }

    boolean hasBetterResidentPrefix(ScheduledRequest item, String policyGroup) {
        return prefillSelector.hasBetterResidentPrefix(item.ctx(), item.prefill().getRole(), policyGroup, item.prefillEp());
    }

    /** Sustained pool-wide Engine queue pressure evidence for global shedding. */
    public boolean isPrefillClusterOverloaded(String policyGroup, long nowMs) {
        RoleType role = prefillRole();
        return role != null && prefillSelector.isPrefillClusterOverloaded(role, policyGroup, nowMs);
    }

    /** Pool occupancy snapshot; null without a Prefill pool. */
    public PrefillPoolSnapshot prefillPoolSnapshot(String policyGroup) {
        RoleType role = prefillRole();
        return role == null ? null : prefillSelector.prefillPoolSnapshot(role, policyGroup);
    }

    public PlacementResult<RouteAdmission, PlacementKey> select(BalanceContext context, String policyGroup) {
        Response validationFailure = validateRequest(context);
        if (validationFailure != null) { return PlacementResult.rejected(validationFailure); }
        DecodeBinding decodeAdmission = DecodeBinding.capture(context);
        List<RoleType> roles = context.getConfig().isQueue() ? queuePlacementRoles : requiredRoles;
        try (PinnedRouting routing = selectAll(context, roles, policyGroup, decodeAdmission)) {
            if (routing.blocker() != null) {
                return PlacementResult.blocked(routing.blocker(), routing.failure(), routing.diagnostics);
            }
            if (routing.failure() != null) {
                return PlacementResult.rejected(routing.failure(), routing.diagnostics);
            }
            if (roles.size() != requiredRoles.size()) {
                String decodeGroup = StringUtils.isNotBlank(policyGroup) ? policyGroup : routing.prefillGroup();
                Response impossible = decodeSelector.validateDemand(decodeAdmission, decodeGroup);
                if (impossible != null) { return PlacementResult.rejected(impossible); }
                decodeAdmission = decodeAdmission.defer(decodeSelector, decodeGroup);
            }
            return PlacementResult.success(RouteAdmission.prepare(context, routing.selections(),
                    buildSuccessResponse(routing.serverStatuses()), decodeAdmission));
        }
    }

    public Response routeVit(BalanceContext context) {
        Response invalid = validateRequest(context);
        if (invalid != null) { return invalid; }
        if (vitCacheSelector != null) {
            vitCacheSelector.recordVitOnlyInputs(context.getRequest().getCacheAffinityKeys());
        }
        if (!requiredRoles.contains(RoleType.VIT) || vitCacheSelector == null) {
            return Response.error(StrategyErrorType.NO_VIT_WORKER);
        }
        ServerStatus vit = vitCacheSelector.select(context, resolvePolicyGroup(context));
        if (vit.isSuccess()) { return buildSuccessResponse(List.of(vit)); }
        Response failure = new Response();
        failure.setSuccess(false);
        failure.setCode(vit.getCode());
        failure.setErrorMessage(vit.getMessage());
        return failure.withExhaustedRole(RoleType.VIT);
    }

    public boolean selectedVitIsValid(BalanceContext context) {
        if (context.getRequest() == null || context.getRequest().getSelectedVit() == null) { return true; }
        return vitCacheSelector != null && requiredRoles.contains(RoleType.VIT)
                && vitCacheSelector.validate(context, resolvePolicyGroup(context)).isSuccess();
    }

    private Response validateRequest(BalanceContext context) {
        if (context == null || context.getRequest() == null) {
            Logger.error("masterRequest is null");
            return Response.error(StrategyErrorType.INVALID_REQUEST);
        }
        var requested = context.getRequest().getRequestedRoles();
        if (!requested.isEmpty() && (!requiredRoles.containsAll(requested)
                || requiredRoles.stream().anyMatch(role -> role != RoleType.VIT && !requested.contains(role)))) {
            // This branch admits the complete configured Prefill-entry Generation route.
            return Response.error(StrategyErrorType.INVALID_REQUEST);
        }
        return null;
    }

    private PinnedRouting selectAll(BalanceContext context, List<RoleType> roles, String policyGroup,
                                   DecodeBinding decodeAdmission) {
        List<SelectedRole> selected = new ArrayList<>(roles.size());
        String group = policyGroup;
        if (StringUtils.isNotBlank(policyGroup)) {
            Logger.info(
                    "Group routing policy selected group, requestId: {}, policy: {}, group: {}",
                    context.getRequestId(),
                    "trafficPolicy",
                    group);
        }

        try {
            if (context.getRequest().getSelectedVit() != null) {
                if (vitCacheSelector == null) {
                    return new PinnedRouting(selected, null, Response.error(StrategyErrorType.VIT_ROUTE_STALE), null);
                }
                SelectedRole vit = vitCacheSelector.selectPinned(context, policyGroup);
                if (vit == null) {
                    return new PinnedRouting(selected, null, Response.error(StrategyErrorType.VIT_ROUTE_STALE), null);
                }
                selected.add(vit);
                group = vit.serverStatus().getGroup();
            }
            for (RoleType role : roles) {
                if (role == RoleType.VIT && context.getRequest().getSelectedVit() != null) { continue; }
                PlacementResult<SelectedRole, PlacementKey> result =
                        selectRole(context, role, group, decodeAdmission);
                if (result.status() != PlacementResult.Status.SUCCESS) {
                    Logger.debug(
                            "Failed to select {} worker for request {}",
                            role.getCode(), context.getRequestId());
                    // A Prefill placement may wait on the selected Decode engine or the shared dispatcher.
                    if (result.failure() != null && !role.supportsPrefill()) { result.failure().withExhaustedRole(role); }
                    if (result.status() == PlacementResult.Status.REJECTED) {
                        return new PinnedRouting(
                                selected, null, result.failure(), result.diagnostics());
                    }
                    if (result.status() == PlacementResult.Status.BLOCKED) {
                        return new PinnedRouting(
                                selected,
                                result.blocker(),
                                result.failure(), result.diagnostics());
                    }
                    throw new IllegalStateException("unexpected selector result: "
                            + result.status());
                }
                SelectedRole selection = result.value();
                try {
                    selected.add(selection);
                } catch (RuntimeException | Error appendFailure) {
                    closeSelection(selection, appendFailure);
                    throw appendFailure;
                }
                if (StringUtils.isBlank(policyGroup)) {
                    group = selection.serverStatus().getGroup();
                }
            }
            return new PinnedRouting(selected, null, null, null);
        } catch (RuntimeException | Error failure) {
            closeSelections(selected, failure);
            throw failure;
        }
    }

    String resolvePolicyGroup(BalanceContext context) {
        if (context == null || context.getRequest() == null) {
            return null;
        }
        FlexlbConfig config = context.getConfig() != null
                ? context.getConfig()
                : configService.loadBalanceConfig();
        if (config == null || config.getRouter().getGroupSelector() == null) {
            return null;
        }
        return config.getRouter().getGroupSelector()
                .resolveTargetGroup(context.getRequest())
                .orElse(null);
    }

    private PlacementResult<SelectedRole, PlacementKey> selectRole(
            BalanceContext context, RoleType role, String group, DecodeBinding decodeAdmission) {
        return switch (role) {
            case PREFILL, PDFUSION ->
                    prefillSelector.select(context, role, group);
            case DECODE -> {
                var result = decodeSelector.select(decodeAdmission, group);
                yield new PlacementResult<>(result.status(), result.value(), result.failure(),
                        result.blocker() == null ? null : new PlacementKey(result.blocker(), group),
                        result.diagnostics());
            }
            case VIT -> selectedOrBlocked(
                    vitCacheSelector != null ? vitCacheSelector.selectPinned(context, group)
                            : vitSelector.select(context, role, group), role, group);
            case FRONTEND -> throw new IllegalArgumentException(
                    "Endpoint selection is not supported for FRONTEND");
        };
    }

    private static PlacementResult<SelectedRole, PlacementKey> selectedOrBlocked(
            SelectedRole selected, RoleType role, String group) {
        return selected == null
                ? PlacementResult.blocked(new PlacementKey(role, group))
                : PlacementResult.success(selected);
    }

    private static List<ServerStatus> serverStatuses(List<SelectedRole> selections) {
        List<ServerStatus> statuses = new ArrayList<>(selections.size());
        for (SelectedRole selection : selections) {
            statuses.add(selection.serverStatus());
        }
        return statuses;
    }

    private static Throwable closeSelections(
            List<SelectedRole> selections,
            Throwable primaryFailure) {
        Throwable failure = primaryFailure;
        for (int index = selections.size() - 1; index >= 0; index--) {
            failure = closeSelection(selections.get(index), failure);
        }
        return failure;
    }

    private static Throwable closeSelection(
            SelectedRole selection,
            Throwable primaryFailure) {
        try {
            selection.close();
        } catch (Throwable closeFailure) {
            return appendFailure(primaryFailure, closeFailure);
        }
        return primaryFailure;
    }

    private static Throwable appendFailure(
            Throwable primaryFailure,
            Throwable cleanupFailure) {
        if (primaryFailure == null) {
            return cleanupFailure;
        }
        if (primaryFailure != cleanupFailure) {
            primaryFailure.addSuppressed(cleanupFailure);
        }
        return primaryFailure;
    }

    private static RuntimeException propagate(Throwable failure) {
        if (failure instanceof RuntimeException runtimeFailure) {
            return runtimeFailure;
        }
        if (failure instanceof Error error) {
            throw error;
        }
        return new IllegalStateException(
                "route selection cleanup failed", failure);
    }

    private static Response buildSuccessResponse(
            List<ServerStatus> statuses) {
        Response response = new Response();
        response.setSuccess(true);
        response.setServerStatus(statuses);
        return response;
    }

    private static final class PinnedRouting implements AutoCloseable {
        private final List<SelectedRole> selections;
        private final PlacementKey blocker;
        private final Response failure;
        private final Map<String, Object> diagnostics;

        private PinnedRouting(
                List<SelectedRole> selections,
                PlacementKey blocker,
                Response failure, Map<String, Object> diagnostics) {
            this.selections = selections;
            this.blocker = blocker;
            this.failure = failure;
            this.diagnostics = diagnostics;
        }

        private PlacementKey blocker() {
            return blocker;
        }

        private Response failure() {
            return failure;
        }

        private List<SelectedRole> selections() {
            return selections;
        }

        private String prefillGroup() {
            return selections.stream().map(SelectedRole::serverStatus)
                    .filter(status -> status.getRole().supportsPrefill())
                    .findFirst().orElseThrow().getGroup();
        }

        private List<ServerStatus> serverStatuses() {
            return DefaultRouter.serverStatuses(selections);
        }

        @Override
        public void close() {
            Throwable failure = closeSelections(selections, null);
            if (failure != null) {
                throw propagate(failure);
            }
        }
    }

}
