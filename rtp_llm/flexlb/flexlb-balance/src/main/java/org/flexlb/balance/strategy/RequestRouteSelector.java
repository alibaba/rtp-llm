package org.flexlb.balance.strategy;

import org.apache.commons.lang3.StringUtils;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.schedule.RequestContext;
import org.flexlb.balance.schedule.RequestPhase;
import org.flexlb.balance.schedule.RequestRoute;
import org.flexlb.balance.schedule.SchedulingMetadata;
import org.flexlb.config.service.ModelMetaConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.util.Failures;
import org.flexlb.util.Logger;
import org.flexlb.worker.endpoint.CapacityKey;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.status.ServerStatus;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.function.Predicate;

/**
 * Selects and registers the required roles through a single route-selection loop, releasing
 * partial registrations when any role fails. Also supports lightweight Stage-1 Prefill assignment
 * for {@code RouteDispatcher} pacing while deferring Decode and VIT selection to dispatch time.
 */
@Component
public class RequestRouteSelector {
    private final PrefillSelectionStrategy prefillStrategy;
    private final DecodeStrategy decodeStrategy;
    private final VitStrategy vitStrategy;
    private final EncoderStrategy encoderStrategy;
    private final List<RoleType> requiredRoles;
    private final EndpointRegistry endpoints;

    @Autowired
    public RequestRouteSelector(
            EndpointRegistry endpoints,
            PrefillSelectionStrategy prefillStrategy,
            DecodeStrategy decodeStrategy,
            VitStrategy vitStrategy,
            EncoderStrategy encoderStrategy,
            ModelMetaConfig modelMetaConfig) {
        this.endpoints = Objects.requireNonNull(endpoints, "endpoints");
        this.encoderStrategy = Objects.requireNonNull(encoderStrategy);
        this.prefillStrategy = Objects.requireNonNull(prefillStrategy, "prefillStrategy");
        this.decodeStrategy = Objects.requireNonNull(decodeStrategy, "decodeStrategy");
        this.vitStrategy = Objects.requireNonNull(vitStrategy, "vitStrategy");
        this.requiredRoles =
                List.copyOf(
                        Objects.requireNonNull(modelMetaConfig, "modelMetaConfig").requiredRoles());
    }

    public boolean usesDispatcher(RequestContext context) {
        if (context == null
                || context.getRequest() == null
                || context.getSchedulingMetadata() == null) {
            return false;
        }
        var roles = resolveRoles(context);
        return roles != null
                && !roles.contains(RoleType.ENCODER)
                && (roles.contains(RoleType.PREFILL) || roles.contains(RoleType.PDFUSION));
    }

    public boolean requiresDecode(RequestContext context) {
        if (context == null || context.getRequest() == null) return false;
        var roles = resolveRoles(context);
        return roles != null && roles.contains(RoleType.DECODE);
    }

    /**
     * Stage-1 Prefill assignment without taking endpoint reservations: validates any pinned VIT,
     * runs a read-only Decode group availability check when Decode is required, and picks the
     * target Prefill/PDFUSION worker for {@code RouteDispatcher}.
     */
    public SelectionResult<PrefillSelectionStrategy.Assignment, CapacityKey> choosePrefill(
            RequestContext context, String policyGroup) {
        Request request = context == null ? null : context.getRequest();
        SchedulingMetadata metadata = context == null ? null : context.getSchedulingMetadata();
        var roles = request == null || metadata == null ? null : resolveRoles(context);
        if (roles == null) {
            return SelectionResult.rejected(Response.error(StrategyErrorType.INVALID_REQUEST));
        }
        logPolicyGroup(context, policyGroup);
        String group = policyGroup;
        if (request.getSelectedVit() != null) {
            RoleSelection vit =
                    !requiredRoles.contains(RoleType.VIT)
                            ? null
                            : vitStrategy.selectForRoute(context, group);
            if (vit == null) {
                return SelectionResult.rejected(Response.error(StrategyErrorType.VIT_ROUTE_STALE));
            }
            group = vit.group();
        }
        if (isClosed(context)) return SelectionResult.closed();

        boolean needsDecode = roles.contains(RoleType.DECODE);
        RoleType prefillRole =
                roles.contains(RoleType.PDFUSION) ? RoleType.PDFUSION : RoleType.PREFILL;
        Set<String> allowedGroups = null;
        if (needsDecode) {
            var decodeCheck = decodeStrategy.checkAvailableGroups(context, group);
            if (decodeCheck.status() != SelectionResult.Status.SUCCESS) {
                context.telemetry().beginRoutingAttempt(RoleType.DECODE);
                return decodeCheck.asFailure();
            }
            allowedGroups = decodeCheck.value();
        }
        context.telemetry().beginRoutingAttempt(prefillRole);
        Set<String> admissibleGroups = allowedGroups;
        Predicate<String> skipGroup =
                group == null && admissibleGroups != null && !admissibleGroups.isEmpty()
                        ? candidate -> !admissibleGroups.contains(candidate)
                        : null;
        var prefillResult =
                prefillStrategy.chooseAssignment(
                        context, prefillRole, policyGroup, group, skipGroup);
        boolean fellBack = false;
        if (prefillResult.status() == SelectionResult.Status.BLOCKED && skipGroup != null) {
            // A free Decode group may have no usable Prefill. Check the actual Prefill choice
            // so the request waits for the role that prevented this pairing.
            prefillResult =
                    prefillStrategy.chooseAssignment(context, prefillRole, policyGroup, null, null);
            fellBack = true;
        }
        if (prefillResult.status() != SelectionResult.Status.SUCCESS) {
            return prefillResult.asFailure();
        }
        var assignment = prefillResult.value();
        if (fellBack
                && needsDecode
                && !admissibleGroups.isEmpty()
                && !admissibleGroups.contains(assignment.group())) {
            context.telemetry().beginRoutingAttempt(RoleType.DECODE);
            var decodeCheck = decodeStrategy.checkAvailableGroups(context, assignment.group());
            if (decodeCheck.status() != SelectionResult.Status.SUCCESS) {
                return decodeCheck.asFailure();
            }
        }
        if (isClosed(context)) return SelectionResult.closed();
        return SelectionResult.success(assignment);
    }

    public SelectionResult<RequestRoute, CapacityKey> selectAndRegister(
            RequestContext context, String policyGroup) {
        return selectRoute(context, policyGroup, null, null);
    }

    public SelectionResult<RequestRoute, CapacityKey> selectAndRegister(
            RequestContext context, String policyGroup, RoleSelection reclaimed) {
        return selectRoute(context, policyGroup, reclaimed, null);
    }

    /**
     * Atomically registers a Stage-1 Prefill assignment together with fresh Decode and optional
     * VIT selections, rolling back partial registrations if any role cannot be acquired.
     */
    public SelectionResult<RequestRoute, CapacityKey> selectAndRegister(
            RequestContext context,
            String policyGroup,
            PrefillSelectionStrategy.Assignment assignedPrefill) {
        return selectRoute(context, policyGroup, null, assignedPrefill);
    }

    public Response routeVit(RequestContext context) {
        if (context == null || context.getRequest() == null) {
            return Response.error(StrategyErrorType.INVALID_REQUEST);
        }
        if (!requiredRoles.contains(RoleType.VIT)) {
            return Response.error(StrategyErrorType.NO_VIT_WORKER);
        }
        ServerStatus vit = vitStrategy.selectCache(context, resolvePolicyGroup(context));
        Response response = new Response();
        response.setSuccess(vit.isSuccess());
        response.setCode(vit.getCode());
        response.setErrorMessage(vit.getMessage());
        if (vit.isSuccess()) {
            response.setServerStatus(List.of(vit));
        }
        return response;
    }

    public String resolvePolicyGroup(RequestContext context) {
        if (context == null || context.getRequest() == null) {
            return null;
        }
        var selector = context.getConfig().getRouter().getGroupSelector();
        Request request = context.getRequest();
        return selector == null
                ? null
                : selector.resolveTargetGroup(
                                request.getRequestId(), request.getApiKey(), request.getSeqLen())
                        .orElse(null);
    }

    public boolean selectedVitIsValid(RequestContext context) {
        if (context.getRequest().getSelectedVit() == null) {
            return true;
        }
        return requiredRoles.contains(RoleType.VIT)
                && vitStrategy.validateSelection(context, resolvePolicyGroup(context)) != null;
    }

    public WorkerEndpoint blockedEndpoint(CapacityKey key) {
        return key == null || key.endpoint() == null
                ? null
                : endpoints.getEndpoint(key.role(), key.endpoint());
    }

    private SelectionResult<RequestRoute, CapacityKey> selectRoute(
            RequestContext context,
            String policyGroup,
            RoleSelection reclaimed,
            PrefillSelectionStrategy.Assignment assignedPrefill) {
        Request request = context == null ? null : context.getRequest();
        SchedulingMetadata metadata = context == null ? null : context.getSchedulingMetadata();
        if (request == null || metadata == null) {
            if (reclaimed != null) reclaimed.rollback();
            return SelectionResult.rejected(Response.error(StrategyErrorType.INVALID_REQUEST));
        }
        if (assignedPrefill == null) {
            logPolicyGroup(context, policyGroup);
        }
        var selections = new ArrayList<RoleSelection>(4);
        boolean transferred = false;
        Throwable selectionFailure = null;
        try {
            String group = policyGroup;
            if (reclaimed != null) {
                selections.add(reclaimed);
                if (!reclaimed.endpoint().acceptsNewRequests()
                        || StringUtils.isNotBlank(policyGroup)
                                && !policyGroup.equals(reclaimed.group())) {
                    return SelectionResult.retry();
                }
                group = reclaimed.group();
            }
            if (assignedPrefill != null) {
                if (!assignedPrefill.endpoint().acceptsNewRequests()
                        || assignedPrefill.endpoint().getStatus().getGenerationId()
                                != assignedPrefill.endpointGenerationId()) {
                    return SelectionResult.retry(
                            Response.error(StrategyErrorType.forRole(assignedPrefill.role())));
                }
                group = assignedPrefill.group();
            }
            if (request.getSelectedVit() != null) {
                RoleSelection vit =
                        !requiredRoles.contains(RoleType.VIT)
                                ? null
                                : vitStrategy.selectForRoute(context, group);
                if (vit == null) {
                    return SelectionResult.rejected(
                            Response.error(StrategyErrorType.VIT_ROUTE_STALE));
                }
                selections.add(vit);
                group = vit.group();
            }
            var roles = resolveRoles(context);
            if (roles == null) {
                return SelectionResult.rejected(Response.error(StrategyErrorType.INVALID_REQUEST));
            }
            if (assignedPrefill != null) {
                if (isClosed(context)) return SelectionResult.closed();
                context.telemetry()
                        .beginAssignedPrefillAttempt(assignedPrefill.role(), assignedPrefill);
                var prefillResult = prefillStrategy.registerAssigned(context, assignedPrefill);
                if (prefillResult.status() != SelectionResult.Status.SUCCESS) {
                    return roleFailure(selections, prefillResult);
                }
                addSelectionOrRollback(selections, prefillResult.value());
            }
            for (RoleType role : roles) {
                if (isClosed(context)) return SelectionResult.closed();
                if (reclaimed != null && role == reclaimed.role()) continue;
                if (assignedPrefill != null && role == assignedPrefill.role()) continue;
                if (role == RoleType.VIT && request.getSelectedVit() != null) continue;
                context.telemetry().beginRoutingAttempt(role);
                var result = selectRole(context, role, group);
                if (result.status() != SelectionResult.Status.SUCCESS) {
                    Logger.debug(
                            "Failed to select {} worker for request {}",
                            role.getCode(),
                            context.getRequestId());
                    if (assignedPrefill != null
                            && role == RoleType.DECODE
                            && result.status() == SelectionResult.Status.BLOCKED
                            && group != null
                            && assignedPrefill.policyGroup() == null
                            && request.getSelectedVit() == null
                            && decodeStrategy.hasOtherAvailableGroup(context, group)) {
                        return SelectionResult.retry();
                    }
                    return roleFailure(selections, result);
                }
                RoleSelection selection = result.value();
                addSelectionOrRollback(selections, selection);
                if (assignedPrefill == null && StringUtils.isBlank(policyGroup)) {
                    group = selection.group();
                }
            }
            if (isClosed(context)) return SelectionResult.closed();
            var result =
                    SelectionResult.<RequestRoute, CapacityKey>success(
                            new RequestRoute(
                                    context.getRequestId(),
                                    context.getConfig().getRequestLifecycle(),
                                    selections));
            transferred = true;
            return result;
        } catch (RuntimeException | Error failure) {
            selectionFailure = failure;
            throw failure;
        } finally {
            if (!transferred) {
                var rollbackFailure = Failures.run(null, () -> rollback(selections));
                if (selectionFailure != null) Failures.append(selectionFailure, rollbackFailure);
                else Failures.rethrow(rollbackFailure, "selection registration rollback failed");
            }
        }
    }

    private static void logPolicyGroup(RequestContext context, String policyGroup) {
        if (StringUtils.isNotBlank(policyGroup)) {
            Logger.info(
                    "Group routing policy selected group, requestId: {}, policy: {}, group: {}",
                    context.getRequestId(),
                    "trafficPolicy",
                    policyGroup);
        }
    }

    private List<RoleType> resolveRoles(RequestContext context) {
        var requested = context.getRequestedRoles();
        if ((!requested.isEmpty() && !requiredRoles.containsAll(requested))
                || context.getPhase() == RequestPhase.ENCODER
                        && !requiredRoles.contains(RoleType.ENCODER)) {
            return null;
        }
        return requested.isEmpty()
                ? (context.getPhase() == RequestPhase.ENCODER
                        ? List.of(RoleType.ENCODER)
                        : requiredRoles)
                : requiredRoles.stream().filter(requested::contains).toList();
    }

    private static boolean isClosed(RequestContext context) {
        return context.isResponseDone() || context.isCancelled();
    }

    private static SelectionResult<RequestRoute, CapacityKey> roleFailure(
            List<RoleSelection> selections, SelectionResult<RoleSelection, CapacityKey> failed) {
        var unavailable = RequestRoute.firstUnavailableEndpoint(selections);
        return unavailable == null
                ? failed.asFailure()
                : SelectionResult.retry(
                        Response.error(
                                StrategyErrorType.forRole(unavailable.getStatus().getRole())));
    }

    private static void addSelectionOrRollback(
            List<RoleSelection> selections, RoleSelection selection) {
        try {
            selections.add(selection);
        } catch (RuntimeException | Error failure) {
            Failures.append(failure, Failures.run(null, selection::rollback));
            throw failure;
        }
    }

    private SelectionResult<RoleSelection, CapacityKey> selectRole(
            RequestContext context, RoleType role, String group) {
        return switch (role) {
            case PREFILL -> prefillStrategy.selectAndRegister(context, group);
            case PDFUSION -> prefillStrategy.selectAndRegisterFusion(context, group);
            case DECODE -> decodeStrategy.selectAndRegister(context, group);
            case ENCODER -> encoderStrategy.selectAndRegister(context, group);
            case VIT -> vitStrategy.selectAndRegister(context, group);
            default ->
                    throw new IllegalArgumentException(
                            "Endpoint selection is not supported for " + role);
        };
    }

    private static void rollback(List<RoleSelection> selections) {
        Throwable failure = null;
        for (var role : selections) failure = Failures.run(failure, role::rollback);
        Failures.rethrow(failure, "selection registration rollback failed");
    }
}
