package org.flexlb.balance.schedule;

import org.flexlb.balance.request.Response;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.util.Logger;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.springframework.stereotype.Component;

import java.util.Objects;
import java.util.concurrent.CompletableFuture;

/**
 * Routes local requests through ViT selection or request registration and scheduling, and records
 * successful cache feedback. Protocol conversion and transport delivery remain with the API.
 */
@Component
public class RequestRoutingService {
    private final RequestLifecycle lifecycle;
    private final RequestScheduler scheduler;
    private final RequestRepository requests;
    private final RequestRouteSelector selector;
    private final CacheAwareService cacheService;

    public RequestRoutingService(
            RequestLifecycle lifecycle,
            RequestScheduler scheduler,
            RequestRepository requests,
            RequestRouteSelector selector,
            CacheAwareService cacheService) {
        this.lifecycle = Objects.requireNonNull(lifecycle, "lifecycle");
        this.scheduler = Objects.requireNonNull(scheduler, "scheduler");
        this.requests = requests;
        this.selector = selector;
        this.cacheService = cacheService;
    }

    public CompletableFuture<Response> submit(RequestContext ctx, Runnable onRegistered) {
        var request = ctx.getRequest();
        CompletableFuture<Response> result;
        try {
            if (request.isVitRouteOnly()) {
                result = CompletableFuture.completedFuture(selector.routeVit(ctx));
                ctx.setFuture(result);
            } else if (request.getSelectedVit() != null
                    && requests.getRequestState(ctx.getRequestId(), ctx.getPhase()) == null
                    && !selector.selectedVitIsValid(ctx)) {
                result =
                        CompletableFuture.completedFuture(
                                Response.error(StrategyErrorType.VIT_ROUTE_STALE));
            } else {
                result = submitScheduled(ctx, onRegistered);
            }
        } catch (RuntimeException failure) {
            result =
                    CompletableFuture.completedFuture(
                            Response.buildErrorResponse(
                                    StrategyErrorType.DISPATCH_FAILED, failure.getMessage()));
        }
        return result.thenApply(
                response -> {
                    if (response.isSuccess()) {
                        try {
                            cacheService.updateFromRoutedRequest(
                                    request.getRequestId(),
                                    request.getBlockSize(),
                                    request.getBlockCacheKeys(),
                                    response.getServerStatus());
                        } catch (RuntimeException failure) {
                            Logger.warn("Routed cache metadata update failed", failure);
                        }
                    }
                    return response;
                });
    }

    public RequestState cancel(String id, CancelReason reason, RequestPhase phase) {
        return lifecycle.cancel(id, reason, phase);
    }

    public void cancel(RequestContext exact, CancelReason reason) {
        if (exact == null) return;
        var owner = requests.ownerOf(exact);
        if (owner != null) {
            owner.cancel(exact, reason);
        }
    }

    private CompletableFuture<Response> submitScheduled(RequestContext ctx, Runnable onRegistered) {
        var future = lifecycle.register(ctx, scheduler.schedulingTimeoutError(), onRegistered);
        if (!future.isDone() && ctx.isOpenForPlanning()) {
            try {
                scheduler.scheduleRequest(ctx);
            } catch (RuntimeException failure) {
                var response =
                        Response.buildErrorResponse(
                                StrategyErrorType.DISPATCH_FAILED, failure.getMessage());
                lifecycle.failBeforeCommit(ctx, response);
                return ctx.getFuture();
            }
        }
        return future;
    }
}
