package org.flexlb.balance.strategy;

import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.cache.match.localstandby.LocalStandbyCacheManager;
import org.flexlb.cache.monitor.CacheMetricsReporter;
import org.flexlb.config.CacheMatchConfiguration;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.route.RoleType;
import org.flexlb.engine.grpc.client.KvcmGrpcClient;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Component
final class KvcmRoutingCache {
    private final CacheMatchConfiguration config;
    private final KvcmGrpcClient client;
    private final LocalStandbyCacheManager standby;
    private final CacheMetricsReporter metrics;

    KvcmRoutingCache(CacheMatchConfiguration config, KvcmGrpcClient client, LocalStandbyCacheManager standby,
                     CacheMetricsReporter metrics) {
        this.config = config;
        this.client = client;
        this.standby = standby;
        this.metrics = metrics;
    }

    boolean enabled() {
        return config.isKvcmEnabled();
    }

    private boolean usePrimary() {
        return !config.isAutoSwitchEnabled() || client.healthSnapshot().isHealthy();
    }

    // Preferred source for the next query. A single failed RPC can still use standby.
    @Scheduled(fixedDelay = 5000)
    public void reportActiveSource() {
        var active = switch (config.getConfiguredMode()) {
            case LOCAL_SYNC -> PrefillCacheMatches.Source.LOCAL_SYNC;
            case LOCAL_GLOBAL_CACHE -> PrefillCacheMatches.Source.LOCAL_GLOBAL_CACHE;
            case KVCM -> usePrimary() ? PrefillCacheMatches.Source.KVCM : PrefillCacheMatches.Source.LOCAL_STANDBY;
        };
        for (var source : PrefillCacheMatches.Source.values()) {
            if (source != PrefillCacheMatches.Source.NONE) {
                metrics.reportActiveCacheSource(source.name(), source == active);
            }
        }
    }

    PrefillCacheMatches match(BalanceContext context, RoleType role, String group,
                              List<EndpointRegistry.PrefillRoutingEntry> candidates) {
        var keys = context.getRequest().getBlockCacheKeys();
        if (keys == null || keys.isEmpty() || candidates.isEmpty()) {
            return PrefillCacheMatches.NONE;
        }
        Map<String, HostCacheMatch> matches = null;
        boolean primary = usePrimary();
        long blockSize = context.getRequest().getCacheKeyBlockSize();
        if (blockSize <= 0) {
            for (var candidate : candidates) {
                long observed = candidate.endpoint().getStatus().getBlockSize();
                if (observed <= 0) { continue; }
                if (blockSize > 0 && blockSize != observed) { return PrefillCacheMatches.NONE; }
                blockSize = observed;
            }
        }
        if (blockSize <= 0) { return PrefillCacheMatches.NONE; }
        if (primary) {
            try {
                matches = client.findMatchingEngines(context.getRequestId(), keys, blockSize, role, group);
            } catch (RuntimeException error) {
                // The client has exhausted this request's budget and reported the failed query.
            }
        }
        if (matches == null) {
            metrics.reportStandbyFallback(primary ? "kvcm_query_failure" : "active_source");
            primary = false;
            matches = HostCacheMatch.fromLocalMatches(standby.findMatchingEngines(keys, role, group));
        }
        double discount = remoteDiscount(context);
        Map<String, HostCacheMatch> result = new HashMap<>();
        for (var candidate : candidates) {
            var worker = candidate.endpoint().getStatus();
            if (worker.getBlockSize() > 0 && worker.getBlockSize() != blockSize) { continue; }
            HostCacheMatch hit = matches.get(worker.getLogicalIpPort());
            if (primary && hit == null && worker.topologySnapshot().multiEngineNum() == 1) {
                hit = matches.get(worker.getIpPort());
            }
            if (hit != null) {
                result.put(candidate.address(), hit);
            }
        }
        return new PrefillCacheMatches(primary ? PrefillCacheMatches.Source.KVCM : PrefillCacheMatches.Source.LOCAL_STANDBY,
                Map.of(), result, keys.size(), blockSize, discount);
    }

    static double remoteDiscount(BalanceContext context) {
        var affinity = context.getConfig().getRouter().getRoles().getPrefill().getCacheAffinity();
        return affinity == null ? 0.2 : affinity.getRemoteDiscount();
    }

    static double scoreMatch(HostCacheMatch hit, int keyCount, double discount) {
        long local = Math.min(keyCount, Math.max(0, hit.localMatchBlocks()));
        long global = Math.min(keyCount, Math.max(0, hit.globalMatchBlocks()));
        return local + Math.max(0, global - local) * discount;
    }
}
