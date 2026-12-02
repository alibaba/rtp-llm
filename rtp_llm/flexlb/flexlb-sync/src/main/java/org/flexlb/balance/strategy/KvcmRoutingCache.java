package org.flexlb.balance.strategy;

import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.cache.match.localstandby.LocalStandbyCacheManager;
import org.flexlb.config.CacheMatchConfiguration;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.route.RoleType;
import org.flexlb.engine.grpc.client.KvcmGrpcClient;
import org.springframework.stereotype.Component;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Component
final class KvcmRoutingCache {
    private final CacheMatchConfiguration config;
    private final KvcmGrpcClient client;
    private final LocalStandbyCacheManager standby;

    KvcmRoutingCache(CacheMatchConfiguration config, KvcmGrpcClient client, LocalStandbyCacheManager standby) {
        this.config = config;
        this.client = client;
        this.standby = standby;
    }

    boolean enabled() {
        return config.isKvcmEnabled();
    }

    Map<String, Double> match(BalanceContext context, RoleType role, String group,
                              List<EndpointRegistry.PrefillRoutingEntry> candidates) {
        var keys = context.getRequest().getBlockCacheKeys();
        if (keys == null || keys.isEmpty() || candidates.isEmpty()) {
            return Map.of();
        }
        Map<String, HostCacheMatch> matches = null;
        boolean primary = !config.isAutoSwitchEnabled() || client.healthSnapshot().isHealthy();
        long blockSize = context.getRequest().getCacheKeyBlockSize();
        if (blockSize <= 0) {
            for (var candidate : candidates) {
                long observed = candidate.endpoint().getStatus().getBlockSize();
                if (observed <= 0) { continue; }
                if (blockSize > 0 && blockSize != observed) { return Map.of(); }
                blockSize = observed;
            }
        }
        if (blockSize <= 0) { return Map.of(); }
        if (primary) {
            try {
                matches = client.findMatchingEngines(context.getRequestId(), keys, blockSize, role, group);
            } catch (RuntimeException error) {
                // The client has exhausted this request's budget and reported the failed query.
            }
        }
        if (matches == null) {
            primary = false;
            matches = HostCacheMatch.fromLocalMatches(standby.findMatchingEngines(keys, role, group));
        }
        double discount = remoteDiscount(context);
        Map<String, Double> result = new HashMap<>();
        for (var candidate : candidates) {
            var worker = candidate.endpoint().getStatus();
            if (worker.getBlockSize() > 0 && worker.getBlockSize() != blockSize) { continue; }
            HostCacheMatch hit = matches.get(worker.getLogicalIpPort());
            if (primary && hit == null && worker.topologySnapshot().multiEngineNum() == 1) {
                hit = matches.get(worker.getIpPort());
            }
            if (hit != null) {
                result.put(candidate.address(), scoreMatch(hit, keys.size(), discount));
            }
        }
        return result;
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
