package org.flexlb.balance.strategy;

import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.cache.match.localglobal.LocalGlobalCacheManager;
import org.flexlb.config.CacheMatchConfiguration;
import org.flexlb.config.CacheMatchMode;
import org.flexlb.config.LocalGlobalCacheMatchingConfig;
import org.flexlb.consistency.MasterElectService;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.route.RoleType;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

import java.util.AbstractList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Component
final class LocalGlobalRoutingCache {
    private final CacheMatchConfiguration config;
    private final LocalGlobalCacheManager cacheManager;
    private final MasterElectService masterElectService;

    @Autowired
    LocalGlobalRoutingCache(
            CacheMatchConfiguration config,
            LocalGlobalCacheManager cacheManager,
            @Autowired(required = false) MasterElectService masterElectService) {
        this.config = config;
        this.cacheManager = cacheManager;
        this.masterElectService = masterElectService;
    }

    boolean enabled() {
        return config.getConfiguredMode() == CacheMatchMode.LOCAL_GLOBAL_CACHE;
    }

    Map<String, Double> match(
            BalanceContext context,
            RoleType role,
            List<EndpointRegistry.PrefillRoutingEntry> candidates) {
        var keys = context.getRequest().getBlockCacheKeys();
        if (keys == null || keys.isEmpty() || candidates.isEmpty()) {
            return Map.of();
        }
        boolean remoteEnabled = context.getConfig() != null
                && context.getConfig().getCacheMatching() instanceof LocalGlobalCacheMatchingConfig localConfig
                ? localConfig.isRemoteKvsEnabled()
                : config.isRemoteKvsEnabled();
        boolean clusterOwner = masterElectService != null
                && masterElectService.isNeedConsistency()
                && masterElectService.isMaster();
        Long leaderEpoch = clusterOwner ? masterElectService.getLeadershipEpoch() : null;
        List<String> addresses = new AbstractList<>() {
            @Override
            public String get(int index) {
                return candidates.get(index).address();
            }

            @Override
            public int size() {
                return candidates.size();
            }
        };
        Map<String, HostCacheMatch> matches =
                cacheManager.findMatchingEngines(keys, role, addresses, remoteEnabled, leaderEpoch);
        if (matches == null || matches.isEmpty()) {
            return Map.of();
        }
        double discount = KvcmRoutingCache.remoteDiscount(context);
        Map<String, Double> result = new HashMap<>(matches.size());
        for (var candidate : candidates) {
            HostCacheMatch hit = matches.get(candidate.address());
            if (hit != null) {
                result.put(candidate.address(), KvcmRoutingCache.scoreMatch(hit, keys.size(), discount));
            }
        }
        return result;
    }
}
