package org.flexlb.cache.match.localglobal;

import org.flexlb.cache.core.ShardedRecentCacheKeyWindow;
import org.flexlb.cache.service.CacheAwareService;
import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.route.RoleType;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Combines local worker prefix matches from {@link CacheAwareService} with theoretical
 * remote prefix matches from {@link ShardedRecentCacheKeyWindow}.
 */
@Component
public class LocalGlobalCacheManager {

    private final CacheAwareService cacheAwareService;
    private final ShardedRecentCacheKeyWindow recentCacheKeyWindow;

    @Autowired
    public LocalGlobalCacheManager(
            CacheAwareService cacheAwareService,
            @Autowired(required = false) ShardedRecentCacheKeyWindow recentCacheKeyWindow) {
        this.cacheAwareService = cacheAwareService;
        this.recentCacheKeyWindow = recentCacheKeyWindow;
    }

    public Map<String, HostCacheMatch> findMatchingEngines(
            List<Long> blockCacheKeys,
            RoleType roleType,
            List<String> candidateEngineIpPorts,
            boolean remoteKvsEnabled,
            Long leaderEpoch) {
        if (blockCacheKeys == null || blockCacheKeys.isEmpty()
                || candidateEngineIpPorts == null || candidateEngineIpPorts.isEmpty()) {
            return Collections.emptyMap();
        }
        Map<String, Integer> localMatches = cacheAwareService == null
                ? Collections.emptyMap()
                : cacheAwareService.findMatchingEngines(blockCacheKeys, roleType, candidateEngineIpPorts);
        int remoteBlocks = remoteKvsEnabled && recentCacheKeyWindow != null
                ? recentCacheKeyWindow.prefixMatchBlocks(blockCacheKeys, leaderEpoch)
                : 0;
        if (remoteBlocks <= 0 && (localMatches == null || localMatches.isEmpty())) {
            return Collections.emptyMap();
        }
        Map<String, HostCacheMatch> matches = new HashMap<>(candidateEngineIpPorts.size());
        for (String address : candidateEngineIpPorts) {
            Integer localMatch = localMatches == null ? null : localMatches.get(address);
            long local = localMatch == null ? 0L : Math.max(0L, localMatch.longValue());
            long global = Math.max(local, remoteBlocks);
            if (global > 0L) {
                matches.put(address, new HostCacheMatch(local, global));
            }
        }
        return matches;
    }
}
