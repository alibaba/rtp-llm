package org.flexlb.cache.match.localglobal;

import org.flexlb.cache.core.ShardedRecentCacheKeyWindow;
import org.flexlb.cache.service.CacheAwareService;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.route.RoleType;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

class LocalGlobalCacheManagerTest {

    private static ShardedRecentCacheKeyWindow window() {
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(new FlexlbConfig());
        return new ShardedRecentCacheKeyWindow(configService);
    }

    @Test
    void combinesLocalMatchesWithTheoreticalPrefixWhenRemoteKvsEnabled() {
        List<Long> keys = List.of(1L, 2L, 3L, 4L);
        List<String> candidates = List.of("10.0.0.1:8080", "10.0.0.2:8080");

        CacheAwareService cacheAwareService = mock(CacheAwareService.class);
        when(cacheAwareService.findMatchingEngines(keys, RoleType.PREFILL, candidates))
                .thenReturn(Map.of("10.0.0.1:8080", 1));

        ShardedRecentCacheKeyWindow window = window();
        window.recordForLeader(1L, List.of(1L, 2L, 3L, 99L));

        LocalGlobalCacheManager manager = new LocalGlobalCacheManager(cacheAwareService, window);

        assertEquals(
                Map.of(
                        "10.0.0.1:8080", new HostCacheMatch(1L, 3L),
                        "10.0.0.2:8080", new HostCacheMatch(0L, 3L)),
                manager.findMatchingEngines(keys, RoleType.PREFILL, candidates, true, 1L));

        // Disabling remote KVS keeps only local matches.
        assertEquals(
                Map.of("10.0.0.1:8080", new HostCacheMatch(1L, 1L)),
                manager.findMatchingEngines(keys, RoleType.PREFILL, candidates, false, 1L));

        // New leader epoch starts cold.
        assertEquals(
                Map.of("10.0.0.1:8080", new HostCacheMatch(1L, 1L)),
                manager.findMatchingEngines(keys, RoleType.PREFILL, candidates, true, 2L));
    }
}
