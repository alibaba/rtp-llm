package org.flexlb.balance.strategy;

import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.endpoint.EndpointRegistry.PrefillRoutingEntry;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.cache.core.ShardedRecentCacheKeyWindow;
import org.flexlb.cache.match.localglobal.LocalGlobalCacheManager;
import org.flexlb.cache.service.CacheAwareService;
import org.flexlb.config.CacheMatchConfiguration;
import org.flexlb.config.ConfigService;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.LocalGlobalCacheMatchingConfig;
import org.flexlb.config.ModelMetaConfig;
import org.flexlb.config.RoutingConfig;
import org.flexlb.consistency.MasterElectService;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.dao.route.ServiceRoute;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.sync.status.WorkerDirectory;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class LocalGlobalRoutingCacheTest {

    private static ShardedRecentCacheKeyWindow window(FlexlbConfig config) {
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        return new ShardedRecentCacheKeyWindow(configService);
    }

    private static CacheMatchConfiguration matchConfig(FlexlbConfig config) {
        ModelMetaConfig meta = mock(ModelMetaConfig.class);
        when(meta.getServiceRoute()).thenReturn(new ServiceRoute());
        return new CacheMatchConfiguration(meta, config);
    }

    private static PrefillRoutingEntry candidate(String address) {
        return new PrefillRoutingEntry(address, mock(PrefillEndpoint.class));
    }

    private static BalanceContext request(FlexlbConfig config, List<Long> keys, long seqLen, long blockSize) {
        BalanceContext context = new BalanceContext(config);
        Request request = new Request();
        request.setRequestId("req-1");
        request.setSeqLen(seqLen);
        request.setCacheKeyBlockSize(blockSize);
        request.setBlockCacheKeys(keys);
        context.setRequest(request);
        context.setSchedulingMetadata(SchedulingMetadata.explicit(50, System.currentTimeMillis() + 60_000L));
        return context;
    }

    @Test
    void enabledMatchesOnlyLocalGlobalModeAndScoresWithRemoteDiscount() {
        assertFalse(new LocalGlobalRoutingCache(
                matchConfig(new FlexlbConfig()),
                mock(LocalGlobalCacheManager.class),
                null).enabled());

        FlexlbConfig config = new FlexlbConfig();
        LocalGlobalCacheMatchingConfig localGlobal = new LocalGlobalCacheMatchingConfig();
        config.setCacheMatching(localGlobal);
        RoutingConfig.CacheAffinityConfig affinity = new RoutingConfig.CacheAffinityConfig();
        affinity.setRemoteDiscount(0.5);
        config.getRouter().getRoles().getPrefill().setCacheAffinity(affinity);

        List<Long> keys = List.of(1L, 2L, 3L, 4L);
        CacheAwareService cacheAwareService = mock(CacheAwareService.class);
        when(cacheAwareService.findMatchingEngines(eq(keys), eq(RoleType.PREFILL), anyList()))
                .thenReturn(Map.of("10.0.0.1:8080", 1));

        ShardedRecentCacheKeyWindow window = window(config);
        MasterElectService election = mock(MasterElectService.class);
        when(election.isNeedConsistency()).thenReturn(true);
        when(election.isMaster()).thenReturn(true);
        when(election.getLeadershipEpoch()).thenReturn(1L);
        window.recordForLeader(1L, List.of(1L, 2L, 3L, 99L));

        LocalGlobalRoutingCache routingCache = new LocalGlobalRoutingCache(
                matchConfig(config),
                new LocalGlobalCacheManager(cacheAwareService, window),
                election);
        assertTrue(routingCache.enabled());

        BalanceContext context = request(config, keys, 1024L, 256L);
        List<PrefillRoutingEntry> candidates = List.of(
                candidate("10.0.0.1:8080"),
                candidate("10.0.0.2:8080"));
        assertEquals(
                Map.of("10.0.0.1:8080", 2.0, "10.0.0.2:8080", 1.5),
                routingCache.match(context, RoleType.PREFILL, candidates));

        localGlobal.setRemoteKvsEnabled(false);
        assertEquals(
                Map.of("10.0.0.1:8080", 1.0),
                routingCache.match(context, RoleType.PREFILL, candidates));
    }

    @Test
    void prefillStrategyUsesTheoreticalRemoteHitOnlyWhenRemoteKvsSwitchIsEnabled() {
        FlexlbConfig config = StrategyTestSupport.config();
        config.setDispatcher(DispatcherConfig.nonBatch());
        config.getRouter().getRoles().getPrefill().getExecutionTimeEstimator()
                .setExpression("sum(computeTokens)");
        LocalGlobalCacheMatchingConfig localGlobal = new LocalGlobalCacheMatchingConfig();
        config.setCacheMatching(localGlobal);

        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        EndpointRegistry registry = StrategyTestSupport.endpointRegistry(configService);
        try {
            WorkerStatus status = StrategyTestSupport.workerStatus(
                    RoleType.PREFILL, "g", "10.0.0.1", 8080, 8081, true, 1_000_000L, 1_000_000L);
            StrategyTestSupport.publishEndpoint(registry, RoleType.PREFILL, "10.0.0.1:8080", status);

            CacheAwareService cacheAwareService = mock(CacheAwareService.class);
            when(cacheAwareService.findMatchingEngines(any(), any(), any())).thenReturn(Map.of());
            EngineHealthReporter healthReporter = mock(EngineHealthReporter.class);

            ShardedRecentCacheKeyWindow window = window(config);
            window.record("prior", List.of(100L, 200L, 300L, 400L));

            CostBasedPrefillStrategy strategy = new CostBasedPrefillStrategy(
                    new WorkerDirectory(registry), cacheAwareService, healthReporter);
            strategy.setLocalGlobalCache(new LocalGlobalRoutingCache(
                    matchConfig(config),
                    new LocalGlobalCacheManager(cacheAwareService, window),
                    null));

            // Default remoteDiscount = 0.2 -> 4 * 0.2 = 0.8 blocks * 250 tokens/block = 200 tokens
            BalanceContext warmContext = request(config, List.of(100L, 200L, 300L, 400L), 1000L, 250L);
            var warmResult = strategy.select(warmContext, RoleType.PREFILL, "g");
            assertEquals(PlacementResult.Status.SUCCESS, warmResult.status());
            try (SelectedRole selected = warmResult.value()) {
                assertEquals(200L, selected.serverStatus().getDebugInfo().getHitCacheLen());
                assertEquals(800L, selected.prefillWorkMs());
            }
            verify(healthReporter).reportSelectedCacheSource(RoleType.PREFILL, "LOCAL_GLOBAL_CACHE");
            verify(healthReporter).reportRoutingSelectedCacheMatchMetrics(RoleType.PREFILL, 200L, 1000L);

            localGlobal.setRemoteKvsEnabled(false);
            BalanceContext localOnlyContext = request(config, List.of(100L, 200L, 300L, 400L), 1000L, 250L);
            var localOnlyResult = strategy.select(localOnlyContext, RoleType.PREFILL, "g");
            assertEquals(PlacementResult.Status.SUCCESS, localOnlyResult.status());
            try (SelectedRole selected = localOnlyResult.value()) {
                assertEquals(0L, selected.serverStatus().getDebugInfo().getHitCacheLen());
                assertEquals(1000L, selected.prefillWorkMs());
            }
        } finally {
            registry.close();
        }
    }
}
