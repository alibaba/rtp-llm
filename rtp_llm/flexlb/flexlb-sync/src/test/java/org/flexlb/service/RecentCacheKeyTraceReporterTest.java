package org.flexlb.service;

import org.flexlb.cache.core.RecentCacheKeyWindow;
import org.flexlb.cache.core.ShardedRecentCacheKeyWindow;
import org.flexlb.cache.monitor.CacheHitTheoryStats;
import org.flexlb.cache.monitor.CacheMetricsReporter;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.LocalGlobalCacheMatchingConfig;
import org.flexlb.consistency.MasterElectService;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.loadbalance.Request;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.InOrder;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.lang.reflect.Field;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.Mockito.inOrder;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class RecentCacheKeyTraceReporterTest {

    @Mock
    private CacheMetricsReporter cacheMetricsReporter;

    @Test
    void should_share_cluster_history_across_requests_and_reset_after_leader_change() throws Exception {
        RecentCacheKeyTraceReporter reporter = new RecentCacheKeyTraceReporter();
        inject(reporter, "shardedRecentCacheKeyWindow", smallWindow());
        inject(reporter, "cacheMetricsReporter", cacheMetricsReporter);
        MasterElectService election = mock(MasterElectService.class);
        inject(reporter, "masterElectService", election);
        when(election.isNeedConsistency()).thenReturn(true);
        when(election.isMaster()).thenReturn(true);
        when(election.getLeadershipEpoch()).thenReturn(1L);
        reporter.report(context(new FlexlbConfig(), List.of(1L, 2L), 1024L, 512L));
        reporter.report(context(new FlexlbConfig(), List.of(1L, 2L), 1024L, 512L));
        when(election.getLeadershipEpoch()).thenReturn(2L);
        reporter.report(context(new FlexlbConfig(), List.of(1L, 2L), 1024L, 512L));
        InOrder order = inOrder(cacheMetricsReporter);
        order.verify(cacheMetricsReporter).reportClusterRecentCacheKeyHitMetrics(
                org.mockito.ArgumentMatchers.any(RecentCacheKeyWindow.Snapshot.class),
                org.mockito.ArgumentMatchers.eq(0L), org.mockito.ArgumentMatchers.eq(1024L));
        order.verify(cacheMetricsReporter).reportClusterRecentCacheKeyHitMetrics(
                org.mockito.ArgumentMatchers.any(RecentCacheKeyWindow.Snapshot.class),
                org.mockito.ArgumentMatchers.eq(1024L), org.mockito.ArgumentMatchers.eq(1024L));
        order.verify(cacheMetricsReporter).reportClusterRecentCacheKeyHitMetrics(
                org.mockito.ArgumentMatchers.any(RecentCacheKeyWindow.Snapshot.class),
                org.mockito.ArgumentMatchers.eq(0L), org.mockito.ArgumentMatchers.eq(1024L));
    }

    @Test
    void should_not_label_follower_or_standalone_history_as_cluster_history() throws Exception {
        RecentCacheKeyTraceReporter reporter = new RecentCacheKeyTraceReporter();
        inject(reporter, "shardedRecentCacheKeyWindow", smallWindow());
        inject(reporter, "cacheMetricsReporter", cacheMetricsReporter);
        MasterElectService election = mock(MasterElectService.class);
        inject(reporter, "masterElectService", election);
        reporter.report(context(new FlexlbConfig(), List.of(1L)));
        when(election.isNeedConsistency()).thenReturn(true);
        when(election.isMaster()).thenReturn(false);
        reporter.report(context(new FlexlbConfig(), List.of(1L)));
        verify(cacheMetricsReporter, never()).reportClusterRecentCacheKeyHitMetrics(
                org.mockito.ArgumentMatchers.any(RecentCacheKeyWindow.Snapshot.class),
                org.mockito.ArgumentMatchers.anyLong(), org.mockito.ArgumentMatchers.anyLong());
    }

    @Test
    void should_suppress_cluster_publication_when_leadership_changes_during_record() throws Exception {
        RecentCacheKeyTraceReporter reporter = new RecentCacheKeyTraceReporter();
        inject(reporter, "shardedRecentCacheKeyWindow", smallWindow());
        inject(reporter, "cacheMetricsReporter", cacheMetricsReporter);
        MasterElectService election = mock(MasterElectService.class);
        inject(reporter, "masterElectService", election);
        when(election.isNeedConsistency()).thenReturn(true);
        when(election.isMaster()).thenReturn(true, false);
        reporter.report(context(new FlexlbConfig(), List.of(1L)));
        verify(cacheMetricsReporter, never()).reportClusterRecentCacheKeyHitMetrics(
                org.mockito.ArgumentMatchers.any(RecentCacheKeyWindow.Snapshot.class),
                org.mockito.ArgumentMatchers.anyLong(), org.mockito.ArgumentMatchers.anyLong());
    }

    @Test
    void should_drop_history_when_recording_is_disabled() throws Exception {
        RecentCacheKeyTraceReporter reporter = new RecentCacheKeyTraceReporter();
        inject(reporter, "shardedRecentCacheKeyWindow", smallWindow());
        inject(reporter, "cacheMetricsReporter", cacheMetricsReporter);
        reporter.report(context(new FlexlbConfig(), List.of(1L)));
        FlexlbConfig disabled = new FlexlbConfig();
        disabled.getObservability().getCacheHit().getRecentKeyWindow().setWriteEnabled(false);
        reporter.report(contextWithConfig(disabled));
        reporter.report(context(new FlexlbConfig(), List.of(1L)));
        verify(cacheMetricsReporter, org.mockito.Mockito.times(2)).reportRecentCacheKeyHitMetrics(
                60_000L, 0L, 1024L);
    }

    @Test
    void should_report_request_hits_against_prior_pool() throws Exception {
        RecentCacheKeyTraceReporter reporter = new RecentCacheKeyTraceReporter();
        inject(reporter, "shardedRecentCacheKeyWindow", smallWindow());
        inject(reporter, "cacheMetricsReporter", cacheMetricsReporter);

        BalanceContext firstContext = mock(BalanceContext.class);
        Request firstRequest = mock(Request.class);
        when(firstContext.getRequestId()).thenReturn("1");
        when(firstContext.getRequest()).thenReturn(firstRequest);
        when(firstRequest.getBlockCacheKeys()).thenReturn(List.of(1L, 2L, 3L));
        when(firstRequest.getSeqLen()).thenReturn(300L);
        when(firstRequest.getCacheKeyBlockSize()).thenReturn(100L);

        BalanceContext secondContext = mock(BalanceContext.class);
        Request secondRequest = mock(Request.class);
        when(secondContext.getRequestId()).thenReturn("2");
        when(secondContext.getRequest()).thenReturn(secondRequest);
        when(secondRequest.getBlockCacheKeys()).thenReturn(List.of(2L, 3L, 4L));
        when(secondRequest.getSeqLen()).thenReturn(300L);
        when(secondRequest.getCacheKeyBlockSize()).thenReturn(100L);

        reporter.report(firstContext);
        reporter.report(secondContext);

        InOrder inOrder = inOrder(cacheMetricsReporter);
        inOrder.verify(cacheMetricsReporter).reportRecentCacheKeyHitMetrics(
                60_000L, 0L, 300L);
        inOrder.verify(cacheMetricsReporter).reportRecentCacheKeyHitMetrics(
                60_000L, 200L, 300L);
    }

    @Test
    void should_skip_window_write_and_metric_when_window_switch_is_off() throws Exception {
        RecentCacheKeyTraceReporter reporter = new RecentCacheKeyTraceReporter();
        inject(reporter, "shardedRecentCacheKeyWindow", smallWindow());
        inject(reporter, "cacheMetricsReporter", cacheMetricsReporter);

        FlexlbConfig disabledConfig = new FlexlbConfig();
        disabledConfig.getObservability().getCacheHit().getRecentKeyWindow()
                .setWriteEnabled(false);
        BalanceContext skippedContext = contextWithConfig(disabledConfig);
        reporter.report(skippedContext);

        FlexlbConfig enabledConfig = new FlexlbConfig();
        BalanceContext nextContext = context(enabledConfig, List.of(1L, 2L));
        reporter.report(nextContext);

        verify(cacheMetricsReporter).reportRecentCacheKeyHitMetrics(
                60_000L, 0L, 1024L);
    }

    @Test
    void should_write_window_but_skip_metric_when_metric_switch_is_off() throws Exception {
        RecentCacheKeyTraceReporter reporter = new RecentCacheKeyTraceReporter();
        inject(reporter, "shardedRecentCacheKeyWindow", smallWindow());
        inject(reporter, "cacheMetricsReporter", cacheMetricsReporter);

        FlexlbConfig metricOffConfig = new FlexlbConfig();
        metricOffConfig.getObservability().getCacheHit().setMetricsEnabled(false);
        BalanceContext firstContext = context(metricOffConfig, List.of(1L, 2L));
        reporter.report(firstContext);
        verify(cacheMetricsReporter, never()).reportRecentCacheKeyHitMetrics(
                org.mockito.Mockito.anyLong(),
                org.mockito.Mockito.anyLong(),
                org.mockito.Mockito.anyLong());

        FlexlbConfig enabledConfig = new FlexlbConfig();
        BalanceContext secondContext = context(enabledConfig, List.of(2L, 3L));
        reporter.report(secondContext);

        verify(cacheMetricsReporter).reportRecentCacheKeyHitMetrics(
                60_000L, 256L, 1024L);
    }

    @Test
    void should_record_zero_theory_hit_for_empty_cache_key_request() throws Exception {
        RecentCacheKeyTraceReporter reporter = new RecentCacheKeyTraceReporter();
        inject(reporter, "shardedRecentCacheKeyWindow", smallWindow());
        inject(reporter, "cacheMetricsReporter", cacheMetricsReporter);

        FlexlbConfig config = new FlexlbConfig();
        reporter.report(context(config, List.of(), 128L, 64L));
        reporter.report(context(config, List.of(1L), 128L, 64L));

        verify(cacheMetricsReporter, org.mockito.Mockito.times(2)).reportRecentCacheKeyHitMetrics(
                60_000L, 0L, 128L);
        verify(cacheMetricsReporter, org.mockito.Mockito.times(2)).reportTheoryCacheHitMetrics(
                org.mockito.Mockito.any(CacheHitTheoryStats.Snapshot.class));
    }

    @Test
    void should_report_theory_hit_tokens_over_input_tokens() throws Exception {
        RecentCacheKeyTraceReporter reporter = new RecentCacheKeyTraceReporter();
        inject(reporter, "shardedRecentCacheKeyWindow", smallWindow());
        inject(reporter, "cacheMetricsReporter", cacheMetricsReporter);

        FlexlbConfig config = new FlexlbConfig();
        reporter.report(context(config, List.of(1L, 2L, 3L), 1024L, 256L));
        reporter.report(context(config, List.of(2L, 3L, 4L), 1024L, 256L));

        org.mockito.ArgumentCaptor<CacheHitTheoryStats.Snapshot> captor =
                org.mockito.ArgumentCaptor.forClass(CacheHitTheoryStats.Snapshot.class);
        verify(cacheMetricsReporter, org.mockito.Mockito.times(2)).reportTheoryCacheHitMetrics(captor.capture());
        CacheHitTheoryStats.Snapshot second = captor.getAllValues().get(1);
        assertEquals(512L, second.getRequestHitCount());
        assertEquals(1024L, second.getRequestTotalCount());
        assertEquals(512L, second.getAllHitCount());
        assertEquals(2048L, second.getAllTotalCount());
    }

    @Test
    void should_report_recent_hit_tokens_with_page_rr_cache_key_block_size() throws Exception {
        RecentCacheKeyTraceReporter reporter = new RecentCacheKeyTraceReporter();
        inject(reporter, "shardedRecentCacheKeyWindow", smallWindow());
        inject(reporter, "cacheMetricsReporter", cacheMetricsReporter);

        FlexlbConfig config = new FlexlbConfig();
        reporter.report(context(config, List.of(13L, 17L), 2048L, 1024L));
        reporter.report(context(config, List.of(17L, 21L), 2048L, 1024L));

        InOrder inOrder = inOrder(cacheMetricsReporter);
        inOrder.verify(cacheMetricsReporter).reportRecentCacheKeyHitMetrics(
                60_000L, 0L, 2048L);
        inOrder.verify(cacheMetricsReporter).reportRecentCacheKeyHitMetrics(
                60_000L, 1024L, 2048L);
    }

    @Test
    void should_retain_window_for_local_global_routing_even_when_observability_write_is_off() throws Exception {
        RecentCacheKeyTraceReporter reporter = new RecentCacheKeyTraceReporter();
        ShardedRecentCacheKeyWindow window = smallWindow();
        inject(reporter, "shardedRecentCacheKeyWindow", window);
        inject(reporter, "cacheMetricsReporter", cacheMetricsReporter);

        FlexlbConfig config = new FlexlbConfig();
        config.getObservability().getCacheHit().getRecentKeyWindow().setWriteEnabled(false);
        config.setCacheMatching(new LocalGlobalCacheMatchingConfig());

        BalanceContext balanceContext = new BalanceContext(config);
        Request request = new Request();
        request.setRequestId("routing-only");
        request.setBlockCacheKeys(List.of(10L, 20L, 30L));
        balanceContext.setRequest(request);

        reporter.report(balanceContext);
        assertEquals(2, window.prefixMatchBlocks(List.of(10L, 20L, 99L), null));
        verify(cacheMetricsReporter, never()).reportRecentCacheKeyHitMetrics(
                org.mockito.Mockito.anyLong(),
                org.mockito.Mockito.anyLong(),
                org.mockito.Mockito.anyLong());
    }

    private static void inject(Object target, String fieldName, Object value) throws Exception {
        Field field = RecentCacheKeyTraceReporter.class.getDeclaredField(fieldName);
        field.setAccessible(true);
        field.set(target, value);
    }

    private static ShardedRecentCacheKeyWindow smallWindow() {
        FlexlbConfig config = new FlexlbConfig();
        config.getObservability().getCacheHit().getRecentKeyWindow()
                .setDurationMs(60_000L);
        config.getObservability().getCacheHit().getRecentKeyWindow()
                .setMaxKeyOccurrences(3_200L);
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        return new ShardedRecentCacheKeyWindow(configService);
    }

    private static BalanceContext contextWithConfig(FlexlbConfig config) {
        BalanceContext balanceContext = mock(BalanceContext.class);
        when(balanceContext.getConfig()).thenReturn(config);
        return balanceContext;
    }

    private static BalanceContext context(FlexlbConfig config, List<Long> cacheKeys) {
        return context(config, cacheKeys, 1024L, 256L);
    }

    private static BalanceContext context(FlexlbConfig config, List<Long> cacheKeys, long seqLen, long cacheKeyBlockSize) {
        BalanceContext balanceContext = mock(BalanceContext.class);
        Request request = mock(Request.class);
        when(balanceContext.getConfig()).thenReturn(config);
        when(balanceContext.getRequest()).thenReturn(request);
        when(request.getBlockCacheKeys()).thenReturn(cacheKeys);
        when(request.getSeqLen()).thenReturn(seqLen);
        when(request.getCacheKeyBlockSize()).thenReturn(cacheKeyBlockSize);
        return balanceContext;
    }
}
