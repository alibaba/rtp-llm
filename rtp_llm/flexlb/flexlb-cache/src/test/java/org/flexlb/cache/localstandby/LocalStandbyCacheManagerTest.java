package org.flexlb.cache.localstandby;

import ch.qos.logback.classic.spi.ILoggingEvent;
import ch.qos.logback.core.read.ListAppender;
import org.flexlb.cache.metrics.CacheMetricsReporter;
import org.flexlb.config.cache.CacheMatchConfiguration;
import org.flexlb.config.cache.KvcmConfig;
import org.flexlb.config.cache.LocalStandbyConfig;
import org.flexlb.config.service.GroupRoleEndPoint;
import org.flexlb.config.service.ModelMetaConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.config.service.ServiceRoute;
import org.flexlb.config.service.WorkerDiscoveryEndpoint;
import org.flexlb.worker.cache.CacheStatus;
import org.flexlb.worker.endpoint.WorkerStatusProvider;
import org.flexlb.worker.status.WorkerStatus;
import org.junit.jupiter.api.Test;
import org.slf4j.LoggerFactory;

import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

import static org.flexlb.cache.CacheMatchTestConfigurations.kvcm;
import static org.flexlb.cache.WorkerStatusTestSupport.workerStatus;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Checks standby cache metadata storage and worker-scoped updates.
 */
class LocalStandbyCacheManagerTest {

    @Test
    void capacityWarningsAreRateLimitedAcrossConcurrentRequests() {
        CacheMetricsReporter reporter = mock(CacheMetricsReporter.class);
        LocalStandbyCacheManager manager =
                new LocalStandbyCacheManager(
                        configuration(300_000, 1, 10.0),
                        mock(WorkerStatusProvider.class),
                        reporter);
        manager.addRoutedRequestBlocks("worker", List.of(1L));
        var logger =
                (ch.qos.logback.classic.Logger)
                        LoggerFactory.getLogger(LocalStandbyCacheManager.class);
        ListAppender<ILoggingEvent> appender = new ListAppender<>();
        appender.start();
        logger.addAppender(appender);
        try {
            IntStream.range(0, 32)
                    .parallel()
                    .forEach(
                            index ->
                                    manager.addRoutedRequestBlocks(
                                            "worker-" + index, List.of(100L + index)));

            assertEquals(
                    1,
                    appender.list.stream()
                            .filter(
                                    event ->
                                            event.getFormattedMessage()
                                                    .contains("reached its capacity limit"))
                            .count());
            verify(reporter, times(32)).reportLocalStandbyCapacityRejected();
        } finally {
            logger.detachAppender(appender);
            appender.stop();
            manager.shutdown();
        }
    }

    @Test
    void matchesOnlyContiguousPrefixForEachWorker() {
        WorkerStatusProvider workerStatusProvider = mock(WorkerStatusProvider.class);
        WorkerStatus worker1 = worker("10.0.0.1", 8080);
        WorkerStatus worker2 = worker("10.0.0.2", 8080);
        when(workerStatusProvider.getWorkerStatuses(RoleType.PREFILL, "default"))
                .thenReturn(List.of(worker1, worker2));
        LocalStandbyCacheManager manager =
                new LocalStandbyCacheManager(
                        configuration(300_000),
                        workerStatusProvider,
                        mock(CacheMetricsReporter.class));

        manager.addRoutedRequestBlocks(worker1.getLogicalIpPort(), List.of(11L, 22L, 33L));
        manager.addRoutedRequestBlocks(worker2.getLogicalIpPort(), List.of(11L, 33L));

        Map<String, Integer> matches =
                manager.findMatchingEngines(List.of(11L, 22L, 33L), RoleType.PREFILL, "default");

        assertEquals(3, matches.get(worker1.getLogicalIpPort()));
        assertEquals(1, matches.get(worker2.getLogicalIpPort()));
        assertEquals(
                Map.of(worker1.getLogicalIpPort(), 1, worker2.getLogicalIpPort(), 1),
                manager.findMatchingEngines(List.of(11L), RoleType.PREFILL, "default"));
        manager.shutdown();
    }

    @Test
    void appliesWorkerReportedCacheMatchRollback() {
        WorkerStatusProvider workerStatusProvider = mock(WorkerStatusProvider.class);
        WorkerStatus worker = worker("10.0.0.1", 8080, RoleType.PDFUSION, 1);
        when(workerStatusProvider.getWorkerStatuses(RoleType.PDFUSION, "default"))
                .thenReturn(List.of(worker));
        LocalStandbyCacheManager manager =
                new LocalStandbyCacheManager(
                        configuration(300_000),
                        workerStatusProvider,
                        mock(CacheMetricsReporter.class));

        manager.addRoutedRequestBlocks(worker.getLogicalIpPort(), List.of(11L, 22L, 33L));

        assertEquals(
                2,
                manager.findMatchingEngines(List.of(11L, 22L, 33L), RoleType.PDFUSION, "default")
                        .get(worker.getLogicalIpPort()));
        assertEquals(
                0,
                manager.findMatchingEngines(List.of(11L), RoleType.PDFUSION, "default")
                        .get(worker.getLogicalIpPort()));
        manager.shutdown();
    }

    @Test
    void doesNotInferCacheMatchRollbackFromRole() {
        WorkerStatusProvider workerStatusProvider = mock(WorkerStatusProvider.class);
        WorkerStatus worker = worker("10.0.0.1", 8080);
        when(workerStatusProvider.getWorkerStatuses(RoleType.PDFUSION, "default"))
                .thenReturn(List.of(worker));
        LocalStandbyCacheManager manager =
                new LocalStandbyCacheManager(
                        configuration(300_000),
                        workerStatusProvider,
                        mock(CacheMetricsReporter.class));
        manager.addRoutedRequestBlocks(worker.getLogicalIpPort(), List.of(11L, 22L, 33L));

        assertEquals(
                3,
                manager.findMatchingEngines(List.of(11L, 22L, 33L), RoleType.PDFUSION, "default")
                        .get(worker.getLogicalIpPort()));
        manager.shutdown();
    }

    @Test
    void expiresEntriesAfterConfiguredTtl() throws InterruptedException {
        WorkerStatusProvider workerStatusProvider = mock(WorkerStatusProvider.class);
        WorkerStatus worker = worker("10.0.0.1", 8080);
        when(workerStatusProvider.getWorkerStatuses(RoleType.PREFILL, "default"))
                .thenReturn(List.of(worker));
        LocalStandbyCacheManager manager =
                new LocalStandbyCacheManager(
                        configuration(20), workerStatusProvider, mock(CacheMetricsReporter.class));
        manager.addRoutedRequestBlocks(worker.getLogicalIpPort(), List.of(11L));

        Thread.sleep(30);

        assertEquals(
                0,
                manager.findMatchingEngines(List.of(11L), RoleType.PREFILL, "default")
                        .get(worker.getLogicalIpPort()));
        assertEquals(0, manager.mappingCount());
        manager.shutdown();
    }

    @Test
    void derivesMaximumEntriesFromHbmCapacityAndConfiguredMultiplier() {
        WorkerStatusProvider workerStatusProvider = mock(WorkerStatusProvider.class);
        WorkerStatus worker =
                workerStatus(
                        "10.0.0.1",
                        8080,
                        RoleType.PREFILL,
                        true,
                        CacheStatus.builder().totalKvCache(10_000).blockSize(100).build());
        when(workerStatusProvider.getWorkerStatuses(RoleType.PREFILL, "default"))
                .thenReturn(List.of(worker));
        LocalStandbyCacheManager manager =
                new LocalStandbyCacheManager(
                        configuration(300_000, 2_000, 10.0),
                        workerStatusProvider,
                        mock(CacheMetricsReporter.class));

        manager.refreshCapacityLimits();
        manager.addRoutedRequestBlocks(worker.getLogicalIpPort(), List.of(11L));

        assertEquals(1_000, manager.maximumEntryCount());
        manager.shutdown();
    }

    @Test
    void capsAggregateWorkerEstimatesAtGlobalMaximum() {
        WorkerStatusProvider workerStatusProvider = mock(WorkerStatusProvider.class);
        WorkerStatus worker1 = workerWithCacheCapacity("10.0.0.1", 8080, 10_000, 100);
        WorkerStatus worker2 = workerWithCacheCapacity("10.0.0.2", 8080, 20_000, 100);
        when(workerStatusProvider.getWorkerStatuses(RoleType.PREFILL, "default"))
                .thenReturn(List.of(worker1, worker2));
        LocalStandbyCacheManager manager =
                new LocalStandbyCacheManager(
                        configuration(300_000, 1_000, 10.0),
                        workerStatusProvider,
                        mock(CacheMetricsReporter.class));
        manager.refreshCapacityLimits();

        assertEquals(1_000, manager.maximumEntryCount());
        manager.shutdown();
    }

    @Test
    void reportsNewMappingsRejectedAtHardCapacityLimit() {
        WorkerStatusProvider workerStatusProvider = mock(WorkerStatusProvider.class);
        CacheMetricsReporter cacheMetricsReporter = mock(CacheMetricsReporter.class);
        WorkerStatus worker = worker("10.0.0.1", 8080);
        when(workerStatusProvider.getWorkerStatuses(RoleType.PREFILL, "default"))
                .thenReturn(List.of(worker));
        LocalStandbyCacheManager manager =
                new LocalStandbyCacheManager(
                        configuration(300_000, 10, 10.0),
                        workerStatusProvider,
                        cacheMetricsReporter);

        manager.addRoutedRequestBlocks(
                worker.getLogicalIpPort(), List.of(1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L));

        manager.reportMappingCount();
        verify(cacheMetricsReporter).reportLocalStandbyCapacityRejected();
        verify(cacheMetricsReporter).reportLocalStandbyMappingCount(anyLong());
        manager.shutdown();
    }

    private WorkerStatus worker(String ip, int port) {
        return worker(ip, port, RoleType.PREFILL, 0);
    }

    private WorkerStatus worker(String ip, int port, RoleType role, int cacheMatchRollbackBlocks) {
        return workerStatus(ip, port, role, false, null, cacheMatchRollbackBlocks);
    }

    private WorkerStatus workerWithCacheCapacity(
            String ip, int port, long totalKvCache, long blockSize) {
        return workerStatus(
                ip,
                port,
                RoleType.PREFILL,
                true,
                CacheStatus.builder().totalKvCache(totalKvCache).blockSize(blockSize).build());
    }

    private CacheMatchConfiguration configuration(long expirationMs) {
        return configuration(
                expirationMs,
                LocalStandbyConfig.DEFAULT_MAXIMUM_ENTRIES,
                LocalStandbyConfig.DEFAULT_CAPACITY_MULTIPLIER);
    }

    private CacheMatchConfiguration configuration(
            long expirationMs, long maximumEntries, double capacityMultiplier) {
        KvcmConfig kvcmTopology = new KvcmConfig();

        ServiceRoute route = new ServiceRoute();
        route.setServiceId("test-service");
        route.setKvcm(kvcmTopology);
        GroupRoleEndPoint roleEndpoint = new GroupRoleEndPoint();
        roleEndpoint.setGroup("default");
        roleEndpoint.setPrefillEndpoint(new WorkerDiscoveryEndpoint());
        route.setRoleEndpoints(List.of(roleEndpoint));

        ModelMetaConfig config = new ModelMetaConfig();
        config.putServiceRoute(route.getServiceId(), route);
        return kvcm(
                config,
                runtime -> {
                    LocalStandbyConfig standby = runtime.getLocalStandby();
                    standby.setTtlMs(expirationMs);
                    standby.setMinimumTtlMs(
                            Math.min(expirationMs, LocalStandbyConfig.DEFAULT_MINIMUM_TTL_MS));
                    standby.setMaximumEntries(maximumEntries);
                    standby.setCapacityMultiplier(capacityMultiplier);
                });
    }
}
