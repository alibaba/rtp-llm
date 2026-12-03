package org.flexlb.engine.grpc.client;

import com.google.protobuf.ByteString;
import com.google.protobuf.UnknownFieldSet;
import io.grpc.Deadline;
import org.flexlb.config.CacheMatchConfiguration;
import org.flexlb.config.KvcmCacheMatchingConfig;
import org.flexlb.config.KvcmCacheMatchingConfig.BackendType;
import org.flexlb.dao.kvcm.KvcmHealthState;
import org.flexlb.dao.route.KvcmConfig;
import org.flexlb.dao.route.RoleType;
import org.flexlb.engine.grpc.core.GrpcTarget;
import org.flexlb.engine.grpc.monitor.GrpcReporter;
import org.flexlb.engine.grpc.monitor.KvcmMetricsReporter;
import org.flexlb.exception.KvcmQueryException;
import org.flexlb.kvcm.grpc.CommonResponseHeader;
import org.flexlb.kvcm.grpc.ErrorCode;
import org.flexlb.kvcm.grpc.GetHostCacheStateRequest;
import org.flexlb.kvcm.grpc.GetHostCacheStateResponse;
import org.flexlb.kvcm.grpc.HostCacheMatch;
import org.flexlb.kvcm.grpc.QueryType;
import org.flexlb.kvcm.grpc.Status;
import org.flexlb.listener.ApplicationWarmupState;
import org.flexlb.metric.NoOpFlexMonitor;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.mockito.ArgumentCaptor;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.flexlb.kvcm.grpc.StorageType.ST_EVENT_REPORT_L2;
import static org.flexlb.kvcm.grpc.StorageType.ST_TAIRMEMPOOL;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class KvcmGrpcClientTest {

    private KvcmGrpcClient client;

    @Test
    void shutdownInterruptsAnActiveServiceStateRefresh() throws InterruptedException {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        KvcmCacheMatchingConfig runtimeConfig = new KvcmCacheMatchingConfig();
        runtimeConfig.setLeaderRefreshIntervalMs(60_000);
        when(configuration.isKvcmEnabled()).thenReturn(true);
        when(configuration.getKvcmConfig()).thenReturn(new KvcmConfig());
        when(configuration.getKvcmRuntimeConfig()).thenReturn(runtimeConfig);
        CountDownLatch refreshStarted = new CountDownLatch(1);
        CountDownLatch refreshInterrupted = new CountDownLatch(1);
        CountDownLatch releaseRefresh = new CountDownLatch(1);
        KvcmLeaderResolver leaderResolver = mock(KvcmLeaderResolver.class);
        KvcmWorkerMetadataResolver metadataResolver = mock(KvcmWorkerMetadataResolver.class);
        when(leaderResolver.refresh())
                .thenAnswer(
                        ignored -> {
                            refreshStarted.countDown();
                            try {
                                releaseRefresh.await(5, TimeUnit.SECONDS);
                                return true;
                            } catch (InterruptedException error) {
                                refreshInterrupted.countDown();
                                Thread.currentThread().interrupt();
                                return false;
                            }
                        });
        client =
                createClient(
                        configuration,
                        mock(KvcmMetaServiceClient.class),
                        leaderResolver,
                        metadataResolver,
                        mock(GrpcReporter.class));
        try {
            assertTrue(refreshStarted.await(2, TimeUnit.SECONDS));

            client.shutdown();

            assertTrue(refreshInterrupted.await(2, TimeUnit.SECONDS));
            verify(metadataResolver, never()).refreshNamespacesAndQueryTypes();
        } finally {
            releaseRefresh.countDown();
        }
    }

    @Test
    void querySuccessesRecoverUnhealthyClientAtTheExistingRecoveryThreshold() throws Exception {
        createHealthTestClient();
        failQuery();
        assertEquals(KvcmHealthState.UNHEALTHY, client.healthSnapshot().state());
        succeedQuery();
        succeedQuery();
        assertEquals(KvcmHealthState.UNHEALTHY, client.healthSnapshot().state());

        succeedQuery();

        assertEquals(KvcmHealthState.HEALTHY, client.healthSnapshot().state());
        assertEquals(
                "cache query recovery threshold reached",
                client.healthSnapshot().lastStateChangeReason());
        assertEquals(0, client.healthSnapshot().consecutiveQueryFailures());
        assertEquals(0, client.healthSnapshot().consecutiveHeartbeatFailures());
    }

    @Test
    void successfulQueriesAndHeartbeatsDoNotCombineIntoEarlyRecovery() throws Exception {
        createHealthTestClient();
        failQuery();
        succeedQuery();
        client.refreshKvcmServiceStateSafely();
        succeedQuery();
        client.refreshKvcmServiceStateSafely();

        assertEquals(KvcmHealthState.UNHEALTHY, client.healthSnapshot().state());
        assertEquals(2, client.healthSnapshot().consecutiveHeartbeatSuccesses());
        client.refreshKvcmServiceStateSafely();
        assertEquals(KvcmHealthState.HEALTHY, client.healthSnapshot().state());
        assertEquals(
                "heartbeat recovery threshold reached",
                client.healthSnapshot().lastStateChangeReason());
    }

    @Test
    void eitherFailureInterruptsBothRecoverySuccessSequences() throws Exception {
        KvcmLeaderResolver leader = createHealthTestClient();
        failQuery();
        succeedQuery();
        succeedQuery();
        when(leader.refresh()).thenReturn(false);
        client.refreshKvcmServiceStateSafely();
        succeedQuery();
        succeedQuery();
        assertEquals(KvcmHealthState.UNHEALTHY, client.healthSnapshot().state());

        when(leader.refresh()).thenReturn(true);
        client.refreshKvcmServiceStateSafely();
        client.refreshKvcmServiceStateSafely();
        failQuery();
        assertEquals(0, client.healthSnapshot().consecutiveHeartbeatSuccesses());
        succeedQuery();
        succeedQuery();
        assertEquals(KvcmHealthState.UNHEALTHY, client.healthSnapshot().state());
        succeedQuery();
        assertEquals(KvcmHealthState.HEALTHY, client.healthSnapshot().state());
    }

    @Test
    void queryRecoveryPublishesOneHealthTransitionAndIgnoresWarmupSuccesses() throws Exception {
        createHealthTestClient();
        failQuery();
        java.util.ArrayList<org.flexlb.dao.kvcm.KvcmHealthSnapshot> updates =
                new java.util.ArrayList<>();
        client.setHealthSnapshotListener(updates::add);
        ApplicationWarmupState warmup =
                (ApplicationWarmupState)
                        ReflectionTestUtils.getField(client, "applicationWarmupState");
        warmup.setWarmupFinished(false);
        for (int query = 0; query < 5; query++) {
            succeedQuery();
        }
        assertEquals(KvcmHealthState.UNHEALTHY, client.healthSnapshot().state());
        warmup.setWarmupFinished(true);
        succeedQuery();
        succeedQuery();
        assertEquals(KvcmHealthState.UNHEALTHY, client.healthSnapshot().state());
        succeedQuery();
        succeedQuery();
        assertEquals(1, updates.size());
        assertTrue(updates.getFirst().isHealthy());
    }

    private KvcmLeaderResolver createHealthTestClient() throws InterruptedException {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        KvcmCacheMatchingConfig runtimeConfig = new KvcmCacheMatchingConfig();
        runtimeConfig.setLeaderRefreshIntervalMs(60_000);
        runtimeConfig.setRecoverySuccessThreshold(3);
        runtimeConfig.setQueryFailureThreshold(1);
        runtimeConfig.setHeartbeatFailureThreshold(1);
        when(configuration.isKvcmEnabled()).thenReturn(true);
        when(configuration.getKvcmConfig()).thenReturn(new KvcmConfig());
        when(configuration.getKvcmRuntimeConfig()).thenReturn(runtimeConfig);
        KvcmLeaderResolver leader = mock(KvcmLeaderResolver.class);
        when(leader.refresh()).thenReturn(true);
        KvcmWorkerMetadataResolver metadata = mock(KvcmWorkerMetadataResolver.class);
        CountDownLatch initialRefresh = new CountDownLatch(1);
        doAnswer(
                        ignored -> {
                            initialRefresh.countDown();
                            return null;
                        })
                .when(metadata)
                .refreshNamespacesAndQueryTypes();
        client =
                createClient(
                        configuration,
                        mock(KvcmMetaServiceClient.class),
                        leader,
                        metadata,
                        mock(GrpcReporter.class));
        assertTrue(initialRefresh.await(2, TimeUnit.SECONDS));
        return leader;
    }

    private void failQuery() {
        ReflectionTestUtils.invokeMethod(client, "recordQueryFailure");
    }

    private void succeedQuery() {
        ReflectionTestUtils.invokeMethod(client, "recordQuerySuccess");
    }

    @AfterEach
    void tearDown() {
        if (client != null) {
            client.shutdown();
        }
    }

    @Test
    void reportsLogicalWorkerMatchesAndMillisecondCallMetrics() throws Exception {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        KvcmConfig config = new KvcmConfig();
        KvcmCacheMatchingConfig runtimeConfig = new KvcmCacheMatchingConfig();
        runtimeConfig.setLeaderRefreshIntervalMs(60_000);
        runtimeConfig.setMaxQueryRetryCount(0);
        runtimeConfig.setMedium(List.of("hbm", "kvs"));
        runtimeConfig.setTopKHostCount(5);
        runtimeConfig.setBackendTypes(List.of(BackendType.ST_TAIRMEMPOOL, BackendType.ST_EVENT_REPORT_L2));
        when(configuration.isKvcmEnabled()).thenReturn(true);
        when(configuration.getKvcmConfig()).thenReturn(config);
        when(configuration.getKvcmRuntimeConfig()).thenReturn(runtimeConfig);

        KvcmMetaServiceClient metaServiceClient = mock(KvcmMetaServiceClient.class);
        KvcmLeaderResolver leaderResolver = mock(KvcmLeaderResolver.class);
        KvcmWorkerMetadataResolver metadataResolver = mock(KvcmWorkerMetadataResolver.class);
        when(metadataResolver.resolveNamespace(RoleType.PREFILL, "default", 2192L))
                .thenReturn("deployment_2192");
        when(metadataResolver.resolveQueryType(RoleType.PREFILL, "default"))
                .thenReturn(QueryType.QT_PREFIX_MATCH);
        when(leaderResolver.resolve()).thenReturn(new GrpcTarget("127.0.0.1", 7001));
        when(metaServiceClient.getHostCacheState(any(), any(), any(Deadline.class)))
                .thenAnswer(
                        invocation -> {
                            TimeUnit.MILLISECONDS.sleep(5L);
                            return GetHostCacheStateResponse.newBuilder()
                                    .setHeader(okHeader())
                                    .addHosts(
                                            HostCacheMatch.newBuilder()
                                                    .setHostIpPort("10.0.0.1:8601@1")
                                                    .setLocal(2)
                                                    .setGlobal(10))
                                    .build();
                        });

        GrpcReporter reporter = mock(GrpcReporter.class);
        client =
                createClient(
                        configuration,
                        metaServiceClient,
                        leaderResolver,
                        metadataResolver,
                        reporter);

        long startedAt = System.nanoTime();
        Map<String, org.flexlb.dao.cache.HostCacheMatch> result =
                client.findMatchingEngines(
                        "request-1", List.of(11L, 22L), 2192L, RoleType.PREFILL, "default");

        long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startedAt) + 1L;
        ArgumentCaptor<Long> duration = ArgumentCaptor.forClass(Long.class);
        verify(reporter)
                .reportCallMetrics(
                        eq("KVCM_GET_HOST_CACHE_STATE"), duration.capture(), eq(false));
        assertTrue(duration.getValue() >= 5L);
        assertTrue(duration.getValue() <= elapsedMs, "Call duration must use milliseconds");

        ArgumentCaptor<GetHostCacheStateRequest> sentRequest =
                ArgumentCaptor.forClass(GetHostCacheStateRequest.class);
        verify(metaServiceClient)
                .getHostCacheState(any(), sentRequest.capture(), any(Deadline.class));
        assertEquals(List.of("hbm", "kvs"), sentRequest.getValue().getMediumList());
        assertEquals(5, sentRequest.getValue().getTopKHostCount());
        assertEquals(List.of(ST_TAIRMEMPOOL, ST_EVENT_REPORT_L2),
                sentRequest.getValue().getBackendTypesList());
        UnknownFieldSet wireFields =
                UnknownFieldSet.parseFrom(sentRequest.getValue().toByteArray());
        assertEquals(List.of(5L), wireFields.getField(7).getVarintList());
        assertEquals(List.of(ByteString.copyFrom(new byte[] {3, 8})),
                wireFields.getField(8).getLengthDelimitedList());

        assertEquals(2, result.get("10.0.0.1:8601@1").localMatchBlocks());
        assertEquals(10, result.get("10.0.0.1:8601@1").globalMatchBlocks());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void selectsRemoteBackendsForDefaultAndLocalOnlyQueries(boolean localOnly) {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        KvcmCacheMatchingConfig runtimeConfig = new KvcmCacheMatchingConfig();
        if (localOnly) {
            runtimeConfig.setTopKHostCount(0);
            runtimeConfig.setBackendTypes(List.of(BackendType.ST_EVENT_REPORT_L2));
        }
        runtimeConfig.setLeaderRefreshIntervalMs(60_000);
        runtimeConfig.setMaxQueryRetryCount(0);
        when(configuration.isKvcmEnabled()).thenReturn(true);
        when(configuration.getKvcmConfig()).thenReturn(new KvcmConfig());
        when(configuration.getKvcmRuntimeConfig()).thenReturn(runtimeConfig);

        KvcmMetaServiceClient metaServiceClient = mock(KvcmMetaServiceClient.class);
        KvcmLeaderResolver leaderResolver = mock(KvcmLeaderResolver.class);
        KvcmWorkerMetadataResolver metadataResolver = mock(KvcmWorkerMetadataResolver.class);
        when(metadataResolver.resolveNamespace(RoleType.PREFILL, "default", 2192L))
                .thenReturn("deployment_2192");
        when(metadataResolver.resolveQueryType(RoleType.PREFILL, "default"))
                .thenReturn(QueryType.QT_PREFIX_MATCH);
        when(leaderResolver.resolve()).thenReturn(new GrpcTarget("127.0.0.1", 7001));
        when(metaServiceClient.getHostCacheState(any(), any(), any(Deadline.class)))
                .thenReturn(GetHostCacheStateResponse.newBuilder().setHeader(okHeader()).build());

        client =
                createClient(
                        configuration,
                        metaServiceClient,
                        leaderResolver,
                        metadataResolver,
                        mock(GrpcReporter.class));
        client.findMatchingEngines("request-3", List.of(11L), 2192L, RoleType.PREFILL, "default");

        ArgumentCaptor<GetHostCacheStateRequest> sentRequest =
                ArgumentCaptor.forClass(GetHostCacheStateRequest.class);
        verify(metaServiceClient)
                .getHostCacheState(any(), sentRequest.capture(), any(Deadline.class));
        assertEquals(localOnly ? 0 : 3, sentRequest.getValue().getTopKHostCount());
        assertEquals(localOnly ? List.of() : List.of(ST_TAIRMEMPOOL),
                sentRequest.getValue().getBackendTypesList());
        assertTrue(sentRequest.getValue().getMediumList().isEmpty());
    }

    @Test
    void skipsQueriesWhenDisabled() {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        when(configuration.isKvcmEnabled()).thenReturn(false);
        client =
                createClient(
                        configuration,
                        mock(KvcmMetaServiceClient.class),
                        mock(KvcmLeaderResolver.class),
                        mock(KvcmWorkerMetadataResolver.class),
                        mock(GrpcReporter.class));

        assertTrue(
                client.findMatchingEngines(
                                "request-2", List.of(11L), 2192L, RoleType.PREFILL, "default")
                        .isEmpty());
    }

    @Test
    void missingWorkerMetadataFailsTheQueryAndLimitsImmediateRefreshes() throws Exception {
        KvcmMetaServiceClient metaService = mock(KvcmMetaServiceClient.class);
        KvcmLeaderResolver leader = mock(KvcmLeaderResolver.class);
        KvcmWorkerMetadataResolver metadata = mock(KvcmWorkerMetadataResolver.class);
        client = createQueryTestClient(metaService, leader, metadata, mock(GrpcReporter.class));
        ScheduledExecutorService executor =
                (ScheduledExecutorService) ReflectionTestUtils.getField(client, "refreshExecutor");
        executor.submit(() -> {}).get(2, TimeUnit.SECONDS);

        KvcmQueryException first =
                assertThrows(
                        KvcmQueryException.class,
                        () ->
                                client.findMatchingEngines(
                                        "missing-1",
                                        List.of(11L),
                                        2192L,
                                        RoleType.PREFILL,
                                        "default"));
        executor.submit(() -> {}).get(2, TimeUnit.SECONDS);
        KvcmQueryException second =
                assertThrows(
                        KvcmQueryException.class,
                        () ->
                                client.findMatchingEngines(
                                        "missing-2",
                                        List.of(11L),
                                        2192L,
                                        RoleType.PREFILL,
                                        "default"));
        executor.submit(() -> {}).get(2, TimeUnit.SECONDS);

        assertTrue(first.getMessage().contains("worker metadata unavailable"));
        assertTrue(second.getMessage().contains("worker metadata unavailable"));
        assertEquals(2, client.healthSnapshot().consecutiveQueryFailures());
        verify(metaService, never()).getHostCacheState(any(), any(), any(Deadline.class));
        verify(leader, times(2)).refresh();
    }

    @Test
    void failingGrpcMetricsDoNotChangeSuccessOrMaskRequestFailure() {
        KvcmMetaServiceClient metaService = mock(KvcmMetaServiceClient.class);
        KvcmLeaderResolver leader = mock(KvcmLeaderResolver.class);
        KvcmWorkerMetadataResolver metadata = mock(KvcmWorkerMetadataResolver.class);
        when(leader.resolve()).thenReturn(new GrpcTarget("127.0.0.1", 7001));
        when(metadata.resolveNamespace(RoleType.PREFILL, "default", 2192L))
                .thenReturn("deployment_2192");
        when(metadata.resolveQueryType(RoleType.PREFILL, "default"))
                .thenReturn(QueryType.QT_PREFIX_MATCH);
        when(metaService.getHostCacheState(any(), any(), any(Deadline.class)))
                .thenReturn(GetHostCacheStateResponse.newBuilder().setHeader(okHeader()).build())
                .thenThrow(io.grpc.Status.DEADLINE_EXCEEDED.asRuntimeException());
        GrpcReporter reporter = mock(GrpcReporter.class);
        doThrow(new IllegalStateException("monitor unavailable"))
                .when(reporter)
                .reportCallMetrics(eq("KVCM_GET_HOST_CACHE_STATE"), anyLong(), eq(false));
        client = createQueryTestClient(metaService, leader, metadata, reporter);

        Map<String, org.flexlb.dao.cache.HostCacheMatch> first =
                client.findMatchingEngines(
                        "success", List.of(11L), 2192L, RoleType.PREFILL, "default");
        KvcmQueryException failure =
                assertThrows(
                        KvcmQueryException.class,
                        () ->
                                client.findMatchingEngines(
                                        "timeout",
                                        List.of(11L),
                                        2192L,
                                        RoleType.PREFILL,
                                        "default"));

        assertTrue(first.isEmpty());
        assertEquals(
                io.grpc.Status.Code.DEADLINE_EXCEEDED,
                io.grpc.Status.fromThrowable(failure).getCode());
        assertEquals(1, client.healthSnapshot().consecutiveQueryFailures());
        verify(metaService, times(2)).getHostCacheState(any(), any(), any(Deadline.class));
    }

    @Test
    void usesTheLatestRuntimeConfigForEveryQuery() {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        KvcmCacheMatchingConfig initialConfig = new KvcmCacheMatchingConfig();
        initialConfig.setLeaderRefreshIntervalMs(60_000);
        initialConfig.setMaxQueryRetryCount(0);
        AtomicReference<KvcmCacheMatchingConfig> runtimeConfig =
                new AtomicReference<>(initialConfig);
        when(configuration.isKvcmEnabled()).thenReturn(true);
        when(configuration.getKvcmConfig()).thenReturn(new KvcmConfig());
        when(configuration.getKvcmRuntimeConfig()).thenAnswer(ignored -> runtimeConfig.get());

        KvcmMetaServiceClient metaServiceClient = mock(KvcmMetaServiceClient.class);
        KvcmLeaderResolver leaderResolver = mock(KvcmLeaderResolver.class);
        KvcmWorkerMetadataResolver metadataResolver = mock(KvcmWorkerMetadataResolver.class);
        when(metadataResolver.resolveNamespace(RoleType.PREFILL, "default", 2192L))
                .thenReturn("deployment_2192");
        when(metadataResolver.resolveQueryType(RoleType.PREFILL, "default"))
                .thenReturn(QueryType.QT_PREFIX_MATCH);
        when(leaderResolver.resolve()).thenReturn(new GrpcTarget("127.0.0.1", 7001));
        when(metaServiceClient.getHostCacheState(any(), any(), any(Deadline.class)))
                .thenReturn(GetHostCacheStateResponse.newBuilder().setHeader(okHeader()).build());

        client =
                createClient(
                        configuration,
                        metaServiceClient,
                        leaderResolver,
                        metadataResolver,
                        mock(GrpcReporter.class));
        client.findMatchingEngines("request-4", List.of(11L), 2192L, RoleType.PREFILL, "default");

        KvcmCacheMatchingConfig updatedConfig = new KvcmCacheMatchingConfig();
        updatedConfig.setLeaderRefreshIntervalMs(60_000);
        updatedConfig.setMaxQueryRetryCount(0);
        updatedConfig.setTopKHostCount(9);
        updatedConfig.setBackendTypes(List.of(BackendType.ST_EVENT_REPORT_L2));
        updatedConfig.setMedium(List.of("kvs"));
        updatedConfig.setRequestTimeoutMs(900L);
        runtimeConfig.set(updatedConfig);
        client.findMatchingEngines("request-5", List.of(11L), 2192L, RoleType.PREFILL, "default");

        ArgumentCaptor<GetHostCacheStateRequest> sentRequest =
                ArgumentCaptor.forClass(GetHostCacheStateRequest.class);
        ArgumentCaptor<Deadline> deadline = ArgumentCaptor.forClass(Deadline.class);
        verify(metaServiceClient, times(2))
                .getHostCacheState(any(), sentRequest.capture(), deadline.capture());
        assertEquals(3, sentRequest.getAllValues().get(0).getTopKHostCount());
        assertEquals(9, sentRequest.getAllValues().get(1).getTopKHostCount());
        assertEquals(List.of(ST_TAIRMEMPOOL), sentRequest.getAllValues().get(0).getBackendTypesList());
        assertEquals(List.of(ST_EVENT_REPORT_L2), sentRequest.getAllValues().get(1).getBackendTypesList());
        assertEquals(List.of("kvs"), sentRequest.getAllValues().get(1).getMediumList());
        assertTrue(deadline.getAllValues().get(1).timeRemaining(TimeUnit.MILLISECONDS) <= 900L);
        assertTrue(deadline.getAllValues().get(1).timeRemaining(TimeUnit.MILLISECONDS) > 0L);
    }

    @Test
    void reusesRuntimeConfigSnapshotAcrossQueryRetries() {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        KvcmCacheMatchingConfig initialConfig = new KvcmCacheMatchingConfig();
        initialConfig.setLeaderRefreshIntervalMs(60_000);
        initialConfig.setMaxQueryRetryCount(1);
        initialConfig.setTopKHostCount(4);
        initialConfig.setBackendTypes(List.of(BackendType.ST_TAIRMEMPOOL, BackendType.ST_EVENT_REPORT_L2));
        initialConfig.setMedium(List.of("hbm"));
        initialConfig.setRequestTimeoutMs(700L);
        AtomicReference<KvcmCacheMatchingConfig> runtimeConfig =
                new AtomicReference<>(initialConfig);
        when(configuration.isKvcmEnabled()).thenReturn(true);
        when(configuration.getKvcmConfig()).thenReturn(new KvcmConfig());
        when(configuration.getKvcmRuntimeConfig()).thenAnswer(ignored -> runtimeConfig.get());

        KvcmMetaServiceClient metaServiceClient = mock(KvcmMetaServiceClient.class);
        KvcmLeaderResolver leaderResolver = mock(KvcmLeaderResolver.class);
        KvcmWorkerMetadataResolver metadataResolver = mock(KvcmWorkerMetadataResolver.class);
        when(metadataResolver.resolveNamespace(RoleType.PREFILL, "default", 2192L))
                .thenReturn("deployment_2192");
        when(metadataResolver.resolveQueryType(RoleType.PREFILL, "default"))
                .thenReturn(QueryType.QT_PREFIX_MATCH);
        when(leaderResolver.resolve()).thenReturn(new GrpcTarget("127.0.0.1", 7001));
        AtomicInteger attempts = new AtomicInteger();
        when(metaServiceClient.getHostCacheState(any(), any(), any(Deadline.class)))
                .thenAnswer(
                        ignored -> {
                            if (attempts.getAndIncrement() == 0) {
                                KvcmCacheMatchingConfig updatedConfig =
                                        new KvcmCacheMatchingConfig();
                                updatedConfig.setLeaderRefreshIntervalMs(60_000);
                                updatedConfig.setMaxQueryRetryCount(0);
                                updatedConfig.setTopKHostCount(9);
                                updatedConfig.setBackendTypes(List.of());
                                updatedConfig.setMedium(List.of("kvs"));
                                updatedConfig.setRequestTimeoutMs(900L);
                                runtimeConfig.set(updatedConfig);
                                throw io.grpc.Status.UNAVAILABLE.asRuntimeException();
                            }
                            return GetHostCacheStateResponse.newBuilder()
                                    .setHeader(okHeader())
                                    .build();
                        });

        client =
                createClient(
                        configuration,
                        metaServiceClient,
                        leaderResolver,
                        metadataResolver,
                        mock(GrpcReporter.class));
        client.findMatchingEngines("request-6", List.of(11L), 2192L, RoleType.PREFILL, "default");

        ArgumentCaptor<GetHostCacheStateRequest> sentRequest =
                ArgumentCaptor.forClass(GetHostCacheStateRequest.class);
        ArgumentCaptor<Deadline> deadline = ArgumentCaptor.forClass(Deadline.class);
        verify(metaServiceClient, times(2))
                .getHostCacheState(any(), sentRequest.capture(), deadline.capture());
        for (GetHostCacheStateRequest request : sentRequest.getAllValues()) {
            assertEquals(4, request.getTopKHostCount());
            assertEquals(List.of(ST_TAIRMEMPOOL, ST_EVENT_REPORT_L2), request.getBackendTypesList());
            assertEquals(List.of("hbm"), request.getMediumList());
        }
        assertSame(
                deadline.getAllValues().get(0),
                deadline.getAllValues().get(1),
                "Retries must share the original query deadline");
    }

    @Test
    void stopsRetryingWhenTheTotalQueryBudgetExpires() {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        KvcmCacheMatchingConfig runtimeConfig = new KvcmCacheMatchingConfig();
        runtimeConfig.setLeaderRefreshIntervalMs(60_000);
        runtimeConfig.setMaxQueryRetryCount(5);
        runtimeConfig.setRequestTimeoutMs(30L);
        when(configuration.isKvcmEnabled()).thenReturn(true);
        when(configuration.getKvcmConfig()).thenReturn(new KvcmConfig());
        when(configuration.getKvcmRuntimeConfig()).thenReturn(runtimeConfig);
        KvcmMetaServiceClient metaServiceClient = mock(KvcmMetaServiceClient.class);
        KvcmLeaderResolver leaderResolver = mock(KvcmLeaderResolver.class);
        KvcmWorkerMetadataResolver metadataResolver = mock(KvcmWorkerMetadataResolver.class);
        when(leaderResolver.resolve()).thenReturn(new GrpcTarget("127.0.0.1", 7001));
        when(metadataResolver.resolveNamespace(RoleType.PREFILL, "default", 2192L))
                .thenReturn("deployment_2192");
        when(metadataResolver.resolveQueryType(RoleType.PREFILL, "default"))
                .thenReturn(QueryType.QT_PREFIX_MATCH);
        when(metaServiceClient.getHostCacheState(any(), any(), any(Deadline.class)))
                .thenAnswer(
                        invocation -> {
                            Deadline deadline = invocation.getArgument(2);
                            TimeUnit.NANOSECONDS.sleep(
                                    Math.max(0L, deadline.timeRemaining(TimeUnit.NANOSECONDS))
                                            + 1_000_000L);
                            throw io.grpc.Status.DEADLINE_EXCEEDED.asRuntimeException();
                        });
        client =
                createClient(
                        configuration,
                        metaServiceClient,
                        leaderResolver,
                        metadataResolver,
                        mock(GrpcReporter.class));

        assertThrows(
                KvcmQueryException.class,
                () ->
                        client.findMatchingEngines(
                                "timeout-query", List.of(11L), 2192L, RoleType.PREFILL, "default"));

        verify(metaServiceClient).getHostCacheState(any(), any(), any(Deadline.class));
    }

    @Test
    void appliesLatestHeartbeatThresholdsWithoutRestart() throws Exception {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        KvcmCacheMatchingConfig initialConfig = new KvcmCacheMatchingConfig();
        initialConfig.setLeaderRefreshIntervalMs(60_000);
        initialConfig.setHeartbeatFailureThreshold(5);
        initialConfig.setRecoverySuccessThreshold(5);
        AtomicReference<KvcmCacheMatchingConfig> runtimeConfig =
                new AtomicReference<>(initialConfig);
        when(configuration.isKvcmEnabled()).thenReturn(true);
        when(configuration.getKvcmConfig()).thenReturn(new KvcmConfig());
        when(configuration.getKvcmRuntimeConfig()).thenAnswer(ignored -> runtimeConfig.get());

        KvcmLeaderResolver leaderResolver = mock(KvcmLeaderResolver.class);
        KvcmWorkerMetadataResolver metadataResolver = mock(KvcmWorkerMetadataResolver.class);
        AtomicReference<Boolean> refreshResult = new AtomicReference<>(true);
        CountDownLatch initialRefresh = new CountDownLatch(1);
        when(leaderResolver.refresh()).thenAnswer(ignored -> refreshResult.get());
        doAnswer(
                        ignored -> {
                            initialRefresh.countDown();
                            return null;
                        })
                .when(metadataResolver)
                .refreshNamespacesAndQueryTypes();
        client =
                createClient(
                        configuration,
                        mock(KvcmMetaServiceClient.class),
                        leaderResolver,
                        metadataResolver,
                        mock(GrpcReporter.class));
        assertTrue(initialRefresh.await(2, TimeUnit.SECONDS));

        KvcmCacheMatchingConfig failureConfig = new KvcmCacheMatchingConfig();
        failureConfig.setHeartbeatFailureThreshold(1);
        failureConfig.setRecoverySuccessThreshold(5);
        runtimeConfig.set(failureConfig);
        refreshResult.set(false);
        client.refreshKvcmServiceStateSafely();
        assertEquals(KvcmHealthState.UNHEALTHY, client.healthSnapshot().state());

        KvcmCacheMatchingConfig recoveryConfig = new KvcmCacheMatchingConfig();
        recoveryConfig.setHeartbeatFailureThreshold(1);
        recoveryConfig.setRecoverySuccessThreshold(1);
        runtimeConfig.set(recoveryConfig);
        refreshResult.set(true);
        client.refreshKvcmServiceStateSafely();
        assertEquals(KvcmHealthState.HEALTHY, client.healthSnapshot().state());
    }

    @Test
    void appliesLatestQueryFailureThresholdWithoutRestart() {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        KvcmCacheMatchingConfig initialConfig = new KvcmCacheMatchingConfig();
        initialConfig.setLeaderRefreshIntervalMs(60_000);
        initialConfig.setMaxQueryRetryCount(0);
        initialConfig.setQueryFailureThreshold(10);
        AtomicReference<KvcmCacheMatchingConfig> runtimeConfig =
                new AtomicReference<>(initialConfig);
        when(configuration.isKvcmEnabled()).thenReturn(true);
        when(configuration.getKvcmConfig()).thenReturn(new KvcmConfig());
        when(configuration.getKvcmRuntimeConfig()).thenAnswer(ignored -> runtimeConfig.get());

        KvcmMetaServiceClient metaServiceClient = mock(KvcmMetaServiceClient.class);
        KvcmLeaderResolver leaderResolver = mock(KvcmLeaderResolver.class);
        KvcmWorkerMetadataResolver metadataResolver = mock(KvcmWorkerMetadataResolver.class);
        when(leaderResolver.refresh()).thenReturn(true);
        when(leaderResolver.resolve()).thenReturn(new GrpcTarget("127.0.0.1", 7001));
        when(metadataResolver.resolveNamespace(RoleType.PREFILL, "default", 2192L))
                .thenReturn("deployment_2192");
        when(metadataResolver.resolveQueryType(RoleType.PREFILL, "default"))
                .thenReturn(QueryType.QT_PREFIX_MATCH);
        when(metaServiceClient.getHostCacheState(any(), any(), any(Deadline.class)))
                .thenThrow(io.grpc.Status.UNAVAILABLE.asRuntimeException());
        client =
                createClient(
                        configuration,
                        metaServiceClient,
                        leaderResolver,
                        metadataResolver,
                        mock(GrpcReporter.class));

        KvcmCacheMatchingConfig updatedConfig = new KvcmCacheMatchingConfig();
        updatedConfig.setMaxQueryRetryCount(0);
        updatedConfig.setQueryFailureThreshold(1);
        runtimeConfig.set(updatedConfig);
        assertThrows(
                KvcmQueryException.class,
                () ->
                        client.findMatchingEngines(
                                "request-7", List.of(11L), 2192L, RoleType.PREFILL, "default"));

        assertEquals(KvcmHealthState.UNHEALTHY, client.healthSnapshot().state());
    }

    @Test
    void reportsFailedGrpcCallMetricsAndLeavesSharedClientLifecycleToSpring() {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        KvcmCacheMatchingConfig runtimeConfig = new KvcmCacheMatchingConfig();
        runtimeConfig.setLeaderRefreshIntervalMs(60_000);
        runtimeConfig.setMaxQueryRetryCount(0);
        when(configuration.isKvcmEnabled()).thenReturn(true);
        when(configuration.getKvcmConfig()).thenReturn(new KvcmConfig());
        when(configuration.getKvcmRuntimeConfig()).thenReturn(runtimeConfig);
        KvcmMetaServiceClient metaServiceClient = mock(KvcmMetaServiceClient.class);
        KvcmLeaderResolver leaderResolver = mock(KvcmLeaderResolver.class);
        when(leaderResolver.resolve()).thenReturn(new GrpcTarget("127.0.0.1", 7001));
        KvcmWorkerMetadataResolver metadataResolver = mock(KvcmWorkerMetadataResolver.class);
        when(metadataResolver.resolveNamespace(RoleType.PREFILL, "default", 2192L))
                .thenReturn("deployment_2192");
        when(metadataResolver.resolveQueryType(RoleType.PREFILL, "default"))
                .thenReturn(QueryType.QT_PREFIX_MATCH);
        when(metaServiceClient.getHostCacheState(any(), any(), any(Deadline.class)))
                .thenThrow(io.grpc.Status.UNAVAILABLE.asRuntimeException());
        GrpcReporter reporter = mock(GrpcReporter.class);
        client =
                createClient(
                        configuration,
                        metaServiceClient,
                        leaderResolver,
                        metadataResolver,
                        reporter);

        assertThrows(
                KvcmQueryException.class,
                () ->
                        client.findMatchingEngines(
                                "failed-query", List.of(11L), 2192L, RoleType.PREFILL, "default"));

        verify(reporter)
                .reportCallMetrics(eq("KVCM_GET_HOST_CACHE_STATE"), anyLong(), eq(false));
        client.shutdown();
        verify(metaServiceClient, org.mockito.Mockito.never()).shutdown();
    }

    private static KvcmGrpcClient createClient(
            CacheMatchConfiguration configuration,
            KvcmMetaServiceClient metaServiceClient,
            KvcmLeaderResolver leaderResolver,
            KvcmWorkerMetadataResolver workerMetadataResolver,
            GrpcReporter grpcReporter) {
        ApplicationWarmupState warmupState = new ApplicationWarmupState();
        warmupState.setWarmupFinished(true);
        return new KvcmGrpcClient(
                configuration,
                metaServiceClient,
                leaderResolver,
                workerMetadataResolver,
                warmupState,
                grpcReporter,
                new KvcmMetricsReporter(NoOpFlexMonitor.getInstance()));
    }

    private static KvcmGrpcClient createQueryTestClient(
            KvcmMetaServiceClient metaService,
            KvcmLeaderResolver leader,
            KvcmWorkerMetadataResolver metadata,
            GrpcReporter reporter) {
        CacheMatchConfiguration configuration = mock(CacheMatchConfiguration.class);
        KvcmCacheMatchingConfig runtimeConfig = new KvcmCacheMatchingConfig();
        runtimeConfig.setLeaderRefreshIntervalMs(60_000);
        runtimeConfig.setMaxQueryRetryCount(0);
        when(configuration.isKvcmEnabled()).thenReturn(true);
        when(configuration.getKvcmConfig()).thenReturn(new KvcmConfig());
        when(configuration.getKvcmRuntimeConfig()).thenReturn(runtimeConfig);
        return createClient(configuration, metaService, leader, metadata, reporter);
    }

    private static CommonResponseHeader okHeader() {
        return CommonResponseHeader.newBuilder()
                .setStatus(Status.newBuilder().setCode(ErrorCode.OK))
                .build();
    }
}
