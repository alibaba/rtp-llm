package org.flexlb.cache;

import io.grpc.Server;
import io.grpc.Status;
import io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.StreamObserver;
import io.netty.channel.nio.NioEventLoopGroup;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.schedule.RequestContext;
import org.flexlb.balance.strategy.VitStrategy;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.master.MasterStatusView;
import org.flexlb.util.metrics.GrpcReporter;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.rpc.EngineAddressResolver;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.flexlb.worker.rpc.protocol.EngineRpcService.CacheStatusPB;
import org.flexlb.worker.rpc.protocol.EngineRpcService.CacheVersionPB;
import org.flexlb.worker.rpc.protocol.EngineRpcService.MultimodalCacheStatusPB;
import org.flexlb.worker.rpc.protocol.MultimodalRpcServiceGrpc;
import org.flexlb.worker.rpc.protocol.RpcServiceGrpc;
import org.flexlb.worker.status.WorkerStatus;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.stream.IntStream;

import static org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.any;
import static org.mockito.Mockito.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

/**
 * Checks VIT cache affinity across residency tiers, polling failures and worker replacement.
 * Cached placement must still respect group, health and generation constraints.
 */
class VitWorkerCacheManagerTest {
    private VitWorkerCacheManager cacheManager;
    private VitStrategy selector;
    private VitWorkerCacheSynchronizer synchronizer;

    private final Map<String, WorkerStatus> live = new HashMap<>();

    private WorkerStatus a;
    private WorkerStatus b;
    private EndpointRegistry workers;
    private EngineGrpcClient grpc;
    private MasterStatusView consistency;

    @BeforeEach
    void setUp() {
        a = worker("10.0.0.1", "one");
        b = worker("10.0.0.2", "two");
        live.put(a.routingAddress(), a);
        live.put(b.routingAddress(), b);
        workers = mock(EndpointRegistry.class);
        when(workers.statusSnapshot(RoleType.VIT)).thenAnswer(call -> Map.copyOf(live));
        var endpointInstances = new java.util.IdentityHashMap<WorkerStatus, WorkerEndpoint>();
        when(workers.endpoints(
                        org.mockito.ArgumentMatchers.eq(RoleType.VIT),
                        org.mockito.ArgumentMatchers.any()))
                .thenAnswer(
                        call ->
                                live.values().stream()
                                        .map(
                                                status ->
                                                        endpointInstances.computeIfAbsent(
                                                                status, WorkerEndpoint::new))
                                        .toList());
        when(workers.getEndpoint(eq(RoleType.VIT), any()))
                .thenAnswer(
                        call -> {
                            WorkerStatus status = live.get(call.getArgument(1));
                            return status == null
                                    ? null
                                    : endpointInstances.computeIfAbsent(
                                            status, WorkerEndpoint::new);
                        });
        grpc = mock(EngineGrpcClient.class);
        consistency = mock(MasterStatusView.class);
        cacheManager = new VitWorkerCacheManager(workers);
        synchronizer = new VitWorkerCacheSynchronizer(workers, grpc, consistency, cacheManager);
        selector = new VitStrategy(cacheManager, workers);
    }

    @AfterEach
    void tearDown() {
        synchronizer.stop();
    }

    @Test
    void cacheAffinityDelegatesEqualCandidatesToReplacementStrategy() {
        snapshot(a, "a1", "image");
        snapshot(b, "b1", "image");
        var calls = new java.util.concurrent.atomic.AtomicInteger();
        var replacementStrategy = org.mockito.Mockito.spy(new VitStrategy(cacheManager, workers));
        org.mockito.Mockito.doAnswer(
                        call -> {
                            java.util.List<VitStrategy.Candidate> addresses = call.getArgument(0);

                            calls.incrementAndGet();
                            assertEquals(
                                    java.util.Set.of(a.routingAddress(), b.routingAddress()),
                                    addresses.stream()
                                            .map(candidate -> candidate.endpoint().ipPort())
                                            .collect(java.util.stream.Collectors.toSet()));
                            assertThrows(
                                    UnsupportedOperationException.class, () -> addresses.clear());
                            return addresses.stream()
                                    .filter(
                                            candidate ->
                                                    candidate
                                                            .endpoint()
                                                            .ipPort()
                                                            .equals(b.routingAddress()))
                                    .findFirst();
                        })
                .when(replacementStrategy)
                .select(any());
        var custom = replacementStrategy;
        var selected = custom.selectCache(context("image"), null);
        assertEquals(1, calls.get(), "cache routing must invoke the injected VIT strategy");
        assertEquals(b.getIp(), selected.getServerIp());
    }

    @Test
    void selectedWorkerIsRevalidatedByAddressAndGeneration() throws Exception {
        b = worker(b.getIp(), "one");
        live.put(b.getIpPort(), b);
        snapshot(a, "a1", "zero");
        snapshot(b, "b1", "one");
        assertEquals(a.getIp(), selector.selectCache(context("zero"), "one").getServerIp());
        var ctx = context("one");
        var selected = selector.selectCache(ctx, "one");
        assertEquals(b.getIp(), selected.getServerIp());
        assertEquals(b.getPort(), selected.getHttpPort());
        var mapper = new com.fasterxml.jackson.databind.ObjectMapper();
        var roundTripped =
                mapper.readValue(
                        mapper.writeValueAsBytes(selected),
                        org.flexlb.worker.status.ServerStatus.class);
        ctx.setRequest(ctx.getRequest().toBuilder().selectedVit(roundTripped).build());
        var pinned = selector.selectForRoute(ctx, "one");
        assertNotNull(pinned);
        var pinnedStatus = pinned.toServerStatus(ctx.getRequestId());
        assertEquals(b.getIp(), pinnedStatus.getServerIp());
        assertEquals(b.getPort(), pinnedStatus.getHttpPort());
        assertEquals(b.getGenerationId(), pinnedStatus.getWorkerGeneration());
        live.put(b.getIpPort(), worker(b.getIp(), "one"));
        assertNull(selector.selectForRoute(ctx, "one"));
    }

    @Test
    void workerRestartInvalidatesColdKeyPlacements() {
        snapshot(a, "a1");
        snapshot(b, "b1");
        selector.selectCache(context("cold1", "cold2"), "one");
        selector.selectCache(context("other"), "two");
        snapshot(a, "a2");
        assertEquals(
                b.getIp(),
                selector.selectCache(context("cold1", "cold2", "other"), null).getServerIp());
    }

    @Test
    void prefersGpuThenCpuThenHashOnlyAndReplacesResidency() {
        List<String> keys = List.of("image");
        tierSnapshot(a, keys, keys, List.of());
        tierSnapshot(b, keys, List.of(), keys);
        assertEquals(a.getIp(), selector.selectCache(context("image"), null).getServerIp());
        tierSnapshot(a, keys, List.of(), List.of());
        assertEquals(b.getIp(), selector.selectCache(context("image"), null).getServerIp());
        // A snapshot without the optional tier fields clears previously advertised residency.
        snapshot(b, "instance", "image");
        tierSnapshot(a, keys, List.of(), keys);
        assertEquals(a.getIp(), selector.selectCache(context("image"), null).getServerIp());
    }

    @Test
    void hashCoveragePrecedesEmbeddingCoverageAndEmbeddingCoveragePrecedesTier() {
        List<String> keys = List.of("image1", "image2");
        tierSnapshot(a, keys, List.of(), List.of());
        tierSnapshot(b, List.of("image1"), keys, List.of());
        assertEquals(
                a.getIp(), selector.selectCache(context("image1", "image2"), null).getServerIp());
        tierSnapshot(a, keys, List.of(), keys);
        tierSnapshot(b, keys, List.of("image1"), List.of());
        assertEquals(
                a.getIp(), selector.selectCache(context("image1", "image2"), null).getServerIp());
        tierSnapshot(b, keys, List.of("image1"), List.of("image2"));
        assertEquals(
                b.getIp(), selector.selectCache(context("image1", "image2"), null).getServerIp());
    }

    @Test
    void embeddingWithoutHashBeatsPendingPlacementButRespectsGroupAndHealth() {
        String selected = selector.selectCache(context("cold"), null).getServerIp();
        WorkerStatus other = selected.equals(a.getIp()) ? b : a;
        WorkerStatus pendingWorker = selected.equals(a.getIp()) ? a : b;
        tierSnapshot(other, List.of(), List.of(), List.of("cold"));
        assertEquals(other.getIp(), selector.selectCache(context("cold"), null).getServerIp());
        assertEquals(
                pendingWorker.getIp(),
                selector.selectCache(context("cold"), pendingWorker.getGroup()).getServerIp());
        live.remove(other.routingAddress());
        assertEquals(
                pendingWorker.getIp(), selector.selectCache(context("cold"), null).getServerIp());
    }

    @Test
    void rejectsInvalidTierSnapshotsWithoutDiscardingKnownResidency() {
        tierSnapshot(a, List.of(), List.of("image"), List.of());
        tierSnapshot(b, List.of(), List.of(), List.of("image"));
        tierSnapshot(a, List.of(), List.of("image"), List.of("image"));
        assertEquals(a.getIp(), selector.selectCache(context("image"), null).getServerIp());
        tierSnapshot(a, List.of(), List.of(), List.of(""));
        assertEquals(a.getIp(), selector.selectCache(context("image"), null).getServerIp());
        List<String> manyKeys = IntStream.range(0, 100_000).mapToObj(i -> "key" + i).toList();
        tierSnapshot(a, manyKeys, List.of(), List.of("extra"));
        assertEquals(a.getIp(), selector.selectCache(context("image"), null).getServerIp());
    }

    @Test
    void refreshUsesGrpcPortAndPreservesTierFields() {
        var snapshot =
                MultimodalCacheStatusPB.newBuilder()
                        .setWorkerInstance("a1")
                        .addKeys("hash")
                        .addGpuEmbeddingKeys("gpu")
                        .addCpuEmbeddingKeys("cpu")
                        .build();
        var request = CacheVersionPB.newBuilder().setNeedCacheKeys(true).build();
        when(grpc.getMultimodalCacheStatusAsync(a.getIp(), 8001, request, 2000))
                .thenReturn(
                        CompletableFuture.completedFuture(
                                CacheStatusPB.newBuilder().setMultimodalCache(snapshot).build()));
        when(grpc.getMultimodalCacheStatusAsync(b.getIp(), 8001, request, 2000))
                .thenReturn(CompletableFuture.completedFuture(CacheStatusPB.getDefaultInstance()));
        synchronizer.refresh();
        synchronizer.refresh();
        verify(grpc, times(1)).getMultimodalCacheStatusAsync(a.getIp(), 8001, request, 2000);
        verify(grpc, times(1)).getMultimodalCacheStatusAsync(b.getIp(), 8001, request, 2000);
        for (String key : List.of("hash", "gpu", "cpu")) {
            assertEquals(a.getIp(), selector.selectCache(context(key), null).getServerIp());
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void failedOrUnsupportedWorkersRetryOnlyAfterInterval() throws Exception {
        when(grpc.getMultimodalCacheStatusAsync(eq(a.getIp()), eq(8001), any(), eq(2000L)))
                .thenReturn(CompletableFuture.failedFuture(new RuntimeException("unavailable")));
        when(grpc.getMultimodalCacheStatusAsync(eq(b.getIp()), eq(8001), any(), eq(2000L)))
                .thenReturn(CompletableFuture.completedFuture(CacheStatusPB.getDefaultInstance()));
        synchronizer.refresh();
        synchronizer.refresh();
        verify(grpc, times(2)).getMultimodalCacheStatusAsync(any(), eq(8001), any(), eq(2000L));
        var field = VitWorkerCacheSynchronizer.class.getDeclaredField("attempts");
        field.setAccessible(true);
        var attempts = (Map<WorkerStatus, Long>) field.get(synchronizer);
        attempts.replaceAll((key, value) -> value - VitWorkerCacheSynchronizer.SYNC_INTERVAL_MS);
        synchronizer.refresh();
        verify(grpc, times(4)).getMultimodalCacheStatusAsync(any(), eq(8001), any(), eq(2000L));
    }

    @Test
    void expiringSnapshotDoesNotResetRecentFailedAttempt() throws Exception {
        snapshot(a, "a1", "image");
        when(grpc.getMultimodalCacheStatusAsync(any(), eq(8001), any(), eq(2000L)))
                .thenReturn(CompletableFuture.failedFuture(new RuntimeException("unavailable")));
        synchronizer.refresh();
        var prune = VitWorkerCacheManager.class.getDeclaredMethod("prune", Map.class, long.class);
        prune.setAccessible(true);
        prune.invoke(
                cacheManager,
                live,
                System.currentTimeMillis() + 2 * VitWorkerCacheSynchronizer.SYNC_INTERVAL_MS + 1);
        synchronizer.refresh();
        verify(grpc, times(2)).getMultimodalCacheStatusAsync(any(), eq(8001), any(), eq(2000L));
    }

    @Test
    void absentGrpcDirectoryKeepsKnownKeysButExplicitEmptyDirectoryClearsThem() {
        tierSnapshot(a, List.of("image"), List.of("image"), List.of());
        snapshot(b, "b1", "image");
        when(grpc.getMultimodalCacheStatusAsync(any(), eq(8001), any(), eq(2000L)))
                .thenReturn(CompletableFuture.completedFuture(CacheStatusPB.getDefaultInstance()));
        synchronizer.refresh();
        assertEquals(a.getIp(), selector.selectCache(context("image"), null).getServerIp());
        snapshot(a, "a1");
        assertEquals(b.getIp(), selector.selectCache(context("image"), null).getServerIp());
    }

    @Test
    void grpcTransportAcceptsLargeDirectoryAndReusesClientChannel() throws Exception {
        List<String> keys =
                IntStream.range(0, 100_000).mapToObj(i -> String.format("%064x", i)).toList();
        var response =
                CacheStatusPB.newBuilder()
                        .setMultimodalCache(
                                MultimodalCacheStatusPB.newBuilder()
                                        .setWorkerInstance("large-worker")
                                        .addAllKeys(keys)
                                        .addAllGpuEmbeddingKeys(keys))
                        .build();
        assertTrue(response.getSerializedSize() > 8 * 1024 * 1024);
        var received = new AtomicReference<CacheVersionPB>();
        Server server =
                NettyServerBuilder.forPort(0)
                        .addService(
                                new MultimodalRpcServiceGrpc.MultimodalRpcServiceImplBase() {
                                    @Override
                                    public void getCacheStatus(
                                            CacheVersionPB request,
                                            StreamObserver<CacheStatusPB> observer) {
                                        received.set(request);
                                        observer.onNext(response);
                                        observer.onCompleted();
                                    }
                                })
                        .addService(
                                new RpcServiceGrpc.RpcServiceImplBase() {
                                    @Override
                                    public void getCacheStatus(
                                            CacheVersionPB request,
                                            StreamObserver<CacheStatusPB> observer) {
                                        observer.onNext(response);
                                        observer.onCompleted();
                                    }
                                })
                        .build()
                        .start();
        var executor = (ThreadPoolExecutor) Executors.newFixedThreadPool(2);
        var eventLoop = new NioEventLoopGroup(1);
        var client =
                new EngineGrpcClient(
                        mock(EngineAddressResolver.class),
                        executor,
                        eventLoop,
                        mock(GrpcReporter.class),
                        1000,
                        org.mockito.Mockito.mock(
                                org.flexlb.config.cache.CacheMatchConfiguration.class));
        try {
            var request = CacheVersionPB.newBuilder().setNeedCacheKeys(true).build();
            for (int i = 0; i < 2; i++) {
                var actual =
                        client.getMultimodalCacheStatusAsync(
                                        "127.0.0.1", server.getPort(), request, 5000)
                                .join();
                assertEquals(response, actual);
                assertTrue(received.get().getNeedCacheKeys());
            }
            CompletionException error =
                    assertThrows(
                            CompletionException.class,
                            () ->
                                    client.getCacheStatusAsync(
                                                    "127.0.0.1", server.getPort(), request, 5000)
                                            .join());
            assertEquals(Status.Code.RESOURCE_EXHAUSTED, Status.fromThrowable(error).getCode());
            cacheManager.replace(a, response.getMultimodalCache());
            assertEquals(
                    a.getIp(),
                    selector.selectCache(context(keys.get(keys.size() - 1)), null).getServerIp());
        } finally {
            client.shutdownChannelPool();
            server.shutdownNow().awaitTermination(5, TimeUnit.SECONDS);
            eventLoop.shutdownGracefully(0, 5, TimeUnit.SECONDS).sync();
            executor.shutdownNow();
        }
    }

    @Test
    void prefersMostHitsAndReplacesEvictedKeys() {
        snapshot(a, "a1", "image1", "image2");
        snapshot(b, "b1", "image1");
        assertEquals(
                a.getIp(), selector.selectCache(context("image1", "image2"), null).getServerIp());
        snapshot(a, "a1");
        assertEquals(b.getIp(), selector.selectCache(context("image1"), null).getServerIp());
    }

    @Test
    void cacheAffinityNeverOverridesGroupOrHealth() {
        snapshot(a, "a1", "image");
        assertEquals(b.getIp(), selector.selectCache(context("image"), "two").getServerIp());
        live.remove(a.routingAddress());
        assertEquals(b.getIp(), selector.selectCache(context("image"), null).getServerIp());
        live.remove(b.routingAddress());
        assertFalse(selector.selectCache(context("image"), null).isSuccess());
    }

    @Test
    void concurrentColdRequestsSharePlacementButNotConfirmedOwnership() throws Exception {
        var executor = Executors.newFixedThreadPool(8);
        try {
            List<Future<String>> selections =
                    IntStream.range(0, 64)
                            .mapToObj(
                                    i ->
                                            executor.submit(
                                                    () ->
                                                            selector.selectCache(
                                                                            context("cold"), null)
                                                                    .getServerIp()))
                            .toList();
            String selected = selections.get(0).get();
            for (Future<String> selection : selections) {
                assertEquals(selected, selection.get());
            }
            WorkerStatus other = selected.equals(a.getIp()) ? b : a;
            snapshot(other, "real", "cold");
            assertEquals(other.getIp(), selector.selectCache(context("cold"), null).getServerIp());
        } finally {
            executor.shutdownNow();
        }
    }

    @Test
    void selectedVitRejectsAnEngineIndexOutsideTheRegisteredEndpoint() {
        var ctx = context("image");
        var selected = selector.selectCache(ctx, "one");
        assertEquals(a.getPhysicalIpPort(), selected.getPhysicalIpPort());
        ctx.setRequest(ctx.getRequest().toBuilder().selectedVit(selected).build());
        assertNotNull(selector.selectForRoute(ctx, "one"));

        selected.setEngineIndex(1);
        ctx.setRequest(ctx.getRequest().toBuilder().selectedVit(selected).build());
        assertNull(selector.selectForRoute(ctx, "one"));
    }

    @Test
    void rejectsStaleSnapshotAndInvalidSelectedWorker() {
        snapshot(a, "a1", "image");
        WorkerStatus replacement = worker(a.getIp(), "one");
        live.put(a.routingAddress(), replacement);
        snapshot(a, "old", "image");
        snapshot(b, "b1", "image");
        assertEquals(b.getIp(), selector.selectCache(context("image"), null).getServerIp());
        var ctx = context("image");
        var selected = selector.selectCache(ctx, "two");
        ctx.setRequest(ctx.getRequest().toBuilder().selectedVit(selected).build());
        assertNotNull(selector.selectForRoute(ctx, "two"));
        assertNull(selector.selectForRoute(ctx, "one"));
        live.remove(b.routingAddress());
        assertNull(selector.selectForRoute(ctx, null));
    }

    @Test
    void snapshotFailureKeepsKnownKeysAndLeaderChangeRefreshesImmediately() {
        snapshot(a, "a1", "image");
        when(consistency.isNeedConsistency()).thenReturn(true);
        when(consistency.isMaster()).thenReturn(false);
        synchronizer.refresh();
        verifyNoInteractions(grpc);
        when(grpc.getMultimodalCacheStatusAsync(any(), eq(8001), any(), eq(2000L)))
                .thenReturn(CompletableFuture.failedFuture(new RuntimeException("unavailable")));
        when(consistency.isMaster()).thenReturn(true);
        synchronizer.refresh();
        assertEquals(a.getIp(), selector.selectCache(context("image"), null).getServerIp());
        synchronizer.refresh();
        verify(grpc, times(2)).getMultimodalCacheStatusAsync(any(), eq(8001), any(), eq(2000L));
        when(consistency.isMaster()).thenReturn(false);
        synchronizer.refresh();
        when(consistency.isMaster()).thenReturn(true);
        synchronizer.refresh();
        verify(grpc, times(4)).getMultimodalCacheStatusAsync(any(), eq(8001), any(), eq(2000L));
    }

    @Test
    void shutdownCancelsInFlightPollingAndPreventsFurtherRefresh() throws Exception {
        var entered = new java.util.concurrent.CountDownLatch(1);
        var completed = new java.util.concurrent.CountDownLatch(1);
        var response = new CompletableFuture<CacheStatusPB>();
        response.whenComplete((value, error) -> completed.countDown());
        when(grpc.getMultimodalCacheStatusAsync(any(), eq(8001), any(), eq(2000L)))
                .thenAnswer(
                        call -> {
                            entered.countDown();
                            return response;
                        });
        synchronizer.start();
        assertTrue(entered.await(5, TimeUnit.SECONDS));
        synchronizer.stop();
        assertTrue(completed.await(5, TimeUnit.SECONDS));
        assertTrue(response.isCancelled());
        org.mockito.Mockito.clearInvocations(grpc);
        synchronizer.refresh();
        verifyNoInteractions(grpc);
    }

    @Test
    void lateRpcResponseCannotPopulateReplacementWorkerCache() throws Exception {
        var entered = new java.util.concurrent.CountDownLatch(1);
        var response = new CompletableFuture<CacheStatusPB>();
        when(grpc.getMultimodalCacheStatusAsync(eq(a.getIp()), eq(8001), any(), eq(2000L)))
                .thenAnswer(
                        call -> {
                            entered.countDown();
                            return response;
                        });
        when(grpc.getMultimodalCacheStatusAsync(eq(b.getIp()), eq(8001), any(), eq(2000L)))
                .thenReturn(CompletableFuture.completedFuture(CacheStatusPB.getDefaultInstance()));
        var executor = Executors.newSingleThreadExecutor();
        try {
            var refresh = executor.submit(synchronizer::refresh);
            assertTrue(entered.await(5, TimeUnit.SECONDS));
            WorkerStatus replacement = worker(a.getIp(), "one");
            live.put(a.routingAddress(), replacement);
            response.complete(
                    CacheStatusPB.newBuilder()
                            .setMultimodalCache(
                                    MultimodalCacheStatusPB.newBuilder()
                                            .setWorkerInstance("old")
                                            .addKeys("image"))
                            .build());
            refresh.get(5, TimeUnit.SECONDS);
            var candidate =
                    cacheManager.candidates("one", List.of("image")).get(a.routingAddress());
            assertEquals(replacement, candidate.worker());
            assertEquals(0, candidate.hashHits());
        } finally {
            response.cancel(true);
            executor.shutdownNow();
        }
    }

    @Test
    void selectionKeepsGenerationThroughCopyAndWorker() throws Exception {
        snapshot(a, "epoch-a", "image");
        var ctx = context("image");
        var selected = selector.selectCache(ctx, "one");
        var copied = org.flexlb.worker.status.ServerStatus.copyOf(selected);
        var mapper = new com.fasterxml.jackson.databind.ObjectMapper();
        assertFalse(
                mapper.writeValueAsString(new org.flexlb.worker.status.ServerStatus())
                        .contains("worker_generation"));
        copied =
                mapper.readValue(
                        mapper.writeValueAsBytes(copied),
                        org.flexlb.worker.status.ServerStatus.class);
        assertEquals(a.getGenerationId(), copied.getWorkerGeneration());
        copied.setWorkerGeneration(0);
        ctx.setRequest(ctx.getRequest().toBuilder().selectedVit(copied).build());
        assertNull(selector.selectForRoute(ctx, "one"));
        copied.setWorkerGeneration(a.getGenerationId());
        ctx.setRequest(ctx.getRequest().toBuilder().selectedVit(copied).build());
        {
            var routeSelection = selector.selectForRoute(ctx, "one");
            org.junit.jupiter.api.Assertions.assertNotNull(routeSelection);
            assertEquals(
                    a.getGenerationId(),
                    routeSelection.toServerStatus(ctx.getRequestId()).getWorkerGeneration());
        }
        live.put(a.routingAddress(), worker(a.getIp(), "one"));
        assertNull(selector.selectForRoute(ctx, "one"));
    }

    private WorkerStatus worker(String ip, String group) {
        return createDiscovered(RoleType.VIT, group, ip, 8000, 8001, "");
    }

    private RequestContext context(String... keys) {
        Request request =
                Request.builder()
                        .requestId("123")
                        .cacheAffinityKeys(List.of(keys))
                        .generateTimeout(30000L)
                        .build();
        RequestContext context = new RequestContext(new FlexlbConfig());
        context.setRequest(request);
        return context;
    }

    private void snapshot(WorkerStatus worker, String epoch, String... keys) {
        cacheManager.replace(
                worker,
                MultimodalCacheStatusPB.newBuilder()
                        .setWorkerInstance(epoch)
                        .addAllKeys(List.of(keys))
                        .build());
    }

    private void tierSnapshot(
            WorkerStatus worker, List<String> hashes, List<String> gpu, List<String> cpu) {
        cacheManager.replace(
                worker,
                MultimodalCacheStatusPB.newBuilder()
                        .setWorkerInstance("instance")
                        .addAllKeys(hashes)
                        .addAllGpuEmbeddingKeys(gpu)
                        .addAllCpuEmbeddingKeys(cpu)
                        .build());
    }
}
