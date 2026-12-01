package org.flexlb.mockengine;

import com.google.protobuf.ByteString;
import io.grpc.stub.StreamObserver;
import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.eviction.EngineCancelChannel;
import org.flexlb.balance.preemption.CancelTarget;
import org.flexlb.balance.scheduler.DefaultBatchDispatcher;
import org.flexlb.balance.scheduler.DefaultRouter;
import org.flexlb.balance.scheduler.PlacementKey;
import org.flexlb.balance.scheduler.RequestScheduler;
import org.flexlb.balance.scheduler.RequestSchedulerTestRuntime;
import org.flexlb.balance.scheduler.RouteAdmission;
import org.flexlb.balance.strategy.CostBasedPrefillStrategy;
import org.flexlb.balance.strategy.DecodeSelector;
import org.flexlb.balance.strategy.RandomStrategy;
import org.flexlb.cache.service.CacheAwareService;
import org.flexlb.config.ConfigService;
import org.flexlb.config.DecisionPolicyConfig;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.ModelMetaConfig;
import org.flexlb.config.PreemptionConfig;
import org.flexlb.config.QueueOrderingConfig;
import org.flexlb.config.VictimStage;
import org.flexlb.constant.CommonConstants;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.engine.grpc.EngineGrpcClient;
import org.flexlb.engine.grpc.EngineRpcService;
import org.flexlb.enums.PriorityPreemptionProgress;
import org.flexlb.enums.TaskPhase;
import org.flexlb.service.monitor.BatchSchedulerReporter;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.service.monitor.RequestSchedulerReporter;
import org.flexlb.sync.status.WorkerDirectory;
import org.flexlb.testfixture.TaskInfo;
import org.flexlb.testfixture.WorkerStatusResponse;
import org.flexlb.testfixture.WorkerStatusTestFixtures;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;
import java.util.function.Function;

import static org.flexlb.mockengine.MockEngineTestSupport.unary;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Shared E2E harness for the real FlexLB scheduler, eviction manager,
 * endpoint runtime, and batch dispatcher wired to an in-process Java mock
 * engine cluster.
 *
 * <p>The E2E loop: the mocked {@link EngineGrpcClient#batchEnqueueAsync} answer
 * bridges into the real {@link JavaMockEngineCluster.FastRpcService#enqueueBatch}
 * of the target port, so dispatch, fault injection, prefill→decode handoff and
 * CANCELLED completions all run through real mock-engine code. The WorkerStatus
 * pump reads real {@code getWorkerStatus} snapshots and feeds them through the
 * prepared-status transaction, closing the calibrate/settle loop exactly like
 * production polling would.
 *
 * <p>By default, {@code ConfigService}/{@code DefaultRouter}/{@code EngineGrpcClient}/reporters
 * are Mockito stand-ins — identical to the flexlb-sync unit-test harness pattern.
 * Routing-regression scenarios can opt into the production {@link DefaultRouter}
 * and endpoint-selection strategies while retaining the in-process transport.
 */
final class AutoTpmE2EHarness implements AutoCloseable {

    final FlexlbConfig config;
    final DecisionPolicyConfig fixedWindowDecision;
    final ConfigService configService = mock(ConfigService.class);
    private final java.util.concurrent.atomic.AtomicReference<Throwable> pumpFailure =
            new java.util.concurrent.atomic.AtomicReference<>();
    final DefaultRouter router = mock(DefaultRouter.class);
    final CacheAwareService cache = mock(CacheAwareService.class);
    final EngineGrpcClient grpcClient = mock(EngineGrpcClient.class);
    final BatchSchedulerReporter reporter = mock(BatchSchedulerReporter.class);
    final EngineHealthReporter healthReporter = mock(EngineHealthReporter.class);
    final RequestSchedulerReporter requestReporter = mock(RequestSchedulerReporter.class);

    final Map<Integer, JavaMockEngineCluster.FastRpcService> services = new ConcurrentHashMap<>();
    final List<JavaMockEngineCluster.FastRpcService> prefillEngines = new ArrayList<>();
    final List<JavaMockEngineCluster.FastRpcService> decodeEngines = new ArrayList<>();
    final ScheduledExecutorService engineScheduler = Executors.newScheduledThreadPool(8);

    final EndpointRegistry endpointRegistry;
    final RequestScheduler scheduler;
    final DefaultBatchDispatcher dispatcher;
    private final RequestSchedulerTestRuntime schedulerRuntime;

    /** requestIds in the order the mock engines actually received them via enqueueBatch. */
    final List<Long> engineArrivalOrder = new CopyOnWriteArrayList<>();
    /** requestId -> first enqueueBatch arrival time (nanos), for latency measurements. */
    final Map<Long, Long> engineArrivalNanos = new ConcurrentHashMap<>();

    /** Prefill index chosen by the deterministic fixture route. */
    volatile Function<BalanceContext, Integer> prefillSelector = ctx -> 0;

    private final Map<Integer, WorkerStatus> statusByPort = new ConcurrentHashMap<>();
    private final Map<Integer, String> ipPortByEnginePort = new ConcurrentHashMap<>();
    private final Map<Long, CompletableFuture<Void>> batchAckGates =
            new ConcurrentHashMap<>();
    private final Object pumpLock = new Object();
    private ScheduledExecutorService pumpExecutor;
    private final Path tempDir;
    private final long prefillMaxBatchTokensOverride;
    private final List<PeerMaster> peerMasters = new CopyOnWriteArrayList<>();

    AutoTpmE2EHarness(int basePort, int nPrefill, int nDecode,
                      String prefillFormulaMs, double decodeStepMs,
                      boolean realCancelChannel) {
        this(basePort, nPrefill, nDecode, prefillFormulaMs, decodeStepMs,
                realCancelChannel, true, defaultFixedWindowDecision(), false);
    }

    AutoTpmE2EHarness(int basePort, int nPrefill, int nDecode,
                      String prefillFormulaMs, double decodeStepMs,
                      boolean realCancelChannel, DecisionPolicyConfig decisionPolicy) {
        this(basePort, nPrefill, nDecode, prefillFormulaMs, decodeStepMs,
                realCancelChannel, true, decisionPolicy, false);
    }

    /**
     * @param autoTpm must be decided at construction time: {@code WorkerBatcher}
     *                freezes its queue comparator from the configured ordering
     *                when the endpoint is registered — flipping the switch after
     *                construction does NOT change the batch queue ordering.
     */
    AutoTpmE2EHarness(int basePort, int nPrefill, int nDecode,
                      String prefillFormulaMs, double decodeStepMs,
                      boolean realCancelChannel, boolean autoTpm) {
        this(basePort, nPrefill, nDecode, prefillFormulaMs, decodeStepMs,
                realCancelChannel, autoTpm, defaultFixedWindowDecision(), false);
    }

    AutoTpmE2EHarness(int basePort, int nPrefill, int nDecode,
                      String prefillFormulaMs, double decodeStepMs,
                      boolean realCancelChannel, boolean autoTpm,
                      DecisionPolicyConfig decisionPolicy,
                      boolean productionRouting) {
        this(basePort, nPrefill, nDecode, prefillFormulaMs, decodeStepMs, realCancelChannel,
                autoTpm, decisionPolicy, productionRouting, null);
    }

    AutoTpmE2EHarness(int basePort, int nPrefill, int nDecode,
                      String prefillFormulaMs, double decodeStepMs,
                      boolean realCancelChannel, boolean autoTpm,
                      DecisionPolicyConfig decisionPolicy, boolean productionRouting,
                      FlexlbConfig initialConfig) {
        this(basePort, nPrefill, nDecode, prefillFormulaMs, decodeStepMs, realCancelChannel,
                autoTpm, decisionPolicy, productionRouting, initialConfig, 6144);
    }

    AutoTpmE2EHarness(int basePort, int nPrefill, int nDecode,
                      String prefillFormulaMs, double decodeStepMs, boolean realCancelChannel,
                      boolean autoTpm, DecisionPolicyConfig decisionPolicy, boolean productionRouting,
                      FlexlbConfig initialConfig, int poolBlocks) {
        this(basePort, nPrefill, nDecode, prefillFormulaMs, decodeStepMs, realCancelChannel,
                autoTpm, decisionPolicy, productionRouting, initialConfig, poolBlocks, -1L);
    }

    AutoTpmE2EHarness(int basePort, int nPrefill, int nDecode,
                      String prefillFormulaMs, double decodeStepMs, boolean realCancelChannel,
                      boolean autoTpm, DecisionPolicyConfig decisionPolicy, boolean productionRouting,
                      FlexlbConfig initialConfig, int poolBlocks, long prefillMaxBatchTokensOverride) {
        this.prefillMaxBatchTokensOverride = prefillMaxBatchTokensOverride;
        this.config = initialConfig == null ? new FlexlbConfig() : initialConfig;
        this.fixedWindowDecision = decisionPolicy.getType()
                == DecisionPolicyConfig.Type.FIXED_WINDOW
                ? decisionPolicy : null;
        try {
            tempDir = Files.createTempDirectory("auto-tpm-e2e");
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        MockPerformanceModel model = model(prefillFormulaMs, decodeStepMs);
        // Sizable pools: master-dispatched traffic routes P->D through
        // role_addrs, so since the P-enqueue decode-KV reservation (20260903)
        // every in-flight request holds its D-side lease AT ENQUEUE — a
        // 100-block pool rejects past ~95 concurrent requests on the 5%
        // reserve watermark. These behavioral E2E tests treat KV capacity as
        // a non-constraint (the KV-rejection surface has dedicated tests).
        for (int i = 0; i < nPrefill; i++) {
            int port = basePort + i;
            JavaMockEngineCluster.FastRpcService svc = new JavaMockEngineCluster.FastRpcService(
                    "prefill", EngineRpcService.RoleTypePB.ROLE_TYPE_PREFILL,
                    port, services, engineScheduler, model, poolBlocks,
                    new JavaMockEngineCluster.ClusterStats());
            services.put(port, svc);
            prefillEngines.add(svc);
        }
        for (int i = 0; i < nDecode; i++) {
            int port = basePort + nPrefill + i;
            JavaMockEngineCluster.FastRpcService svc = new JavaMockEngineCluster.FastRpcService(
                    "decode", EngineRpcService.RoleTypePB.ROLE_TYPE_DECODE,
                    port, services, engineScheduler, model, poolBlocks,
                    new JavaMockEngineCluster.ClusterStats());
            services.put(port, svc);
            decodeEngines.add(svc);
        }

        // Conservative defaults; scenarios override before submitting traffic.
        // Priority ordering must be set BEFORE registerEndpoint (WorkerBatcher freezes it).
        if (initialConfig == null) {
            if (autoTpm) {
                config.queueScheduler().setOrdering(QueueOrderingConfig.priority());
            }
            config.setDispatcher(new DispatcherConfig());
            config.queueScheduler().setDecision(decisionPolicy);
        }
        // the default fixed_window algorithm reads fixedWaitMs (not windowMs):
        // hold dispatch by default so scenarios can assert stable queue state
        config.getRequestLifecycle().getRequest().setTimeoutMs(3_600_000L);
        config.getRequestLifecycle().getDecision().setLifetime(2.0);
        when(configService.loadBalanceConfig()).thenReturn(config);

        when(router.select(any(BalanceContext.class), any()))
                .thenAnswer(inv -> routeResult(inv.getArgument(0)));
        // ---- E2E bridge: mocked gRPC transport → real in-process mock engine ----
        when(grpcClient.batchEnqueueAsync(anyString(), anyInt(),
                any(EngineRpcService.EnqueueBatchRequestPB.class)))
                .thenAnswer(inv -> {
                    int port = inv.getArgument(1);
                    EngineRpcService.EnqueueBatchRequestPB request = inv.getArgument(2);
                    JavaMockEngineCluster.FastRpcService svc = services.get(port);
                    if (svc == null) {
                        return CompletableFuture.failedFuture(
                                new RuntimeException("no mock engine on port " + port));
                    }
                    request.getDpSlotsList().stream()
                            .flatMap(slot -> slot.getRequestsList().stream())
                            .forEach(in -> {
                                long rid = in.getInput().getRequestId();
                                engineArrivalOrder.add(rid);
                                engineArrivalNanos.putIfAbsent(rid, System.nanoTime());
                            });
                    CompletableFuture<EngineRpcService.EnqueueBatchResponsePB> future =
                            new CompletableFuture<>();
                    svc.enqueueBatch(request, new StreamObserver<>() {
                        private EngineRpcService.EnqueueBatchResponsePB response;

                        @Override
                        public void onNext(EngineRpcService.EnqueueBatchResponsePB value) {
                            response = value;
                        }

                        @Override
                        public void onError(Throwable t) {
                            future.completeExceptionally(t);
                        }

                        @Override
                        public void onCompleted() {
                            CompletableFuture<?>[] gates = request.getDpSlotsList().stream()
                                    .flatMap(slot -> slot.getRequestsList().stream())
                                    .map(in -> batchAckGates.get(
                                            in.getInput().getRequestId()))
                                    .filter(java.util.Objects::nonNull)
                                    .toArray(CompletableFuture<?>[]::new);
                            CompletableFuture.allOf(gates).whenComplete(
                                    (ignored, gateFailure) -> {
                                        if (gateFailure == null) {
                                            future.complete(response);
                                        } else {
                                            future.completeExceptionally(gateFailure);
                                        }
                                    });
                        }
                    });
                    return future;
                });

        dispatcher = new DefaultBatchDispatcher(grpcClient, configService, null);
        EngineCancelChannel cancelChannel = realCancelChannel
                ? new MockEngineCancelChannel(services)
                : new UnsupportedCancelStub();
        schedulerRuntime = new RequestSchedulerTestRuntime(
                configService,
                dispatcher::tryPrepareSubmission,
                reporter,
                requestReporter,
                cancelChannel);
        endpointRegistry = schedulerRuntime.endpointRegistry();
        scheduler = schedulerRuntime.scheduler();

        for (JavaMockEngineCluster.FastRpcService svc : prefillEngines) {
            registerEndpoint(RoleType.PREFILL, svc);
        }
        for (JavaMockEngineCluster.FastRpcService svc : decodeEngines) {
            registerEndpoint(RoleType.DECODE, svc);
        }
        schedulerRuntime.bindRouter(
                productionRouting ? productionRouter() : router);
    }

    // ==================== endpoint / route wiring ====================

    DecisionPolicyConfig fixedWindowDecision() {
        if (fixedWindowDecision == null) {
            throw new IllegalStateException("FIXED_WINDOW decision is not active");
        }
        return fixedWindowDecision;
    }

    private static DecisionPolicyConfig defaultFixedWindowDecision() {
        DecisionPolicyConfig decision = new DecisionPolicyConfig();
        decision.setMaxRequests(100);
        decision.setMaxCollectionWaitMs(10_000);
        return decision;
    }

    private void registerEndpoint(RoleType role, JavaMockEngineCluster.FastRpcService svc) {
        int grpcPort = svc.getGrpcPort();
        WorkerStatus ws = publishEndpoint(role, svc);
        statusByPort.put(grpcPort, ws);
        ipPortByEnginePort.put(grpcPort, ws.getIpPort());
    }

    private static int httpPort(int grpcPort) {
        return grpcPort - CommonConstants.GRPC_PORT_OFFSET;
    }

    private WorkerStatus publishEndpoint(
            RoleType role, JavaMockEngineCluster.FastRpcService svc) {
        // The migration reporter uses IP alone. Give each in-process worker a distinct
        // loopback identity when measuring how many hotspot sources actually moved work.
        String ip = Boolean.getBoolean("flexlb.multiHotspotReplay")
                ? "127.0.1." + (1 + svc.getGrpcPort() % 200) : "127.0.0.1";
        WorkerStatus status = WorkerStatus.createDiscovered(
                role, "g1", ip, httpPort(svc.getGrpcPort()), svc.getGrpcPort(), null);
        // Discovery and polling share the Engine's version sequence. A synthetic
        // version can collide with the first real response and hide completions.
        WorkerStatusResponse initial = statusResponse(role, workerStatus(svc, 0L));
        status.lock.lock();
        try {
            WorkerStatus.PreparedStatus prepared = WorkerStatusTestFixtures.prepare(status, WorkerStatusTestFixtures.observation(status, initial));
            endpointRegistry.publishPreparedEndpoint(
                    status.getIpPort(), status, prepared);
        } finally {
            status.lock.unlock();
        }
        return status;
    }

    private WorkerStatusResponse statusResponse(
            RoleType role, EngineRpcService.WorkerStatusPB snapshot) {
        WorkerStatusResponse response = new WorkerStatusResponse();
        response.setRole(role);
        response.setAlive(snapshot.getAlive());
        response.setAvailableKvCacheTokens(snapshot.getAvailableKvCache());
        response.setTotalKvCacheTokens(snapshot.getTotalKvCache());
        response.setMaxBatchTokensSize(
                role == RoleType.PREFILL && prefillMaxBatchTokensOverride >= 0L
                        ? prefillMaxBatchTokensOverride
                        : snapshot.getMaxBatchTokensSize());
        response.setMaxSeqLen(snapshot.getMaxSeqLen());
        response.setStatusVersion(snapshot.getStatusVersion());
        response.setLatestFinishedVersion(snapshot.getLatestFinishedVersion());
        Map<String, TaskInfo> running = new HashMap<>();
        for (EngineRpcService.TaskInfoPB task : snapshot.getRunningTaskInfoList()) {
            running.put(String.valueOf(task.getRequestId()), toTaskInfo(task));
        }
        response.setRunningTaskInfo(running);
        Map<String, TaskInfo> finished = new HashMap<>();
        for (EngineRpcService.TaskInfoPB task : snapshot.getFinishedTaskListList()) {
            finished.put(String.valueOf(task.getRequestId()), toTaskInfo(task));
        }
        response.setFinishedTaskInfo(finished);
        return response;
    }

    PrefillEndpoint prefillEndpoint(int index) {
        return (PrefillEndpoint) endpointRegistry.get(
                RoleType.PREFILL,
                ipPortByEnginePort.get(prefillEngines.get(index).getGrpcPort()));
    }

    DecodeEndpoint decodeEndpoint(int index) {
        return (DecodeEndpoint) endpointRegistry.get(
                RoleType.DECODE,
                ipPortByEnginePort.get(decodeEngines.get(index).getGrpcPort()));
    }

    void setDecodeKvCapacity(int index, long available, long total) {
        synchronized (pumpLock) {
            JavaMockEngineCluster.FastRpcService service = decodeEngines.get(index);
            WorkerStatus status = statusByPort.get(service.getGrpcPort());
            WorkerStatusResponse response = statusResponse(RoleType.DECODE,
                    workerStatus(service, status.appliedStatusCursor().latestFinishedTaskVersion()));
            response.setAvailableKvCacheTokens(available);
            response.setTotalKvCacheTokens(total);
            schedulerRuntime.applyStatus(status, response);
        }
    }

    /**
     * Let the mock engine accept and execute one request while withholding its
     * EnqueueBatch ACK from the dispatcher until the returned gate is closed.
     */
    AutoCloseable holdBatchAck(long requestId) {
        CompletableFuture<Void> gate = new CompletableFuture<>();
        if (batchAckGates.putIfAbsent(requestId, gate) != null) {
            throw new IllegalStateException(
                    "batch ACK is already gated for request " + requestId);
        }
        return () -> {
            if (batchAckGates.remove(requestId, gate)) {
                gate.complete(null);
            }
        };
    }

    void allowPreemption(VictimStage first, VictimStage... additional) {
        PreemptionConfig preemption = new PreemptionConfig();
        EnumSet<VictimStage> stages = EnumSet.of(first, additional);
        preemption.setAllowedVictimStages(stages);
        config.priorityOrdering().setPreemption(preemption);
    }

    private ServerStatus prefillServer(int index, long requestId) {
        int grpcPort = prefillEngines.get(index).getGrpcPort();
        return server(
                RoleType.PREFILL, "127.0.0.1", httpPort(grpcPort), grpcPort, requestId);
    }

    private ServerStatus decodeServer(int index, long requestId) {
        int grpcPort = decodeEngines.get(index).getGrpcPort();
        return server(
                RoleType.DECODE, "127.0.0.1", httpPort(grpcPort), grpcPort,
                requestId);
    }

    /**
     * Deterministic full-route stand-in for queue tests. Transient Decode
     * capacity is deliberately not filtered here: production queue routing
     * selects a physically valid winner first, and the commit boundary turns
     * an exact capacity miss into either a wait or a preemption transaction.
     */
    Response defaultRoute(BalanceContext ctx) {
        int prefillIndex = prefillSelector.apply(ctx);
        ServerStatus prefill = prefillServer(prefillIndex, Long.parseLong(ctx.getRequestId()));
        Response response = new Response();
        response.setSuccess(true);
        response.setServerStatus(List.of(
                prefill,
                decodeServer(0, Long.parseLong(ctx.getRequestId()))));
        return response;
    }

    private PlacementResult<RouteAdmission, PlacementKey> routeResult(BalanceContext context) {
        return schedulerRuntime.routeResult(context, defaultRoute(context));
    }

    private DefaultRouter productionRouter() {
        WorkerDirectory workers = new WorkerDirectory(endpointRegistry);
        when(cache.findMatchingEngines(any(), any(), any()))
                .thenReturn(Map.of());
        ModelMetaConfig modelMeta = mock(ModelMetaConfig.class);
        when(modelMeta.requiredRoles()).thenReturn(
                List.of(RoleType.DECODE, RoleType.PREFILL));
        return new DefaultRouter(
                new CostBasedPrefillStrategy(
                        workers, cache, healthReporter),
                new DecodeSelector(workers),
                new RandomStrategy(workers),
                configService,
                modelMeta);
    }

    private static ServerStatus server(
            RoleType role, String ip, int httpPort, int grpcPort, long requestId) {
        ServerStatus status = new ServerStatus();
        status.setSuccess(true);
        status.setRole(role);
        status.setServerIp(ip);
        status.setHttpPort(httpPort);
        status.setGrpcPort(grpcPort);
        status.setDpRank(0);
        status.setGroup("g1");
        status.setRequestId(String.valueOf(requestId));
        return status;
    }

    // ==================== request construction ====================

    BalanceContext context(long requestId, int priority) {
        return context(requestId, priority, 128, 8);
    }

    BalanceContext context(long requestId, int priority, long seqLen, int maxNewTokens) {
        Request request = new Request();
        request.setRequestId(String.valueOf(requestId));
        request.setSeqLen(seqLen);
        request.setMaxNewTokens(maxNewTokens);
        request.setNumBeams(1);
        request.setModel("test-model");
        request.setPriority(priority);

        BalanceContext ctx = new BalanceContext(config);
        ctx.setRequest(request);
        ctx.setGenerateInputPb(
                ByteString.copyFrom(generateInputBytes(requestId, (int) seqLen, maxNewTokens)));
        // Mirror production admission with immutable request scheduling metadata.
        // A 30 s request lifetime avoids accidental expiry during eviction tests.
        ctx.setSchedulingMetadata(SchedulingMetadata.explicit(
                priority, ctx.getStartTime() + 30_000));
        return ctx;
    }

    static byte[] generateInputBytes(long requestId, int inputTokens, int maxNewTokens) {
        EngineRpcService.GenerateInputPB.Builder input = EngineRpcService.GenerateInputPB.newBuilder()
                .setRequestId(requestId)
                .setGenerateConfig(EngineRpcService.GenerateConfigPB.newBuilder()
                        .setMaxNewTokens(maxNewTokens)
                        .build());
        for (int token = 0; token < inputTokens; token++) {
            input.addTokenIds(token);
        }
        return input.build().toByteArray();
    }

    // ==================== WorkerStatus pump (engine → scheduler feedback) ====================

    /**
     * One pump round: read the real WorkerStatus of every mock engine and feed
     * it into the scheduler + decode endpoint calibrate, advancing the
     * per-engine finished-version cursor exactly like production polling.
     */
    void pumpOnce() {
        synchronized (pumpLock) {
            for (JavaMockEngineCluster.FastRpcService svc : services.values()) {
                pumpEngine(svc);
            }
            for (PeerMaster peer : peerMasters) {
                peer.pumpOnce();
            }
        }
    }

    /** Attach an additional independent FlexLB Master sharing the exact same mock engine cluster. */
    PeerMaster attachPeerMaster(FlexlbConfig peerConfig) {
        PeerMaster peer = new PeerMaster(peerConfig);
        peerMasters.add(peer);
        return peer;
    }

    final class PeerMaster implements AutoCloseable {
        final FlexlbConfig peerConfig;
        final ConfigService peerConfigService = mock(ConfigService.class);
        final CacheAwareService peerCache = mock(CacheAwareService.class);
        final EngineHealthReporter peerHealthReporter = mock(EngineHealthReporter.class);
        final BatchSchedulerReporter peerReporter = mock(BatchSchedulerReporter.class);
        final RequestSchedulerReporter peerRequestReporter = mock(RequestSchedulerReporter.class);
        final DefaultBatchDispatcher peerDispatcher;
        final RequestSchedulerTestRuntime peerRuntime;
        final EndpointRegistry peerEndpointRegistry;
        final RequestScheduler peerScheduler;
        private final Map<Integer, WorkerStatus> peerStatusByPort = new ConcurrentHashMap<>();
        private final Map<Integer, String> peerIpPortByEnginePort = new ConcurrentHashMap<>();

        PeerMaster(FlexlbConfig peerConfig) {
            this.peerConfig = peerConfig;
            peerConfig.getRequestLifecycle().getRequest().setTimeoutMs(3_600_000L);
            peerConfig.getRequestLifecycle().getDecision().setLifetime(2.0);
            when(peerConfigService.loadBalanceConfig()).thenReturn(peerConfig);
            peerDispatcher = new DefaultBatchDispatcher(grpcClient, peerConfigService, null);
            peerRuntime = new RequestSchedulerTestRuntime(
                    peerConfigService,
                    peerDispatcher::tryPrepareSubmission,
                    peerReporter,
                    peerRequestReporter,
                    new UnsupportedCancelStub());
            peerEndpointRegistry = peerRuntime.endpointRegistry();
            peerScheduler = peerRuntime.scheduler();
            for (JavaMockEngineCluster.FastRpcService svc : prefillEngines) {
                registerPeerEndpoint(RoleType.PREFILL, svc);
            }
            for (JavaMockEngineCluster.FastRpcService svc : decodeEngines) {
                registerPeerEndpoint(RoleType.DECODE, svc);
            }
            WorkerDirectory workers = new WorkerDirectory(peerEndpointRegistry);
            when(peerCache.findMatchingEngines(any(), any(), any())).thenReturn(Map.of());
            ModelMetaConfig modelMeta = mock(ModelMetaConfig.class);
            when(modelMeta.requiredRoles()).thenReturn(List.of(RoleType.DECODE, RoleType.PREFILL));
            peerRuntime.bindRouter(new DefaultRouter(
                    new CostBasedPrefillStrategy(workers, peerCache, peerHealthReporter),
                    new DecodeSelector(workers),
                    new RandomStrategy(workers),
                    peerConfigService,
                    modelMeta));
        }

        private void registerPeerEndpoint(RoleType role, JavaMockEngineCluster.FastRpcService svc) {
            int grpcPort = svc.getGrpcPort();
            String ip = Boolean.getBoolean("flexlb.multiHotspotReplay")
                    ? "127.0.1." + (1 + grpcPort % 200) : "127.0.0.1";
            WorkerStatus status = WorkerStatus.createDiscovered(
                    role, "g1", ip, httpPort(grpcPort), grpcPort, null);
            WorkerStatusResponse initial = statusResponse(role, workerStatus(svc, 0L));
            status.lock.lock();
            try {
                WorkerStatus.PreparedStatus prepared = WorkerStatusTestFixtures.prepare(
                        status, WorkerStatusTestFixtures.observation(status, initial));
                peerEndpointRegistry.publishPreparedEndpoint(status.getIpPort(), status, prepared);
            } finally {
                status.lock.unlock();
            }
            peerStatusByPort.put(grpcPort, status);
            peerIpPortByEnginePort.put(grpcPort, status.getIpPort());
        }

        PrefillEndpoint prefillEndpoint(int index) {
            return (PrefillEndpoint) peerEndpointRegistry.get(
                    RoleType.PREFILL,
                    peerIpPortByEnginePort.get(prefillEngines.get(index).getGrpcPort()));
        }

        void pumpOnce() {
            for (JavaMockEngineCluster.FastRpcService svc : services.values()) {
                WorkerStatus status = peerStatusByPort.get(svc.getGrpcPort());
                EngineRpcService.WorkerStatusPB snapshot = workerStatus(
                        svc, status.appliedStatusCursor().latestFinishedTaskVersion());
                RoleType role = decodeEngines.contains(svc) ? RoleType.DECODE : RoleType.PREFILL;
                peerRuntime.applyStatus(status, statusResponse(role, snapshot));
            }
        }

        @Override
        public void close() {
            peerRuntime.close();
            peerDispatcher.shutdown();
        }
    }

    void pumpPrefillOnce(int index) {
        synchronized (pumpLock) {
            pumpEngine(prefillEngines.get(index));
        }
    }

    void pumpDecodeOnce(int index) {
        synchronized (pumpLock) {
            pumpEngine(decodeEngines.get(index));
        }
    }

    private void pumpEngine(JavaMockEngineCluster.FastRpcService svc) {
        WorkerStatus status = statusByPort.get(svc.getGrpcPort());
        // Only the canonical applied cursor acknowledges completions. Rejected
        // or same-version snapshots leave records available for the next poll.
        EngineRpcService.WorkerStatusPB snapshot = workerStatus(
                svc, status.appliedStatusCursor().latestFinishedTaskVersion());
        RoleType role = decodeEngines.contains(svc) ? RoleType.DECODE : RoleType.PREFILL;
        schedulerRuntime.applyStatus(status, statusResponse(role, snapshot));
    }

    static TaskInfo toTaskInfo(EngineRpcService.TaskInfoPB task) {
        TaskInfo info = new TaskInfo();
        info.setRequestId(task.getRequestId());
        info.setInputLength(task.getInputLength());
        info.setPrefixLength(task.getPrefixLength());
        info.setBatchId(task.getBatchId());
        info.setErrorCode(task.getErrorInfo().getErrorCode());
        info.setErrorMessage(task.getErrorInfo().getErrorMessage());
        info.setEndTimeMs(task.getEndTimeMs());
        if (task.getPriorityPreemptionProgress()
                == EngineRpcService.PriorityPreemptionProgressPB.PRIORITY_PREEMPTION_CANCELING) {
            info.setPriorityPreemptionProgress(PriorityPreemptionProgress.CANCELING);
        } else if (task.getPriorityPreemptionProgress()
                == EngineRpcService.PriorityPreemptionProgressPB.PRIORITY_PREEMPTION_CANCELED) {
            info.setPriorityPreemptionProgress(PriorityPreemptionProgress.CANCELED);
        }
        if (task.getPhase() == EngineRpcService.TaskPhase.TASK_PHASE_RUNNING) {
            info.setPhase(TaskPhase.RUNNING);
        } else if (task.getPhase() == EngineRpcService.TaskPhase.TASK_PHASE_RECEIVED) {
            info.setPhase(TaskPhase.RECEIVED);
        }
        return info;
    }

    static EngineRpcService.WorkerStatusPB workerStatus(
            JavaMockEngineCluster.FastRpcService svc, long sinceVersion) {
        return unary(observer -> svc.getWorkerStatus(
                EngineRpcService.StatusVersionPB.newBuilder()
                        .setLatestFinishedVersion(sinceVersion)
                        .build(),
                observer));
    }

    void startAutoPump(long intervalMs) {
        if (pumpExecutor != null) {
            return;
        }
        pumpExecutor = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "e2e-worker-status-pump");
            t.setDaemon(true);
            return t;
        });
        pumpExecutor.scheduleWithFixedDelay(() -> {
            try {
                pumpOnce();
            } catch (Throwable failure) {
                pumpFailure.compareAndSet(null, failure);
            }
        }, intervalMs, intervalMs, TimeUnit.MILLISECONDS);
    }

    void assertAutoPumpHealthy() {
        Throwable failure = pumpFailure.get();
        if (failure != null) {
            throw new AssertionError("WorkerStatus pump failed", failure);
        }
    }

    void stopAutoPump() {
        if (pumpExecutor != null) {
            pumpExecutor.shutdownNow();
            pumpExecutor = null;
        }
    }

    // ==================== misc helpers ====================

    static void await(BooleanSupplier condition, long timeoutMs, String message)
            throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs);
        while (System.nanoTime() < deadline) {
            if (condition.getAsBoolean()) {
                return;
            }
            Thread.sleep(5);
        }
        throw new AssertionError("await timed out: " + message);
    }

    private MockPerformanceModel model(String prefillFormulaMs, double decodeStepMs) {
        try {
            return MockEngineTestSupport.performanceModel(
                    tempDir, prefillFormulaMs, 1.0, decodeStepMs);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    @Override
    public void close() {
        stopAutoPump();
        for (PeerMaster peer : peerMasters) {
            peer.close();
        }
        peerMasters.clear();
        schedulerRuntime.close();
        dispatcher.shutdown();
        for (JavaMockEngineCluster.FastRpcService svc : services.values()) {
            svc.shutdown();
        }
        engineScheduler.shutdownNow();
    }

    /** Test-local fail-closed cancel transport for non-preemption scenarios. */
    private static final class UnsupportedCancelStub
            implements EngineCancelChannel {
        @Override
        public boolean isSupported(DecodeEndpoint endpoint) {
            return false;
        }

        @Override
        public CompletableFuture<CancelAck> cancel(
                CancelTarget target, String requestId, long timeoutMs) {
            return CompletableFuture.completedFuture(
                    CancelAck.UNSUPPORTED);
        }
    }
}
