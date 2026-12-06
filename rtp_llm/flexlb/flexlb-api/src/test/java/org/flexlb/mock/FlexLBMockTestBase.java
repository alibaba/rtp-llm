package org.flexlb.mock;

import io.netty.channel.nio.NioEventLoopGroup;
import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.schedule.EngineRequestCanceller;
import org.flexlb.balance.schedule.RequestContext;
import org.flexlb.balance.schedule.RequestLifecycle;
import org.flexlb.balance.schedule.RequestRoute;
import org.flexlb.balance.schedule.RequestSchedulerTestRuntime;
import org.flexlb.balance.schedule.SchedulerTestServices;
import org.flexlb.balance.schedule.SchedulingMetadata;
import org.flexlb.balance.strategy.CostBasedPrefillStrategy;
import org.flexlb.balance.strategy.DecodeStrategy;
import org.flexlb.balance.strategy.EncoderStrategy;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.VitStrategy;
import org.flexlb.cache.VitWorkerCacheManager;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.cache.metrics.CacheMetricsReporter;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.InternalRuntimeSettings;
import org.flexlb.config.service.ModelMetaConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.util.metrics.GrpcReporter;
import org.flexlb.util.metrics.NoOpFlexMonitor;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.rpc.EngineAddressResolver;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.flexlb.worker.rpc.protocol.EngineRpcService;
import org.flexlb.worker.status.ServerStatus;
import org.flexlb.worker.status.WorkerStatus;
import org.flexlb.worker.status.WorkerStatusResponse;
import org.flexlb.worker.status.WorkerStatusTestSupport;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

import static org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;
import static org.mockito.Mockito.withSettings;

/**
 * Base class for mock-worker integration tests.
 *
 * <p>Sets up a real {@link RequestLifecycle} backed by a real
 * {@link EngineGrpcClient} that creates real Netty gRPC channels to
 * mock workers.  No Spring Boot context, no model loading, no GPU.
 *
 * <p>Subclasses call {@link #setupWorkers} in {@code @BeforeEach} (or
 * rely on the default), then use {@link #submitRequest(long)} and
 *
 * <p>Architecture:
 * <pre>
 * Real RequestLifecycle (test-only composition root)
 *   ├── Real EngineRequestCanceller
 *   │     └── Real EngineGrpcClient (real Netty channels)
 *   │           ↕  real gRPC (Netty)
 *   │     MockPrefillWorker (gRPC server, no model)
 *   │     MockDecodeWorker  (gRPC server, no model)
 *   ├── Real EndpointRegistry
 *   └── Mock RequestRouteSelector (returns mock worker addresses)
 * </pre>
 */
public abstract class FlexLBMockTestBase {
    private static final Logger log = LoggerFactory.getLogger(FlexLBMockTestBase.class);

    /**
     * Addressable logical endpoints: one subnet per 254 endpoints.
     */
    private static final int LOGICAL_WORKER_INDEX_LIMIT = 254 * 254;

    // ==================== Managed resources ====================
    protected MockPrefillWorker mockPrefillWorker;
    protected MockDecodeWorker mockDecodeWorker;
    protected RequestLifecycle scheduler;
    protected EndpointRegistry endpointRegistry;
    protected FlexlbConfig config;
    protected ConfigService configService;
    protected RequestRouteSelector router;
    protected EngineGrpcClient grpcClient;
    protected EngineRequestCanceller dispatcher;
    protected DeliveryMetricsReporter reporter;
    protected EndpointRegistry engineWorkerStatus;
    protected RequestSchedulerTestRuntime schedulerRuntime;
    private NioEventLoopGroup eventLoopGroup;
    private ThreadPoolExecutor grpcExecutor;

    // Additional prefill workers started by tests (for multi-worker scenarios)
    private final List<MockPrefillWorker> additionalPrefillWorkers = new ArrayList<>();
    private final List<String> additionalPrefillIpPorts = new ArrayList<>();
    private final List<String> additionalDecodeIpPorts = new ArrayList<>();

    // ==================== Worker addresses (set by setupWorkers) ====================
    protected String prefillIp;

    protected int prefillHttpPort;
    protected int prefillGrpcPort;

    protected String prefillIpPort;
    protected String decodeIp;

    protected int decodeHttpPort;
    protected int decodeGrpcPort;

    protected String decodeIpPort;

    // ==================== Lifecycle ====================
    /**
     * Start mock workers and wire up the scheduler.  Override
     * {@link #createPrefillBehavior()} and {@link #createDecodeBehavior()}
     * to customize worker behavior.
     */
    @BeforeEach
    public void setUpBase() throws Exception {
        // 1. Start mock workers
        mockPrefillWorker = new MockPrefillWorker(createPrefillBehavior());
        mockPrefillWorker.start(0);
        prefillGrpcPort = mockPrefillWorker.getPort();
        prefillHttpPort = prefillGrpcPort - 1;
        prefillIp = "127.0.0.1";
        prefillIpPort = prefillIp + ":" + prefillHttpPort;

        mockDecodeWorker = new MockDecodeWorker(createDecodeBehavior());
        mockDecodeWorker.start(0);
        decodeGrpcPort = mockDecodeWorker.getPort();
        decodeHttpPort = decodeGrpcPort - 1;
        decodeIp = "127.0.0.1";
        decodeIpPort = decodeIp + ":" + decodeHttpPort;

        log.info(
                "Mock workers started: prefill=127.0.0.1:{}(grpc={}), decode=127.0.0.1:{}(grpc={})",
                prefillHttpPort,
                prefillGrpcPort,
                decodeHttpPort,
                decodeGrpcPort);

        // 2. Create config
        config = createConfig();
        // These tests need config values, not an ever-growing history of config reads.
        configService = mock(ConfigService.class, withSettings().stubOnly());
        when(configService.loadBalanceConfig()).thenReturn(config);

        // 3. Create gRPC infrastructure
        InternalRuntimeSettings runtime = config.getInternalRuntime();
        eventLoopGroup = new NioEventLoopGroup(runtime.getGrpcClientEventLoopThreads());
        grpcExecutor =
                new ThreadPoolExecutor(
                        runtime.getGrpcClientExecutorThreads(),
                        runtime.getGrpcClientExecutorThreads(),
                        60L,
                        TimeUnit.SECONDS,
                        new LinkedBlockingQueue<>(runtime.getGrpcClientExecutorQueueCapacity()));

        EngineAddressResolver nameResolver = org.mockito.Mockito.mock(EngineAddressResolver.class);
        GrpcReporter grpcReporter = new GrpcReporter(new NoOpFlexMonitor());
        grpcClient =
                new EngineGrpcClient(
                        nameResolver,
                        grpcExecutor,
                        eventLoopGroup,
                        grpcReporter,
                        1_000,
                        org.mockito.Mockito.mock(
                                org.flexlb.config.cache.CacheMatchConfiguration.class));

        // 4. Reporter is a constructor dependency of the shared delivery dispatcher.
        reporter = createDeliveryMetricsReporter();

        // 5. Create real dispatcher
        dispatcher = new EngineRequestCanceller(grpcClient);

        // 6. Compose the real request lifecycle and endpoint runtime. The
        // router is bound after endpoints and the registry-backed status view
        // exist, matching production's constructor graph without reopening it.
        schedulerRuntime =
                new RequestSchedulerTestRuntime(
                        configService,
                        dispatcher,
                        reporter,
                        createRequestSchedulerReporter(),
                        grpcClient);
        endpointRegistry = schedulerRuntime.endpointRegistry();
        scheduler = schedulerRuntime.entry();

        // 7. Engine status is mocked by default; E2E subclasses can use the real registry-backed
        // view.
        engineWorkerStatus = endpointRegistry;

        // 8. Build WorkerStatus for prefill and decode mock workers
        WorkerEndpoint prefillEndpoint =
                publishEndpoint(
                        RoleType.PREFILL,
                        prefillIp,
                        prefillHttpPort,
                        prefillGrpcPort,
                        0L,
                        1_000_000L,
                        2_000_000L);

        WorkerEndpoint decodeEndpoint =
                publishEndpoint(
                        RoleType.DECODE,
                        decodeIp,
                        decodeHttpPort,
                        decodeGrpcPort,
                        0L,
                        1_000_000L,
                        2_000_000L);

        WorkerStatus prefillWs = prefillEndpoint.getStatus();
        WorkerStatus decodeWs = decodeEndpoint.getStatus();

        // 11. Fixed routing by default; E2E subclasses can install production routing.
        router = createRouter();
        schedulerRuntime.bindRouter(router);

        // 12. Publish discovered status in the fixture's directory.
        discover(prefillWs);
        discover(decodeWs);
        publishCancellationReports(mockPrefillWorker, prefillWs);
        publishCancellationReports(mockDecodeWorker, decodeWs);
    }

    @AfterEach
    public void tearDownBase() {
        // Stop scheduler-owned work before tearing down its dispatcher or workers.
        Throwable shutdownFailure = null;
        try {
            if (schedulerRuntime != null) {
                schedulerRuntime.close();
            }
        } catch (Throwable failure) {
            shutdownFailure = failure;
        }

        // Stop additional prefill workers started by tests.
        for (MockPrefillWorker worker : additionalPrefillWorkers) {
            worker.stop();
        }
        additionalPrefillWorkers.clear();
        additionalPrefillIpPorts.clear();
        additionalDecodeIpPorts.clear();

        if (mockPrefillWorker != null) {
            mockPrefillWorker.stop();
        }
        if (mockDecodeWorker != null) {
            mockDecodeWorker.stop();
        }
        if (grpcClient != null) {
            grpcClient.shutdownChannelPool();
        }
        if (grpcExecutor != null) {
            grpcExecutor.shutdownNow();
            try {
                grpcExecutor.awaitTermination(2, TimeUnit.SECONDS);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
            }
        }
        if (eventLoopGroup != null) {
            eventLoopGroup.shutdownGracefully(0, 2, TimeUnit.SECONDS).syncUninterruptibly();
        }
        if (shutdownFailure != null) {
            throw new AssertionError("scheduler cleanup failed", shutdownFailure);
        }
    }

    // ==================== Override points ====================
    /**
     * Override to configure prefill worker behavior.
     * Default: immediate response, no failures.
     */
    protected MockWorkerBehavior createPrefillBehavior() {
        return MockWorkerBehavior.builder().build();
    }

    /**
     * Override to configure decode worker behavior.
     * Default: immediate response, no failures.
     */
    protected MockWorkerBehavior createDecodeBehavior() {
        return MockWorkerBehavior.builder().build();
    }

    protected final RequestRouteSelector createProductionRouter(ModelMetaConfig meta) {
        return new RequestRouteSelector(
                endpointRegistry,
                new CostBasedPrefillStrategy(
                        configService,
                        endpointRegistry,
                        mock(CacheAwareService.class),
                        mock(CacheMetricsReporter.class)),
                new DecodeStrategy(configService, endpointRegistry),
                new VitStrategy(mock(VitWorkerCacheManager.class), endpointRegistry),
                new EncoderStrategy(configService, endpointRegistry),
                meta);
    }

    protected RequestRouteSelector createRouter() {
        RequestRouteSelector fixedRouter = mock(RequestRouteSelector.class);
        when(fixedRouter.selectAndRegister(any(RequestContext.class), any()))
                .thenAnswer(
                        inv -> {
                            RequestContext ctx = inv.getArgument(0);
                            return schedulerRuntime.routeResult(
                                    ctx, successRoute(Long.parseLong(ctx.getRequestId())));
                        });
        return fixedRouter;
    }

    /**
     * Build the exact pinned queue admission for a fixture response.
     */
    protected final org.flexlb.balance.strategy.SelectionResult<
                    RequestRoute, org.flexlb.worker.endpoint.CapacityKey>
            routeResult(RequestContext context, Response response) {
        return schedulerRuntime.routeResult(context, response);
    }

    protected DeliveryMetricsReporter createDeliveryMetricsReporter() {
        return mock(DeliveryMetricsReporter.class);
    }

    protected RequestSchedulerReporter createRequestSchedulerReporter() {
        return mock(RequestSchedulerReporter.class);
    }

    protected org.flexlb.balance.schedule.RequestRepository requestRegistry() {
        return schedulerRuntime.requestRegistry();
    }

    protected long enqueueTimeoutMillis() {
        return 5_000L;
    }

    protected FlexlbConfig createConfig() {
        FlexlbConfig cfg = org.flexlb.mock.TestFlexlbConfigs.create();
        return cfg;
    }

    // ==================== Helper: submit ====================
    /**
     * Submit a request with the given ID and default seq_len=128.
     */
    protected CompletableFuture<Response> submitRequest(long requestId) {
        return SchedulerTestServices.entry(scheduler).submit(createRequestContext(requestId));
    }

    // ==================== Internal: RequestContext construction ====================
    protected RequestContext createRequestContext(long requestId) {
        return createRequestContext(requestId, 128);
    }

    protected RequestContext createRequestContext(String requestId) {
        return createRequestContext(requestId, 128);
    }

    protected RequestContext createRequestContext(long requestId, long seqLen) {
        var context = createRequestContext(Long.toString(requestId), seqLen);

        return context;
    }

    /**
     * Submit a request with the given ID and seq_len.
     */
    protected CompletableFuture<Response> submitRequest(long requestId, long seqLen) {
        return SchedulerTestServices.entry(scheduler)
                .submit(createRequestContext(requestId, seqLen));
    }

    // ==================== Helper: endpoint accessors ====================
    protected PrefillEndpoint getPrefillEndpoint() {
        return (PrefillEndpoint)
                endpointRegistry.getEndpoint(RoleType.PREFILL, prefillIpPort + "@0");
    }

    // ==================== Helper: multi-worker support ====================
    /**
     * Start an additional mock prefill worker and register it in the EndpointRegistry.
     *
     * <p>The worker is automatically stopped in {@code @AfterEach}.  Tests can use
     * {@link #workerIpPort(MockWorker)} to get the worker's {@code ip:httpPort} key
     * for routing and endpoint lookups.
     *
     * @param behavior behavior configuration for the new worker
     * @return the started {@link MockPrefillWorker}
     */
    protected MockPrefillWorker addPrefillWorker(MockWorkerBehavior behavior) throws IOException {
        return addPrefillWorker(behavior, 0);
    }

    /**
     * Start an additional Prefill worker; port 0 asks the OS to allocate its gRPC port.
     */
    protected MockPrefillWorker addPrefillWorker(MockWorkerBehavior behavior, int grpcPort)
            throws IOException {
        MockPrefillWorker worker = new MockPrefillWorker(behavior);
        worker.start(grpcPort);
        additionalPrefillWorkers.add(worker);
        int actualGrpcPort = worker.getPort();
        int httpPort = actualGrpcPort - 1;
        String ip = "127.0.0.1";
        String ipPort = ip + ":" + httpPort;

        WorkerEndpoint endpoint =
                publishEndpoint(
                        RoleType.PREFILL, ip, httpPort, actualGrpcPort, 0L, 1_000_000L, 2_000_000L);

        WorkerStatus ws = endpoint.getStatus();
        discover(ws);
        publishCancellationReports(worker, ws);

        additionalPrefillIpPorts.add(ipPort);

        log.info("Additional prefill worker started: {} (grpc={})", ipPort, actualGrpcPort);
        return worker;
    }

    protected final WorkerEndpoint publishEndpoint(
            RoleType role,
            String ip,
            int httpPort,
            int grpcPort,
            long dpRank,
            long availableKv,
            long totalKv) {
        WorkerStatus status =
                createDiscovered(role, workerGroup(dpRank), ip, httpPort, grpcPort, null);
        WorkerStatusResponse initial = workerStatusResponse(role, dpRank, availableKv, totalKv, 1L);
        status.lock.lock();
        try {
            WorkerStatusTestSupport.recordSuccessfulPoll(status, true);
            WorkerStatus.PreparedStatus prepared =
                    status.prepareStatus(
                            WorkerStatusTestSupport.freezeStatusResponse(status, initial));
            return endpointRegistry
                    .updateEndpoint(status.routingAddress(), status, prepared)
                    .endpoint();
        } finally {
            status.lock.unlock();
        }
    }

    protected String workerGroup(long dpRank) {
        return "test-group";
    }

    /**
     * Get the {@code ip:httpPort} string for a mock worker (for routing/endpoint lookup).
     */
    protected static String workerIpPort(MockWorker worker) {
        return "127.0.0.1:" + worker.getHttpPort();
    }

    /**
     * Return every live prefill mock used by the current fixture.
     */
    protected List<MockPrefillWorker> allPrefillWorkers() {
        List<MockPrefillWorker> workers = new ArrayList<>(additionalPrefillWorkers.size() + 1);
        workers.add(mockPrefillWorker);
        workers.addAll(additionalPrefillWorkers);
        return List.copyOf(workers);
    }

    /**
     * Add a Prefill endpoint without starting a server. Frontend-delivery tests only
     * return its route metadata; the Master does not contact Prefill before replying.
     */
    protected PrefillEndpoint addLogicalPrefillEndpoint(int workerIndex) {
        if (workerIndex <= 0 || workerIndex > LOGICAL_WORKER_INDEX_LIMIT) {
            throw new IllegalArgumentException(
                    "logical prefill worker index must be in [1, "
                            + LOGICAL_WORKER_INDEX_LIMIT
                            + "]");
        }
        String ip = "198.19." + (workerIndex - 1) / 254 + "." + ((workerIndex - 1) % 254 + 1);
        int httpPort = 60_000;
        int grpcPort = httpPort + 1;
        String ipPort = ip + ":" + httpPort;

        PrefillEndpoint endpoint =
                (PrefillEndpoint)
                        publishEndpoint(
                                RoleType.PREFILL,
                                ip,
                                httpPort,
                                grpcPort,
                                workerIndex,
                                1_000_000_000L,
                                2_000_000_000L);

        WorkerStatus ws = endpoint.getStatus();
        discover(ws);
        additionalPrefillIpPorts.add(ipPort);
        return endpoint;
    }

    /**
     * Add a decode endpoint without starting a server. The Master schedule path only
     * selects decode metadata; it does not contact decode before returning the ACK.
     */
    protected DecodeEndpoint addLogicalDecodeEndpoint(int workerIndex) {
        if (workerIndex <= 0 || workerIndex > LOGICAL_WORKER_INDEX_LIMIT) {
            throw new IllegalArgumentException(
                    "logical decode worker index must be in [1, "
                            + LOGICAL_WORKER_INDEX_LIMIT
                            + "]");
        }
        // RFC 2544 benchmarking block, spread over subnets so a production-sized
        // decode fleet still gets one distinct address per endpoint.
        String ip = "198.18." + (workerIndex - 1) / 254 + "." + ((workerIndex - 1) % 254 + 1);
        int httpPort = 61_000;
        int grpcPort = httpPort + 1;
        String ipPort = ip + ":" + httpPort;

        DecodeEndpoint endpoint =
                (DecodeEndpoint)
                        publishEndpoint(
                                RoleType.DECODE,
                                ip,
                                httpPort,
                                grpcPort,
                                workerIndex,
                                1_000_000_000L,
                                2_000_000_000L);

        WorkerStatus ws = endpoint.getStatus();
        discover(ws);
        additionalDecodeIpPorts.add(ipPort);
        return endpoint;
    }

    /**
     * Apply one strictly newer response through the production transaction.
     */
    protected final void applyWorkerStatusResponse(
            WorkerStatus status, WorkerStatusResponse response) {
        schedulerRuntime.applyStatus(status, response);
    }

    /**
     * Apply one already immutable gRPC status observation.
     */
    protected final void applyWorkerStatusObservation(
            WorkerStatus status, WorkerStatus.StatusObservation observation) {
        schedulerRuntime.applyStatus(status, observation);
    }

    /**
     * Publish a synthetic Decode capacity observation for integration setup.
     */
    protected final void publishDecodeCapacity(long available, long total) {
        WorkerStatus status = getDecodeEndpoint().getStatus();
        WorkerStatusResponse response =
                workerStatusResponse(
                        RoleType.DECODE,
                        status.getDpRank(),
                        available,
                        total,
                        status.appliedStatusCursor().statusVersion() + 1L);
        schedulerRuntime.applyStatus(status, response);
    }

    protected DecodeEndpoint getDecodeEndpoint() {
        return (DecodeEndpoint) endpointRegistry.getEndpoint(RoleType.DECODE, decodeIpPort + "@0");
    }

    private RequestContext createRequestContext(String requestId, long seqLen) {
        Request request =
                Request.builder()
                        .requestId(String.valueOf(requestId))
                        .seqLen(seqLen)
                        .maxNewTokens(8)
                        .numBeams(1)
                        .model("mock-model")
                        .build();

        RequestContext ctx = new RequestContext(config);
        ctx.setRequest(request);
        ctx.setSchedulingMetadata(
                SchedulingMetadata.of(
                        request.getRawPriority(),
                        null,
                        config.resolveExpiresAtMs(ctx.telemetry().timing().startedAtMs()),
                        config.defaultPriority()));

        return ctx;
    }

    private static byte[] generateInputBytes(long requestId) {
        EngineRpcService.GenerateInputPB input =
                EngineRpcService.GenerateInputPB.newBuilder()
                        .setRequestId(requestId)
                        .addTokenIds(101)
                        .addTokenIds(102)
                        .setGenerateConfig(
                                EngineRpcService.GenerateConfigPB.newBuilder()
                                        .setMaxNewTokens(8)
                                        .setCanUsePdSeparation(true)
                                        .setGroupTimeout(com.google.protobuf.Int32Value.of(77))
                                        .build())
                        .build();
        return input.toByteArray();
    }

    private void discover(WorkerStatus status) {
        engineWorkerStatus.currentOrDiscover(
                status.getRole(), status.routingAddress(), () -> status);
    }

    private void publishCancellationReports(MockWorker worker, WorkerStatus status) {
        // These fixtures publish capacity on demand instead of running WorkerStatus polling.
        var service = worker.getRpcService();
        service.onCancelledTask(
                () -> {
                    var endpoint =
                            endpointRegistry.getEndpoint(status.getRole(), status.routingAddress());
                    if (endpoint == null || endpoint.getStatus() != status) return;
                    var cursor = status.appliedStatusCursor();
                    service.getWorkerStatus(
                            EngineRpcService.StatusVersionPB.newBuilder()
                                    .setLatestCacheVersion(cursor.statusVersion())
                                    .setLatestFinishedVersion(cursor.latestFinishedTaskVersion())
                                    .build(),
                            new io.grpc.stub.StreamObserver<>() {
                                @Override
                                public void onNext(EngineRpcService.WorkerStatusPB response) {
                                    applyWorkerStatusObservation(
                                            status,
                                            org.flexlb.worker.rpc.WorkerStatusRpcClient
                                                    .convertToStatusObservation(
                                                            status,
                                                            response.toBuilder()
                                                                    .setRole(
                                                                            status.getRole()
                                                                                    .getCode())
                                                                    .build()));
                                }

                                @Override
                                public void onError(Throwable failure) {
                                    throw new AssertionError(
                                            "mock cancellation status failed", failure);
                                }

                                @Override
                                public void onCompleted() {}
                            });
                });
    }

    private static WorkerStatusResponse workerStatusResponse(
            RoleType role, long dpRank, long availableKv, long totalKv, long statusVersion) {
        WorkerStatusResponse response = new WorkerStatusResponse();
        response.setRole(role);
        response.setAlive(true);
        response.setDpRank(dpRank);
        response.setAvailableKvCacheTokens(availableKv);
        response.setTotalKvCacheTokens(totalKv);
        response.setStatusVersion(statusVersion);
        response.setLatestFinishedVersion(0L);
        return response;
    }

    private Response successRoute(long requestId) {
        Response response = new Response();
        response.setSuccess(true);
        response.setServerStatus(
                List.of(
                        serverStatus(
                                RoleType.PREFILL,
                                prefillIp,
                                prefillHttpPort,
                                prefillGrpcPort,
                                requestId),
                        serverStatus(
                                RoleType.DECODE,
                                decodeIp,
                                decodeHttpPort,
                                decodeGrpcPort,
                                requestId)));
        return response;
    }

    private static ServerStatus serverStatus(
            RoleType role, String ip, int httpPort, int grpcPort, long requestId) {
        ServerStatus status = new ServerStatus();
        status.setSuccess(true);
        status.setRole(role);
        status.setServerIp(ip);
        status.setHttpPort(httpPort);
        status.setGrpcPort(grpcPort);
        status.setDpRank(0);
        status.setGroup("test-group");
        status.setRequestId(String.valueOf(requestId));
        return status;
    }
}
