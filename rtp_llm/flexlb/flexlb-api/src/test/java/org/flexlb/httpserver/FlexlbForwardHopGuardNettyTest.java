package org.flexlb.httpserver;

import io.grpc.ManagedChannel;
import io.grpc.Server;
import io.grpc.ServerCall;
import io.grpc.ServerCallHandler;
import io.grpc.ServerInterceptor;
import io.grpc.ServerInterceptors;
import io.grpc.Status;
import io.grpc.netty.NettyChannelBuilder;
import io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.ServerCallStreamObserver;
import io.grpc.stub.StreamObserver;
import io.netty.channel.EventLoopGroup;
import io.netty.channel.nio.NioEventLoopGroup;
import org.flexlb.balance.scheduler.CancelReason;
import org.flexlb.balance.scheduler.DeliveryClaimKind;
import org.flexlb.balance.scheduler.RequestState;
import org.flexlb.config.ConfigService;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.consistency.LBStatusConsistencyService;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.schedule.grpc.FlexlbScheduleProtocol;
import org.flexlb.schedule.grpc.FlexlbServiceGrpc;
import org.flexlb.service.RouteService;
import org.flexlb.service.monitor.BatchSchedulerReporter;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.service.monitor.RequestSchedulerReporter;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.net.InetSocketAddress;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Real Netty boundaries for forwarding guards and exact-owner cancellation.
 */
class FlexlbForwardHopGuardNettyTest {
    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void selfTargetReturnsImmediatelyWithoutRecursiveRpc() throws Exception {
        try (Node node = Node.start("127.0.0.1")) {
            node.masterAddress.set(node.httpAddress());

            List<FlexlbScheduleProtocol.FlexlbScheduleResponsePB> responses = new ArrayList<>();
            try (Client client = Client.connect(node.grpcPort())) {
                long started = System.nanoTime();
                for (int i = 0; i < 8; i++) {
                    responses.add(client.stub.schedule(request(71_000L + i)));
                }
                assertTrue(
                        Duration.ofNanos(System.nanoTime() - started)
                                        .compareTo(Duration.ofSeconds(2))
                                < 0,
                        "self-target guard must not wait on a recursive RPC");
            }

            assertEquals(8, node.inboundCalls.get());
            assertEquals(0, node.rejections.get());
            assertTrue(
                    responses.stream()
                            .allMatch(FlexlbScheduleProtocol.FlexlbScheduleResponsePB::getSuccess));
            verify(node.routeService, times(8)).route(any());
            node.awaitExecutorIdle();
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void twoStaleFollowersForwardOnlyOnce() throws Exception {
        try (Node first = Node.start("10.0.0.1");
                Node second = Node.start("10.0.0.2")) {
            first.masterAddress.set(second.httpAddress());
            second.masterAddress.set(first.httpAddress());

            FlexlbScheduleProtocol.FlexlbScheduleResponsePB response;
            long started = System.nanoTime();
            try (Client client = Client.connect(first.grpcPort())) {
                response = client.stub.schedule(request(72_001L));
            }

            assertTrue(
                    Duration.ofNanos(System.nanoTime() - started).compareTo(Duration.ofSeconds(2))
                            < 0,
                    "hop guard must terminate stale follower ping-pong");
            assertTrue(response.getSuccess());
            assertEquals(
                    1, first.inboundCalls.get(), "request must not return to the first follower");
            assertEquals(1, second.inboundCalls.get(), "only one forwarded RPC is allowed");
            assertEquals(0, first.rejections.get());
            assertEquals(0, second.rejections.get());
            verify(first.routeService, times(1)).route(any());
            verify(second.routeService, never()).route(any());
            first.awaitExecutorIdle();
            second.awaitExecutorIdle();
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void stoppedMasterFallsBackToLocalScheduling() throws Exception {
        try (Node first = Node.start("10.0.0.1");
                Node closing = Node.start("10.0.0.2")) {
            first.masterAddress.set(closing.httpAddress());
            when(closing.consistency.isMaster()).thenReturn(true);
            closing.server.shutdown().awaitTermination(3, TimeUnit.SECONDS);
            try (Client client = Client.connect(first.grpcPort())) {
                assertTrue(client.stub.schedule(request(73_001L)).getSuccess());
            }
            assertEquals(1, first.inboundCalls.get());
            assertEquals(0, closing.inboundCalls.get());
            verify(first.routeService, times(1)).route(any());
            verify(closing.routeService, never()).route(any());
        }
    }

    @Test
    @Timeout(value = 15, unit = TimeUnit.SECONDS)
    void deadMasterBeforeConnectRoutesLocallyWithoutSendingAnRpc() throws Exception {
        try (Node first = Node.start("10.0.0.1");
                Node dead = Node.start("10.0.0.2")) {
            first.masterAddress.set(dead.httpAddress());
            dead.server.shutdownNow().awaitTermination(3, TimeUnit.SECONDS);
            try (Client client = Client.connect(first.grpcPort())) {
                var response = client.stub.schedule(request(74_001L));
                assertTrue(response.getSuccess());
            }
            verify(first.routeService, times(1)).route(any());
            verify(dead.routeService, never()).route(any());
        }
    }

    @Test
    @Timeout(value = 15, unit = TimeUnit.SECONDS)
    void masterDiesAfterAdmissionDoesNotDoubleDispatch() throws Exception {
        try (Node sender = Node.start("10.0.0.1");
                Node master = Node.start("10.0.0.2");
                Client client = Client.connect(sender.grpcPort())) {
            sender.masterAddress.set(master.httpAddress());
            when(master.consistency.isMaster()).thenReturn(true);
            var admitted = new java.util.concurrent.CountDownLatch(1);
            when(master.routeService.route(any()))
                    .thenAnswer(
                            invocation -> {
                                admitted.countDown();
                                return new CompletableFuture<Response>();
                            });
            var pending =
                    FlexlbServiceGrpc.newFutureStub(client.channel)
                            .withDeadlineAfter(8, TimeUnit.SECONDS)
                            .schedule(request(75_001L));
            assertTrue(admitted.await(3, TimeUnit.SECONDS));
            master.server.shutdownNow().awaitTermination(3, TimeUnit.SECONDS);
            var response = pending.get(8, TimeUnit.SECONDS);
            assertEquals(StrategyErrorType.BATCH_SLO_EXPIRED.getErrorCode(), response.getCode());
            verify(master.routeService, times(1)).route(any());
            verify(sender.routeService, never()).route(any());
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void remoteTransportErrorsDoNotCancelOrScheduleLocally() throws Exception {
        for (var status : List.of(io.grpc.Status.UNAVAILABLE, io.grpc.Status.DEADLINE_EXCEEDED)) {
            var scheduleCalls = new AtomicInteger();
            var cancelCalls = new AtomicInteger();
            Server master =
                    NettyServerBuilder.forPort(0)
                            .addService(
                                    new FlexlbServiceGrpc.FlexlbServiceImplBase() {
                                        @Override
                                        public void schedule(
                                                FlexlbScheduleProtocol.FlexlbScheduleRequestPB
                                                        request,
                                                io.grpc.stub.StreamObserver<
                                                                FlexlbScheduleProtocol
                                                                        .FlexlbScheduleResponsePB>
                                                        observer) {
                                            scheduleCalls.incrementAndGet();
                                            observer.onError(status.asRuntimeException());
                                        }

                                        @Override
                                        public void cancel(
                                                FlexlbScheduleProtocol.FlexlbCancelRequestPB
                                                        request,
                                                io.grpc.stub.StreamObserver<
                                                                FlexlbScheduleProtocol
                                                                        .FlexlbCancelResponsePB>
                                                        observer) {
                                            cancelCalls.incrementAndGet();
                                            observer.onNext(
                                                    FlexlbScheduleProtocol.FlexlbCancelResponsePB
                                                            .getDefaultInstance());
                                            observer.onCompleted();
                                        }
                                    })
                            .build()
                            .start();
            try (Node sender = Node.start("10.0.0.1");
                    Client client = Client.connect(sender.grpcPort())) {
                sender.masterAddress.set(
                        "127.0.0.1:"
                                + (master.getPort() - FlexlbGrpcServer.FLEXLB_GRPC_PORT_OFFSET));
                var response = client.stub.schedule(request(77_001L));
                assertFalse(response.getSuccess());
                assertEquals(
                        StrategyErrorType.BATCH_SLO_EXPIRED.getErrorCode(), response.getCode());
                assertEquals(1, scheduleCalls.get());
                assertEquals(0, cancelCalls.get());
                verify(sender.routeService, never()).route(any());
            } finally {
                master.shutdownNow().awaitTermination(3, TimeUnit.SECONDS);
            }
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void leaderGrpcOverloadIsPreservedThroughFollower() throws Exception {
        var overload = Status.RESOURCE_EXHAUSTED.withDescription("DIRECT Schedule executor full");
        var scheduleCalls = new AtomicInteger();
        Server leader =
                NettyServerBuilder.forPort(0)
                        .addService(
                                new FlexlbServiceGrpc.FlexlbServiceImplBase() {
                                    @Override
                                    public void schedule(
                                            FlexlbScheduleProtocol.FlexlbScheduleRequestPB request,
                                            StreamObserver<
                                                            FlexlbScheduleProtocol
                                                                    .FlexlbScheduleResponsePB>
                                                    observer) {
                                        scheduleCalls.incrementAndGet();
                                        observer.onError(overload.asRuntimeException());
                                    }
                                })
                        .build()
                        .start();
        try (Node follower = Node.start("10.0.0.1");
                Client direct = Client.connect(leader.getPort());
                Client forwarded = Client.connect(follower.grpcPort())) {
            follower.masterAddress.set(
                    "127.0.0.1:" + (leader.getPort() - FlexlbGrpcServer.FLEXLB_GRPC_PORT_OFFSET));

            var directError =
                    assertThrows(
                            io.grpc.StatusRuntimeException.class,
                            () -> direct.stub.schedule(request(78_001L)));
            var forwardedError =
                    assertThrows(
                            io.grpc.StatusRuntimeException.class,
                            () -> forwarded.stub.schedule(request(78_002L)));

            assertEquals(overload.getCode(), directError.getStatus().getCode());
            assertEquals(directError.getStatus().getCode(), forwardedError.getStatus().getCode());
            assertEquals(
                    directError.getStatus().getDescription(),
                    forwardedError.getStatus().getDescription());
            assertEquals(2, scheduleCalls.get());
            verify(follower.routeService, never()).route(any());
        } finally {
            leader.shutdownNow().awaitTermination(3, TimeUnit.SECONDS);
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void resourceRejectionIsReturnedWithoutLocalReplay() throws Exception {
        try (Node sender = Node.start("10.0.0.1");
                Node master = Node.start("10.0.0.2");
                Client client = Client.connect(sender.grpcPort())) {
            sender.masterAddress.set(master.httpAddress());
            when(master.consistency.isMaster()).thenReturn(true);
            when(master.routeService.route(any()))
                    .thenReturn(
                            CompletableFuture.completedFuture(
                                    Response.error(StrategyErrorType.RESOURCE_EXHAUSTED)));
            var response = client.stub.schedule(request(76_001L));
            assertEquals(StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(), response.getCode());
            verify(master.routeService, times(1)).route(any());
            verify(sender.routeService, never()).route(any());
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void normalClientCancelReachesLocalOwnerAfterItStepsDown() throws Exception {
        long requestId = 73_001L;
        try (Node originalMaster = Node.start("10.0.0.1");
                Client client = Client.connect(originalMaster.grpcPort())) {
            when(originalMaster.routeService.getRequestState(Long.toString(requestId), 0L))
                    .thenReturn(requestState(requestId, RequestState.Phase.ACKNOWLEDGED));
            when(originalMaster.routeService.cancelRequest(
                            Long.toString(requestId), 0L, CancelReason.CLIENT_CANCELLED))
                    .thenReturn(requestState(requestId, RequestState.Phase.CANCELLED));

            originalMaster.isMaster.set(true);
            FlexlbScheduleProtocol.GetRequestStateResponsePB state =
                    client.stub.getRequestState(
                            FlexlbScheduleProtocol.GetRequestStateRequestPB.newBuilder()
                                    .setRequestId(requestId)
                                    .build());
            assertTrue(state.getFound());
            assertEquals(
                    FlexlbScheduleProtocol.RequestStatePB.REQUEST_STATE_ACKNOWLEDGED,
                    state.getLifecycle().getState());

            originalMaster.isMaster.set(false);
            originalMaster.masterAddress.set("127.0.0.2:7001");
            FlexlbScheduleProtocol.FlexlbCancelResponsePB response =
                    client.stub.cancel(
                            FlexlbScheduleProtocol.FlexlbCancelRequestPB.newBuilder()
                                    .setRequestId(requestId)
                                    .setReason(
                                            FlexlbScheduleProtocol.CancelReasonPB
                                                    .CANCEL_REASON_CLIENT_CANCELLED)
                                    .build());

            assertTrue(response.getFound());
            assertEquals(
                    FlexlbScheduleProtocol.RequestStatePB.REQUEST_STATE_CANCELLED,
                    response.getLifecycle().getState());
            verify(originalMaster.routeService)
                    .cancelRequest(Long.toString(requestId), 0L, CancelReason.CLIENT_CANCELLED);
            assertEquals(2, originalMaster.inboundCalls.get());
            originalMaster.awaitExecutorIdle();
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void forgedHopOneMissDoesNotForwardOrCancelUnrelatedState() throws Exception {
        long requestedId = 74_001L;
        long unrelatedLocalId = 74_002L;
        try (Node follower = Node.start("10.0.0.1");
                Node currentMaster = Node.start("10.0.0.2");
                Client client = Client.connect(follower.grpcPort())) {
            follower.masterAddress.set(currentMaster.httpAddress());
            currentMaster.isMaster.set(true);
            when(follower.routeService.cancelRequest(
                            Long.toString(unrelatedLocalId), 0L, CancelReason.CLIENT_CANCELLED))
                    .thenReturn(requestState(unrelatedLocalId, RequestState.Phase.CANCELLED));
            when(currentMaster.routeService.cancelRequest(
                            Long.toString(requestedId), 0L, CancelReason.CLIENT_CANCELLED))
                    .thenReturn(requestState(requestedId, RequestState.Phase.CANCELLED));

            FlexlbScheduleProtocol.FlexlbCancelResponsePB response =
                    client.stub.cancel(
                            FlexlbScheduleProtocol.FlexlbCancelRequestPB.newBuilder()
                                    .setRequestId(requestedId)
                                    .setReason(
                                            FlexlbScheduleProtocol.CancelReasonPB
                                                    .CANCEL_REASON_CLIENT_CANCELLED)
                                    .setForwardHop(1)
                                    .build());

            assertFalse(response.getFound());
            assertFalse(response.hasLifecycle());
            verify(follower.routeService)
                    .cancelRequest(Long.toString(requestedId), 0L, CancelReason.CLIENT_CANCELLED);
            verify(follower.routeService, never())
                    .cancelRequest(
                            Long.toString(unrelatedLocalId), 0L, CancelReason.CLIENT_CANCELLED);
            verify(currentMaster.routeService, never())
                    .cancelRequest(anyString(), anyLong(), any(CancelReason.class));
            assertEquals(1, follower.inboundCalls.get());
            assertEquals(0, currentMaster.inboundCalls.get());
            follower.awaitExecutorIdle();
            currentMaster.awaitExecutorIdle();
        }
    }

    @Test
    @Timeout(value = 15, unit = TimeUnit.SECONDS)
    void pendingStateForwardsLeaveFollowerFreeAndPropagateCancellationAndDeadline()
            throws Exception {
        var leaderRequests = new LinkedBlockingQueue<ForwardedStateQuery>();
        var leaderCancellations = new LinkedBlockingQueue<Long>();
        Server leader =
                NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                        .addService(
                                new FlexlbServiceGrpc.FlexlbServiceImplBase() {
                                    @Override
                                    public void getRequestState(
                                            FlexlbScheduleProtocol.GetRequestStateRequestPB request,
                                            StreamObserver<
                                                            FlexlbScheduleProtocol
                                                                    .GetRequestStateResponsePB>
                                                    observer) {
                                        var call =
                                                (ServerCallStreamObserver<
                                                                FlexlbScheduleProtocol
                                                                        .GetRequestStateResponsePB>)
                                                        observer;
                                        call.setOnCancelHandler(
                                                () ->
                                                        leaderCancellations.add(
                                                                request.getRequestId()));
                                        leaderRequests.add(
                                                new ForwardedStateQuery(request, observer));
                                    }
                                })
                        .build()
                        .start();
        try (Node follower = Node.start("10.0.0.1");
                Client client = Client.connect(follower.grpcPort())) {
            follower.masterAddress.set(
                    "127.0.0.1:" + (leader.getPort() - FlexlbGrpcServer.FLEXLB_GRPC_PORT_OFFSET));
            var stub = FlexlbServiceGrpc.newFutureStub(client.channel);
            var queries = new ArrayList<ForwardedStateQuery>();
            for (long requestId = 1;
                    requestId <= follower.serverExecutor.getMaximumPoolSize();
                    requestId++) {
                var pending = stub.getRequestState(stateRequest(requestId));
                var received = leaderRequests.poll(2, TimeUnit.SECONDS);
                assertNotNull(received);
                assertEquals(1, received.request().getForwardHop());
                assertFalse(pending.isDone());
                queries.add(received);
            }
            when(follower.routeService.getRequestState("999", 0L))
                    .thenReturn(requestState(999L, RequestState.Phase.ACKNOWLEDGED));
            assertTrue(
                    client.stub
                            .withDeadlineAfter(1, TimeUnit.SECONDS)
                            .getRequestState(stateRequest(999L))
                            .getFound());
            follower.awaitExecutorIdle();

            var cancelled = stub.getRequestState(stateRequest(101L));
            assertNotNull(leaderRequests.poll(2, TimeUnit.SECONDS));
            assertTrue(cancelled.cancel(true));
            assertEquals(101L, leaderCancellations.poll(2, TimeUnit.SECONDS));

            var expiring =
                    stub.withDeadlineAfter(1, TimeUnit.SECONDS).getRequestState(stateRequest(102L));
            assertNotNull(leaderRequests.poll(1, TimeUnit.SECONDS));
            var timeout =
                    assertThrows(
                            java.util.concurrent.ExecutionException.class,
                            () -> expiring.get(2, TimeUnit.SECONDS));
            assertEquals(Status.Code.DEADLINE_EXCEEDED, Status.fromThrowable(timeout).getCode());
            assertEquals(102L, leaderCancellations.poll(2, TimeUnit.SECONDS));

            for (var query : queries) {
                query.observer()
                        .onNext(
                                FlexlbScheduleProtocol.GetRequestStateResponsePB
                                        .getDefaultInstance());
                query.observer().onCompleted();
            }
            var retry = stub.getRequestState(stateRequest(103L));
            var received = leaderRequests.poll(2, TimeUnit.SECONDS);
            assertNotNull(received);
            received.observer()
                    .onNext(FlexlbScheduleProtocol.GetRequestStateResponsePB.getDefaultInstance());
            received.observer().onCompleted();
            assertFalse(retry.get(2, TimeUnit.SECONDS).getFound());
        } finally {
            leader.shutdownNow().awaitTermination(3, TimeUnit.SECONDS);
        }
    }

    private static FlexlbScheduleProtocol.GetRequestStateRequestPB stateRequest(long requestId) {
        return FlexlbScheduleProtocol.GetRequestStateRequestPB.newBuilder()
                .setRequestId(requestId)
                .build();
    }

    private static FlexlbScheduleProtocol.FlexlbScheduleRequestPB request(long requestId) {
        return FlexlbScheduleProtocol.FlexlbScheduleRequestPB.newBuilder()
                .setRequestId(requestId)
                .setSeqLen(1024)
                .build();
    }

    private static RequestState requestState(long requestId, RequestState.Phase phase) {
        return new RequestState(
                Long.toString(requestId),
                requestId,
                phase,
                DeliveryClaimKind.NONE,
                0L,
                1L,
                2L,
                phase.name());
    }

    /**
     * A state query held by the Leader until the test responds or the caller cancels.
     */
    private record ForwardedStateQuery(
            FlexlbScheduleProtocol.GetRequestStateRequestPB request,
            StreamObserver<FlexlbScheduleProtocol.GetRequestStateResponsePB> observer) {}

    /**
     * Owns a client connection used to verify the forwarding hop limit over Netty.
     */
    private static final class Client implements AutoCloseable {
        private final ManagedChannel channel;
        private final FlexlbServiceGrpc.FlexlbServiceBlockingStub stub;

        private Client(ManagedChannel channel) {
            this.channel = channel;
            this.stub =
                    FlexlbServiceGrpc.newBlockingStub(channel)
                            .withDeadlineAfter(5, TimeUnit.SECONDS);
        }

        @Override
        public void close() throws InterruptedException {
            channel.shutdownNow();
            channel.awaitTermination(5, TimeUnit.SECONDS);
        }

        static Client connect(int port) {
            return new Client(
                    NettyChannelBuilder.forAddress("127.0.0.1", port).usePlaintext().build());
        }
    }

    /**
     * Runs one forwarding-test server and exposes its addresses and executor completion.
     */
    private static final class Node implements AutoCloseable {
        private final AtomicReference<String> masterAddress = new AtomicReference<>();
        private final AtomicBoolean isMaster = new AtomicBoolean(false);
        private final AtomicInteger inboundCalls = new AtomicInteger();
        private final AtomicInteger rejections = new AtomicInteger();
        private final LBStatusConsistencyService consistency;
        private final RouteService routeService;
        private final FlexlbGrpcForwarder forwarder;
        private final EventLoopGroup channelEventLoop;
        private final ExecutorService channelExecutor;
        private final ThreadPoolExecutor serverExecutor;
        private final Server server;
        private final FlexlbServiceImpl service;

        private Node(String localIdentity) throws Exception {
            consistency = mock(LBStatusConsistencyService.class);
            when(consistency.isNeedConsistency()).thenReturn(true);
            when(consistency.isMaster()).thenAnswer(invocation -> isMaster.get());
            when(consistency.getLocalHostIp()).thenReturn(localIdentity);
            when(consistency.getMasterHostIpPort()).thenAnswer(invocation -> masterAddress.get());

            ConfigService configService = mock(ConfigService.class);
            var routingConfig = org.flexlb.mock.TestFlexlbConfigs.create();
            routingConfig.setDispatcher(DispatcherConfig.nonBatch());
            when(configService.loadBalanceConfig()).thenReturn(routingConfig);
            routeService = mock(RouteService.class);
            Response local = new Response();
            local.setSuccess(true);
            local.setCode(200);
            when(routeService.route(any())).thenReturn(CompletableFuture.completedFuture(local));
            EngineHealthReporter healthReporter = mock(EngineHealthReporter.class);

            channelEventLoop = new NioEventLoopGroup(1);
            channelExecutor = Executors.newFixedThreadPool(2);
            forwarder =
                    new FlexlbGrpcForwarder(
                            consistency,
                            configService,
                            healthReporter,
                            channelEventLoop,
                            channelExecutor);
            service =
                    new FlexlbServiceImpl(
                            routeService,
                            consistency,
                            healthReporter,
                            forwarder,
                            configService,
                            mock(BatchSchedulerReporter.class),
                            mock(ServerScheduleLatencyRecorder.class),
                            mock(RequestSchedulerReporter.class));

            serverExecutor =
                    new ThreadPoolExecutor(
                            4,
                            4,
                            0L,
                            TimeUnit.MILLISECONDS,
                            new ArrayBlockingQueue<>(16),
                            runnable -> new Thread(runnable, "hop-guard-netty-test"),
                            (runnable, executor) -> {
                                rejections.incrementAndGet();
                                new ThreadPoolExecutor.AbortPolicy()
                                        .rejectedExecution(runnable, executor);
                            });
            ServerInterceptor countCalls =
                    new ServerInterceptor() {
                        @Override
                        public <ReqT, RespT> ServerCall.Listener<ReqT> interceptCall(
                                ServerCall<ReqT, RespT> call,
                                io.grpc.Metadata headers,
                                ServerCallHandler<ReqT, RespT> next) {
                            inboundCalls.incrementAndGet();
                            return next.startCall(call, headers);
                        }
                    };
            server =
                    NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                            .executor(serverExecutor)
                            .addService(ServerInterceptors.intercept(service, countCalls))
                            .build()
                            .start();
        }

        @Override
        public void close() throws InterruptedException {
            forwarder.shutdown();
            server.shutdownNow();
            server.awaitTermination(5, TimeUnit.SECONDS);
            serverExecutor.shutdownNow();
            channelExecutor.shutdownNow();
            channelEventLoop.shutdownGracefully().sync();
        }

        static Node start(String localIdentity) throws Exception {
            return new Node(localIdentity);
        }

        String httpAddress() {
            return "127.0.0.1:" + (grpcPort() - FlexlbGrpcServer.FLEXLB_GRPC_PORT_OFFSET);
        }

        int grpcPort() {
            return server.getPort();
        }

        void awaitExecutorIdle() throws InterruptedException {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
            while ((serverExecutor.getActiveCount() != 0 || !serverExecutor.getQueue().isEmpty())
                    && System.nanoTime() < deadline) {
                Thread.sleep(10);
            }
            assertEquals(0, serverExecutor.getActiveCount());
            assertTrue(serverExecutor.getQueue().isEmpty());
        }
    }
}
