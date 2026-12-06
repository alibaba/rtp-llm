package org.flexlb.api.server;

import io.grpc.ManagedChannel;
import io.grpc.Metadata;
import io.grpc.Server;
import io.grpc.ServerCall;
import io.grpc.ServerCallHandler;
import io.grpc.ServerInterceptor;
import io.grpc.ServerInterceptors;
import io.grpc.netty.NettyChannelBuilder;
import io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.MetadataUtils;
import io.netty.channel.EventLoopGroup;
import io.netty.channel.nio.NioEventLoopGroup;
import org.flexlb.api.ServerScheduleLatencyRecorder;
import org.flexlb.api.metrics.ApiMetricsReporter;
import org.flexlb.api.protocol.FlexlbScheduleProtocol;
import org.flexlb.api.protocol.FlexlbServiceGrpc;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.schedule.CancelReason;
import org.flexlb.balance.schedule.RequestContext;
import org.flexlb.balance.schedule.RequestLifecycle;
import org.flexlb.balance.schedule.RequestState;
import org.flexlb.config.ConfigService;
import org.flexlb.master.MasterStatusService;
import org.flexlb.util.PriorityNormalizer;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.mockito.ArgumentCaptor;

import java.net.InetSocketAddress;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertIterableEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Exercises schedule forwarding, hop guards, and cancellation over real Netty connections.
 */
class FlexlbForwardHopGuardNettyTest {
    private static final Metadata.Key<String> CUSTOM_HEADER =
            Metadata.Key.of("x-flexlb-forward-test", Metadata.ASCII_STRING_MARSHALLER);
    private static final Metadata.Key<byte[]> BINARY_HEADER =
            Metadata.Key.of("x-flexlb-forward-test-bin", Metadata.BINARY_BYTE_MARSHALLER);

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void forwardingPreservesRequestHeadersAndQosPriority() throws Exception {
        try (Node follower = Node.start("10.0.0.1");
                Node master = Node.start("10.0.0.2");
                Client client = Client.connect(follower.grpcPort())) {
            master.isMaster.set(true);
            follower.masterAddress.set(master.httpAddress());
            Metadata headers = new Metadata();
            headers.put(
                    Metadata.Key.of(
                            PriorityNormalizer.QOS_HEADER_NAME, Metadata.ASCII_STRING_MARSHALLER),
                    "90");
            headers.put(CUSTOM_HEADER, "first");
            headers.put(CUSTOM_HEADER, "second");
            byte[] binaryValue = {0, 1, (byte) 0xff};
            headers.put(BINARY_HEADER, binaryValue);
            var stubWithHeaders =
                    client.stub.withInterceptors(
                            MetadataUtils.newAttachHeadersInterceptor(headers));

            assertTrue(stubWithHeaders.schedule(request(72_101L)).getSuccess());
            assertForwardedHeaders(master.lastRequestHeaders.get(), binaryValue);
            stubWithHeaders.getRequestState(
                    FlexlbScheduleProtocol.GetRequestStateRequestPB.newBuilder()
                            .setRequestId(72_101L)
                            .build());
            assertForwardedHeaders(master.lastRequestHeaders.get(), binaryValue);
            stubWithHeaders.cancel(
                    FlexlbScheduleProtocol.FlexlbCancelRequestPB.newBuilder()
                            .setRequestId(72_101L)
                            .build());
            assertForwardedHeaders(master.lastRequestHeaders.get(), binaryValue);
            assertEquals(3, master.inboundCalls.get());
            assertTrue(
                    stubWithHeaders
                            .schedule(request(72_102L).toBuilder().setPriority(70).build())
                            .getSuccess());
            assertTrue(client.stub.schedule(request(72_103L)).getSuccess());
            assertNull(master.lastRequestHeaders.get().get(CUSTOM_HEADER));

            var requests = ArgumentCaptor.forClass(RequestContext.class);
            verify(master.requestScheduler, times(3)).register(requests.capture(), any(), any());
            assertEquals(
                    List.of(90, 70, 50),
                    requests.getAllValues().stream().map(RequestContext::getPriority).toList());
        }
    }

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
            verify(node.requestScheduler, times(8)).register(any(), any(), any());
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
            verify(first.requestScheduler, times(1)).register(any(), any(), any());
            verify(second.requestScheduler, never()).register(any(), any(), any());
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
            verify(first.requestScheduler, times(1)).register(any(), any(), any());
            verify(closing.requestScheduler, never()).register(any(), any(), any());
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
            verify(first.requestScheduler, times(1)).register(any(), any(), any());
            verify(dead.requestScheduler, never()).register(any(), any(), any());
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
            when(master.requestScheduler.register(any(), any(), any()))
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
            assertEquals(
                    StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED.getErrorCode(),
                    response.getCode());
            verify(master.requestScheduler, times(1)).register(any(), any(), any());
            verify(sender.requestScheduler, never()).register(any(), any(), any());
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void remoteTransportErrorsDoNotCancelOrScheduleLocally() throws Exception {
        for (var status : List.of(io.grpc.Status.UNAVAILABLE, io.grpc.Status.DEADLINE_EXCEEDED)) {
            var scheduleCalls = new AtomicInteger();
            var cancelCalls = new AtomicInteger();
            Server master =
                    NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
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
                        StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED.getErrorCode(),
                        response.getCode());
                assertEquals(1, scheduleCalls.get());
                assertEquals(0, cancelCalls.get());
                verify(sender.requestScheduler, never()).register(any(), any(), any());
            } finally {
                master.shutdownNow().awaitTermination(3, TimeUnit.SECONDS);
            }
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
            when(master.requestScheduler.register(any(), any(), any()))
                    .thenReturn(
                            CompletableFuture.completedFuture(
                                    Response.error(StrategyErrorType.RESOURCE_EXHAUSTED)));
            var response = client.stub.schedule(request(76_001L));
            assertEquals(StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(), response.getCode());
            verify(master.requestScheduler, times(1)).register(any(), any(), any());
            verify(sender.requestScheduler, never()).register(any(), any(), any());
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void normalClientCancelReachesLocalOwnerAfterItStepsDown() throws Exception {
        long requestId = 73_001L;
        try (Node originalMaster = Node.start("10.0.0.1");
                Client client = Client.connect(originalMaster.grpcPort())) {
            when(org.flexlb.balance.schedule.SchedulerTestSupport.repository(
                                    originalMaster.requestState)
                            .getRequestState(
                                    String.valueOf(requestId),
                                    org.flexlb.balance.schedule.RequestPhase.GENERATION))
                    .thenReturn(requestState(requestId, RequestState.State.ACKNOWLEDGED));
            when(originalMaster.requestScheduler.cancel(
                            String.valueOf(requestId),
                            CancelReason.CLIENT_CANCELLED,
                            org.flexlb.balance.schedule.RequestPhase.GENERATION))
                    .thenReturn(requestState(requestId, RequestState.State.CANCELLED));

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
            verify(originalMaster.requestScheduler)
                    .cancel(
                            String.valueOf(requestId),
                            CancelReason.CLIENT_CANCELLED,
                            org.flexlb.balance.schedule.RequestPhase.GENERATION);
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
            when(follower.requestScheduler.cancel(
                            String.valueOf(unrelatedLocalId),
                            CancelReason.CLIENT_CANCELLED,
                            org.flexlb.balance.schedule.RequestPhase.GENERATION))
                    .thenReturn(requestState(unrelatedLocalId, RequestState.State.CANCELLED));
            when(currentMaster.requestScheduler.cancel(
                            String.valueOf(requestedId),
                            CancelReason.CLIENT_CANCELLED,
                            org.flexlb.balance.schedule.RequestPhase.GENERATION))
                    .thenReturn(requestState(requestedId, RequestState.State.CANCELLED));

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
            verify(follower.requestScheduler)
                    .cancel(
                            String.valueOf(requestedId),
                            CancelReason.CLIENT_CANCELLED,
                            org.flexlb.balance.schedule.RequestPhase.GENERATION);
            verify(follower.requestScheduler, never())
                    .cancel(
                            String.valueOf(unrelatedLocalId),
                            CancelReason.CLIENT_CANCELLED,
                            org.flexlb.balance.schedule.RequestPhase.GENERATION);
            verify(currentMaster.requestScheduler, never())
                    .cancel(
                            org.mockito.ArgumentMatchers.anyString(),
                            any(CancelReason.class),
                            any(org.flexlb.balance.schedule.RequestPhase.class));
            assertEquals(1, follower.inboundCalls.get());
            assertEquals(0, currentMaster.inboundCalls.get());
            follower.awaitExecutorIdle();
            currentMaster.awaitExecutorIdle();
        }
    }

    private static void assertForwardedHeaders(Metadata headers, byte[] binaryValue) {
        assertIterableEquals(List.of("first", "second"), headers.getAll(CUSTOM_HEADER));
        assertArrayEquals(binaryValue, headers.get(BINARY_HEADER));
    }

    private static FlexlbScheduleProtocol.FlexlbScheduleRequestPB request(long requestId) {
        return FlexlbScheduleProtocol.FlexlbScheduleRequestPB.newBuilder()
                .setRequestId(requestId)
                .setSeqLen(1024)
                .build();
    }

    private static RequestState requestState(long requestId, RequestState.State phase) {
        return new RequestState(
                String.valueOf(requestId),
                requestId,
                org.flexlb.balance.schedule.RequestPhase.GENERATION,
                phase,
                1L,
                2L,
                phase.name());
    }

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
     * Runs one forwarding-test server and exposes received headers and executor completion.
     */
    private static final class Node implements AutoCloseable {
        private final AtomicReference<String> masterAddress = new AtomicReference<>();
        private final AtomicBoolean isMaster = new AtomicBoolean(false);
        private final AtomicInteger inboundCalls = new AtomicInteger();
        private final AtomicInteger rejections = new AtomicInteger();
        private final AtomicReference<Metadata> lastRequestHeaders = new AtomicReference<>();
        private final MasterStatusService consistency;
        private final RequestLifecycle requestScheduler;
        private final RequestLifecycle requestState = mock(RequestLifecycle.class);
        private final FlexlbGrpcForwarder forwarder;
        private final EventLoopGroup channelEventLoop;
        private final ExecutorService channelExecutor;
        private final ThreadPoolExecutor serverExecutor;
        private final Server server;
        private final FlexlbServiceImpl service;

        private Node(String localIdentity) throws Exception {
            consistency = mock(MasterStatusService.class);
            when(consistency.isNeedConsistency()).thenReturn(true);
            when(consistency.isMaster()).thenAnswer(invocation -> isMaster.get());
            when(consistency.getLocalHostIp()).thenReturn(localIdentity);
            when(consistency.getMasterHostIpPort()).thenAnswer(invocation -> masterAddress.get());

            ConfigService configService = mock(ConfigService.class);
            when(configService.loadBalanceConfig())
                    .thenReturn(org.flexlb.mock.TestFlexlbConfigs.create());
            requestScheduler = mock(RequestLifecycle.class);
            Response local = new Response();
            local.setSuccess(true);
            local.setCode(200);
            when(requestScheduler.register(any(), any(), any()))
                    .thenReturn(CompletableFuture.completedFuture(local));
            ApiMetricsReporter healthReporter = mock(ApiMetricsReporter.class);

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
                    FlexlbServiceTestSupport.create(
                            requestScheduler,
                            org.flexlb.balance.schedule.SchedulerTestSupport.repository(
                                    requestState),
                            consistency,
                            healthReporter,
                            forwarder,
                            configService,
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
                            Metadata requestHeaders = new Metadata();
                            requestHeaders.merge(headers);
                            lastRequestHeaders.set(requestHeaders);
                            return next.startCall(call, headers);
                        }
                    };
            server =
                    NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0))
                            .executor(serverExecutor)
                            .addService(
                                    ServerInterceptors.intercept(
                                            service,
                                            countCalls,
                                            new GrpcRequestHeadersInterceptor()))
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
