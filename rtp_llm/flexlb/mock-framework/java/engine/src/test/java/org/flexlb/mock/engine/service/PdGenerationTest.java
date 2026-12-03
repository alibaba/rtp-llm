package org.flexlb.mock.engine.service;

import org.flexlb.mock.protocol.grpc.MockEngineProtocol.RemoteStage;

import org.flexlb.mock.protocol.grpc.MockDecodeServiceGrpc;
import org.flexlb.mock.protocol.grpc.MockEngineProtocol.DecodeFrame;
import org.flexlb.mock.protocol.grpc.MockEngineProtocol.DecodeLayout;
import org.flexlb.mock.protocol.grpc.MockEngineProtocol.ImageSeeds;
import org.flexlb.mock.protocol.grpc.MockVitServiceGrpc;
import org.flexlb.mock.protocol.PromptCacheKeys.Span;
import org.flexlb.mock.protocol.MultimodalProtocol;
import com.fasterxml.jackson.databind.*;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.google.protobuf.ByteString;
import io.grpc.*;
import io.grpc.stub.StreamObserver;
import java.nio.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.function.BooleanSupplier;
import java.util.stream.IntStream;
import org.flexlb.engine.grpc.EngineRpcService.*;
import org.flexlb.engine.grpc.RpcServiceGrpc;
import org.flexlb.engine.grpc.MultimodalRpcServiceGrpc;
import org.flexlb.mock.engine.config.RtpConfig;
import org.flexlb.mock.engine.execution.LLMMockEngine;
import org.flexlb.mock.engine.forward.ComputeModel;
import org.flexlb.mock.engine.scheduler.LLMMockEngineTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.flexlb.mock.engine.cache.KvCacheManager.Ready;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Exercises Prefill and Decode together over the native gRPC protocol.
 */
class PdGenerationTest {
    @TempDir Path directory;

    @Test void stopWordsDoNotChangeMockOutputLength() throws Exception {
        try (var prefill = node("prefill", 16, 1); var decode = node("decode", 32, 1)) {
            var rpc = RpcServiceGrpc.newBlockingStub(prefill.channel).withDeadlineAfter(4, TimeUnit.SECONDS);
            for (int outputLength : List.of(1, 3)) {
                var request = input(decode, outputLength, 4, outputLength, 3000, true).toBuilder();
                // The mock emits the last prompt token first. Matching it must not end the stream early.
                request.getGenerateConfigBuilder().setStopWordsList(IntMatrix.newBuilder()
                    .addRows(IntVector.newBuilder().addValues(4)));
                var responses = rpc.generateStreamCall(request.build());
                GenerateOutputsPB last = null;
                while (responses.hasNext()) last = responses.next();
                assertNotNull(last);
                assertTrue(last.getFlattenOutput().getFinished(0));
                assertEquals(outputLength, last.getFlattenOutput().getAuxInfo(0).getOutputLen());
            }
        }
    }

    @Test void shardedPrefillTransfersSemanticInputToUnshardedDecode() throws Exception {
        try(var p=node("prefill",16,1,Map.of("settings",Map.of("prefill_cp_size",4)));
            var d=node("decode",32,1,Map.of("settings",Map.of("prefill_cp_size",4)))) {
            var request=input(d,71,17,5,3000,true);
            var rpc=RpcServiceGrpc.newBlockingStub(p.channel).withDeadlineAfter(4,TimeUnit.SECONDS);
            var results=rpc.generateStreamCall(request);
            GenerateOutputsPB last=null;
            while(results.hasNext()) last=results.next();
            assertNotNull(last);assertTrue(last.getFlattenOutput().getFinished(0));
            assertEquals(5,last.getFlattenOutput().getAuxInfo(0).getOutputLen());
            var query=CacheVersionPB.newBuilder().setNeedCacheKeys(true).setLatestCacheVersion(-1).build();
            var ps=rpc.getCacheStatus(query);
            var ds=RpcServiceGrpc.newBlockingStub(d.channel).withDeadlineAfter(2,TimeUnit.SECONDS).getCacheStatus(query);
            var base=org.flexlb.mock.protocol.MultimodalProtocol.computePromptKeys(org.flexlb.mock.protocol.MultimodalProtocol.text(request), 2, 0, 1).keys();
            assertEquals(Set.of(base.get(3),base.get(7)),Set.copyOf(ps.getCacheKeyListList()));
            assertTrue(ds.getCacheKeyListList().containsAll(base));
            assertEquals(0, ps.getCacheKeysCount());
            assertEquals(0, ds.getCacheKeysCount());
            assertEquals(8,ps.getBlockSize());assertEquals(128,ps.getTotalKvCache());
            assertEquals(2,ds.getBlockSize());assertEquals(64,ds.getTotalKvCache());
        }
    }

    @Test void localPdBatchAndGroupPrepareEachImageExactlyOnceBeforeScheduling() throws Exception {
        long featureSeed = 777;
        var calls = new ConcurrentHashMap<Long, Integer>();
        var vision = io.grpc.netty.NettyServerBuilder.forPort(0)
            .addService(new MockVitServiceGrpc.MockVitServiceImplBase() {
                @Override public void prepareImages(MultimodalInputsPB input, StreamObserver<ImageSeeds> response) {
                    calls.merge(input.getRequestId(), 1, Integer::sum);
                    response.onNext(ImageSeeds.newBuilder().addSplitSize(1)
                        .addSeeds(featureSeed)
                        .build());
                    response.onCompleted();
                }
            }).build().start();
        try (var p = node("prefill", 32, 1); var d = node("decode", 32, 1)) {
            var rpc = RpcServiceGrpc.newBlockingStub(p.channel).withDeadlineAfter(4, TimeUnit.SECONDS);
            for (int mode = 0; mode < 4; mode++) {
                int count = mode < 2 ? 1 : 2;
                var inputs = new ArrayList<GenerateInputPB>();
                for (int n = 0; n < count; n++) inputs.add(image(input(d, 10L * mode + n, 4, mode == 0 ? 1 : 3, 3000, true), vision.getPort()));
                if (mode == 2) assertEquals(0, enqueue(p, 3000, inputs.toArray(GenerateInputPB[]::new)).getErrorsCount());
                if (mode == 3) {
                    var group = EnqueueGroupRequestPB.newBuilder().setBatchId(99).setFetchAttachTimeoutMs(3000);
                    for (var input : inputs) group.addRequests(EnqueueGroupInputPB.newBuilder().setInput(input));
                    assertEquals(0, rpc.enqueueGroup(group.build()).getErrorsCount());
                }
                for (var input : inputs) {
                    var outputs = mode < 2 ? rpc.generateStreamCall(input)
                        : rpc.fetchResponse(FetchRequestPB.newBuilder().setRequestId(input.getRequestId()).build());
                    GenerateOutputsPB last = null;
                    while (outputs.hasNext()) last = outputs.next();
                    assertNotNull(last); assertTrue(last.getFlattenOutput().getFinished(0));
                    assertEquals(mode == 0 ? 1 : 3, last.getFlattenOutput().getAuxInfo(0).getOutputLen());
                    assertEquals(1, calls.get(input.getRequestId()));
                }
            }
            // Cache identity must use the prepared hash, not the image placeholder token.
            var prepared = image(input(d, 0, 4, 1, 3000, true), vision.getPort()).toBuilder().clearMultimodalInputs().build();
            int rowHash = org.flexlb.mock.protocol.MultimodalProtocol.expandFeatureHashes(featureSeed, 1)
                .asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN).getInt();
            var keys = org.flexlb.mock.protocol.MultimodalProtocol.computePromptKeys(new org.flexlb.mock.protocol.MultimodalProtocol.Prepared(prepared,
                List.of(new Span(1, List.of(rowHash)))), 2, 0, 1).keys();
            var cached = rpc.getCacheStatus(CacheVersionPB.newBuilder().setNeedCacheKeys(true).build());
            assertTrue(cached.getCacheKeyListList().containsAll(keys));
            assertEquals(6, calls.size());
            for(var item:List.of(Map.entry(p,6),Map.entry(d,5))) {
                try(var stream=java.net.URI.create((String)item.getKey().node.endpoints().get("metrics")).toURL().openStream()) {
                    String text=new String(stream.readAllBytes(),java.nio.charset.StandardCharsets.UTF_8);
                    assertEquals(item.getValue().doubleValue(),LocalRpcTest.sample(text,"rtp_llm_rpc_onflight_request_count",""));
                    assertTrue(LocalRpcTest.sample(text,"rtp_llm_rpc_onflight_request_sum","")>=item.getValue());
                }
            }
        } finally { vision.shutdownNow().awaitTermination(3, TimeUnit.SECONDS); }
    }

    @Test void prefillUsesNativeVisionHashesToExpandInputAndBuildCacheKeys() throws Exception {
        var query = new CompletableFuture<MultimodalHashRequestPB>();
        var hashes = ByteString.copyFrom(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(131).putInt(-92).array());
        var vision = io.grpc.netty.NettyServerBuilder.forPort(0)
            .addService(new MultimodalRpcServiceGrpc.MultimodalRpcServiceImplBase() {
                @Override public void getMultimodalHashes(MultimodalHashRequestPB request,
                                                          StreamObserver<MultimodalHashResponsePB> response) {
                    query.complete(request);
                    response.onNext(MultimodalHashResponsePB.newBuilder()
                        .addEntries(MultimodalHashEntryPB.newBuilder().setKey(request.getKeys(0))
                            .setHashHit(true).addSplitSize(2).setFeatureHashes(hashes))
                        .build());
                    response.onCompleted();
                }
            }).build().start();
        try (var p = node("prefill", 16, 1); var d = node("decode", 16, 1)) {
            var request = image(input(d, 201, 3, 1, 3000, true), vision.getPort());
            var rpc = RpcServiceGrpc.newBlockingStub(p.channel).withDeadlineAfter(4, TimeUnit.SECONDS);
            var outputs = rpc.generateStreamCall(request);
            GenerateOutputsPB last = null;
            while (outputs.hasNext()) last = outputs.next();
            assertNotNull(last);
            assertTrue(last.getFlattenOutput().getFinished(0));

            var submitted = query.get(1, TimeUnit.SECONDS);
            var media = request.getMultimodalInputs(0);
            assertEquals(List.of(media), submitted.getInputs().getMultimodalInputsList());
            assertEquals(List.of(MultimodalProtocol.key(media)), submitted.getKeysList());
            assertEquals(request.getRequestId(), submitted.getInputs().getRequestId());
            assertFalse(submitted.getInputs().getSupportRdma());
            assertTrue(submitted.getTimeoutMs() > 0);

            var expanded = request.toBuilder().clearMultimodalInputs().clearTokenIds()
                .addAllTokenIds(request.getTokenIdsList().subList(0, 2))
                .addTokenIds(MultimodalProtocol.IMAGE_TOKEN)
                .addAllTokenIds(request.getTokenIdsList().subList(2, request.getTokenIdsCount())).build();
            var prepared = new MultimodalProtocol.Prepared(expanded, List.of(new Span(1, List.of(131, -92))));
            var keys = MultimodalProtocol.computePromptKeys(prepared, 2, 0, 1).keys();
            var cached = rpc.getCacheStatus(CacheVersionPB.newBuilder().setNeedCacheKeys(true).build());
            assertTrue(cached.getCacheKeyListList().containsAll(keys));
        } finally {
            vision.shutdownNow().awaitTermination(3, TimeUnit.SECONDS);
        }
    }

    @Test void prefillAcceptsMainExpandedTokensWithoutAVisionAddress() throws Exception {
        try (var p = node("prefill", 16, 1); var d = node("decode", 16, 1)) {
            var request = input(d, 202, 3, 2, 3000, true).toBuilder()
                .clearTokenIds().addAllTokenIds(List.of(17, 18, -92, 131))
                .addMultimodalInputs(MultimodalInputPB.newBuilder().setMultimodalType(1).setMultimodalUrl("image"))
                .setMultimodalTokenLayout(MultimodalTokenLayoutPB.newBuilder()
                    .addSpans(MultimodalTokenSpanPB.newBuilder().setOffset(2).setLength(2)))
                .build();
            try (var call = new Call(p, request)) {
                call.completeOutput(2);
            }
            var rpc = RpcServiceGrpc.newBlockingStub(p.channel).withDeadlineAfter(4, TimeUnit.SECONDS);
            var cached = rpc.getCacheStatus(CacheVersionPB.newBuilder().setNeedCacheKeys(true).build());
            var expected = MultimodalProtocol.computePromptKeys(MultimodalProtocol.text(request), 2, 0, 1).keys();
            assertTrue(cached.getCacheKeyListList().containsAll(expected));
            assertEquals(42, RpcMessages.sampledToken(request));

            var malformed = request.toBuilder().setRequestId(203)
                .setMultimodalTokenLayout(MultimodalTokenLayoutPB.newBuilder()
                    .addSpans(MultimodalTokenSpanPB.newBuilder().setOffset(2).setLength(3)))
                .build();
            try (var call = new Call(p, malformed)) {
                call.error(Status.Code.INVALID_ARGUMENT);
            }
        }
    }

    @Test void preparationIsVisibleWithoutInflatingSchedulerLoadAndFailureHasOneTerminal() throws Exception {
        var pending = new LinkedBlockingQueue<StreamObserver<ImageSeeds>>();
        var vision = io.grpc.netty.NettyServerBuilder.forPort(0)
            .addService(new MockVitServiceGrpc.MockVitServiceImplBase() {
                @Override public void prepareImages(MultimodalInputsPB input, StreamObserver<ImageSeeds> response) {
                    pending.add(response);
                }
            }).build().start();
        try (var p = node("prefill", 16, 1); var d = node("decode", 16, 1)) {
            for (int output : new int[]{1, 3}) {
                try (var call = new Call(p, image(input(d, output, 4, output, 3000, true), vision.getPort()))) {
                    var response = pending.poll(2, TimeUnit.SECONDS); assertNotNull(response);
                    var active = p.status();
                    assertEquals(1, active.getRunningTaskInfoCount());
                    assertEquals(TaskPhase.TASK_PHASE_PENDING, active.getRunningTaskInfo(0).getPhase());
                    assertEquals(output, active.getRunningTaskInfo(0).getRequestId());
                    assertEquals(32, active.getAvailableKvCache());
                    assertEquals(0, metric(p, "rtp_llm_requests_started_total", ""));
                    assertEquals(0, metric(p, "rtp_llm_scheduler_requests", "state=\"waiting\""));
                    response.onError(Status.UNAVAILABLE.withDescription("V unavailable").asRuntimeException());
                    call.error(Status.Code.UNAVAILABLE);
                    var ended = p.status();
                    assertEquals(0, ended.getRunningTaskInfoCount());
                    assertEquals(output == 1 ? 1 : 2, ended.getFinishedTaskListCount());
                    var task = ended.getFinishedTaskList(ended.getFinishedTaskListCount() - 1);
                    assertEquals(output, task.getRequestId());
                    assertEquals(TaskPhase.TASK_PHASE_PENDING, task.getPhase());
                    assertEquals(Status.Code.UNAVAILABLE.value(), task.getErrorInfo().getErrorCode());
                    var delta = RpcServiceGrpc.newBlockingStub(p.channel).getWorkerStatus(StatusVersionPB.newBuilder()
                        .setLatestFinishedVersion(ended.getLatestFinishedVersion()).build());
                    assertEquals(0, delta.getFinishedTaskListCount());
                }
            }
        } finally { vision.shutdownNow().awaitTermination(3, TimeUnit.SECONDS); }
    }

    @Test void localVisionFailureAndDeadlineNeverAdmitToScheduler() throws Exception {
        var calls = new java.util.concurrent.atomic.AtomicInteger();
        var vision = io.grpc.netty.NettyServerBuilder.forPort(0)
            .addService(new MockVitServiceGrpc.MockVitServiceImplBase() {
                @Override public void prepareImages(MultimodalInputsPB input, StreamObserver<ImageSeeds> response) {
                    calls.incrementAndGet();
                    if (input.getRequestId() == 1) response.onError(Status.UNAVAILABLE.withDescription("V unavailable").asRuntimeException());
                    // The second call stays pending until the original request budget expires.
                }
            }).build().start();
        try (var p = node("prefill", 16, 1); var d = node("decode", 16, 1)) {
            var rpc = RpcServiceGrpc.newBlockingStub(p.channel).withDeadlineAfter(3, TimeUnit.SECONDS);
            for (int id : new int[]{1, 2}) {
                var request = image(input(d, id, 4, 1, id == 1 ? 2000 : 200, true), vision.getPort());
                var error = assertThrows(StatusRuntimeException.class, () -> rpc.generateStreamCall(request).hasNext());
                assertEquals(id == 1 ? Status.Code.UNAVAILABLE : Status.Code.DEADLINE_EXCEEDED, error.getStatus().getCode());
                assertEquals(0, p.status().getRunningTaskInfoCount());
                assertEquals(id, p.status().getFinishedTaskListCount());
                var finished = p.status().getFinishedTaskList(id - 1);
                assertEquals(id, finished.getRequestId());
                assertEquals(TaskPhase.TASK_PHASE_PENDING, finished.getPhase());
                assertEquals(id == 1 ? Status.Code.UNAVAILABLE.value() : 603, finished.getErrorInfo().getErrorCode());
                assertEquals(32, p.status().getAvailableKvCache());
            }
            assertEquals(2, calls.get());
        } finally { vision.shutdownNow().awaitTermination(3, TimeUnit.SECONDS); }
    }

    @Test void cancelledVisionWaitCannotAllocateDecodeEvenWhenVisionCompletesLate() throws Exception {
        var entered = new CountDownLatch(1); var cancelled = new CountDownLatch(1);
        var observer = new java.util.concurrent.atomic.AtomicReference<StreamObserver<ImageSeeds>>();
        var allocations = new java.util.concurrent.atomic.AtomicInteger();
        var vision = io.grpc.netty.NettyServerBuilder.forPort(0)
            .addService(new MockVitServiceGrpc.MockVitServiceImplBase() {
                @Override public void prepareImages(MultimodalInputsPB input, StreamObserver<ImageSeeds> response) {
                    ((io.grpc.stub.ServerCallStreamObserver<ImageSeeds>) response).setOnCancelHandler(cancelled::countDown);
                    observer.set(response); entered.countDown();
                }
            }).build().start();
        var decode = io.grpc.netty.NettyServerBuilder.forPort(0).addService(new MockDecodeServiceGrpc.MockDecodeServiceImplBase() {
            @Override public void getDecodeLayout(EmptyPB request, StreamObserver<DecodeLayout> response) {
                response.onNext(DecodeLayout.newBuilder().setBlockSize(2).build());
                response.onCompleted();
            }
            @Override public StreamObserver<DecodeFrame> remoteGenerate(StreamObserver<GenerateOutputsPB> response) {
                return new StreamObserver<>() {
                    public void onNext(DecodeFrame input) { allocations.incrementAndGet(); }
                    public void onError(Throwable error) {}
                    public void onCompleted() { response.onCompleted(); }
                };
            }
        }).build().start();
        try (var p = node("prefill", 16, 1); var d = node("decode", 16, 1)) {
            var request = image(input(d, 9001, 4, 3, 3000, true), vision.getPort()).toBuilder();
            request.getGenerateConfigBuilder().getRoleAddrsBuilder(0).setGrpcPort(decode.getPort());
            try (var call = new Call(p, request.build())) { assertTrue(entered.await(2, TimeUnit.SECONDS)); }
            assertTrue(cancelled.await(2, TimeUnit.SECONDS), "P cancellation must reach its active ViT RPC");
            try {
                observer.get().onNext(ImageSeeds.getDefaultInstance()); observer.get().onCompleted();
            } catch (StatusRuntimeException expected) { assertEquals(Status.Code.CANCELLED, expected.getStatus().getCode()); }
            assertEquals(0, allocations.get());
            assertEquals(0, p.status().getRunningTaskInfoCount());
        } finally {
            vision.shutdownNow().awaitTermination(3, TimeUnit.SECONDS);
            decode.shutdownNow().awaitTermination(3, TimeUnit.SECONDS);
        }
    }

    @Test void allGenerationPathsRejectTheSameUnsupportedInputsBeforeAdmission() throws Exception {
        try (var p = node("prefill", 16, 1); var d = node("decode", 16, 1)) {
            var modes = List.<java.util.function.Consumer<GenerateConfigPB.Builder>>of(
                g -> g.setPrefillOnly(true),
                g -> g.setSpEdit(true), g -> g.setSpInputLookup(true),
                g -> g.setReturnLogits(true), g -> g.setNumBeams(2), g -> g.setAdapterName(com.google.protobuf.StringValue.of("adapter")));
            long id = 1000;
            for (var mode : modes) {
                for (int length : new int[]{1, 2}) {
                    var request = input(d, id++, 4, length, 1000, true).toBuilder();
                    mode.accept(request.getGenerateConfigBuilder());
                    try (var call = new Call(p, request.build())) { call.error(Status.Code.UNIMPLEMENTED); }
                    var batch = enqueue(p, 2000, request.build());
                    assertEquals(0, batch.getSuccessesCount());
                    assertEquals(1, batch.getErrorsCount());
                    assertEquals(Status.Code.UNIMPLEMENTED.value(), batch.getErrors(0).getErrorInfo().getErrorCode());
                    var rejected = new LinkedBlockingQueue<Throwable>();
                    var remote = MockDecodeServiceGrpc.newStub(d.channel).withDeadlineAfter(2, TimeUnit.SECONDS).remoteGenerate(new StreamObserver<GenerateOutputsPB>() {
                        public void onNext(GenerateOutputsPB value) { fail("Unsupported input was admitted"); }
                        public void onError(Throwable error) { rejected.add(error); }
                        public void onCompleted() { fail("Unsupported input completed"); }
                    });
                    remote.onNext(DecodeAdmissionTest.allocate("validation", request.build()));
                    var error = rejected.poll(3, TimeUnit.SECONDS);
                    assertNotNull(error); assertEquals(Status.Code.UNIMPLEMENTED, Status.fromThrowable(error).getCode());
                }
            }
            assertEquals(0, p.status().getRunningTaskInfoCount()); assertEquals(0, d.status().getRunningTaskInfoCount());
            assertEquals(32, p.status().getAvailableKvCache()); assertEquals(32, d.status().getAvailableKvCache());
        }
    }

    @Test void singleTokenBatchAndGroupCompleteWithoutDecodeForwardAndRetainFetchOutput() throws Exception {
        try (var p = node("prefill", 16, 1); var d = node("decode", 16, 1)) {
            long id = 2000;
            for (boolean group : new boolean[]{false, true}) for (boolean canUsePd : new boolean[]{false, true}) {
                var request = input(d, id++, 5, 1, 3000, true).toBuilder();
                request.getGenerateConfigBuilder().setCanUsePdSeparation(canUsePd).setIgnoreEos(true);
                var input = request.build();
                var ack = group ? RpcServiceGrpc.newBlockingStub(p.channel).withDeadlineAfter(3, TimeUnit.SECONDS)
                    .enqueueGroup(EnqueueGroupRequestPB.newBuilder().setBatchId(81)
                        .addRequests(EnqueueGroupInputPB.newBuilder().setInput(input)).build()) : enqueue(p, 2000, input);
                assertEquals(1, ack.getSuccessesCount()); assertEquals(0, ack.getErrorsCount());
                await(() -> p.status().getRunningTaskInfoCount() == 0 && d.status().getRunningTaskInfoCount() == 0);
                try (var call = new Call(p, input, true)) {
                    call.output(1, true, 1); assertEquals("completed", call.next());
                }
                assertEquals(32, p.status().getAvailableKvCache()); assertEquals(32, d.status().getAvailableKvCache());
            }
            assertEquals(0, metric(d, "rtp_llm_model_forward_seconds_count", "role=\"decode\""));
            assertTrue(p.status().getFinishedTaskListList().stream().noneMatch(TaskInfoPB::hasErrorInfo));
            assertTrue(d.status().getFinishedTaskListList().stream().noneMatch(TaskInfoPB::hasErrorInfo));
        }
    }

    @Test void mixedSingleAndMultiTokenBatchKeepsEachOutputLengthExact() throws Exception {
        try (var p = node("prefill", 16, 1); var d = node("decode", 16, 1)) {
            var one = input(d, 2100, 5, 1, 3000, true);
            var many = input(d, 2101, 5, 3, 3000, true);
            var ack = enqueue(p, 2000, one, many);
            assertEquals(2, ack.getSuccessesCount()); assertEquals(0, ack.getErrorsCount());
            try (var first = new Call(p, one, true); var second = new Call(p, many, true)) {
                first.output(1, true, 1); assertEquals("completed", first.next());
                for (int i = 1; i <= 3; i++) second.output(i, i == 3, 1);
                assertEquals("completed", second.next());
            }
            await(() -> p.status().getRunningTaskInfoCount() == 0 && d.status().getRunningTaskInfoCount() == 0);
            assertEquals(2, metric(d, "rtp_llm_forward_tokens_total", "kind=\"output\""));
        }
    }

    @Test void prefillKvRemainsOwnedUntilNativeLoadAckOrCancellation() throws Exception {
        for (boolean cancelled : new boolean[]{false, true}) {
            var load = new CountDownLatch(1);
            var replies = new java.util.concurrent.atomic.AtomicReference<StreamObserver<GenerateOutputsPB>>();
            var remote = io.grpc.netty.NettyServerBuilder.forPort(0).addService(new MockDecodeServiceGrpc.MockDecodeServiceImplBase() {
                @Override public void getDecodeLayout(EmptyPB request, StreamObserver<DecodeLayout> response) {
                    response.onNext(DecodeLayout.newBuilder().setBlockSize(2).setCacheKeySeed(0).build());
                    response.onCompleted();
                }
                @Override public StreamObserver<DecodeFrame> remoteGenerate(StreamObserver<GenerateOutputsPB> response) {
                    replies.set(response);
                    return new StreamObserver<>() {
                        public void onNext(DecodeFrame frame) {
                            if (frame.getStage() == RemoteStage.ALLOCATE) response.onNext(GenerateOutputsPB.getDefaultInstance());
                            else if (frame.getStage() == RemoteStage.LOAD) load.countDown();
                            else if (frame.getStage() == RemoteStage.PREFILL_COMPLETE) response.onCompleted();
                        }
                        public void onError(Throwable error) {}
                        public void onCompleted() {}
                    };
                }
            }).build().start();
            try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1)) {
                var input = input(d, 2200, 5, 1, 3000, true).toBuilder();
                input.getGenerateConfigBuilder().getRoleAddrsBuilder(0).setGrpcPort(remote.getPort());
                assertEquals(1, enqueue(p, 2000, input.build()).getSuccessesCount());
                assertTrue(load.await(3, TimeUnit.SECONDS));
                assertEquals(10, p.status().getAvailableKvCache());
                if (cancelled) {
                    assertEquals(CancelStatusPB.CANCEL_STATUS_ACCEPTED, cancel(p, 2200));
                } else {
                    replies.get().onNext(GenerateOutputsPB.newBuilder().setErrorInfo(RpcErrorPB.getDefaultInstance()).build());
                    try (var call = new Call(p, input.build(), true)) {
                        call.output(1, true, 1); assertEquals("completed", call.next());
                    }
                }
                await(() -> p.status().getAvailableKvCache() == 16 && p.status().getRunningTaskInfoCount() == 0);
            } finally { remote.shutdownNow().awaitTermination(3, TimeUnit.SECONDS); }
        }
    }

    @Test void nativePdHandoffDoesNotRequireMatchingLocalBlockLayouts() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1, Map.of("settings", Map.of("seq_size_per_block", 3)));
             var call = new Call(p, input(d, 2300, 5, 3, 3000, true))) {
            for (int i = 1; i <= 3; i++) call.output(i, i == 3, 1);
            assertEquals("completed", call.next());
            await(() -> p.status().getAvailableKvCache() == 16 && d.status().getAvailableKvCache() == 24);
        }
    }

    @Test void batchCompletesBothSchedulersWithoutFetchAndRetainsOutput() throws Exception {
        try (var p = node("prefill", 8, 100); var d = node("decode", 8, 1)) {
            var request = input(d, 101, 5, 4, 3000, true);
            var ack = enqueue(p, 2000, request); assertEquals(81, ack.getBatchId()); assertEquals(1, ack.getSuccessesCount());
            assertEquals(1, d.status().getRunningTaskInfoCount());
            await(() -> p.status().getRunningTaskInfoCount() == 1);
            assertEquals(81, p.status().getRunningTaskInfo(0).getBatchId());
            await(() -> d.status().getRunningTaskInfoCount() == 0 && p.status().getRunningTaskInfoCount() == 0);
            assertTrue(metric(d, "rtp_llm_model_forward_seconds_count", "role=\"decode\"") > 0);
            assertTrue(p.status().getFinishedTaskListList().stream().anyMatch(t -> t.getRequestId() == 101));
            assertTrue(d.status().getFinishedTaskListList().stream().anyMatch(t -> t.getRequestId() == 101));
            assertEquals(16, p.status().getAvailableKvCache()); assertEquals(16, d.status().getAvailableKvCache());
            try (var fetch = new Call(p, request, true)) {
                fetch.completeOutput(4);
            }
            await(() -> d.status().getRunningTaskInfoCount() == 0 && p.status().getRunningTaskInfoCount() == 0);
            assertEquals(CancelStatusPB.CANCEL_STATUS_NOT_FOUND, cancel(p, 101));
        }
    }

    @Test void enqueueRpcDeadlineDoesNotOwnDeferredGeneration() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1)) {
            var context = Context.current().withCancellation();
            var request = input(d, 102, 5, 3, 2000, true);
            context.call(() -> enqueue(p, 1500, request)); context.cancel(null);
            Thread.sleep(60);
            try (var fetch = new Call(p, request, true)) {
                fetch.completeOutput(3);
            }
        }
    }

    @Test void unattachedOutputExpiresWithoutHoldingSchedulerResources() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1)) {
            var request = input(d, 103, 5, 4, 0, true);
            assertEquals(1, enqueue(p, 80, request).getSuccessesCount());
            await(() -> p.status().getRunningTaskInfoCount() == 0 && d.status().getRunningTaskInfoCount() == 0);
            assertEquals(16, p.status().getAvailableKvCache()); assertEquals(16, d.status().getAvailableKvCache());
            Thread.sleep(100);
            try (var fetch = new Call(p, request, true)) { fetch.error(Status.Code.NOT_FOUND); }
        }
    }

    @Test void deadlineWithoutDescriptionPreservesNativeErrorCode() throws Exception {
        var failure = RpcErrors.scheduling(Status.DEADLINE_EXCEEDED.asRuntimeException());
        var error = RpcErrors.failure(failure);
        assertEquals(Status.Code.DEADLINE_EXCEEDED, error.getStatus().getCode());
        var key = Metadata.Key.of("grpc-status-details-bin", Metadata.BINARY_BYTE_MARSHALLER);
        var details = ErrorDetailsPB.parseFrom(error.getTrailers().get(key));
        assertEquals(603, details.getErrorCode());
        assertEquals("", details.getErrorMessage());
    }

    @Test void requestTimeoutCompletesSchedulersAndRetainsErrorForFetch() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 500)) {
            var request = input(d, 104, 5, 4, 100, true);
            assertEquals(1, enqueue(p, 3000, request).getSuccessesCount());
            await(() -> d.status().getRunningTaskInfoCount() == 0 && p.status().getRunningTaskInfoCount() == 0);
            try (var fetch = new Call(p, request, true)) { fetch.error(Status.Code.DEADLINE_EXCEEDED); }
        }
    }

    @Test void disconnectingFetchDoesNotCancelDecodeOrHoldResources() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 30)) {
            var request = input(d, 110, 5, 4, 2000, true); enqueue(p, 1500, request);
            try (var fetch = new Call(p, request, true)) { fetch.output(1, false, 1); }
            await(() -> d.status().getRunningTaskInfoCount() == 0 && p.status().getRunningTaskInfoCount() == 0);
            assertTrue(d.status().getFinishedTaskListList().stream().anyMatch(t -> t.getRequestId() == 110 && !t.hasErrorInfo()));
            assertEquals(16, p.status().getAvailableKvCache()); assertEquals(16, d.status().getAvailableKvCache());
        }
    }

    @Test void cancelBeforeEnqueueFencesFutureAdmissionAndFetchWith8429() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1)) {
            assertEquals(CancelStatusPB.CANCEL_STATUS_TOMBSTONED, cancel(p, 105));
            var request = input(d, 105, 5, 4, 1000, true); var ack = enqueue(p, 1000, request);
            assertEquals(0, ack.getSuccessesCount()); assertEquals(8429, ack.getErrors(0).getErrorInfo().getErrorCode());
            assertEquals(0, d.status().getRunningTaskInfoCount());
            try (var fetch = new Call(p, request, true)) { assertEquals(8429, code(fetch.error(Status.Code.RESOURCE_EXHAUSTED))); }
            assertEquals(CancelStatusPB.CANCEL_STATUS_TOMBSTONED, cancel(p, 105));
            assertEquals(Status.Code.INVALID_ARGUMENT, assertThrows(StatusRuntimeException.class, () -> cancel(p, 0)).getStatus().getCode());
        }
    }

    @Test void decodeCancelRoutesToOriginalPrefillAndPreservesFenceAndTerminalFeedback() throws Exception {
        try (var p = node("prefill", 8, 1000); var d = node("decode", 8, 1)) {
            var rpc = RpcServiceGrpc.newBlockingStub(d.channel).withDeadlineAfter(3, TimeUnit.SECONDS);
            var unseen = CancelRequestPB.newBuilder().setRequestId(901).setPrefillAddress(p.node.rpcAddress()).build();
            assertEquals(CancelStatusPB.CANCEL_STATUS_TOMBSTONED, rpc.cancel(unseen).getStatus());
            assertEquals(8429, enqueue(p, 1000, input(d, 901, 5, 4, 3000, true)).getErrors(0).getErrorInfo().getErrorCode());
            var request = input(d, 902, 5, 4, 5000, true);
            assertEquals(1, enqueue(p, 1500, request).getSuccessesCount());
            assertEquals(CancelStatusPB.CANCEL_STATUS_ACCEPTED,
                rpc.cancel(unseen.toBuilder().setRequestId(902).build()).getStatus());
            await(() -> p.status().getRunningTaskInfoCount() == 0 && d.status().getRunningTaskInfoCount() == 0);
            assertTrue(p.status().getFinishedTaskListList().stream().anyMatch(task -> task.getRequestId() == 902
                && task.getErrorInfo().getErrorCode() == 8429));
            assertEquals(Status.Code.INVALID_ARGUMENT, assertThrows(StatusRuntimeException.class,
                () -> rpc.cancel(unseen.toBuilder().clearPrefillAddress().build())).getStatus().getCode());
            assertEquals(Status.Code.INVALID_ARGUMENT, assertThrows(StatusRuntimeException.class,
                () -> rpc.cancel(unseen.toBuilder().setPrefillAddress(d.node.rpcAddress()).build())).getStatus().getCode());
        }
    }

    @Test void cancelDuringStreamingFencesDeferredAdmissionWithoutEndingTheStream() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1);
             var holder = assertInstanceOf(Ready.class, d.node.cacheManager().prepare(12, List.of())).lease()) {
            var request = input(d, 2210, 5, 4, 5000, true);
            try (var call = new Call(p, request)) {
                await(() -> d.status().getRunningTaskInfoList().stream().anyMatch(
                    task -> task.getRequestId() == request.getRequestId() && task.getIsWaiting()));
                assertEquals(CancelStatusPB.CANCEL_STATUS_TOMBSTONED, cancel(p, request.getRequestId()));
                var ack = enqueue(p, 1000, request);
                assertEquals(0, ack.getSuccessesCount());
                assertEquals(1, ack.getErrorsCount());
                assertEquals(8429, ack.getErrors(0).getErrorInfo().getErrorCode());
                holder.close();
                call.completeOutput(4);
                assertEquals(CancelStatusPB.CANCEL_STATUS_TOMBSTONED, cancel(p, request.getRequestId()));
            }
        }
    }

    @Test void cancelUnattachedBatchReleasesBothOwnersAndLeavesPreemptionFence() throws Exception {
        try (var p = node("prefill", 8, 1000); var d = node("decode", 8, 1)) {
            var request = input(d, 106, 5, 4, 2000, true); enqueue(p, 1500, request);
            assertEquals(CancelStatusPB.CANCEL_STATUS_ACCEPTED, cancel(p, 106));
            await(() -> p.status().getRunningTaskInfoCount() == 0 && d.status().getRunningTaskInfoCount() == 0);
            var terminal = p.status().getFinishedTaskListList().stream()
                .filter(task -> task.getRequestId() == request.getRequestId())
                .findFirst().orElseThrow();
            assertEquals(8429, terminal.getErrorInfo().getErrorCode());
            assertEquals(PriorityPreemptionProgressPB.PRIORITY_PREEMPTION_CANCELED,
                terminal.getPriorityPreemptionProgress());
            assertEquals(16, p.status().getAvailableKvCache()); assertEquals(16, d.status().getAvailableKvCache());
            try (var fetch = new Call(p, request, true)) { assertEquals(8429, code(fetch.error(Status.Code.RESOURCE_EXHAUSTED))); }
            assertEquals(8429, enqueue(p, 1000, request).getErrors(0).getErrorInfo().getErrorCode());
        }
    }

    @Test void cancelAttachedFetchPropagatesPreemptionAndSecondFetchCannotStealIt() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 500)) {
            var request = input(d, 107, 5, 4, 3000, true); enqueue(p, 100, request);
            try (var fetch = new Call(p, request, true)) {
                fetch.output(1, false, 1);
                try (var duplicate = new Call(p, request, true)) { duplicate.error(Status.Code.ALREADY_EXISTS); }
                assertEquals(CancelStatusPB.CANCEL_STATUS_ACCEPTED, cancel(p, 107));
                assertEquals(8429, code(fetch.error(Status.Code.RESOURCE_EXHAUSTED)));
            }
            await(() -> d.status().getRunningTaskInfoCount() == 0);
        }
    }

    @Test void duplicateBatchRejectsEveryEntryWithoutAnyAdmissionAndMixedErrorsStayPerRequest() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1)) {
            var request = input(d, 108, 5, 4, 2000, true);
            var duplicate = enqueue(p, 1000, request, request);
            assertEquals(2, duplicate.getErrorsCount()); assertEquals(0, duplicate.getSuccessesCount());
            assertEquals(Status.Code.ALREADY_EXISTS.value(), duplicate.getErrors(0).getErrorInfo().getErrorCode());
            assertEquals(0, d.status().getRunningTaskInfoCount());
            var invalid = request.toBuilder().setRequestId(109).clearTokenIds().build();
            var mixed = enqueue(p, 1000, request, invalid);
            assertEquals(1, mixed.getErrorsCount()); assertEquals(109, mixed.getErrors(0).getRequestId()); assertEquals(1, mixed.getSuccessesCount());
            cancel(p, 108);
        }
    }

    @Test void groupEnvelopeAndInvalidDpRankMissingInputAreHandledWithoutLostEntries() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1)) {
            var stub = RpcServiceGrpc.newBlockingStub(p.channel).withDeadlineAfter(3, TimeUnit.SECONDS);
            var request = input(d, 110, 5, 4, 2000, true);
            var invalid = stub.enqueueGroup(EnqueueGroupRequestPB.newBuilder().setBatchId(82).setDpRank(1)
                .addRequests(EnqueueGroupInputPB.newBuilder().setInput(request)).addRequests(EnqueueGroupInputPB.getDefaultInstance()).build());
            assertEquals(2, invalid.getErrorsCount()); assertEquals(82, invalid.getBatchId());
            var good = stub.enqueueGroup(EnqueueGroupRequestPB.newBuilder().setBatchId(83)
                .addRequests(EnqueueGroupInputPB.newBuilder().setInput(request)).build());
            assertEquals(1, good.getSuccessesCount()); cancel(p, 110);
        }
    }

    @Test void attachedFetchOutlivesAttachmentLeaseAndCancellingItReleasesDecode() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 180)) {
            var request = input(d, 111, 5, 6, 3000, true); enqueue(p, 100, request);
            try (var fetch = new Call(p, request, true)) {
                fetch.output(1, false, 1); fetch.output(2, false, 1);
            }
            await(() -> d.status().getRunningTaskInfoCount() == 0);
            assertEquals(16, d.status().getAvailableKvCache());
        }
    }

    @Test void batchPreparationFailureCannotReturnSuccess() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 1, 1)) {
            var ack = enqueue(p, 1000, input(d, 112, 5, 4, 1000, true));
            assertEquals(0, ack.getSuccessesCount()); assertEquals(602, ack.getErrors(0).getErrorInfo().getErrorCode());
            assertEquals(0, p.status().getRunningTaskInfoCount());
        }
    }

    @Test void closingPrefillWithAnUnfetchedBatchCancelsDecodeReservation() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1)) {
            enqueue(p, 10000, input(d, 113, 5, 4, 0, true)); p.node.close();
            await(() -> d.status().getRunningTaskInfoCount() == 0);
            assertEquals(16, d.status().getAvailableKvCache());
        }
    }

    @Test void duplicateActiveIdDoesNotReplaceTheOriginalDeferredOwner() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1)) {
            var request = input(d, 114, 5, 3, 2000, true); enqueue(p, 1500, request);
            assertEquals(Status.Code.ALREADY_EXISTS.value(), enqueue(p, 1000, request).getErrors(0).getErrorInfo().getErrorCode());
            try (var fetch = new Call(p, request, true)) {
                fetch.output(1, false, 1); fetch.output(2, false, 1); fetch.output(3, true, 1); assertEquals("completed", fetch.next());
            }
        }
    }

    @Test void cancellingDuringDecodeAllocationRejectsAdmissionWithoutCancellingAnotherRequest() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1000);
                var busy = new Call(p, input(d, 115, 5, 4, 4000, true)); var workers = Executors.newVirtualThreadPerTaskExecutor()) {
            busy.output(1, false, 1);
            var pending = workers.submit(() -> enqueue(p, 2000, input(d, 116, 11, 4, 3000, true)));
            await(() -> d.status().getRunningTaskInfoList().stream().filter(task -> task.getIsWaiting()).count() == 1);
            assertEquals(CancelStatusPB.CANCEL_STATUS_ACCEPTED, cancel(p, 116));
            var ack = pending.get(2, TimeUnit.SECONDS);
            assertEquals(0, ack.getSuccessesCount()); assertEquals(8429, ack.getErrors(0).getErrorInfo().getErrorCode());
            await(() -> d.status().getRunningTaskInfoList().stream().filter(task -> task.getIsWaiting()).count() == 0);
            assertEquals(1, d.status().getRunningTaskInfoCount());
        }
    }

    @Test void wideDecodeStepsKeepTheBudgetTailExact() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 16, 1, Map.of("decode", Map.of("tokens.per.step", 4)));
                var call = new Call(p, input(d, 1, 5, 10, 2000, true))) {
            call.output(1, false, 1); call.output(5, false, 4); call.output(9, false, 4); call.output(10, true, 1);
            assertEquals("completed", call.next()); assertEquals(3, metric(d, "rtp_llm_model_forward_seconds_count", "role=\"decode\""));
            assertEquals(9, metric(d, "rtp_llm_forward_tokens_total", "kind=\"output\""));
            assertEquals(3, metric(d, "rtp_llm_forward_tokens_total", "kind=\"compute\""));
            assertEquals(3, d.status().getFinishedTaskList(0).getIterateCount());
        }
    }

    @Test void sampledLengthOfOneCompletesDecodeWithoutAnExtraTokenOrForward() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1, Map.of("output", Map.of("mean.tokens", 1)));
                var call = new Call(p, input(d, 1, 5, 10, 2000, true))) {
            call.output(1, false, 1); call.output(1, true, 0); assertEquals("completed", call.next());
            assertEquals(0, metric(d, "rtp_llm_model_forward_seconds_count", "role=\"decode\""));
            assertFalse(d.status().getFinishedTaskList(0).hasErrorInfo()); assertEquals(16, d.status().getAvailableKvCache());
        }
    }

    @Test void sampledLengthIsStableAcrossRoundWidths() throws Exception {
        var compute = ComputeModel.fromJson(new ObjectMapper().readTree("""
            {"forward":{"expression":"1"},"output":{"mean_tokens":10,"stddev_percent":20,"seed":42}}
            """));
        int expected = compute.decodeOutputLimit("77", 3, 20, false);
        for (int width : new int[]{1, 4}) {
            try (var p = node("prefill", 16, 1);
                    var d = node("decode", 16, 1, Map.of("decode", Map.of("tokens.per.step", width), "output", Map.of("mean.tokens", 10, "stddev.percent", 20, "seed", 42)))) {
                var input = input(d, 77, 5, 20, 2000, true).toBuilder(); input.getGenerateConfigBuilder().setMinNewTokens(3);
                try (var call = new Call(p, input.build())) {
                    int sum = 0; boolean finished = false;
                    for (Object value; !(value = call.next()).equals("completed");) {
                        assertInstanceOf(GenerateOutputsPB.class, value); var flat = ((GenerateOutputsPB) value).getFlattenOutput();
                        assertFalse(finished); sum += flat.getAuxInfo(0).getStepOutputLen(); assertEquals(sum, flat.getAuxInfo(0).getOutputLen());
                        assertEquals(flat.getAuxInfo(0).getStepOutputLen(), flat.getOutputIds().getShape(2)); finished = flat.getFinished(0);
                    }
                    assertTrue(finished); assertEquals(expected, sum);
                }
            }
        }
    }

    @Test void ignoreEosKeepsAnExplicitOutputLengthAuthoritative() throws Exception {
        try (var p = node("prefill", 8, 1);
                var d = node("decode", 8, 1, Map.of("output", Map.of("mean.tokens", 1)))) {
            var input = input(d, 1, 3, 4, 2000, true).toBuilder(); input.getGenerateConfigBuilder().setIgnoreEos(true);
            try (var call = new Call(p, input.build())) { call.completeOutput(4); }
        }
    }

    @Test void decodeReportsOnlyCommittedOutputAtTheSampledLimit() throws Exception {
        try (var p = node("prefill", 16, 1); var d = node("decode", 16, 1,
                Map.of("decode", Map.of("tokens.per.step", 5), "output", Map.of("mean.tokens", 1)))) {
            var input = input(d, 1, 5, 20, 2000, true).toBuilder(); input.getGenerateConfigBuilder().setMinNewTokens(3);
            try (var call = new Call(p, input.build())) {
                call.output(1, false, 1); call.output(3, true, 2); assertEquals("completed", call.next());
                assertEquals(1, metric(d, "rtp_llm_forward_tokens_total", "kind=\"compute\""));
                assertEquals(2, metric(d, "rtp_llm_forward_tokens_total", "kind=\"output\""));
            }
            await(() -> p.status().getAvailableKvCache() == 32 && d.status().getAvailableKvCache() == 32);
        }
    }

    @Test void fractionalDecodeProgressReportsComputeAndOutputSeparately() throws Exception {
        try (var p = node("prefill", 16, 1); var d = node("decode", 16, 1,
                Map.of("decode", Map.of("tokens.per.step", 2.6)));
                var call = new Call(p, input(d, 1, 3, 8, 2000, true))) {
            call.output(1, false, 1);
            call.output(4, false, 3);
            call.output(7, false, 3);
            call.output(8, true, 1);
            assertEquals("completed", call.next());
            assertEquals(3, metric(d, "rtp_llm_model_forward_seconds_count", "role=\"decode\""));
            assertEquals(3, metric(d, "rtp_llm_forward_tokens_total", "kind=\"compute\""));
            assertEquals(7, metric(d, "rtp_llm_forward_tokens_total", "kind=\"output\""));
            assertTrue(metric(d, "rtp_llm_sp_estimate_tpot_us_sum", "") > 0);
            assertTrue(metric(p, "rtp_llm_gather_model_input_us_sum", "") > 0);
            assertTrue(metric(d, "rtp_llm_gather_model_input_us_sum", "") > 0);
        }
    }

    @Test void nonIncrementalFrontendRequestStillReceivesNativeDeltaChunks() throws Exception {
        try (var p = node("prefill", 8, 15); var d = node("decode", 8, 15); var call = new Call(p, input(d, 1, 5, 4, 2000, false))) {
            long ttft = -1;
            for (int i = 1; i <= 4; i++) {
                var output = call.output(i, i == 4, 1);
                var ids = output.getFlattenOutput().getOutputIds().getInt32Data().asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
                while (ids.hasRemaining()) assertEquals(5, ids.getInt());
                long current = output.getFlattenOutput().getAuxInfo(0).getFirstTokenCostTimeUs();
                if (ttft < 0) ttft = current; else assertEquals(ttft, current);
            }
            assertEquals("completed", call.next());
            await(() -> p.status().getAvailableKvCache() == 16 && d.status().getAvailableKvCache() == 16);
            assertEquals(1, metric(p, "rtp_llm_model_forward_seconds_count", "role=\"prefill\""));
            assertEquals(3, metric(d, "rtp_llm_model_forward_seconds_count", "role=\"decode\""));
            assertFalse(d.status().getFinishedTaskList(0).hasErrorInfo()); assertEquals(3, d.status().getFinishedTaskList(0).getIterateCount());
        }
    }

    @Test void incrementalStreamDoesNotRepeatFirstTokenOrReturnCumulativePayloads() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1); var call = new Call(p, input(d, 1, 3, 6, 2000, true))) {
            for (int i = 1; i <= 6; i++) call.output(i, i == 6, 1);
            assertEquals("completed", call.next()); assertEquals(5, metric(d, "rtp_llm_forward_tokens_total", "kind=\"output\""));
        }
    }

    @Test void invalidRouteAndUnsupportedModesFailBeforeAllocatingResources() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1)) {
            var invalid = input(d, 1, 3, 4, 1000, false).toBuilder(); invalid.getGenerateConfigBuilder().clearRoleAddrs();
            try (var call = new Call(p, invalid.build())) { assertEquals(605, code(call.error(Status.Code.INVALID_ARGUMENT))); }
            invalid = input(d, 1, 3, 4, 1000, false).toBuilder(); invalid.getGenerateConfigBuilder().setCanUsePdSeparation(false);
            try (var call = new Call(p, invalid.build())) { call.error(Status.Code.UNIMPLEMENTED); }
            assertEquals(16, p.status().getAvailableKvCache()); assertEquals(16, d.status().getAvailableKvCache());
        }
    }

    @Test void cancellationDuringPComputeFinishesForwardAndReleasesBothNodesWithoutOutput() throws Exception {
        try (var p = node("prefill", 8, 1000); var d = node("decode", 8, 1); var call = new Call(p, input(d, 1, 5, 4, 3000, true))) {
            await(() -> p.status().getRunningTaskInfoList().stream().filter(task -> !task.getIsWaiting()).count() == 1 && d.status().getRunningTaskInfoList().stream().filter(task -> task.getIsWaiting()).count() == 1);
            call.close();
            await(() -> p.status().getAvailableKvCache() == 16 && d.status().getAvailableKvCache() == 16);
            assertEquals(1, metric(p, "rtp_llm_model_forward_seconds_count", "role=\"prefill\""));
            assertTrue(metric(p, "rtp_llm_model_forward_seconds_sum", "role=\"prefill\"") >= 1);
            assertEquals(0, metric(p, "rtp_llm_forward_tokens_total", "kind=\"output\""));
        }
    }

    @Test
    void acceptedDecodeCancelKeepsPrefillResourcesUntilRunningForwardFinishes() throws Exception {
        long requestId = 2300;
        try (var p = node("prefill", 8, 1500); var d = node("decode", 8, 1)) {
            var request = input(d, requestId, 5, 4, 5000, true);
            assertEquals(1, enqueue(p, 2300, request).getSuccessesCount());
            await(() -> p.status().getRunningTaskInfoList().stream()
                .anyMatch(task -> task.getRequestId() == requestId && !task.getIsWaiting()));

            var cancel = CancelRequestPB.newBuilder()
                .setRequestId(requestId)
                .setPrefillAddress(p.node.rpcAddress())
                .build();
            var decode = RpcServiceGrpc.newBlockingStub(d.channel).withDeadlineAfter(2, TimeUnit.SECONDS);
            assertEquals(CancelStatusPB.CANCEL_STATUS_ACCEPTED, decode.cancel(cancel).getStatus());

            // At the 500 ms preemption budget the forward still owns its KV.
            TimeUnit.MILLISECONDS.sleep(500);
            var running = p.status();
            assertTrue(running.getAvailableKvCache() < 16);
            assertTrue(running.getFinishedTaskListList().stream().noneMatch(task -> task.getRequestId() == requestId));

            await(() -> p.status().getAvailableKvCache() == 16 && d.status().getAvailableKvCache() == 16);
            var finished = p.status().getFinishedTaskListList().stream()
                .filter(task -> task.getRequestId() == requestId)
                .findFirst().orElseThrow();
            assertEquals(8429, finished.getErrorInfo().getErrorCode());
            assertEquals(PriorityPreemptionProgressPB.PRIORITY_PREEMPTION_CANCELED,
                finished.getPriorityPreemptionProgress());
            assertEquals(0, metric(p, "rtp_llm_forward_tokens_total", "kind=\"output\""));
        }
    }

    @Test void upstreamOutputDisconnectDoesNotCancelDCompute() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 50); var call = new Call(p, input(d, 1, 5, 4, 3000, true))) {
            call.output(1, false, 1); await(() -> d.status().getRunningTaskInfoList().stream().filter(task -> !task.getIsWaiting()).count() == 1);
            call.close(); await(() -> d.status().getAvailableKvCache() == 16);
            assertEquals(3, metric(d, "rtp_llm_model_forward_seconds_count", "role=\"decode\""));
            assertEquals(16, p.status().getAvailableKvCache());
        }
    }

    @Test void prefillDoesNotStartBeforeDecodeAllocationAcknowledgement() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1); var holder = assertInstanceOf(Ready.class, d.node.cacheManager().prepare(12, List.of())).lease();
                var call = new Call(p, input(d, 1, 5, 4, 2500, true))) {
            await(() -> d.status().getRunningTaskInfoList().stream().filter(task -> task.getIsWaiting()).count() == 1);
            assertEquals(1, p.status().getRunningTaskInfoCount());
            assertEquals(TaskPhase.TASK_PHASE_PENDING, p.status().getRunningTaskInfo(0).getPhase());
            assertEquals(16, p.status().getAvailableKvCache());
            assertEquals(0, metric(p, "rtp_llm_requests_started_total", "")); holder.close();
            for (int n = 1; n <= 4; n++) call.output(n, n == 4, 1);
            assertEquals("completed", call.next());
        }
    }

    @Test void growthPressureFailsLikeRtpAndCannotResumeAfterRelease() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 4, 10); var holder = assertInstanceOf(Ready.class, d.node.cacheManager().prepare(4, List.of())).lease();
                var call = new Call(p, input(d, 1, 3, 6, 2500, true))) {
            assertEquals(602, code(call.errorAfterProgress(Status.Code.RESOURCE_EXHAUSTED, 2)));
            assertEquals(4, d.status().getAvailableKvCache()); holder.close();
            assertNull(call.outputs.poll(150, TimeUnit.MILLISECONDS));
            assertEquals(8, d.status().getAvailableKvCache());
            assertEquals(0, d.node.cacheManager().snapshot(-1, true).keys().length);
            assertEquals(1, metric(d, "rtp_llm_model_forward_seconds_count", "role=\"decode\""));
        }
    }

    @Test void growthBeyondPhysicalCapacityFailsWith602AndDoesNotPublishDCache() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 3, 1); var call = new Call(p, input(d, 1, 3, 6, 2000, true))) {
            assertEquals(602, code(call.errorAfterProgress(Status.Code.RESOURCE_EXHAUSTED, 4)));
            assertEquals(6, d.status().getAvailableKvCache()); assertEquals(0, d.node.cacheManager().snapshot(-1, true).keys().length);
        }
    }

    @Test void deadlineDuringCapacityWaitReleasesRequestAndDoesNotWakeIntoGeneration() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 4, 1); var holder = assertInstanceOf(Ready.class, d.node.cacheManager().prepare(6, List.of())).lease();
                var call = new Call(p, input(d, 1, 3, 6, 300, true))) {
            await(() -> d.status().getRunningTaskInfoList().stream().filter(task -> task.getIsWaiting()).count() == 1);
            call.error(Status.Code.DEADLINE_EXCEEDED);
            await(() -> d.status().getRunningTaskInfoList().stream().filter(task -> task.getIsWaiting()).count() == 0); holder.close();
            await(() -> d.status().getAvailableKvCache() == 8);
            assertEquals(0, metric(d, "rtp_llm_model_forward_seconds_count", "role=\"decode\""));
            assertEquals(0, metric(p, "rtp_llm_model_forward_seconds_count", "role=\"prefill\""));
            assertNull(call.outputs.poll(150, TimeUnit.MILLISECONDS));
        }
    }

    @Test void closingDecodeMidGenerationFailsPRequestAndReleasesP() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1000); var call = new Call(p, input(d, 1, 3, 4, 2000, true))) {
            call.output(1, false, 1); await(() -> d.status().getRunningTaskInfoList().stream().filter(task -> !task.getIsWaiting()).count() == 1); d.node.close();
            call.error(Status.Code.UNAVAILABLE); assertEquals(16, p.status().getAvailableKvCache());
        }
    }

    @Test void cancellingOneRequestDoesNotCloseSharedChannelOrCancelAnother() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 30);
                var first = new Call(p, input(d, 1, 3, 6, 2500, true)); var second = new Call(p, input(d, 2, 3, 4, 2500, true))) {
            first.output(1, false, 1); second.output(1, false, 1); first.close();
            for (int i = 2; i <= 4; i++) second.output(i, i == 4, 1);
            assertEquals("completed", second.next()); await(() -> d.status().getAvailableKvCache() == 16);
        }
    }

    @Test void unlimitedRequestIsOwnedByItsPCallAndCanCompleteNormally() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1); var call = new Call(p, input(d, 1, 3, 4, 0, true))) {
            call.completeOutput(4);
        }
    }

    @Test void duplicatePRequestCannotReplaceTheOriginalOwner() throws Exception {
        try (var p = node("prefill", 8, 1000); var d = node("decode", 8, 1); var first = new Call(p, input(d, 1, 3, 4, 2500, true))) {
            await(() -> p.status().getRunningTaskInfoList().stream().filter(task -> !task.getIsWaiting()).count() == 1);
            try (var duplicate = new Call(p, input(d, 1, 3, 4, 2500, true))) { duplicate.error(Status.Code.ALREADY_EXISTS); }
            assertEquals(1, p.status().getRunningTaskInfoCount()); first.close();
            await(() -> p.status().getAvailableKvCache() == 16 && d.status().getAvailableKvCache() == 16);
        }
    }

    @Test void closingPAfterLoadStillCancelsTheRemoteGeneration() throws Exception {
        try (var p = node("prefill", 8, 1); var d = node("decode", 8, 1000); var call = new Call(p, input(d, 1, 3, 4, 2500, true))) {
            call.output(1, false, 1); await(() -> d.status().getRunningTaskInfoList().stream().filter(task -> !task.getIsWaiting()).count() == 1); p.node.close();
            assertInstanceOf(Throwable.class, call.next()); await(() -> d.status().getAvailableKvCache() == 16);
        }
    }

    @Test void slowConsumerDoesNotHoldDecodeCompletionOrKv() throws Exception {
        try (var p = node("prefill", 8, 0); var d = node("decode", 2048, 0); var context = Context.current().withCancellation()) {
            var replies = new LinkedBlockingQueue<Object>();
            context.run(() -> RpcServiceGrpc.newStub(p.channel).generateStreamCall(input(d, 1, 3, 3000, 5000, false),
                new io.grpc.stub.ClientResponseObserver<GenerateInputPB, GenerateOutputsPB>() {
                    @Override public void beforeStart(io.grpc.stub.ClientCallStreamObserver<GenerateInputPB> request) { request.disableAutoRequestWithInitial(1); }
                    @Override public void onNext(GenerateOutputsPB value) { replies.add(value); }
                    @Override public void onError(Throwable error) { replies.add(error); }
                    @Override public void onCompleted() { replies.add("completed"); }
                }));
            assertInstanceOf(GenerateOutputsPB.class, replies.poll(3, TimeUnit.SECONDS));
            await(() -> d.status().getFinishedTaskListCount() == 1 && p.status().getAvailableKvCache() == 16 && d.status().getAvailableKvCache() == 4096);
            assertFalse(d.status().getFinishedTaskList(0).hasErrorInfo());
            assertEquals(2999, metric(d, "rtp_llm_model_forward_seconds_count", "role=\"decode\""));
        }
    }

    @Test void downstreamFailureDuringPrefillFinishesForwardAndReleasesKv() throws Exception {
        try (var p = node("prefill", 8, 1000); var d = node("decode", 8, 1);
             var call = new Call(p, input(d, 2400, 3, 4, 3000, true))) {
            await(() -> p.status().getRunningTaskInfoList().stream().filter(task -> !task.getIsWaiting()).count() == 1);
            d.node.close();
            call.error(Status.Code.UNAVAILABLE);
            await(() -> p.status().getAvailableKvCache() == 16);
            assertEquals(1, metric(p, "rtp_llm_model_forward_seconds_count", "role=\"prefill\""));
            assertEquals(0, metric(p, "rtp_llm_forward_tokens_total", "kind=\"output\""));
        }
    }

    @Test void decodeComputeAndCapacityDoNotWaitForRemoteOutputConsumption() throws Exception {
        try (var d = node("decode", 2048, 0); var context = Context.current().withCancellation()) {
            var replies = new LinkedBlockingQueue<Object>();
            var stream = context.call(() -> MockDecodeServiceGrpc.newStub(d.channel).remoteGenerate(
                new io.grpc.stub.ClientResponseObserver<DecodeFrame, GenerateOutputsPB>() {
                    public void beforeStart(io.grpc.stub.ClientCallStreamObserver<DecodeFrame> request) {
                        request.disableAutoRequestWithInitial(2);
                    }
                    public void onNext(GenerateOutputsPB output) { replies.add(output); }
                    public void onError(Throwable error) { replies.add(error); }
                    public void onCompleted() { replies.add("completed"); }
                }));
            var request = input(d, 2500, 3, 3000, 5000, false);
            stream.onNext(DecodeAdmissionTest.allocate("p", request));
            assertInstanceOf(GenerateOutputsPB.class, replies.poll(3, TimeUnit.SECONDS));
            stream.onNext(DecodeFrame.newBuilder().setStage(RemoteStage.LOAD).setClientId("p").setRequestId(2500).build());
            assertInstanceOf(GenerateOutputsPB.class, replies.poll(3, TimeUnit.SECONDS));
            stream.onNext(DecodeFrame.newBuilder().setStage(RemoteStage.GENERATE)
                .setClientId("p").setRequestId(2500).setFirstGenerateTokenId(3).build());
            stream.onCompleted();
            await(() -> d.status().getFinishedTaskListCount() == 1 && d.status().getAvailableKvCache() == 4096);
            assertFalse(d.status().getFinishedTaskList(0).hasErrorInfo());
            assertEquals(2999, metric(d, "rtp_llm_model_forward_seconds_count", "role=\"decode\""));
            assertTrue(replies.isEmpty());
        }
    }

    @Test void downstreamFailureBeforeFirstTokenCancelsRetainedPSource() throws Exception {
        try (var p = node("prefill", 8, 1000); var d = node("decode", 8, 1)) {
            var input = input(d, 1, 3, 4, 1000, true); d.node.close();
            try (var call = new Call(p, input)) {
                call.error(Status.Code.UNAVAILABLE); await(() -> p.status().getAvailableKvCache() == 16);
                assertEquals(0, metric(p, "rtp_llm_model_forward_seconds_count", "role=\"prefill\""));
            }
        }
    }

    @Test void masterBatchWaitsForAllDecodePreparationsAndExecutesOnePrefillForward() throws Exception {
        var settings = Map.<String, Object>of("settings", Map.of("concurrency_limit", 4, "max_batch_tokens_size", 100));
        try (var p = node("prefill", 16, 10, settings); var d = node("decode", 8, 1);
             var holder = assertInstanceOf(Ready.class, d.node.cacheManager().prepare(8, List.of())).lease();
             var workers = Executors.newVirtualThreadPerTaskExecutor()) {
            var accepted = workers.submit(() -> enqueue(p, 2000,
                input(d, 701, 5, 3, 3000, true), input(d, 702, 7, 3, 3000, true)));
            await(() -> d.status().getRunningTaskInfoCount() == 2 && d.status().getAvailableKvCache() < 8);
            assertFalse(accepted.isDone());
            assertEquals(0, metric(p, "rtp_llm_requests_started_total", ""));
            holder.close();
            var ack = accepted.get(3, TimeUnit.SECONDS);
            assertEquals(2, ack.getSuccessesCount()); assertEquals(0, ack.getErrorsCount());
            await(() -> p.status().getFinishedTaskListCount() == 2 && d.status().getFinishedTaskListCount() == 2);
            assertEquals(1, metric(p, "rtp_llm_model_forward_seconds_count", "role=\"prefill\""));
            assertEquals(32, p.status().getAvailableKvCache()); assertEquals(16, d.status().getAvailableKvCache());
        }
    }

    @Test void failedDecodePreparationDoesNotDiscardTheSuccessfulBatchMember() throws Exception {
        var settings = Map.<String, Object>of("settings", Map.of("concurrency_limit", 4, "max_batch_tokens_size", 100));
        try (var p = node("prefill", 16, 10, settings); var d = node("decode", 8, 1)) {
            var ack = enqueue(p, 2000, input(d, 711, 5, 3, 2000, true), input(d, 712, 50, 3, 2000, true));
            assertEquals(1, ack.getSuccessesCount()); assertEquals(711, ack.getSuccesses(0).getRequestId());
            assertEquals(1, ack.getErrorsCount()); assertEquals(602, ack.getErrors(0).getErrorInfo().getErrorCode());
            await(() -> p.status().getFinishedTaskListCount() == 2 && d.status().getFinishedTaskListCount() == 1);
            assertEquals(1, metric(p, "rtp_llm_model_forward_seconds_count", "role=\"prefill\""));
            assertEquals(32, p.status().getAvailableKvCache()); assertEquals(16, d.status().getAvailableKvCache());
        }
    }

    @Test void decodeRpcTimeoutReturnsBatchAndReleasesKvWithoutRequestTimeout() throws Exception {
        var settings = Map.<String, Object>of("settings", Map.of("max_rpc_timeout_ms", 1000));
        try (var p = node("prefill", 16, 10, settings); var d = node("decode", 8, 1);
             var holder = assertInstanceOf(Ready.class, d.node.cacheManager().prepare(8, List.of())).lease();
             var workers = Executors.newVirtualThreadPerTaskExecutor()) {
            var accepted = workers.submit(() -> enqueue(p, 2000,
                input(d, 731, 5, 3, 0, true), input(d, 732, 7, 3, 0, true)));
            await(() -> d.status().getRunningTaskInfoCount() == 2 && d.status().getAvailableKvCache() < 8);
            assertFalse(accepted.isDone());

            var response = accepted.get(3, TimeUnit.SECONDS);
            assertEquals(2, response.getSuccessesCount() + response.getErrorsCount());
            assertTrue(response.getErrorsList().stream()
                .anyMatch(error -> error.getErrorInfo().getErrorCode() == Status.Code.DEADLINE_EXCEEDED.value()));
            await(() -> d.status().getFinishedTaskListCount() == 2 && d.status().getAvailableKvCache() == 8);
        }
    }

    @Test void cancellingOneMemberDuringBatchPreparationUnblocksTheRemainingGroup() throws Exception {
        var settings = Map.<String, Object>of("settings", Map.of("concurrency_limit", 4, "max_batch_tokens_size", 100));
        try (var p = node("prefill", 16, 10, settings); var d = node("decode", 8, 1);
             var holder = assertInstanceOf(Ready.class, d.node.cacheManager().prepare(8, List.of())).lease();
             var workers = Executors.newVirtualThreadPerTaskExecutor()) {
            var accepted = workers.submit(() -> enqueue(p, 2000,
                input(d, 721, 5, 3, 3000, true), input(d, 722, 5, 3, 3000, true)));
            await(() -> d.status().getRunningTaskInfoCount() == 2 && d.status().getAvailableKvCache() < 8);
            long pending = d.status().getRunningTaskInfoList().stream()
                .filter(task -> task.getPhase() == TaskPhase.TASK_PHASE_RECEIVED).findFirst().orElseThrow().getRequestId();
            assertEquals(CancelStatusPB.CANCEL_STATUS_ACCEPTED, cancel(p, pending));
            var ack = accepted.get(3, TimeUnit.SECONDS);
            assertEquals(1, ack.getSuccessesCount()); assertEquals(1, ack.getErrorsCount());
            assertEquals(pending, ack.getErrors(0).getRequestId());
            assertEquals(8429, ack.getErrors(0).getErrorInfo().getErrorCode());
            await(() -> p.status().getFinishedTaskListCount() == 2 && d.status().getFinishedTaskListCount() == 2);
            assertEquals(1, metric(p, "rtp_llm_model_forward_seconds_count", "role=\"prefill\""));
            assertEquals(8, d.status().getAvailableKvCache());
            holder.close(); assertEquals(16, d.status().getAvailableKvCache());
        }
    }

    @Test void rejectedPrefillMemberKeepsNativeInputErrorAndReleasesItsPreparedDecode() throws Exception {
        var settings = Map.<String, Object>of("settings", Map.of("concurrency_limit", 4,
            "max_batch_tokens_size", 100, "max_seq_len", 8));
        try (var p = node("prefill", 16, 10, settings); var d = node("decode", 16, 1)) {
            var ack = enqueue(p, 2000, input(d, 731, 5, 3, 2000, true), input(d, 732, 8, 3, 2000, true));
            assertEquals(1, ack.getSuccessesCount()); assertEquals(731, ack.getSuccesses(0).getRequestId());
            assertEquals(1, ack.getErrorsCount()); assertEquals(605, ack.getErrors(0).getErrorInfo().getErrorCode());
            await(() -> p.status().getFinishedTaskListCount() == 2 && d.status().getFinishedTaskListCount() == 2);
            assertEquals(32, p.status().getAvailableKvCache()); assertEquals(32, d.status().getAvailableKvCache());
        }
    }

    @Test void contextLimitFinishesBeforeRequestedLengthIncludingFirstTokenOnlyDecode() throws Exception {
        for (int sequence : List.of(4, 6)) try (var p = node("prefill", 16, 0);
                var d = node("decode", 16, 0, Map.of("settings", Map.of("max_seq_len", sequence),
                    "mock.compute", Map.of("decode", Map.of("tokens.per.step", 3))))) {
            var request = input(d, sequence, 3, 100, 3000, true).toBuilder();
            request.getGenerateConfigBuilder().setIgnoreEos(true).setMinNewTokens(50);
            try (var call = new Call(p, request.build())) {
                call.output(1, false, 1);
                if (sequence == 4) call.output(1, true, 0);
                else call.output(3, true, 2);
                assertEquals("completed", call.next());
            }
        }
    }

    @Test void prefillCanFinishAtItsContextLimit() throws Exception {
        try (var p = node("prefill", 16, 0, Map.of("settings", Map.of("max_seq_len", 4)));
                var d = node("decode", 16, 0)) {
            var request = input(d, 100, 3, 100, 3000, true).toBuilder();
            request.getGenerateConfigBuilder().setIgnoreEos(true).setMinNewTokens(50);
            try (var call = new Call(p, request.build())) {
                call.output(1, true, 1);
                assertEquals("completed", call.next());
            }
        }
    }

    private Harness node(String role, int blocks, int millis) throws Exception { return node(role, blocks, millis, Map.of()); }

    private Harness node(String role, int blocks, int millis, Map<String, Object> models) throws Exception {
        var json = new ObjectMapper(); ObjectNode root = json.valueToTree(LLMMockEngineTest.configuration(role));
        ((ObjectNode) root.path("component").path("config")).put("seq_size_per_block", 2).put("reuse_cache", true);
        // This suite exercises native batch admission as well as individual PD calls.
        if (role.equals("prefill")) ((ObjectNode) root.path("component").path("config")).put("mock.scheduler.mode", "group");
        ((ObjectNode) root.path("component").path("config")).put("test_block_num", blocks + 1);
        ((ObjectNode) root.path("component").path("config").path("mock.compute").path("forward")).put("expression", Integer.toString(millis));
        models.forEach((key, value) -> {
            var compute = (ObjectNode) root.path("component").path("config").path("mock.compute");
            if (key.equals("settings")) ((ObjectNode) root.path("component").path("config")).setAll((ObjectNode) json.valueToTree(value));
            else if (key.equals("mock.compute")) compute.setAll((ObjectNode) json.valueToTree(value));
            else compute.set(key, json.valueToTree(value));
        });
        var path = directory.resolve(role + ".json"); json.writeValue(path.toFile(), root);
        return new Harness(LLMMockEngine.start(RtpConfig.load(path)));
    }

    private static GenerateInputPB input(Harness d, long id, int length, int output, int timeout, boolean incremental) {
        int port = Integer.parseInt(d.node.rpcAddress().split(":")[1]);
        return GenerateInputPB.newBuilder().setRequestId(id).setPriority(7).addAllTokenIds(IntStream.rangeClosed(1, length).boxed().toList())
            .setGenerateConfig(GenerateConfigPB.newBuilder().setMaxNewTokens(output).setTimeoutMs(timeout).setReuseCache(true)
                .setCanUsePdSeparation(true).setReturnIncremental(incremental).addRoleAddrs(RoleAddrPB.newBuilder()
                    .setRole(RoleAddrPB.RoleType.DECODE).setIp("127.0.0.1").setGrpcPort(port))).build();
    }

    private static void await(BooleanSupplier condition) throws Exception {
        long end = System.nanoTime() + TimeUnit.SECONDS.toNanos(4);
        while (!condition.getAsBoolean()) { if (System.nanoTime() >= end) fail("Condition timed out"); Thread.sleep(5); }
    }

    private static GenerateInputPB image(GenerateInputPB input, int port) {
        var result = input.toBuilder().addMultimodalInputs(MultimodalInputPB.newBuilder()
            .setMultimodalType(1).setMultimodalUrl("image"))
            .setTokenIds(1, org.flexlb.mock.protocol.MultimodalProtocol.IMAGE_TOKEN);
        result.getGenerateConfigBuilder().addRoleAddrs(RoleAddrPB.newBuilder()
            .setRole(RoleAddrPB.RoleType.VIT).setIp("127.0.0.1").setGrpcPort(port));
        return result.build();
    }

    private static long code(Throwable error) throws Exception {
        return ErrorDetailsPB.parseFrom(Status.trailersFromThrowable(error).get(Metadata.Key.of("grpc-status-details-bin", Metadata.BINARY_BYTE_MARSHALLER))).getErrorCode();
    }

    private static double metric(Harness node, String name, String label) throws Exception {
        try (var stream = java.net.URI.create((String) node.node.endpoints().get("metrics")).toURL().openStream()) {
            return LocalRpcTest.sample(new String(stream.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8), name, label);
        }
    }

    private static EnqueueBatchResponsePB enqueue(Harness p, long ttl, GenerateInputPB... inputs) {
        var slot = EnqueueBatchDpSlotPB.newBuilder();
        for (var input : inputs) slot.addRequests(EnqueueBatchExternalInputPB.newBuilder().setInput(input));
        return RpcServiceGrpc.newBlockingStub(p.channel).withDeadlineAfter(4, TimeUnit.SECONDS).enqueueBatch(
            EnqueueBatchRequestPB.newBuilder().setBatchId(81).setFetchAttachTimeoutMs(ttl).addDpSlots(slot).build());
    }

    private static CancelStatusPB cancel(Harness p, long id) {
        return RpcServiceGrpc.newBlockingStub(p.channel).withDeadlineAfter(3, TimeUnit.SECONDS)
            .cancel(CancelRequestPB.newBuilder().setRequestId(id).build()).getStatus();
    }

    /**
     * Owns a local mock engine and the gRPC channel used by the test.
     */
    private static final class Harness implements AutoCloseable {
        final LLMMockEngine node;
        final ManagedChannel channel;

        Harness(LLMMockEngine node) { this.node = node; channel = ManagedChannelBuilder.forTarget(node.rpcAddress()).usePlaintext().build(); }

        @Override public void close() throws Exception { channel.shutdownNow().awaitTermination(3, TimeUnit.SECONDS); node.close(); }

        WorkerStatusPB status() { return RpcServiceGrpc.newBlockingStub(channel).withDeadlineAfter(3, TimeUnit.SECONDS).getWorkerStatus(StatusVersionPB.getDefaultInstance()); }
    }

    /**
     * Opens a Prefill stream and exposes its responses to the test.
     */
    private static final class Call implements AutoCloseable {
        final Context.CancellableContext context = Context.current().withCancellation();
        final BlockingQueue<Object> outputs = new LinkedBlockingQueue<>();

        Call(Harness p, GenerateInputPB input) { this(p, input, false); }

        Call(Harness p, GenerateInputPB input, boolean fetch) { context.run(() -> {
            var observer = new StreamObserver<GenerateOutputsPB>() {
            @Override public void onNext(GenerateOutputsPB value) { outputs.add(value); }
            @Override public void onError(Throwable error) { outputs.add(error); }
            @Override public void onCompleted() { outputs.add("completed"); }
            };
            if (fetch) RpcServiceGrpc.newStub(p.channel).fetchResponse(FetchRequestPB.newBuilder().setRequestId(input.getRequestId()).build(), observer);
            else RpcServiceGrpc.newStub(p.channel).generateStreamCall(input, observer);
        }); }

        @Override public void close() { context.cancel(null); }

        GenerateOutputsPB output(int count, boolean finished, int width) throws Exception {
            var value = next(); assertInstanceOf(GenerateOutputsPB.class, value, String.valueOf(value)); var output = (GenerateOutputsPB) value;
            var flat = output.getFlattenOutput(); assertEquals(count, flat.getAuxInfo(0).getOutputLen());
            assertEquals(finished, flat.getFinished(0)); assertEquals(width, flat.getOutputIds().getShape(2));
            assertEquals(width * 4, flat.getOutputIds().getInt32Data().size()); assertTrue(flat.getAuxInfo(0).getPdSep());
            return output;
        }

        Object next() throws Exception { var value = outputs.poll(4, TimeUnit.SECONDS); assertNotNull(value); return value; }

        void completeOutput(int expected) throws Exception {
            int length = 0;
            while (true) {
                var value = next(); assertInstanceOf(GenerateOutputsPB.class, value);
                var flat = ((GenerateOutputsPB) value).getFlattenOutput();
                int width = Math.toIntExact(flat.getOutputIds().getShape(2)); length += width;
                assertEquals(length, flat.getAuxInfo(0).getOutputLen());
                assertEquals(width * 4, flat.getOutputIds().getInt32Data().size());
                assertTrue(width <= GenerateResponseStream.MAX_FRAME_TOKENS);
                if (flat.getFinished(0)) break;
            }
            assertEquals(expected, length); assertEquals("completed", next());
        }

        Throwable errorAfterProgress(Status.Code expected, int maximum) throws Exception {
            int length = 0;
            while (true) {
                var value = next();
                if (value instanceof Throwable error) { assertEquals(expected, Status.fromThrowable(error).getCode()); return error; }
                assertInstanceOf(GenerateOutputsPB.class, value);
                var flat = ((GenerateOutputsPB) value).getFlattenOutput();
                length += flat.getOutputIds().getShape(2);
                assertEquals(length, flat.getAuxInfo(0).getOutputLen());
                assertTrue(length <= maximum); assertFalse(flat.getFinished(0));
            }
        }

        Throwable error(Status.Code expected) throws Exception { var value = next(); assertInstanceOf(Throwable.class, value);
            assertEquals(expected, Status.fromThrowable((Throwable) value).getCode()); return (Throwable) value; }
    }

}
