package org.flexlb.mock;

import io.grpc.stub.StreamObserver;
import org.flexlb.worker.rpc.protocol.EngineRpcService;
import org.flexlb.worker.rpc.protocol.RpcServiceGrpc;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Consumer;

/**
 * Mock implementation of {@link RpcServiceGrpc.RpcServiceImplBase}.
 *
 * <p>Implements only the RPCs needed by FlexLB's batch scheduler:
 * <ul>
 *   <li>{@code enqueueBatch()} — records requests, applies configured delay, returns success/error</li>
 *   <code>getWorkerStatus()} — returns configurable {@link EngineRpcService.WorkerStatusPB}</code>
 *   <li>{@code getCacheStatus()} — returns configurable {@link EngineRpcService.CacheStatusPB}</li>
 *   <li>{@code checkHealth()} — always returns healthy</li>
 * </ul>
 * All other RPCs fall through to the default (UNIMPLEMENTED) behavior.
 *
 * <p>All call records use thread-safe collections ({@link CopyOnWriteArrayList},
 * {@link java.util.concurrent.ConcurrentHashMap}) so they can be read from test threads
 * for assertion without additional synchronization.
 */
public class MockRpcService extends RpcServiceGrpc.RpcServiceImplBase {
    private static final Logger log = LoggerFactory.getLogger(MockRpcService.class);

    // The fixture has no decoder execution or KV allocation. Fencing under this
    // lock prevents delayed Enqueue handlers from creating any later acceptance.
    private final java.util.Map<Long, Long> fences = new java.util.HashMap<>();
    private final List<FinishedTask> finishedTasks = new ArrayList<>();

    private volatile Consumer<EngineRpcService.EnqueueBatchRequestPB> acceptedBatchListener;
    private volatile Runnable cancelledTaskListener = () -> {};

    // ==================== Call records (thread-safe, for assertions) ====================

    /**
     * All EnqueueBatch requests received, in arrival order.
     */
    final CopyOnWriteArrayList<EngineRpcService.EnqueueBatchRequestPB> enqueuedRequests =
            new CopyOnWriteArrayList<>();

    /**
     * Counter for GetWorkerStatus calls.
     */
    final AtomicLong workerStatusCallCount = new AtomicLong(0);

    // ==================== Behavior (volatile, hot-swappable) ====================

    private volatile MockWorkerBehavior behavior = MockWorkerBehavior.builder().build();

    /**
     * Optional execution bridge for tests that exercise repeated delivery and status polling.
     */
    public void onAcceptedBatch(Consumer<EngineRpcService.EnqueueBatchRequestPB> listener) {
        acceptedBatchListener = listener;
    }

    /**
     * Publish authoritative, versioned completion facts through GetWorkerStatus.
     */
    public void completeBatch(EngineRpcService.EnqueueBatchRequestPB batch) {
        synchronized (finishedTasks) {
            for (var slot : batch.getDpSlotsList()) {
                for (var external : slot.getRequestsList()) {
                    var input = external.getInput();
                    var task =
                            EngineRpcService.TaskInfoPB.newBuilder()
                                    .setRequestId(input.getRequestId())
                                    .setInputLength(input.getTokenIdsCount())
                                    .setBatchId(batch.getBatchId())
                                    .setPhase(EngineRpcService.TaskPhase.TASK_PHASE_RUNNING)
                                    .setEndTimeMs(System.currentTimeMillis())
                                    .setExecutionTimeMs(1)
                                    .setIterateCount(1)
                                    .build();
                    finishedTasks.add(new FinishedTask(finishedTasks.size() + 1L, task));
                }
            }
        }
    }

    /**
     * Update behavior at runtime.  Thread-safe — the next RPC will see the new config.
     */
    public void setBehavior(MockWorkerBehavior behavior) {
        this.behavior = behavior;
    }

    // ==================== Accessors for test assertions ====================

    /**
     * Release a payload after a test has retained the evidence it needs.
     */
    public void removeRecordedBatch(EngineRpcService.EnqueueBatchRequestPB batch) {
        enqueuedRequests.remove(batch);
    }

    public int getEnqueueCount() {
        return enqueuedRequests.size();
    }

    public long getWorkerStatusCallCount() {
        return workerStatusCallCount.get();
    }

    /**
     * Clear all call records (useful between test cases sharing a worker).
     */
    public void resetRecords() {
        enqueuedRequests.clear();
        workerStatusCallCount.set(0);
    }

    // ==================== RPC implementations ====================

    @Override
    public void enqueueBatch(
            EngineRpcService.EnqueueBatchRequestPB request,
            StreamObserver<EngineRpcService.EnqueueBatchResponsePB> responseObserver) {
        enqueuedRequests.add(request);
        MockWorkerBehavior beh = behavior;
        log.debug(
                "MockRpcService enqueueBatch: batch_id={}, dp_slots={}, delay_ms={}, fail={}",
                request.getBatchId(),
                request.getDpSlotsCount(),
                beh.getEnqueueDelayMs(),
                beh.isFailOnEnqueue());

        if (beh.getEnqueueDelayMs() > 0) {
            try {
                Thread.sleep(beh.getEnqueueDelayMs());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }

        EngineRpcService.EnqueueBatchResponsePB.Builder responseBuilder =
                EngineRpcService.EnqueueBatchResponsePB.newBuilder()
                        .setBatchId(request.getBatchId());

        synchronized (fences) {
            if (beh.isFailOnEnqueue()) {
                for (EngineRpcService.EnqueueBatchDpSlotPB slot : request.getDpSlotsList()) {
                    for (EngineRpcService.EnqueueBatchExternalInputPB ext :
                            slot.getRequestsList()) {
                        long reqId = ext.getInput().getRequestId();
                        responseBuilder.addErrors(
                                EngineRpcService.EnqueueBatchErrorPB.newBuilder()
                                        .setRequestId(reqId)
                                        .setErrorInfo(
                                                EngineRpcService.ErrorDetailsPB.newBuilder()
                                                        .setErrorCode(beh.getEnqueueErrorCode())
                                                        .setErrorMessage(
                                                                beh.getEnqueueErrorMessage())
                                                        .build())
                                        .build());
                    }
                }
            } else {
                for (EngineRpcService.EnqueueBatchDpSlotPB slot : request.getDpSlotsList()) {
                    for (EngineRpcService.EnqueueBatchExternalInputPB ext :
                            slot.getRequestsList()) {
                        long reqId = ext.getInput().getRequestId();
                        if (fences.containsKey(reqId)) {
                            responseBuilder.addErrors(
                                    EngineRpcService.EnqueueBatchErrorPB.newBuilder()
                                            .setRequestId(reqId)
                                            .setErrorInfo(
                                                    EngineRpcService.ErrorDetailsPB.newBuilder()
                                                            .setErrorCode(1)
                                                            .setErrorMessage("request cancelled")));
                            continue;
                        }
                        responseBuilder.addSuccesses(
                                EngineRpcService.EnqueueBatchSuccessPB.newBuilder()
                                        .setRequestId(reqId)
                                        .build());
                    }
                }
            }
        }
        responseObserver.onNext(responseBuilder.build());
        responseObserver.onCompleted();
        Consumer<EngineRpcService.EnqueueBatchRequestPB> listener = acceptedBatchListener;
        if (!beh.isFailOnEnqueue() && listener != null) {
            listener.accept(request);
        }
    }

    @Override
    public void cancel(
            EngineRpcService.CancelRequestPB request,
            StreamObserver<EngineRpcService.CancelResponsePB> observer) {
        if (!request.getPrefillAddress().isEmpty()) {
            var prefill =
                    io.grpc.ManagedChannelBuilder.forTarget(request.getPrefillAddress())
                            .usePlaintext()
                            .build();
            try {
                RpcServiceGrpc.newBlockingStub(prefill)
                        .withDeadlineAfter(1, java.util.concurrent.TimeUnit.SECONDS)
                        .cancel(request.toBuilder().clearPrefillAddress().build());
            } catch (io.grpc.StatusRuntimeException failure) {
                observer.onError(failure);
                return;
            } finally {
                prefill.shutdownNow();
            }
        }
        synchronized (fences) {
            if (fences.putIfAbsent(request.getRequestId(), request.getCancelErrorCode()) == null) {
                synchronized (finishedTasks) {
                    var task =
                            EngineRpcService.TaskInfoPB.newBuilder()
                                    .setRequestId(request.getRequestId())
                                    .setPhase(EngineRpcService.TaskPhase.TASK_PHASE_RUNNING)
                                    .setEndTimeMs(System.currentTimeMillis())
                                    .setErrorInfo(
                                            EngineRpcService.ErrorDetailsPB.newBuilder()
                                                    .setErrorCode(
                                                            request.getCancelErrorCode() == 0
                                                                    ? EngineRpcService.ErrorCodePB
                                                                            .PRIORITY_PREEMPTED_VALUE
                                                                    : (int)
                                                                            request
                                                                                    .getCancelErrorCode()))
                                    .build();
                    finishedTasks.add(new FinishedTask(finishedTasks.size() + 1L, task));
                }
            }
        }
        cancelledTaskListener.run();
        observer.onNext(
                EngineRpcService.CancelResponsePB.newBuilder()
                        .setStatus(EngineRpcService.CancelStatusPB.CANCEL_STATUS_TOMBSTONED)
                        .build());
        observer.onCompleted();
    }

    @Override
    public void getWorkerStatus(
            EngineRpcService.StatusVersionPB request,
            StreamObserver<EngineRpcService.WorkerStatusPB> responseObserver) {
        workerStatusCallCount.incrementAndGet();
        MockWorkerBehavior beh = behavior;

        EngineRpcService.WorkerStatusPB.Builder builder =
                EngineRpcService.WorkerStatusPB.newBuilder()
                        .setAlive(true)
                        .setRoleType(beh.getRoleType())
                        .setAvailableConcurrency(beh.getAvailableConcurrency())
                        .setAvailableKvCache(beh.getAvailableKvCache())
                        .setTotalKvCache(beh.getTotalKvCache())
                        .setStatusVersion(request.getLatestCacheVersion() + 1)
                        .setLatestFinishedVersion(request.getLatestFinishedVersion())
                        .setDpSize(1)
                        .setTpSize(1)
                        .setDpRank(0);

        synchronized (finishedTasks) {
            if (!finishedTasks.isEmpty()) {
                long version = finishedTasks.getLast().version();
                builder.setStatusVersion(
                                Math.max(request.getLatestCacheVersion() + 1L, version + 1L))
                        .setLatestFinishedVersion(version);
                for (FinishedTask finished : finishedTasks) {
                    if (finished.version() > request.getLatestFinishedVersion()) {
                        builder.addFinishedTaskList(finished.task());
                    }
                }
            }
        }
        responseObserver.onNext(builder.build());
        responseObserver.onCompleted();
    }

    @Override
    public void getCacheStatus(
            EngineRpcService.CacheVersionPB request,
            StreamObserver<EngineRpcService.CacheStatusPB> responseObserver) {
        MockWorkerBehavior beh = behavior;

        EngineRpcService.CacheStatusPB.Builder builder =
                EngineRpcService.CacheStatusPB.newBuilder()
                        .setAvailableKvCache(beh.getAvailableKvCache())
                        .setTotalKvCache(beh.getTotalKvCache())
                        .setBlockSize(1024)
                        .setVersion(request.getLatestCacheVersion() + 1);

        responseObserver.onNext(builder.build());
        responseObserver.onCompleted();
    }

    @Override
    public void checkHealth(
            EngineRpcService.EmptyPB request,
            StreamObserver<EngineRpcService.CheckHealthResponsePB> responseObserver) {
        responseObserver.onNext(
                EngineRpcService.CheckHealthResponsePB.newBuilder().setHealth("ok").build());
        responseObserver.onCompleted();
    }

    void onCancelledTask(Runnable listener) {
        cancelledTaskListener = listener;
    }

    private record FinishedTask(long version, EngineRpcService.TaskInfoPB task) {}
}
