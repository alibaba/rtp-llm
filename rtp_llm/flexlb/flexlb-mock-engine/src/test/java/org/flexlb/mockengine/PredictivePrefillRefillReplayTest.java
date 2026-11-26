package org.flexlb.mockengine;

import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.config.DecisionPolicyConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.route.RoleType;
import org.flexlb.engine.grpc.EngineRpcService.EnqueueBatchRequestPB;
import org.flexlb.engine.grpc.EngineRpcService.EnqueueBatchResponsePB;
import org.flexlb.engine.grpc.EngineRpcService.EnqueueBatchSuccessPB;
import org.flexlb.engine.grpc.EngineRpcService.PrefillRefillGrantPB;
import org.flexlb.engine.grpc.EngineRpcService.PrefillRefillRequestPB;
import org.flexlb.enums.TaskPhase;
import org.flexlb.service.grpc.EngineGrpcService;
import org.flexlb.testfixture.TaskInfo;
import org.flexlb.testfixture.WorkerStatusResponse;
import org.flexlb.testfixture.WorkerStatusTestFixtures;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.doAnswer;

/** Actual Master queue and BATCH dispatcher against a synthetic single Worker forward clock. */
class PredictivePrefillRefillReplayTest {
    private static final int BATCH_WIDTH = 4;
    private static final long FORWARD_MS = 80;
    private static final long FEEDBACK_MS = 14;
    private static final long GRANT_LEAD_MS = 40;
    private static final int REQUESTS = 32;

    @ParameterizedTest(name = "{0}, prep={1} ms")
    @CsvSource({"backlogged,20", "backlogged,55", "sparse,20"})
    @Timeout(40)
    void comparesLegacyAndPredictiveRefill(String workload, long preparationMs) throws Exception {
        Result legacy = run(false, workload, preparationMs);
        Result predictive = run(true, workload, preparationMs);
        assertEquals(REQUESTS, legacy.completed());
        assertEquals(REQUESTS, predictive.completed());
        assertEquals(0, legacy.rejected());
        assertEquals(0, predictive.rejected());
        assertEquals(0, legacy.granted());
        assertTrue(predictive.granted() > 0);
        System.out.printf("prefill_refill_replay workload=%s preparation_ms=%d legacy=[%s] predictive=[%s]%n",
                workload, preparationMs, legacy, predictive);
    }

    private static Result run(boolean enabled, String workload, long preparationMs) throws Exception {
        var config = new FlexlbConfig();
        var decision = new DecisionPolicyConfig();
        decision.setMaxRequests(BATCH_WIDTH);
        decision.setMaxCollectionWaitMs(12L);
        config.queueScheduler().setDecision(decision);
        config.getDispatcher().setMaxWaitingSizePrefillWorker(BATCH_WIDTH);
        // This replay measures a single Worker's admission and forward, without Decode or cleanup pressure.
        config.getDispatcher().setMaxInflightPerPrefillWorker(REQUESTS);
        config.getDispatcher().setPredictivePrefillRefill(enabled);
        try (var harness = new AutoTpmE2EHarness(63610, 1, 1, "1", 1.0,
                false, false, decision, false, config);
             var worker = new SyntheticWorker(harness.prefillEndpoint(0), preparationMs)) {
            doAnswer(call -> worker.awaitGrant(call.getArgument(2)))
                    .when(harness.grpcClient).awaitPrefillRefillAsync(anyString(), anyInt(), any(), anyLong());
            doAnswer(call -> worker.enqueue(call.getArgument(2)))
                    .when(harness.grpcClient).batchEnqueueAsync(anyString(), anyInt(), any(EnqueueBatchRequestPB.class));
            harness.prefillEndpoint(0).watchPrefillRefill(new EngineGrpcService(harness.grpcClient));
            worker.start().get(2, TimeUnit.SECONDS);

            List<CompletableFuture<Response>> submissions = new ArrayList<>();
            for (int id = 1; id <= REQUESTS; id++) {
                worker.recordOffer(id);
                submissions.add(harness.scheduler.submit(harness.context(id, 50)));
                if (workload.equals("sparse") && id % BATCH_WIDTH == 0 && id < REQUESTS) {
                    TimeUnit.MILLISECONDS.sleep(170L);
                }
            }
            for (var submission : submissions) {
                try {
                    assertTrue(submission.get(5, TimeUnit.SECONDS).isSuccess());
                } catch (java.util.concurrent.TimeoutException timeout) {
                    throw new AssertionError("refill=" + enabled + " " + worker.diagnostics(), timeout);
                }
            }
            return worker.finished.get(8, TimeUnit.SECONDS);
        }
    }

    private record Result(int completed, int rejected, int granted, int forwards,
                          double meanGapMs, double meanReadyWaitMs, double elapsedMs, double simulatedTtftP95Ms) {
        @Override
        public String toString() {
            return String.format(java.util.Locale.ROOT,
                    "completed=%d rejected=%d grants=%d forwards=%d mean_batch=%.2f mean_gap_ms=%.2f "
                            + "mean_ready_wait_ms=%.2f elapsed_ms=%.2f simulated_ttft_p95_ms=%.2f",
                    completed, rejected, granted, forwards, (double) completed / forwards, meanGapMs,
                    meanReadyWaitMs, elapsedMs, simulatedTtftP95Ms);
        }
    }

    private static final class SyntheticWorker implements AutoCloseable {
        private final PrefillEndpoint endpoint;
        private final long preparationMs;
        private final ScheduledExecutorService clock = Executors.newSingleThreadScheduledExecutor();
        private final Map<String, TaskInfo> acknowledged = new HashMap<>();
        private final Map<Long, Long> offeredAt = new ConcurrentHashMap<>();
        private final List<Long> simulatedTtftNanos = new ArrayList<>();
        private final CompletableFuture<Result> finished = new CompletableFuture<>();
        private CompletableFuture<PrefillRefillGrantPB> watcher;
        private long outstandingGrant;
        private long nextGrant = 1;
        private long forwardEnds;
        private long seedReleased;
        private long lastRelease;
        private long gapNanos;
        private long readyWaitNanos;
        private ReadyBatch staged;
        private boolean preparing;
        private boolean running;
        private volatile int granted;
        private volatile int rejected;
        private volatile int completed;
        private volatile int forwards;

        SyntheticWorker(PrefillEndpoint endpoint, long preparationMs) {
            this.endpoint = endpoint;
            this.preparationMs = preparationMs;
        }

        void recordOffer(long requestId) {
            offeredAt.put(requestId, System.nanoTime());
        }

        CompletableFuture<Void> start() {
            var started = new CompletableFuture<Void>();
            clock.execute(() -> {
                publishWaiting(BATCH_WIDTH);
                beginForward(null);
                started.complete(null);
            });
            return started;
        }

        CompletableFuture<PrefillRefillGrantPB> awaitGrant(PrefillRefillRequestPB request) {
            var result = new CompletableFuture<PrefillRefillGrantPB>();
            clock.execute(() -> {
                if (watcher != null || request.getMaxWaitingStreams() != BATCH_WIDTH) {
                    result.completeExceptionally(new IllegalStateException("invalid refill watch"));
                    return;
                }
                watcher = result;
                maybeGrant();
            });
            return result;
        }

        CompletableFuture<EnqueueBatchResponsePB> enqueue(EnqueueBatchRequestPB request) {
            var result = new CompletableFuture<EnqueueBatchResponsePB>();
            clock.execute(() -> {
                long grant = request.getPrefillRefillGrantId();
                List<Long> ids = request.getDpSlotsList().stream().flatMap(slot -> slot.getRequestsList().stream())
                        .map(item -> item.getInput().getRequestId()).toList();
                if (preparing || ids.isEmpty() || ids.size() > BATCH_WIDTH
                        || grant != 0 && grant != outstandingGrant) {
                    rejected += ids.size();
                    result.completeExceptionally(new IllegalStateException("invalid refill batch"));
                    return;
                }
                if (grant != 0) { outstandingGrant = 0; }
                preparing = true;
                clock.schedule(() -> {
                    preparing = false;
                    var ready = new ReadyBatch(request.getBatchId(), ids, System.nanoTime(), result);
                    if (running) {
                        if (staged != null) {
                            rejected += ids.size();
                            result.completeExceptionally(new IllegalStateException("staging over capacity"));
                        } else {
                            staged = ready;
                        }
                    } else {
                        beginForward(ready);
                    }
                }, preparationMs, TimeUnit.MILLISECONDS);
            });
            return result;
        }

        private void maybeGrant() {
            if (watcher == null || outstandingGrant != 0 || preparing || staged != null) { return; }
            long delayNanos = forwardEnds - System.nanoTime() - TimeUnit.MILLISECONDS.toNanos(GRANT_LEAD_MS);
            if (running && delayNanos > 0L) {
                clock.schedule(this::maybeGrant, delayNanos, TimeUnit.NANOSECONDS);
                return;
            }
            outstandingGrant = nextGrant++;
            granted++;
            var recipient = watcher;
            watcher = null;
            recipient.complete(PrefillRefillGrantPB.newBuilder()
                    .setGrantId(outstandingGrant).setMaxRequests(BATCH_WIDTH).build());
        }

        private void beginForward(ReadyBatch batch) {
            long now = System.nanoTime();
            running = true;
            forwardEnds = now + TimeUnit.MILLISECONDS.toNanos(FORWARD_MS);
            if (batch != null) {
                forwards++;
                gapNanos += Math.max(0L, now - lastRelease);
                readyWaitNanos += now - batch.readyAt();
                var ack = EnqueueBatchResponsePB.newBuilder().setBatchId(batch.batchId());
                for (long id : batch.ids()) {
                    var task = new TaskInfo();
                    task.setRequestId(id);
                    task.setBatchId(batch.batchId());
                    task.setPhase(TaskPhase.RUNNING);
                    acknowledged.put(Long.toString(id), task);
                    ack.addSuccesses(EnqueueBatchSuccessPB.newBuilder().setRequestId(id));
                }
                publishWaiting(BATCH_WIDTH);
                batch.acknowledgement().complete(ack.build());
            }
            clock.schedule(() -> release(batch), FORWARD_MS, TimeUnit.MILLISECONDS);
            maybeGrant();
        }

        private void release(ReadyBatch batch) {
            running = false;
            lastRelease = System.nanoTime();
            if (batch == null) {
                seedReleased = lastRelease;
            } else {
                completed += batch.ids().size();
                // A synthetic forward emits its first output at release. Decode is outside this fixture.
                for (long id : batch.ids()) { simulatedTtftNanos.add(lastRelease - offeredAt.get(id)); }
            }
            if (completed == REQUESTS) {
                simulatedTtftNanos.sort(Long::compare);
                int lastP95 = (int) Math.ceil(0.95 * completed) - 1;
                finished.complete(new Result(completed, rejected, granted, forwards,
                        gapNanos / (1_000_000.0 * forwards), readyWaitNanos / (1_000_000.0 * forwards),
                        (lastRelease - seedReleased) / 1_000_000.0,
                        simulatedTtftNanos.get(lastP95) / 1_000_000.0));
                return;
            }
            ReadyBatch next = staged;
            staged = null;
            if (next != null) {
                beginForward(next);
            } else {
                // Legacy Master learns of release on the next worker status observation.
                clock.schedule(() -> {
                    if (!running) { publishWaiting(0); }
                }, FEEDBACK_MS, TimeUnit.MILLISECONDS);
                maybeGrant();
            }
        }

        private void publishWaiting(int waiting) {
            var status = endpoint.getStatus();
            var report = new WorkerStatusResponse();
            report.setRole(RoleType.PREFILL);
            report.setAlive(true);
            report.setStatusVersion(status.appliedStatusCursor().statusVersion());
            report.setRunningTaskInfo(acknowledged);
            report.setWaitingQueryLen(waiting);
            endpoint.observeStatusHeartbeat(status, WorkerStatusTestFixtures.observation(status, report)).run();
        }

        private String diagnostics() {
            return "grants=" + granted + " rejected=" + rejected + " completed=" + completed
                    + " forwards=" + forwards + " master=" + endpoint.queueWaitDiagnostics();
        }

        @Override
        public void close() {
            clock.shutdownNow();
        }

        private record ReadyBatch(long batchId, List<Long> ids, long readyAt,
                                  CompletableFuture<EnqueueBatchResponsePB> acknowledgement) { }
    }
}
