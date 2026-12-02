package org.flexlb.mockengine;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import io.grpc.stub.StreamObserver;
import org.flexlb.config.DecisionPolicyConfig;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.QueueOrderingConfig;
import org.flexlb.config.RoutingConfig;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.master.CacheStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.engine.grpc.EngineRpcService;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.atomic.LongAdder;
import java.util.stream.LongStream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.when;

/**
 * Reproducible NON_BATCH Prefill dispatch smoothness evaluation suite backed by
 * {@code trace_30min.jsonl} and the in-process {@link JavaMockEngineCluster}.
 *
 * <p>Run on demand:
 * <pre>
 * ./mvnw -pl flexlb-mock-engine -DfailIfNoTests=false \
 *   -Dflexlb.smoothnessEval=true \
 *   -Dflexlb.smoothnessEvalLabel=baseline \
 *   -Dtest=PrefillDispatchSmoothnessEvalTest test
 * </pre>
 */
@EnabledIfSystemProperty(named = "flexlb.smoothnessEval", matches = "true")
class PrefillDispatchSmoothnessEvalTest {

    private static final ObjectMapper JSON = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);
    private static final int BLOCK_SIZE = 1024;
    private static final int WAITING_MAX = 64;
    private static final int INFLIGHT_MAX = 128;
    private static final int STATUS_POLL_MS = 50;
    private static final int POOL_BLOCKS = 262_144;
    // Mirrors ~80k compute tokens/s scaled down by 0.15x (so a 1M-token batch runs ~1.88s, matching mockSleepScale=0.15).
    private static final String PREFILL_FORMULA_MS = "sum(computeTokens) / 535.0 + 15.0";
    private static final double DECODE_STEP_MS = 2.0;

    private record TraceRow(long atMs, long id, int inputLen, int priority, List<Long> keys) {}

    private record ClientRecord(long id, int inputLen, long submitMs, long routeMs,
                                long firstFrameMs, long doneMs, boolean ok, String prefillPort) {}

    private record PrefillEvent(long rid, String engine, long arrivalMs, long startMs, long doneMs,
                                long execMs, int batchSize, long inputLen, long hitTokens) {
        long computeTokens() {
            return Math.max(0L, inputLen - hitTokens);
        }
    }

    private record ForwardBatch(String engine, long startMs, long doneMs, int size, long computeTokens, long inputTokens) {}

    @Test
    @Timeout(300)
    void runBaselineSuite() throws Exception {
        String label = System.getProperty("flexlb.smoothnessEvalLabel", "baseline");
        List<TraceRow> source = loadTraceRows();

        boolean smooth = Boolean.getBoolean("flexlb.smoothPrefillDispatch");
        Map<String, Object> report = new LinkedHashMap<>();
        report.put("label", label);
        report.put("smoothPrefillDispatch", smooth);
        report.put("mode", "NON_BATCH / QUEUE / SINGLE");
        report.put("waitingMax", WAITING_MAX);
        report.put("inflightMax", INFLIGHT_MAX);
        report.put("statusPollMs", STATUS_POLL_MS);
        report.put("prefillFormulaMs", PREFILL_FORMULA_MS);
        report.put("sourceTrace", "tools/online_eval/data/online_logs/trace_30min.jsonl");

        Map<String, Object> scenarios = new LinkedHashMap<>();
        scenarios.put("single_ordinary", runScenario(
                "single_ordinary", 64100, 1, 1, false,
                buildOrdinaryWorkload(source, 480, 22)));
        scenarios.put("single_mixed_heavy", runScenario(
                "single_mixed_heavy", 64200, 1, 1, false,
                buildMixedHeavyWorkload(source, 360, 24)));
        scenarios.put("single_sparse_burst", runScenario(
                "single_sparse_burst", 64300, 1, 1, false,
                buildSparseBurstWorkload(source)));
        scenarios.put("multi_4p_skewed", runScenario(
                "multi_4p_skewed", 64400, 4, 4, true,
                buildMulti4pSkewedWorkload(source, 480)));
        report.put("scenarios", scenarios);

        Path outputDir = repoFlexlbRoot().resolve("outputs/smoothness-eval");
        Files.createDirectories(outputDir);
        Path outputFile = outputDir.resolve(label + ".json");
        Files.writeString(outputFile, JSON.writeValueAsString(report));

        printSummaryTable(label, scenarios, outputFile);
    }

    @Test
    @Timeout(360)
    void runHighScaleSuite() throws Exception {
        String label = System.getProperty("flexlb.smoothnessEvalLabel", "highscale_baseline");
        boolean smooth = Boolean.getBoolean("flexlb.smoothPrefillDispatch");
        List<TraceRow> source = loadTraceRows();

        Map<String, Object> report = new LinkedHashMap<>();
        report.put("label", label);
        report.put("smoothPrefillDispatch", smooth);
        report.put("mode", "NON_BATCH / QUEUE / SINGLE");
        report.put("waitingMax", WAITING_MAX);
        report.put("inflightMax", INFLIGHT_MAX);
        report.put("statusPollMs", STATUS_POLL_MS);
        report.put("prefillFormulaMs", PREFILL_FORMULA_MS);
        report.put("sourceTrace", "tools/online_eval/data/online_logs/trace_30min.jsonl");

        Map<String, Object> scenarios = new LinkedHashMap<>();
        scenarios.put("scale_12p_450qps", runScenario(
                "scale_12p_450qps", 64500, 12, 4, true, 12,
                buildHighScaleSkewedWorkload(source, 2400, 450.0, 12, 3, 500_000L)));
        scenarios.put("scale_16p_800qps", runScenario(
                "scale_16p_800qps", 64600, 16, 8, true, 16,
                buildHighScaleSkewedWorkload(source, 3200, 800.0, 16, 4, 600_000L)));
        scenarios.put("scale_24p_1100qps", runScenario(
                "scale_24p_1100qps", 64700, 24, 8, true, 24,
                buildHighScaleSkewedWorkload(source, 4000, 1100.0, 24, 6, 700_000L)));
        report.put("scenarios", scenarios);

        Path outputDir = repoFlexlbRoot().resolve("outputs/smoothness-eval");
        Files.createDirectories(outputDir);
        Path outputFile = outputDir.resolve(label + ".json");
        Files.writeString(outputFile, JSON.writeValueAsString(report));

        printSummaryTable(label, scenarios, outputFile);
    }

    @Test
    @Timeout(420)
    void runWhaleAlignedSuite() throws Exception {
        String label = System.getProperty("flexlb.smoothnessEvalLabel", "whale_baseline");
        boolean smooth = Boolean.getBoolean("flexlb.smoothPrefillDispatch");
        List<TraceRow> source = loadTraceRows();

        Map<String, Object> report = new LinkedHashMap<>();
        report.put("label", label);
        report.put("smoothPrefillDispatch", smooth);
        report.put("mode", "NON_BATCH / QUEUE / SINGLE / WHALE_ALIGNED");
        report.put("waitingMax", WAITING_MAX);
        report.put("inflightMax", INFLIGHT_MAX);
        report.put("statusPollMs", STATUS_POLL_MS);
        report.put("engineFormulaMs", PREFILL_FORMULA_MS);
        report.put("sourceTrace", "tools/online_eval/data/online_logs/trace_30min.jsonl");

        Map<String, Object> scenarios = new LinkedHashMap<>();
        // 1. Exact Whale production config: max_batch_tokens_size == 0 (count cap 64),
        //    executionTimeEstimator = "sum(computeTokens) / 20000000" (returns 1ms!), prefillCostOrder = true.
        scenarios.put("whale_countcap_1ms_pred", runScenario(
                "whale_countcap_1ms_pred", 65100, 12, 6, true, 12,
                buildHighScaleSkewedWorkload(source, 2400, 500.0, 12, 3, 800_000L),
                true, "sum(computeTokens) / 20000000", 0L, 1));
        // 2. Same broken 1ms Whale predictor, but with real engine max_batch_tokens_size (1M).
        scenarios.put("whale_tokencap_1ms_pred", runScenario(
                "whale_tokencap_1ms_pred", 65200, 12, 6, true, 12,
                buildHighScaleSkewedWorkload(source, 2400, 500.0, 12, 3, 850_000L),
                true, "sum(computeTokens) / 20000000", -1L, 1));
        // 3. Severe 2.5x over-prediction error (tests calibration against inter-forward gaps).
        scenarios.put("whale_overpred_2_5x", runScenario(
                "whale_overpred_2_5x", 65300, 12, 6, true, 12,
                buildHighScaleSkewedWorkload(source, 2400, 500.0, 12, 3, 900_000L),
                true, "sum(computeTokens) / 214.0 + 37.5", -1L, 1));
        // 4. Dual-Master sharing 12P + 6D with exact Whale config (count cap 64 + 1ms predictor + foreignWaiting).
        scenarios.put("whale_dual_master_12p", runScenario(
                "whale_dual_master_12p", 65400, 12, 6, true, 12,
                buildHighScaleSkewedWorkload(source, 2400, 520.0, 12, 3, 950_000L),
                true, "sum(computeTokens) / 20000000", 0L, 2));
        // 5. Sustained-overload Dual-Master (8P + 4D, 2800 reqs @ 360 QPS > 2x capacity) matching online Whale
        //    steady-state saturation where waiting sits near 64 and Master queues stay deep.
        scenarios.put("whale_sustained_8p_2m", runScenario(
                "whale_sustained_8p_2m", 65500, 8, 4, true, 8,
                buildHighScaleSkewedWorkload(source, 2800, 360.0, 8, 3, 1_000_000L),
                true, "sum(computeTokens) / 20000000", 0L, 2));
        report.put("scenarios", scenarios);

        Path outputDir = repoFlexlbRoot().resolve("outputs/smoothness-eval");
        Files.createDirectories(outputDir);
        Path outputFile = outputDir.resolve(label + ".json");
        Files.writeString(outputFile, JSON.writeValueAsString(report));

        printSummaryTable(label, scenarios, outputFile);
    }

    @Test
    @Timeout(180)
    void runGlm51HighHitSuite() throws Exception {
        String label = System.getProperty("flexlb.smoothnessEvalLabel", "glm51_repro");
        boolean smooth = Boolean.getBoolean("flexlb.smoothPrefillDispatch");

        Map<String, Object> report = new LinkedHashMap<>();
        report.put("label", label);
        report.put("smoothPrefillDispatch", smooth);
        report.put("mode", "NON_BATCH / QUEUE / SINGLE / GLM51_HIGH_HIT_128K");

        // Mirrors whale_prod_GLM-5_1-bailian_clone:
        // 2 Prefill workers, ~68K avg input tokens with 91% prefix cache hit (~6K compute tokens/req),
        // engine reports max_batch_tokens_size = 131_072 (128K) while executing ~131K compute tokens
        // per batch, and Master has the broken 1ms formula.
        Map<String, Object> scenarios = new LinkedHashMap<>();
        scenarios.put("glm51_high_hit_128k", runScenario(
                "glm51_high_hit_128k", 65700, 2, 2, true, 2,
                buildGlm51HighHitWorkload(600, 160.0, 2, 1_200_000L),
                true, "sum(computeTokens) / 20000000", 131_072L, 1));
        report.put("scenarios", scenarios);

        Path outputDir = repoFlexlbRoot().resolve("outputs/smoothness-eval");
        Files.createDirectories(outputDir);
        Path outputFile = outputDir.resolve(label + ".json");
        Files.writeString(outputFile, JSON.writeValueAsString(report));

        printSummaryTable(label, scenarios, outputFile);
    }

    private List<TraceRow> buildGlm51HighHitWorkload(
            int count, double targetQps, int nFamilies, long idBase) {
        List<TraceRow> out = new ArrayList<>(count);
        long intervalMs = Math.max(1L, Math.round(1000.0 / targetQps));
        for (int i = 0; i < count; i++) {
            long id = idBase + i;
            // 48K-104K prompts (avg ~68K) with 91% shared prefix (~6K compute tokens/req).
            int len = 48_000 + ((i * 7_919) % 56_000);
            int family = i % nFamilies;
            List<Long> keys = familyKeys(id, family, len, 0.91);
            out.add(new TraceRow(i * intervalMs, id, len, 50, keys));
        }
        return out;
    }

    private Map<String, Object> runScenario(
            String name,
            int basePort,
            int nPrefill,
            int nDecode,
            boolean productionRouting,
            List<TraceRow> workload) throws Exception {
        return runScenario(name, basePort, nPrefill, nDecode, productionRouting, 0, workload);
    }

    private Map<String, Object> runScenario(
            String name,
            int basePort,
            int nPrefill,
            int nDecode,
            boolean productionRouting,
            int warmupFamilies,
            List<TraceRow> workload) throws Exception {
        return runScenario(name, basePort, nPrefill, nDecode, productionRouting, warmupFamilies,
                workload, false, PREFILL_FORMULA_MS, -1L, 1);
    }

    private Map<String, Object> runScenario(
            String name,
            int basePort,
            int nPrefill,
            int nDecode,
            boolean productionRouting,
            int warmupFamilies,
            List<TraceRow> workload,
            boolean whaleConfig,
            String estimatorExpression,
            long reportedMaxBatchTokensOverride,
            int numMasters) throws Exception {

        FlexlbConfig config = buildConfig(productionRouting, whaleConfig, estimatorExpression);
        Path eventsFile = Files.createTempFile("smoothness-eval-" + name + "-", ".jsonl");

        try (var h = new AutoTpmE2EHarness(basePort, nPrefill, nDecode, PREFILL_FORMULA_MS, DECODE_STEP_MS,
                false, false, config.queueScheduler().getDecision(), productionRouting, config, POOL_BLOCKS,
                reportedMaxBatchTokensOverride);
             var eventLog = JavaMockEngineCluster.EngineEventLog.open(eventsFile.toString());
             var frontend = Executors.newVirtualThreadPerTaskExecutor();
             var cacheRefresher = Executors.newSingleThreadScheduledExecutor()) {

            List<AutoTpmE2EHarness.PeerMaster> peers = new ArrayList<>();
            for (int m = 1; m < numMasters; m++) {
                peers.add(h.attachPeerMaster(buildConfig(productionRouting, whaleConfig, estimatorExpression)));
            }

            if (warmupFamilies > 0) {
                warmupPrefixFamilies(h, warmupFamilies);
            }

            for (var p : h.prefillEngines) {
                p.setEngineEventLog(eventLog);
            }

            AtomicReference<Map<String, Set<Long>>> cacheIndexRef = new AtomicReference<>(Map.of());
            if (productionRouting) {
                cacheIndexRef.set(buildCacheIndex(h, peers));
                installCacheIndex(h, peers, cacheIndexRef);
                long cacheRefreshMs = nPrefill >= 12 ? 150L : 50L;
                cacheRefresher.scheduleWithFixedDelay(() -> cacheIndexRef.set(buildCacheIndex(h, peers)),
                        cacheRefreshMs, cacheRefreshMs, TimeUnit.MILLISECONDS);
            }

            var queuedMoves = new LongAdder();
            var newMoves = new LongAdder();
            doAnswer(call -> {
                String reason = call.getArgument(2);
                if ("QUEUED_ROUTE_COMMITTED".equals(reason)) {
                    queuedMoves.increment();
                } else if ("ROUTE_COMMITTED".equals(reason)) {
                    newMoves.increment();
                }
                return null;
            }).when(h.healthReporter).reportPrefillHotspotDecision(any(), any(), any());
            for (var peer : peers) {
                doAnswer(call -> {
                    String reason = call.getArgument(2);
                    if ("QUEUED_ROUTE_COMMITTED".equals(reason)) {
                        queuedMoves.increment();
                    } else if ("ROUTE_COMMITTED".equals(reason)) {
                        newMoves.increment();
                    }
                    return null;
                }).when(peer.peerHealthReporter).reportPrefillHotspotDecision(any(), any(), any());
            }

            h.startAutoPump(STATUS_POLL_MS);

            Map<Long, ClientRecord> clientRecords = new ConcurrentHashMap<>();
            List<CompletableFuture<Void>> futures = new ArrayList<>(workload.size());
            long wallStartNanos = System.nanoTime();
            long wallStartEpochMs = System.currentTimeMillis();

            int rowIdx = 0;
            for (TraceRow row : workload) {
                long dueNanos = wallStartNanos + TimeUnit.MILLISECONDS.toNanos(row.atMs());
                long sleepNanos = dueNanos - System.nanoTime();
                if (sleepNanos > 0) {
                    TimeUnit.NANOSECONDS.sleep(sleepNanos);
                }

                long submitMs = System.currentTimeMillis();
                int masterIdx = rowIdx++ % numMasters;
                FlexlbConfig submitCfg = masterIdx == 0 ? config : peers.get(masterIdx - 1).peerConfig;
                var submitScheduler = masterIdx == 0 ? h.scheduler : peers.get(masterIdx - 1).peerScheduler;
                BalanceContext ctx = buildContext(h, submitCfg, row);
                EngineRpcService.GenerateInputPB inputPb = buildInputPb(row);

                futures.add(submitScheduler.submit(ctx).thenComposeAsync(route -> {
                    long routeMs = System.currentTimeMillis();
                    if (!route.isSuccess()) {
                        clientRecords.put(row.id(), new ClientRecord(
                                row.id(), row.inputLen(), submitMs, routeMs, 0L, routeMs, false, ""));
                        return CompletableFuture.completedFuture(null);
                    }
                    int prefillPort = rolePort(route, RoleType.PREFILL);
                    int decodePort = rolePort(route, RoleType.DECODE);
                    var enriched = inputPb.toBuilder();
                    enriched.getGenerateConfigBuilder().addRoleAddrs(
                            EngineRpcService.RoleAddrPB.newBuilder()
                                    .setRole(EngineRpcService.RoleAddrPB.RoleType.DECODE)
                                    .setRoleStr("DECODE")
                                    .setGrpcPort(decodePort));

                    CompletableFuture<Void> streamDone = new CompletableFuture<>();
                    AtomicBoolean gotFirst = new AtomicBoolean(false);
                    AtomicReference<Long> firstFrameMs = new AtomicReference<>(0L);

                    h.services.get(prefillPort).generateStreamCall(enriched.build(), new StreamObserver<>() {
                        @Override
                        public void onNext(EngineRpcService.GenerateOutputsPB frame) {
                            if (gotFirst.compareAndSet(false, true)) {
                                firstFrameMs.set(System.currentTimeMillis());
                            }
                        }

                        @Override
                        public void onError(Throwable error) {
                            long doneMs = System.currentTimeMillis();
                            clientRecords.put(row.id(), new ClientRecord(
                                    row.id(), row.inputLen(), submitMs, routeMs,
                                    firstFrameMs.get(), doneMs, false, String.valueOf(prefillPort)));
                            streamDone.complete(null);
                        }

                        @Override
                        public void onCompleted() {
                            long doneMs = System.currentTimeMillis();
                            long ff = firstFrameMs.get() > 0 ? firstFrameMs.get() : doneMs;
                            clientRecords.put(row.id(), new ClientRecord(
                                    row.id(), row.inputLen(), submitMs, routeMs,
                                    ff, doneMs, true, String.valueOf(prefillPort)));
                            streamDone.complete(null);
                        }
                    });
                    return streamDone.orTimeout(120, TimeUnit.SECONDS);
                }, frontend));
            }

            CompletableFuture.allOf(futures.toArray(CompletableFuture[]::new)).get(180, TimeUnit.SECONDS);
            long wallEndNanos = System.nanoTime();
            long wallEndEpochMs = System.currentTimeMillis();

            // Wait for status pump to settle final completions.
            AutoTpmE2EHarness.await(() -> {
                for (int i = 0; i < nPrefill; i++) {
                    if (h.prefillEndpoint(i).queuedRequestCount() != 0) {
                        return false;
                    }
                }
                return true;
            }, 15_000, "queues drained");
            h.assertAutoPumpHealthy();

            List<PrefillEvent> events = readPrefillEvents(eventsFile);
            double wallSeconds = (wallEndNanos - wallStartNanos) / 1e9;
            return analyzeScenario(
                    name, nPrefill, workload.size(), wallStartEpochMs, wallEndEpochMs, wallSeconds,
                    clientRecords, events, queuedMoves.sum(), newMoves.sum());
        } finally {
            Files.deleteIfExists(eventsFile);
        }
    }

    private Map<String, Object> analyzeScenario(
            String name,
            int nPrefill,
            int totalRequests,
            long wallStartMs,
            long wallEndMs,
            double wallSeconds,
            Map<Long, ClientRecord> clientRecords,
            List<PrefillEvent> events,
            long queuedMoves,
            long newMoves) {

        List<ClientRecord> okRecords = clientRecords.values().stream()
                .filter(ClientRecord::ok)
                .toList();
        assertEquals(totalRequests, okRecords.size(), name + " should complete all requests");

        double[] ttftMs = okRecords.stream().mapToDouble(r -> Math.max(0L, r.firstFrameMs() - r.submitMs())).sorted().toArray();
        double[] masterWaitMs = okRecords.stream().mapToDouble(r -> Math.max(0L, r.routeMs() - r.submitMs())).sorted().toArray();
        double[] workerWaitMs = events.stream().mapToDouble(e -> Math.max(0L, e.startMs() - e.arrivalMs())).sorted().toArray();

        // Group events into actual worker forward batches by (engine, prefill_start_ms).
        Map<String, List<PrefillEvent>> eventsByEngine = new TreeMap<>();
        for (PrefillEvent e : events) {
            eventsByEngine.computeIfAbsent(e.engine(), k -> new ArrayList<>()).add(e);
        }

        List<ForwardBatch> allBatches = new ArrayList<>();
        List<Double> offeredGaps = new ArrayList<>();
        List<Double> allGaps = new ArrayList<>();
        Map<String, Long> computeTokensByWorker = new TreeMap<>();

        // Time-weighted waiting tokens per worker over [minArrival, maxDone].
        long minTs = events.stream().mapToLong(PrefillEvent::arrivalMs).min().orElse(wallStartMs);
        long maxTs = events.stream().mapToLong(PrefillEvent::doneMs).max().orElse(wallEndMs);

        List<Double> perWorkerMeanWaitTok = new ArrayList<>();
        List<Double> perWorkerP95WaitTok = new ArrayList<>();
        long overallPeakWaitTok = 0L;
        long totalMillisAbove1M = 0L;
        List<Double> perWorkerMeanWaitReq = new ArrayList<>();
        long overallPeakWaitReq = 0L;

        // Per-worker 200ms and 1s dispatch count burstiness.
        List<Double> dispatchCountsPer200ms = new ArrayList<>();
        List<Double> dispatchCountsPer1s = new ArrayList<>();

        // Sampled per-worker waiting tokens every 100ms for multi-worker outlier analysis.
        int sampleBins = Math.max(1, (int) ((maxTs - minTs) / 100L) + 1);
        long[][] sampledWaitTokens = new long[eventsByEngine.size()][sampleBins];
        int workerIdx = 0;

        for (var entry : eventsByEngine.entrySet()) {
            String engine = entry.getKey();
            List<PrefillEvent> engEvents = entry.getValue();
            computeTokensByWorker.put(engine, engEvents.stream().mapToLong(PrefillEvent::computeTokens).sum());

            // Exact step-function timeline of waiting compute tokens & request count on this worker.
            TreeMap<Long, Long> deltas = new TreeMap<>();
            TreeMap<Long, Long> reqDeltas = new TreeMap<>();
            for (PrefillEvent e : engEvents) {
                long tok = e.computeTokens();
                if (tok > 0) {
                    deltas.merge(e.arrivalMs(), tok, Long::sum);
                    deltas.merge(e.startMs(), -tok, Long::sum);
                }
                reqDeltas.merge(e.arrivalMs(), 1L, Long::sum);
                reqDeltas.merge(e.startMs(), -1L, Long::sum);
            }

            long curReq = 0L;
            long prevReqTs = minTs;
            long weightedReqSum = 0L;
            long peakReq = 0L;
            for (var d : reqDeltas.entrySet()) {
                long ts = d.getKey();
                if (ts > prevReqTs) {
                    weightedReqSum += curReq * (ts - prevReqTs);
                    prevReqTs = ts;
                }
                curReq = Math.max(0L, curReq + d.getValue());
                if (curReq > peakReq) {
                    peakReq = curReq;
                }
            }
            if (maxTs > prevReqTs) {
                weightedReqSum += curReq * (maxTs - prevReqTs);
            }
            perWorkerMeanWaitReq.add((double) weightedReqSum / Math.max(1L, maxTs - minTs));
            overallPeakWaitReq = Math.max(overallPeakWaitReq, peakReq);

            long curTok = 0L;
            long prevTs = minTs;
            long weightedSum = 0L;
            long totalDuration = Math.max(1L, maxTs - minTs);
            long peak = 0L;
            long millisAbove1M = 0L;
            List<long[]> intervals = new ArrayList<>();

            for (var d : deltas.entrySet()) {
                long ts = d.getKey();
                if (ts > prevTs) {
                    long dt = ts - prevTs;
                    weightedSum += curTok * dt;
                    if (curTok >= 1_000_000L) {
                        millisAbove1M += dt;
                    }
                    intervals.add(new long[]{curTok, dt});
                    fillSamples(sampledWaitTokens[workerIdx], minTs, prevTs, ts, curTok);
                    prevTs = ts;
                }
                curTok = Math.max(0L, curTok + d.getValue());
                if (curTok > peak) {
                    peak = curTok;
                }
            }
            if (maxTs > prevTs) {
                long dt = maxTs - prevTs;
                weightedSum += curTok * dt;
                intervals.add(new long[]{curTok, dt});
                fillSamples(sampledWaitTokens[workerIdx], minTs, prevTs, maxTs, curTok);
            }

            perWorkerMeanWaitTok.add((double) weightedSum / totalDuration);
            perWorkerP95WaitTok.add(weightedPercentile(intervals, 0.95));
            overallPeakWaitTok = Math.max(overallPeakWaitTok, peak);
            totalMillisAbove1M += millisAbove1M;

            // Dispatch burstiness in 200ms and 1s buckets during active window.
            Map<Long, Integer> bucketCounts = new HashMap<>();
            Map<Long, Integer> secCounts = new HashMap<>();
            long firstArr = engEvents.stream().mapToLong(PrefillEvent::arrivalMs).min().orElse(minTs);
            long lastArr = engEvents.stream().mapToLong(PrefillEvent::arrivalMs).max().orElse(maxTs);
            for (PrefillEvent e : engEvents) {
                long b = (e.arrivalMs() - firstArr) / 200L;
                bucketCounts.merge(b, 1, Integer::sum);
                long sb = (e.arrivalMs() - firstArr) / 1_000L;
                secCounts.merge(sb, 1, Integer::sum);
            }
            long nBuckets = Math.max(1L, (lastArr - firstArr) / 200L + 1);
            for (long b = 0; b < nBuckets; b++) {
                dispatchCountsPer200ms.add((double) bucketCounts.getOrDefault(b, 0));
            }
            long nSecBuckets = Math.max(1L, (lastArr - firstArr) / 1_000L + 1);
            for (long b = 0; b < nSecBuckets; b++) {
                dispatchCountsPer1s.add((double) secCounts.getOrDefault(b, 0));
            }

            // Reconstruct forward batches on this worker.
            Map<Long, List<PrefillEvent>> byStart = new TreeMap<>();
            for (PrefillEvent e : engEvents) {
                byStart.computeIfAbsent(e.startMs(), k -> new ArrayList<>()).add(e);
            }
            List<ForwardBatch> workerBatches = new ArrayList<>();
            for (var bEntry : byStart.entrySet()) {
                List<PrefillEvent> members = bEntry.getValue();
                long done = members.stream().mapToLong(PrefillEvent::doneMs).max().orElse(bEntry.getKey());
                long cTok = members.stream().mapToLong(PrefillEvent::computeTokens).sum();
                long iTok = members.stream().mapToLong(PrefillEvent::inputLen).sum();
                workerBatches.add(new ForwardBatch(engine, bEntry.getKey(), done, members.size(), cTok, iTok));
            }
            allBatches.addAll(workerBatches);

            for (int i = 1; i < workerBatches.size(); i++) {
                long prevDone = workerBatches.get(i - 1).doneMs();
                long nextStart = workerBatches.get(i).startMs();
                double gap = Math.max(0L, nextStart - prevDone);
                allGaps.add(gap);
                // Offered gap: at prevDone, at least one request in this worker's next batch had already been submitted.
                boolean hadOffered = byStart.get(nextStart).stream().anyMatch(e -> {
                    ClientRecord cr = clientRecords.get(e.rid());
                    return cr != null && cr.submitMs() <= prevDone;
                });
                if (hadOffered) {
                    offeredGaps.add(gap);
                }
            }
            workerIdx++;
        }

        double[] offeredGapArr = offeredGaps.stream().mapToDouble(Double::doubleValue).sorted().toArray();
        double[] dispatchArr = dispatchCountsPer200ms.stream().mapToDouble(Double::doubleValue).sorted().toArray();
        double[] dispatch1sArr = dispatchCountsPer1s.stream().mapToDouble(Double::doubleValue).sorted().toArray();
        double dispatchMean = mean(dispatchArr);
        double dispatchCv = dispatchMean > 0 ? stddev(dispatchArr, dispatchMean) / dispatchMean : 0.0;

        Map<String, Object> m = new LinkedHashMap<>();
        m.put("ok", okRecords.size());
        m.put("total", totalRequests);
        m.put("wall_s", round3(wallSeconds));
        m.put("qps", round3(okRecords.size() / wallSeconds));

        // End-to-end TTFT & Master wait
        m.put("ttft_avg_ms", round1(mean(ttftMs)));
        m.put("ttft_p50_ms", round1(percentile(ttftMs, 0.50)));
        m.put("ttft_p95_ms", round1(percentile(ttftMs, 0.95)));
        m.put("ttft_p99_ms", round1(percentile(ttftMs, 0.99)));
        m.put("ttft_max_ms", round1(max(ttftMs)));

        m.put("master_wait_avg_ms", round1(mean(masterWaitMs)));
        m.put("master_wait_p95_ms", round1(percentile(masterWaitMs, 0.95)));
        m.put("master_wait_max_ms", round1(max(masterWaitMs)));

        // Worker waiting queue & smoothness
        m.put("worker_wait_avg_ms", round1(mean(workerWaitMs)));
        m.put("worker_wait_p95_ms", round1(percentile(workerWaitMs, 0.95)));
        m.put("worker_wait_max_ms", round1(max(workerWaitMs)));

        m.put("wait_tok_mean", Math.round(perWorkerMeanWaitTok.stream().mapToDouble(Double::doubleValue).average().orElse(0)));
        m.put("wait_tok_p95", Math.round(perWorkerP95WaitTok.stream().mapToDouble(Double::doubleValue).max().orElse(0)));
        m.put("wait_tok_peak", overallPeakWaitTok);
        m.put("wait_req_mean", round1(perWorkerMeanWaitReq.stream().mapToDouble(Double::doubleValue).average().orElse(0)));
        m.put("wait_req_peak", overallPeakWaitReq);
        m.put("millis_wait_tok_ge_1m", totalMillisAbove1M);

        m.put("dispatch_200ms_p95", round1(percentile(dispatchArr, 0.95)));
        m.put("dispatch_200ms_max", round1(max(dispatchArr)));
        m.put("dispatch_1s_max", round1(max(dispatch1sArr)));
        m.put("dispatch_cv", round3(dispatchCv));

        // GPU continuity & batching
        m.put("exec_groups", allBatches.size());
        m.put("avg_batch_size", round2(allBatches.stream().mapToInt(ForwardBatch::size).average().orElse(0)));
        m.put("avg_batch_compute_tokens", Math.round(allBatches.stream().mapToLong(ForwardBatch::computeTokens).average().orElse(0)));
        m.put("offered_gap_n", offeredGapArr.length);
        m.put("offered_gap_p50_ms", round1(percentile(offeredGapArr, 0.50)));
        m.put("offered_gap_p95_ms", round1(percentile(offeredGapArr, 0.95)));
        m.put("offered_gap_max_ms", round1(max(offeredGapArr)));

        // Multi-worker balance metrics
        if (nPrefill > 1 && eventsByEngine.size() > 1) {
            List<Double> outlierRatios = new ArrayList<>();
            int activeBins = 0;
            int above15Bins = 0;
            for (int b = 0; b < sampleBins; b++) {
                long[] vals = new long[eventsByEngine.size()];
                long sum = 0;
                for (int w = 0; w < eventsByEngine.size(); w++) {
                    vals[w] = sampledWaitTokens[w][b];
                    sum += vals[w];
                }
                if (sum == 0) {
                    continue;
                }
                Arrays.sort(vals);
                double median = vals.length % 2 == 1
                        ? vals[vals.length / 2]
                        : (vals[vals.length / 2 - 1] + vals[vals.length / 2]) / 2.0;
                long maxVal = vals[vals.length - 1];
                if (median > 0) {
                    double ratio = maxVal / median;
                    outlierRatios.add(ratio);
                    activeBins++;
                    if (ratio > 1.5) {
                        above15Bins++;
                    }
                }
            }
            double[] ratioArr = outlierRatios.stream().mapToDouble(Double::doubleValue).sorted().toArray();
            long minWorkerTok = computeTokensByWorker.values().stream().mapToLong(Long::longValue).min().orElse(0);
            long maxWorkerTok = computeTokensByWorker.values().stream().mapToLong(Long::longValue).max().orElse(1);
            m.put("outlier_ratio_p95", round2(percentile(ratioArr, 0.95)));
            m.put("pct_time_outlier_gt_1_5x", activeBins > 0 ? round1(100.0 * above15Bins / activeBins) : 0.0);
            m.put("worker_compute_max_over_min", minWorkerTok > 0 ? round2((double) maxWorkerTok / minWorkerTok) : 0.0);
            m.put("hotspot_queued_moves", queuedMoves);
            m.put("hotspot_new_moves", newMoves);
        }

        return m;
    }

    private FlexlbConfig buildConfig(boolean productionRouting, boolean whaleConfig, String estimatorExpression) {
        FlexlbConfig config = new FlexlbConfig();
        config.queueScheduler().setDecision(DecisionPolicyConfig.single());
        config.queueScheduler().setOrdering(new QueueOrderingConfig());
        config.setDispatcher(DispatcherConfig.nonBatch());
        config.getDispatcher().setSmoothPrefillDispatch(Boolean.getBoolean("flexlb.smoothPrefillDispatch"));
        config.getDispatcher().setMaxWaitingSizePrefillWorker(WAITING_MAX);
        config.getDispatcher().setMaxInflightPerPrefillWorker(INFLIGHT_MAX);
        if (whaleConfig) {
            config.getDispatcher().setPrefillCostOrder(true);
        }
        config.getWorkerRegistry().getHealth().setStatusPollIntervalMs(STATUS_POLL_MS);
        config.getRouter().getRoles().getPrefill().getExecutionTimeEstimator().setExpression(estimatorExpression);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(-1L);

        if (productionRouting) {
            var prefill = config.getRouter().getRoles().getPrefill();
            var affinity = new RoutingConfig.CacheAffinityConfig();
            affinity.setMaxExtraTtftMs(100_000_000);
            affinity.setMinPrefixHitPercent(5);
            prefill.setCacheAffinity(affinity);
            var release = prefill.getHotspotRelease();
            release.setEnabled(true);
            if (whaleConfig) {
                release.setOutlierFactor(1.75);
                release.setSustainedPressureMs(0L);
                release.setSetpointFloor(10);
                release.setMaxExtraComputePermille(200);
                release.setComputeTokenFloor(1000L);
                release.setSourceTopK(5);
                release.setQueuedRequestPolicy(RoutingConfig.QueuedRequestPolicy.MIN_SOURCE_CACHE_HIT_RATE);
            } else {
                release.setOutlierFactor(1.5);
                release.setSustainedPressureMs(200L);
                release.setMaxExtraComputePermille(50);
                release.setQueuedRequestPolicy(RoutingConfig.QueuedRequestPolicy.LOWEST_HIT_RATE_FIRST);
            }
        }
        return config;
    }

    private List<TraceRow> loadTraceRows() throws Exception {
        Path trace = tracePath();
        List<TraceRow> rows = new ArrayList<>();
        long id = 10_000L;
        for (String line : Files.readAllLines(trace)) {
            JsonNode row = JSON.readTree(line);
            int il = row.path("il").asInt(0);
            if (il > 0) {
                rows.add(new TraceRow(row.path("ts").asLong(0L), id++, il, 50, List.of()));
            }
        }
        rows.sort(Comparator.comparingLong(TraceRow::atMs).thenComparingLong(TraceRow::id));
        assertTrue(rows.size() >= 720, "expected >= 720 trace rows");
        return rows;
    }

    private List<TraceRow> buildOrdinaryWorkload(List<TraceRow> source, int count, int speedUp) {
        List<TraceRow> segment = source.subList(100, 100 + count);
        long baseTs = segment.getFirst().atMs();
        List<TraceRow> out = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            TraceRow r = segment.get(i);
            long atMs = (r.atMs() - baseTs) / speedUp;
            out.add(new TraceRow(atMs, 100_000L + i, r.inputLen(), 50, uniqueKeys(100_000L + i, r.inputLen())));
        }
        return out;
    }

    private List<TraceRow> buildMixedHeavyWorkload(List<TraceRow> source, int count, int speedUp) {
        List<TraceRow> segment = source.subList(100, 100 + count);
        long baseTs = segment.getFirst().atMs();
        List<TraceRow> out = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            TraceRow r = segment.get(i);
            int posInBlock = i % 90;
            int len = posInBlock < 6 ? 240_000 + posInBlock * 15_000 : r.inputLen();
            long atMs = (r.atMs() - baseTs) / speedUp;
            out.add(new TraceRow(atMs, 200_000L + i, len, 50, uniqueKeys(200_000L + i, len)));
        }
        return out;
    }

    private List<TraceRow> buildSparseBurstWorkload(List<TraceRow> source) {
        // 5 bursts: each starts with 1x 65k prompt, followed 20ms later by 4x 295k prompts,
        // interleaved with 35 ordinary trace prompts spaced 30ms apart.
        List<TraceRow> out = new ArrayList<>();
        long id = 300_000L;
        long cursorMs = 0L;
        int srcIdx = 200;
        for (int burst = 0; burst < 5; burst++) {
            out.add(new TraceRow(cursorMs, id, 65_000, 50, uniqueKeys(id, 65_000)));
            id++;
            cursorMs += 20L;
            for (int j = 0; j < 4; j++) {
                out.add(new TraceRow(cursorMs + j * 2L, id, 295_000, 50, uniqueKeys(id, 295_000)));
                id++;
            }
            cursorMs += 2_600L;
            for (int k = 0; k < 35; k++) {
                int il = source.get(srcIdx++ % source.size()).inputLen();
                out.add(new TraceRow(cursorMs, id, il, 50, uniqueKeys(id, il)));
                id++;
                cursorMs += 30L;
            }
            cursorMs += 400L;
        }
        return out;
    }

    private List<TraceRow> buildMulti4pSkewedWorkload(List<TraceRow> source, int count) {
        // 4P cluster: 70% share hot prefix family 0 (concentrating traffic onto 1 worker) plus
        // periodic 240k-315k heavy prompts that create sustained backlog on the hot worker.
        List<TraceRow> segment = source.subList(100, 100 + count);
        long baseTs = segment.getFirst().atMs();
        List<TraceRow> out = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            TraceRow r = segment.get(i);
            long id = 400_000L + i;
            boolean heavy = (i % 45) < 4;
            int len = heavy ? 240_000 + (i % 4) * 25_000 : r.inputLen();
            int family = (i % 10) < 7 ? 0 : (1 + (i % 3));
            List<Long> keys = familyKeys(id, family, len, heavy ? 0.25 : 0.65);
            long atMs = (r.atMs() - baseTs) / 36;
            out.add(new TraceRow(atMs, id, len, 50, keys));
        }
        return out;
    }

    private List<TraceRow> buildHighScaleSkewedWorkload(
            List<TraceRow> source, int count, double targetOfferedQps,
            int totalFamilies, int hotFamilies, long idBase) {
        // Preserve real trace_30min.jsonl inter-arrival burst structure scaled to targetOfferedQps,
        // concentrate 75% of requests onto hotFamilies, and inject 220k-310k heavy prompts (~9% of traffic)
        // to stress high-QPS multi-worker balancing and waiting-token stability.
        int startIdx = 100;
        long rawSpanMs = Math.max(1L,
                source.get(startIdx + count - 1).atMs() - source.get(startIdx).atMs());
        double targetSpanMs = (count / targetOfferedQps) * 1000.0;
        double scale = targetSpanMs / rawSpanMs;
        long baseTs = source.get(startIdx).atMs();

        int peerFamilies = Math.max(1, totalFamilies - hotFamilies);
        List<TraceRow> out = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            TraceRow r = source.get(startIdx + i);
            long id = idBase + i;
            boolean heavy = (i % 44) < 4;
            int len = heavy ? 220_000 + (i % 4) * 30_000 : r.inputLen();
            int family = (i % 4) < 3
                    ? (i % hotFamilies)
                    : (hotFamilies + (i % peerFamilies));
            List<Long> keys = familyKeys(id, family, len, heavy ? 0.25 : 0.65);
            long atMs = Math.round((r.atMs() - baseTs) * scale);
            out.add(new TraceRow(atMs, id, len, 50, keys));
        }
        return out;
    }

    private static List<Long> uniqueKeys(long id, int inputLen) {
        int blocks = inputLen / BLOCK_SIZE;
        return LongStream.range(0, blocks)
                .map(b -> (id << 20) | b)
                .boxed()
                .toList();
    }

    private static List<Long> familyKeys(long id, int family, int inputLen, double sharedFraction) {
        int blocks = inputLen / BLOCK_SIZE;
        int shared = Math.min(blocks, (int) (blocks * sharedFraction));
        List<Long> keys = new ArrayList<>(blocks);
        for (int b = 0; b < blocks; b++) {
            if (b < shared) {
                keys.add(9_000_000L + family * 100_000L + b);
            } else {
                keys.add((1L << 50) | (id << 20) | b);
            }
        }
        return keys;
    }

    private void warmupPrefixFamilies(AutoTpmE2EHarness h, int families) throws Exception {
        int nPrefill = h.prefillEngines.size();
        int[] expected = new int[nPrefill];
        for (int f = 0; f < families; f++) {
            int worker = f % nPrefill;
            long rid = 90_000_000L + f;
            int len = 32_768;
            List<Long> keys = familyKeys(rid, f, len, 1.0);
            var input = buildInputPb(new TraceRow(0L, rid, len, 50, keys));
            assertEquals(1, MockEngineTestSupport.enqueue(
                    h.prefillEngines.get(worker),
                    MockEngineTestSupport.batch(rid, MockEngineTestSupport.slot(0, input))).getSuccessesCount());
            expected[worker]++;
        }
        for (int i = 0; i < nPrefill; i++) {
            int worker = i;
            AutoTpmE2EHarness.await(() -> h.prefillEngines.get(worker).getCompletedCount() == expected[worker],
                    15_000, "prefix family warmup");
        }
    }

    private BalanceContext buildContext(AutoTpmE2EHarness h, FlexlbConfig cfg, TraceRow row) {
        BalanceContext ctx = h.context(row.id(), row.priority(), 0, 8);
        if (cfg != h.config) {
            BalanceContext peerCtx = new BalanceContext(cfg);
            peerCtx.setRequest(ctx.getRequest());
            peerCtx.setGenerateInputPb(ctx.getGenerateInputPb());
            ctx = peerCtx;
        }
        ctx.getRequest().setSeqLen(row.inputLen());
        ctx.getRequest().setBlockCacheKeys(row.keys());
        ctx.getRequest().setCacheKeyBlockSize((long) BLOCK_SIZE);
        ctx.setSchedulingMetadata(SchedulingMetadata.explicit(row.priority(), System.currentTimeMillis() + 120_000L));
        return ctx;
    }

    private EngineRpcService.GenerateInputPB buildInputPb(TraceRow row) throws Exception {
        String meta = JSON.writeValueAsString(Map.of(
                "input_len", row.inputLen(),
                "block_cache_keys", row.keys()));
        return EngineRpcService.GenerateInputPB.newBuilder()
                .setRequestId(row.id())
                .setGenerateConfig(EngineRpcService.GenerateConfigPB.newBuilder()
                        .setMaxNewTokens(8)
                        .setUniqueKey(meta))
                .build();
    }

    private static int rolePort(Response route, RoleType role) {
        return route.getServerStatus().stream()
                .filter(s -> s.getRole() == role)
                .findFirst()
                .orElseThrow()
                .getGrpcPort();
    }

    private static Map<String, Set<Long>> buildCacheIndex(
            AutoTpmE2EHarness h, List<AutoTpmE2EHarness.PeerMaster> peers) {
        Map<String, Set<Long>> index = new HashMap<>();
        for (int i = 0; i < h.prefillEngines.size(); i++) {
            Set<Long> keys = new HashSet<>();
            var snapshot = h.prefillEngines.get(i).getSnapshot();
            for (Object key : (Collection<?>) snapshot.get("cache_key_set")) {
                keys.add(((Number) key).longValue());
            }
            var report = CacheStatus.builder()
                    .cachedKeys(keys)
                    .cacheKeySize(keys.size())
                    .blockSize(((Number) snapshot.get("block_size")).longValue())
                    .availableKvCache(((Number) snapshot.get("available_kv_tokens")).longValue())
                    .totalKvCache(((Number) snapshot.get("total_kv_tokens")).longValue())
                    .build();
            var endpoint = h.prefillEndpoint(i);
            index.put(endpoint.ipPort(), keys);
            var status = endpoint.getStatus();
            status.cacheMutationLock.lock();
            try {
                status.publishCacheStatus(report);
            } finally {
                status.cacheMutationLock.unlock();
            }
            for (var peer : peers) {
                var peerStatus = peer.prefillEndpoint(i).getStatus();
                peerStatus.cacheMutationLock.lock();
                try {
                    peerStatus.publishCacheStatus(report);
                } finally {
                    peerStatus.cacheMutationLock.unlock();
                }
            }
        }
        return index;
    }

    private static void installCacheIndex(
            AutoTpmE2EHarness h,
            List<AutoTpmE2EHarness.PeerMaster> peers,
            AtomicReference<Map<String, Set<Long>>> index) {
        org.mockito.stubbing.Answer<Map<String, Integer>> answer = call -> {
            List<Long> keys = call.getArgument(0);
            Map<String, Integer> matches = new HashMap<>();
            index.get().forEach((ip, resident) -> {
                int n = 0;
                while (n < keys.size() && resident.contains(keys.get(n))) {
                    n++;
                }
                matches.put(ip, n);
            });
            return matches;
        };
        when(h.cache.findMatchingEngines(any(), any(), any())).thenAnswer(answer);
        for (var peer : peers) {
            when(peer.peerCache.findMatchingEngines(any(), any(), any())).thenAnswer(answer);
        }
    }

    private static List<PrefillEvent> readPrefillEvents(Path eventsFile) throws Exception {
        List<PrefillEvent> list = new ArrayList<>();
        for (String line : Files.readAllLines(eventsFile)) {
            if (line.isBlank()) {
                continue;
            }
            JsonNode n = JSON.readTree(line);
            if (!"prefill_done".equals(n.path("event").asText())) {
                continue;
            }
            list.add(new PrefillEvent(
                    n.path("rid").asLong(),
                    n.path("engine_name").asText(),
                    n.path("engine_arrival_ms").asLong(),
                    n.path("prefill_start_ms").asLong(),
                    n.path("prefill_done_ms").asLong(),
                    n.path("exec_ms").asLong(),
                    n.path("batch_size").asInt(),
                    n.path("input_len").asLong(),
                    n.path("cache_hit_tokens").asLong()));
        }
        return list;
    }

    private static Path tracePath() {
        Path fixture = Path.of("tools/online_eval/data/online_logs/trace_30min.jsonl");
        Path dir = Path.of("").toAbsolutePath();
        while (dir != null && !Files.isRegularFile(dir.resolve(fixture))) {
            dir = dir.getParent();
        }
        assertNotNull(dir, "missing trace_30min.jsonl");
        return dir.resolve(fixture);
    }

    private static Path repoFlexlbRoot() {
        Path dir = Path.of("").toAbsolutePath();
        while (dir != null && !Files.isRegularFile(dir.resolve("pom.xml"))) {
            dir = dir.getParent();
        }
        if (dir != null && dir.getFileName().toString().startsWith("flexlb-")) {
            dir = dir.getParent();
        }
        assertNotNull(dir, "cannot locate flexlb root");
        return dir;
    }

    private static void fillSamples(long[] samples, long originMs, long startMs, long endMs, long value) {
        int from = Math.max(0, (int) ((startMs - originMs) / 100L));
        int to = Math.min(samples.length - 1, (int) ((endMs - originMs) / 100L));
        for (int i = from; i <= to; i++) {
            samples[i] = Math.max(samples[i], value);
        }
    }

    private static double weightedPercentile(List<long[]> valueDurationPairs, double p) {
        if (valueDurationPairs.isEmpty()) {
            return 0.0;
        }
        valueDurationPairs.sort(Comparator.comparingLong(a -> a[0]));
        long total = valueDurationPairs.stream().mapToLong(a -> a[1]).sum();
        if (total <= 0) {
            return 0.0;
        }
        double target = total * p;
        long acc = 0L;
        for (long[] pair : valueDurationPairs) {
            acc += pair[1];
            if (acc >= target) {
                return pair[0];
            }
        }
        return valueDurationPairs.getLast()[0];
    }

    private static double percentile(double[] sorted, double p) {
        if (sorted.length == 0) {
            return 0.0;
        }
        int idx = (int) Math.ceil(sorted.length * p) - 1;
        return sorted[Math.max(0, Math.min(sorted.length - 1, idx))];
    }

    private static double mean(double[] arr) {
        if (arr.length == 0) {
            return 0.0;
        }
        double sum = 0.0;
        for (double v : arr) {
            sum += v;
        }
        return sum / arr.length;
    }

    private static double stddev(double[] arr, double mean) {
        if (arr.length == 0) {
            return 0.0;
        }
        double sumSq = 0.0;
        for (double v : arr) {
            double d = v - mean;
            sumSq += d * d;
        }
        return Math.sqrt(sumSq / arr.length);
    }

    private static double max(double[] sorted) {
        return sorted.length == 0 ? 0.0 : sorted[sorted.length - 1];
    }

    private static double round1(double v) {
        return Math.round(v * 10.0) / 10.0;
    }

    private static double round2(double v) {
        return Math.round(v * 100.0) / 100.0;
    }

    private static double round3(double v) {
        return Math.round(v * 1000.0) / 1000.0;
    }

    @SuppressWarnings("unchecked")
    private static void printSummaryTable(String label, Map<String, Object> scenarios, Path outputFile) {
        System.out.println("\n================ SMOOTHNESS EVAL (" + label + ") ================");
        System.out.printf(Locale.ROOT,
                "%-20s %6s %8s %8s %8s %8s %8s %9s %9s %9s %6s %7s %7s%n",
                "scenario", "qps", "ttftAvg", "ttftP95", "ttftMax", "mWait95", "wWait95",
                "wTokMean", "wTokP95", "wTokPeak", "execG", "gapP95", "dispCV");
        for (var e : scenarios.entrySet()) {
            Map<String, Object> m = (Map<String, Object>) e.getValue();
            System.out.printf(Locale.ROOT,
                    "%-20s %6s %8s %8s %8s %8s %8s %9s %9s %9s %6s %7s %7s%n",
                    e.getKey(), m.get("qps"), m.get("ttft_avg_ms"), m.get("ttft_p95_ms"), m.get("ttft_max_ms"),
                    m.get("master_wait_p95_ms"), m.get("worker_wait_p95_ms"),
                    m.get("wait_tok_mean"), m.get("wait_tok_p95"), m.get("wait_tok_peak"),
                    m.get("exec_groups"), m.get("offered_gap_p95_ms"), m.get("dispatch_cv"));
            if (m.containsKey("outlier_ratio_p95")) {
                System.out.printf(Locale.ROOT,
                        "  -> multi-worker: outlierP95=%s pctAbove1.5x=%s%% computeMax/Min=%s queuedMoves=%s newMoves=%s%n",
                        m.get("outlier_ratio_p95"), m.get("pct_time_outlier_gt_1_5x"),
                        m.get("worker_compute_max_over_min"), m.get("hotspot_queued_moves"), m.get("hotspot_new_moves"));
            }
        }
        System.out.println("Saved JSON: " + outputFile);
        System.out.println("===================================================================\n");
    }
}
