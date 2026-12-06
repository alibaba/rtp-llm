package org.flexlb.mock.engine.scheduler;

import java.util.List;
import java.util.Map;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import org.flexlb.mock.engine.scheduler.RtpMetrics.StepStats;
import org.flexlb.mock.metrics.MetricTags;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies RTP metric names, samples, and aggregation.
 */
class RtpMetricsTest {
    private static final RtpMetrics.State IDLE = new RtpMetrics.State(0, 0, 0, 0, 100, 100, 100, 0, 1);
    private static final RtpMetrics.RequestStats REQUEST =
        new RtpMetrics.RequestStats(20_000, 4_000, 2_000, 0, -1, 10, 3, 2, 4);

    @Test void exposesZeroCountersAndCurrentStateWithoutResetOnScrape() {
        var state = new AtomicReference<>(IDLE);
        var metrics = new RtpMetrics("prefill", state::get);
        assertEquals(0, sample(scrape(metrics), "rtp_llm_requests_started_total", ""));
        state.set(new RtpMetrics.State(2, 1, 3, 4, 100, 70, 50, 30, 5));
        var before = scrape(metrics);
        assertEquals(2, sample(before, "rtp_llm_scheduler_requests", "state=\"waiting\""));
        assertEquals(70, sample(before, "rtp_llm_kv_tokens", "state=\"available\""));
        assertEquals(3, sample(before, "rtp_llm_scheduler_requests", "state=\"loading\""));
        assertEquals(4, sample(before, "rtp_llm_scheduler_requests", "state=\"ready\""));
        assertEquals(70, sample(scrape(metrics), "rtp_llm_kv_tokens", "state=\"available\""));
        state.set(IDLE);
        assertEquals(100, sample(scrape(metrics), "rtp_llm_kv_tokens", "state=\"available\""));
    }

    static double sample(String text, String name, String label) {
        return text.lines().filter(line -> line.startsWith(name + "{") && line.contains(label))
            .mapToDouble(line -> Double.parseDouble(line.substring(line.lastIndexOf(' ') + 1))).findFirst().orElseThrow();
    }

    static String scrape(RtpMetrics metrics) {
        return MetricTags.scrape(metrics.collect());
    }

    @Test void keepsTokenWeightsDurationAndOutcomesSeparate() {
        var metrics = new RtpMetrics("prefill", () -> IDLE);
        metrics.started(); metrics.started();
        metrics.cacheLookup(100, 60); metrics.cacheLookup(10, 0);
        stepCompleted(metrics, true, new StepStats(0, 0, 0, 20_000_000, 20_000_000, 20_000_000, 1000, 100, 40, 1, 0, 20_000_000));
        stepCompleted(metrics, true, new StepStats(0, 0, 0, 10_000_000, 10_000_000, 10_000_000, 1000, 10, 10, 1, 0, 10_000_000));
        metrics.requestFinished(RtpMetrics.Outcome.success, REQUEST, true);
        metrics.requestFinished(RtpMetrics.Outcome.timeout, REQUEST, true);
        var text = scrape(metrics);
        assertEquals(110, sample(text, "rtp_llm_cache_lookup_tokens_total", ""));
        assertEquals(60, sample(text, "rtp_llm_cache_hit_tokens_total", ""));
        assertEquals(50, sample(text, "rtp_llm_forward_tokens_total", "kind=\"compute\""));
        assertEquals(110, sample(text, "rtp_llm_forward_tokens_total", "kind=\"input\""));
        assertEquals(2, sample(text, "rtp_llm_model_forward_seconds_count", ""));
        assertEquals(.03, sample(text, "rtp_llm_model_forward_seconds_sum", ""), 1e-9);
        assertEquals(15_000, mean(text, "rtp_llm_model_forward_us", ""));
        assertEquals(10_000, sample(text, "mock_model_forward_actual_us", ""));
        assertFalse(scrape(metrics).contains("rtp_llm_model_forward_us{"));
        assertEquals(1, sample(text, "mock_model_forward_planned_us", ""));
        assertFalse(text.contains("node="));
        assertFalse(text.contains("engine="));
        for (String outcome : new String[]{"success", "timeout"})
            assertEquals(1, sample(text, "rtp_llm_framework_requests_total", "outcome=\"" + outcome + "\""));
    }

    static void stepCompleted(RtpMetrics metrics, boolean prefill, StepStats step) {
        metrics.stepCompleted(
                step,
                Map.of(
                        0,
                        new RtpMetrics.TokenCounts(
                                prefill ? step.computed() : 0,
                                prefill ? step.input() : 0,
                                prefill ? 0 : step.acceptedTokens(),
                                prefill ? step.computed() : step.acceptedTokens())));
    }

    static double mean(String text, String name, String label) {
        return sample(text, name + "_sum", label) / sample(text, name + "_count", label);
    }

    @Test void reportsActualReuseAtCompletionWhenEnabled() {
        var prefill = new RtpMetrics("prefill", () -> IDLE);
        prefill.prepared(10, 4, 100);
        assertFalse(scrape(prefill).contains("rtp_llm_kv_cache_reuse_length"));
        prefill.requestFinished(RtpMetrics.Outcome.success, REQUEST, true);
        var completed = scrape(prefill);
        assertEquals(4, mean(completed, "rtp_llm_kv_cache_reuse_length", "role=\"prefill\""));
        assertEquals(10, mean(completed, "rtp_llm_input_token_length", "role=\"prefill\""));

        var decode = new RtpMetrics("decode", () -> IDLE);
        decode.prepared(10, 4, 100);
        decode.requestFinished(RtpMetrics.Outcome.success, REQUEST, true);
        var decoded = scrape(decode);
        assertEquals(4, mean(decoded, "rtp_llm_kv_cache_reuse_length", "role=\"decode\""));
        assertEquals(10, mean(decoded, "rtp_llm_input_token_length", "role=\"decode\""));

        var disabled = new RtpMetrics("decode", () -> IDLE);
        disabled.requestFinished(RtpMetrics.Outcome.success, REQUEST, false);
        assertFalse(scrape(disabled).contains("rtp_llm_kv_cache_reuse_length"));
    }

    @Test void theoryCountsPriorCompleteBlocksAndExpiresOldKeys() {
        var clock = new AtomicLong();
        var metrics = new RtpMetrics("prefill", () -> IDLE, clock::get);
        var hit = "rtp_llm_prefill_worker_recent_cache_key_hit_count";
        var total = "rtp_llm_prefill_worker_recent_cache_key_total_count";
        metrics.recordPrefillCacheKeys(List.of(1L, 2L), 10, 4);
        clock.addAndGet(TimeUnit.MINUTES.toNanos(20));
        var first = scrape(metrics);
        assertEquals(0, sample(first, hit + "_sum", ""));
        assertEquals(10, sample(first, total + "_sum", ""));

        metrics.recordPrefillCacheKeys(List.of(1L), 6, 4);
        clock.addAndGet(TimeUnit.MINUTES.toNanos(11));
        assertEquals(4, sample(scrape(metrics), hit + "_sum", ""));
        metrics.recordPrefillCacheKeys(List.of(1L, 2L), 10, 4);
        clock.incrementAndGet();
        assertEquals(8, sample(scrape(metrics), hit + "_sum", ""));
    }

    @Test void batchAndForwardMetricsFollowWorkAndProductionRole() {
        var p = new RtpMetrics("prefill", () -> IDLE);
        stepCompleted(p, true, new StepStats(2, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0));
        var prefill = scrape(p);
        assertEquals(2, mean(prefill, "rtp_llm_context_batch_size_when_has_context", ""));
        assertFalse(prefill.contains("rtp_llm_generate_batch_size"));
        assertFalse(prefill.contains("rtp_llm_execute_token_size"));
        stepCompleted(p, true, new StepStats(2, 3, 12, 0, 0, 0, 0, 10, 10, 0, 0, 0));
        assertEquals(3, mean(scrape(p), "rtp_llm_generate_batch_size_when_has_context", ""));

        var d = new RtpMetrics("decode", () -> IDLE);
        stepCompleted(d, false, new StepStats(0, 3, 12, 5_000_000, 5_000_000, 5_000_000, 4_000_000, 6, 6, 3, 0, 5_000_000));
        var decode = scrape(d);
        assertEquals(3, mean(decode, "rtp_llm_generate_batch_size", ""));
        assertEquals(5_000, sample(decode, "mock_model_forward_actual_us", ""));
        assertFalse(decode.contains("rtp_llm_model_forward_us"));
        assertFalse(decode.contains("rtp_llm_context_batch_size"));
        assertFalse(decode.contains("_when_has_context"));
    }

    @Test void stepAndTpotSamplesOnlyDescribeCompletedWork() {
        var prefill = new RtpMetrics("prefill", () -> IDLE);
        stepCompleted(prefill, true, new StepStats(1, 0, 12, 7_000_000, 7_000_000, 0, 0, 0, 0, 0, 0, 7_000_000));
        var text = scrape(prefill);
        assertEquals(7000, mean(text, "rtp_llm_step_latency_us", ""));
        assertFalse(text.contains("rtp_llm_sp_estimate_tpot_us"));

        var decode = new RtpMetrics("decode", () -> IDLE);
        stepCompleted(decode, false, new StepStats(0, 1, 12, 6_000_000, 6_000_000, 0, 0, 0, 0, 0, 0, 6_000_000));
        assertFalse(scrape(decode).contains("rtp_llm_sp_estimate_tpot_us"));
        stepCompleted(decode, false, new StepStats(0, 2, 12, 9_000_000, 9_000_000, 0, 0, 2, 2, 6, 6, 12_000_000));
        text = scrape(decode);
        assertEquals(7500, mean(text, "rtp_llm_step_latency_us", ""));
        assertEquals(2, sample(text, "rtp_llm_step_latency_us_count", ""));
        assertEquals(4000, mean(text, "rtp_llm_sp_estimate_tpot_us", ""));

    }

    @Test void nativeQueueAndKvMetricsKeepRealUnitsAndDoNotInventHostAvailability() {
        var metrics = new RtpMetrics("prefill", () -> new RtpMetrics.State(2, 1, 3, 4, 100, 70, 50, 30, 5));
        metrics.schedulerRound(2, 1);
        var text = scrape(metrics);
        assertEquals(2, mean(text, "rtp_llm_wait_stream_size", ""));
        assertEquals(1, mean(text, "rtp_llm_running_stream_size", ""));
        assertEquals(0, mean(text, "rtp_llm_loading_cache_stream_size", ""));
        assertEquals(70, sample(text, "rtp_llm_kv_cache_left_seq", ""));
        assertEquals(20, sample(text, "rtp_llm_kv_cache_total_blocks", "tier=\"DEVICE\""));
        assertEquals(14, sample(text, "rtp_llm_kv_cache_available_blocks", "tier=\"DEVICE\""));
        assertEquals(10, sample(text, "rtp_llm_kv_cache_used_blocks", "tier=\"DEVICE\""));
        assertEquals(6, sample(text, "rtp_llm_kv_cache_active_blocks", "tier=\"DEVICE\""));
        assertEquals(30, sample(text, "rtp_llm_kv_cache_used_ratio", "tier=\"DEVICE\""));
        assertFalse(text.contains("tier=\"HOST\""));
        assertFalse(text.contains("mock_engine_"));
        assertThrows(IllegalArgumentException.class, () -> new RtpMetrics.State(0, 0, 0, 0, 100, 71, 50, 0, 5));
    }

    @Test void evictionLifetimeAndIdleTimeShareCapacityTags() {
        var metrics = new RtpMetrics("prefill", () -> IDLE);
        metrics.blockEvicted(10_000_000, 3_000_000);
        var text = scrape(metrics);
        for (var name : List.of("lifetime", "idletime")) {
            var metric = "rtp_llm_kv_cache_evicted_block_" + name + "_ms";
            var sample = text.lines().filter(line -> line.startsWith(metric + "_count{")).findFirst().orElseThrow();
            assertTrue(sample.contains("tier=\"DEVICE\"") && sample.contains("group_type=\"full\"")
                && sample.contains("trigger_type=\"capacity\""));
            assertEquals(1, sample(text, metric + "_count", ""));
            assertEquals(name.equals("lifetime") ? 10 : 3, sample(text, metric + "_sum", ""));
        }
    }

    @Test void recordsBlocksForEmptyReclaimsAndCountsPartialReclaimsOnce() {
        var metrics = new RtpMetrics("prefill", () -> IDLE);
        String trigger = "rtp_llm_kv_cache_eviction_trigger_qps_total";
        String blocks = "rtp_llm_kv_cache_eviction_blocks_count";
        String required = "block_type=\"required\"";
        String scheduled = "block_type=\"scheduled\"";
        metrics.blocksReclaimed(4, 0);
        var text = scrape(metrics);
        assertFalse(text.contains(trigger));
        assertEquals(4, sample(text, blocks + "_sum", required));
        assertEquals(0, sample(text, blocks + "_sum", scheduled));
        assertEquals(1, sample(text, blocks + "_count", scheduled));

        metrics.blocksReclaimed(4, 2);
        text = scrape(metrics);
        assertEquals(1, sample(text, trigger, "trigger_type=\"capacity\""));
        assertEquals(8, sample(text, blocks + "_sum", required));
        assertEquals(2, sample(text, blocks + "_sum", scheduled));
        assertEquals(2, sample(text, blocks + "_count", scheduled));
    }

    @Test void nativeThroughputSeparatesActiveTimeWallTimeAndTerminalQpsAndClearsIdleWindows() {
        var clock = new java.util.concurrent.atomic.AtomicLong();
        var metrics = new RtpMetrics("prefill", () -> IDLE, clock::get);
        metrics.started(); metrics.started(); metrics.started();
        stepCompleted(metrics, true, new StepStats(0, 0, 0, 20_000_000, 20_000_000, 20_000_000, 1000, 100, 40, 1, 0, 20_000_000));
        stepCompleted(metrics, true, new StepStats(0, 0, 0, 10_000_000, 10_000_000, 10_000_000, 1000, 10, 10, 1, 0, 10_000_000));
        metrics.requestFinished(RtpMetrics.Outcome.success, REQUEST, true);
        metrics.requestFinished(RtpMetrics.Outcome.timeout, REQUEST, true);
        clock.set(1_000_000_000);
        var text = scrape(metrics);
        assertFalse(text.contains("rtp_llm_generate_tps"));
        assertEquals(50 / .03, sample(text, "rtp_llm_context_tps", ""), 1e-9);
        assertEquals(110 / .03, sample(text, "rtp_llm_context_tps_with_cache", ""), 1e-9);
        assertEquals(50, sample(text, "rtp_llm_context_wall_tps", ""));
        assertEquals(110, sample(text, "rtp_llm_context_wall_tps_with_cache", ""));
        assertEquals(1_000_000, sample(text, "rtp_llm_wall_tps_report_interval_us", ""));
        assertEquals(2, sample(text, "rtp_llm_framework_qps_total", ""));
        assertEquals(1, sample(text, "rtp_llm_framework_error_qps_total", ""));
        clock.set(2_000_000_000);
        text = scrape(metrics);
        assertEquals(0, sample(text, "rtp_llm_context_tps", ""));
        assertEquals(2, sample(text, "rtp_llm_framework_qps_total", ""));
        stepCompleted(metrics, true, new StepStats(0, 0, 0, 40_000_000, 40_000_000, 10_000_000, 1000, 100, 0, 1, 0, 40_000_000));
        clock.set(3_000_000_000L);
        text = scrape(metrics);
        assertFalse(text.contains("rtp_llm_context_tps{"));
        assertEquals(2500, sample(text, "rtp_llm_context_tps_with_cache", ""));
        assertEquals(.03, sample(text, "rtp_llm_context_forward_seconds_total", ""), 1e-9);
        assertEquals(.07, sample(text, "rtp_llm_context_forward_with_cache_seconds_total", ""), 1e-9);
    }

    @Test void requestFinishRecordsTimingsOnlyForNativeStreamOutcomes() {
        var metrics = new RtpMetrics("decode", () -> IDLE);
        metrics.requestFinished(RtpMetrics.Outcome.error, REQUEST, true);
        var error = scrape(metrics);
        assertEquals(1, sample(error, "rtp_llm_framework_requests_total", "outcome=\"error\""));
        assertFalse(error.contains("rtp_llm_latency_us_count{"));

        metrics.requestFinished(RtpMetrics.Outcome.cancelled, REQUEST, true);
        var cancelled = scrape(metrics);
        assertEquals(1, sample(cancelled, "rtp_llm_framework_requests_total", "outcome=\"cancelled\""));
        assertEquals(20, mean(cancelled, "rtp_llm_latency_us", ""));
        assertEquals(4, mean(cancelled, "rtp_llm_wait_latency_us", ""));
        assertEquals(2, mean(cancelled, "rtp_llm_stream_enqueue_to_canrun_us", ""));
        assertEquals(3, mean(cancelled, "rtp_llm_output_token_length", ""));
        assertFalse(cancelled.contains("rtp_llm_first_token_latency_us_count{"));
        assertFalse(cancelled.contains("rtp_llm_stream_canrun_to_running_us_count{"));
    }

    @Test void nativeStreamZeroRulesDoNotDiscardZeroCacheReuseObservations() {
        var metrics = new RtpMetrics("prefill", () -> IDLE);
        var zero = new RtpMetrics.RequestStats(1000, 0, 0, 0, 0, 10, 0, 0, 0);
        metrics.requestFinished(RtpMetrics.Outcome.cancelled, zero, true);
        var text = scrape(metrics);
        for (var name : List.of("rtp_llm_wait_latency_us", "rtp_llm_first_token_latency_us",
                "rtp_llm_stream_enqueue_to_canrun_us", "rtp_llm_stream_canrun_to_running_us",
                "rtp_llm_output_token_length", "rtp_llm_iterate_count", "rtp_llm_reuse_length"))
            assertFalse(text.contains(name + "_count{"), name);
        assertEquals(1, sample(text, "rtp_llm_input_token_length_count", ""));
        assertEquals(0, sample(text, "rtp_llm_kv_cache_reuse_length_sum", ""));
        assertEquals(1, sample(text, "rtp_llm_kv_cache_reuse_length_count", ""));
    }

    @Test void decodeNativeWindowCountsUseAcceptedTokensAndPreserveCommittedOutputCounter() {
        var clock = new java.util.concurrent.atomic.AtomicLong();
        var metrics = new RtpMetrics("decode", () -> IDLE, clock::get);
        stepCompleted(metrics, false, new StepStats(0, 1, 12, 8_000_000, 8_000_000, 5_000_000, 1000, 6, 6, 3, 6, 8_000_000));
        stepCompleted(metrics, false, new StepStats(0, 0, 0, 50_000_000, 50_000_000, 40_000_000, 1000, 4, 4, 0, 0, 50_000_000));
        clock.set(2_000_000_000);
        var text = scrape(metrics);
        assertEquals(6, sample(text, "rtp_llm_generate_tps", "priority=\"0\""));
        assertEquals(6, sample(text, "rtp_llm_total_tps", ""));
        assertEquals(3, sample(text, "rtp_llm_forward_tokens_total", "kind=\"output\""));
        assertFalse(text.contains("rtp_llm_context_tps"));

        clock.set(3_000_000_000L);
        assertEquals(0, sample(scrape(metrics), "rtp_llm_generate_tps", ""));
        stepCompleted(metrics, false, new StepStats(0, 0, 0, 10_000_000, 10_000_000, 10_000_000, 1000, 4, 4, 2, 5, 10_000_000));
        clock.set(4_000_000_000L);
        assertEquals(5, sample(scrape(metrics), "rtp_llm_generate_tps", ""));
    }

    @Test void longForwardKeepsTpsWindowWhileTerminalQpsContinuesAndFailuresReleaseIt() {
        var clock = new AtomicLong();
        var metrics = new RtpMetrics("prefill", () -> IDLE, clock::get);
        metrics.computeStarted();
        clock.set(1_000_000_000L);
        metrics.requestFinished(RtpMetrics.Outcome.error, REQUEST, false);
        var text = scrape(metrics);
        assertFalse(text.contains("rtp_llm_context_wall_tps{"));
        assertEquals(1, sample(text, "rtp_llm_framework_error_qps_total", ""));
        clock.set(2_000_000_000L);
        assertFalse(scrape(metrics).contains("rtp_llm_context_tps{"));
        stepCompleted(metrics, true, new StepStats(1, 0, 100, 3_000_000_000L, 3_000_000_000L,
            2_000_000_000L, 0, 90, 60, 1, 1, 3_000_000_000L));
        metrics.computeFinished();
        clock.set(3_000_000_000L); text = scrape(metrics);
        assertEquals(60, sample(text, "rtp_llm_total_tps", ""));
        assertEquals(20, sample(text, "rtp_llm_context_tps", ""));
        assertEquals(20, sample(text, "rtp_llm_context_wall_tps", ""));
        assertEquals(3_000_000, sample(text, "rtp_llm_wall_tps_report_interval_us", ""));
        assertEquals(3, sample(text, "rtp_llm_context_forward_seconds_total", ""));
        metrics.computeStarted(); clock.set(4_000_000_000L);
        assertFalse(scrape(metrics).contains("rtp_llm_total_tps{"));
        metrics.computeFinished(); clock.set(5_000_000_000L);
        assertEquals(0, sample(scrape(metrics), "rtp_llm_total_tps", "priority=\"0\""));
    }

    @Test void priorityBucketsUseSharedBatchTimeAndSumToWholeWorker() {
        var clock = new AtomicLong();
        var metrics = new RtpMetrics("prefill", () -> IDLE, clock::get);
        metrics.stepCompleted(new StepStats(2, 0, 100, 100_000_000, 100_000_000, 50_000_000,
            0, 150, 100, 2, 2, 100_000_000), Map.of(
                0, new RtpMetrics.TokenCounts(40, 60, 0, 40),
                7, new RtpMetrics.TokenCounts(60, 90, 0, 60)));
        clock.set(2_000_000_000L);
        var text = scrape(metrics);
        assertEquals(400, sample(text, "rtp_llm_context_tps", "priority=\"0\""));
        assertEquals(600, sample(text, "rtp_llm_context_tps", "priority=\"7\""));
        assertEquals(45, sample(text, "rtp_llm_context_wall_tps_with_cache", "priority=\"7\""));
        assertEquals(60, sample(text, "rtp_llm_total_tps", "priority=\"7\""));
        assertEquals(40, sample(text, "rtp_llm_context_tokens", "priority=\"0\""));
        assertEquals(1, text.lines().filter(l -> l.startsWith("# TYPE rtp_llm_context_tps ")).count());
        assertEquals(.1, sample(text, "rtp_llm_context_forward_seconds_total", ""), 1e-9);

        var decode = new RtpMetrics("decode", () -> IDLE, clock::get);
        decode.stepCompleted(new StepStats(0, 2, 100, 0, 0, 0, 0, 2, 2, 3, 7, 0),
            Map.of(0, new RtpMetrics.TokenCounts(0, 0, 3, 3), 7, new RtpMetrics.TokenCounts(0, 0, 4, 4)));
        clock.set(3_000_000_000L); text = scrape(decode);
        assertEquals(3, sample(text, "rtp_llm_generate_tps", "priority=\"0\""));
        assertEquals(4, sample(text, "rtp_llm_generate_tps", "priority=\"7\""));
        assertEquals(3, sample(text, "rtp_llm_forward_tokens_total", "kind=\"output\""));
    }

    @Test void independentRegistriesDoNotLeakEvenWithIdenticalIdentity() {
        var a = new RtpMetrics("prefill", () -> IDLE);
        var b = new RtpMetrics("prefill", () -> IDLE);
        a.started();
        assertEquals(1, sample(scrape(a), "rtp_llm_requests_started_total", ""));
        assertEquals(0, sample(scrape(b), "rtp_llm_requests_started_total", ""));
    }

    @Test void validatesObservationsBeforeChangingAnyCounter() {
        var metrics = new RtpMetrics("prefill", () -> IDLE);
        assertThrows(IllegalArgumentException.class, () -> metrics.cacheLookup(1, 2));
        assertThrows(IllegalArgumentException.class, () -> stepCompleted(metrics, true, new StepStats(0, 0, 0, -1, -1, -1, 1000, 1, 1, 1, 0, -1)));
        assertThrows(IllegalArgumentException.class, () -> stepCompleted(metrics, true, new StepStats(0, 0, 0, 1, 1, 1, 1000, 1, 2, 1, 0, 1)));
        assertThrows(IllegalArgumentException.class, () -> new RtpMetrics.State(0, 0, 0, 0, 10, 11, 0, 0, 1));
        assertEquals(0, sample(scrape(metrics), "rtp_llm_cache_lookup_tokens_total", ""));
        assertEquals(0, sample(scrape(metrics), "rtp_llm_model_forward_seconds_count", ""));
    }

    @Test void concurrentWritersAndScrapesPreserveFinalTotals() throws Exception {
        var metrics = new RtpMetrics("prefill", () -> IDLE);
        try (var threads = Executors.newVirtualThreadPerTaskExecutor()) {
            var writes = new java.util.ArrayList<Future<?>>();
            for (int thread = 0; thread < 8; thread++) writes.add(threads.submit(() -> {
                for (int i = 0; i < 500; i++) {
                    metrics.started(); metrics.cacheLookup(5, 2); stepCompleted(metrics, true, new StepStats(0, 0, 0, 1000, 1000, 1000, 1000, 5, 3, 1, 0, 1000));
                    metrics.requestFinished(RtpMetrics.Outcome.success, REQUEST, true);
                    if (i % 50 == 0) assertFalse(scrape(metrics).isEmpty());
                }
            }));
            for (var write : writes) write.get(5, TimeUnit.SECONDS);
        }
        var text = scrape(metrics);
        assertEquals(4000, sample(text, "rtp_llm_requests_started_total", ""));
        assertEquals(8000, sample(text, "rtp_llm_cache_hit_tokens_total", ""));
        assertEquals(12000, sample(text, "rtp_llm_forward_tokens_total", "kind=\"compute\""));
        assertEquals(4000, sample(text, "rtp_llm_model_forward_seconds_count", ""));
    }
}
