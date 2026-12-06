package org.flexlb.balance.schedule;

import io.opentelemetry.context.Context;
import org.flexlb.config.service.RoleType;

import java.util.EnumMap;
import java.util.Map;

/**
 * Holds non-lifecycle observability, tracing, timing, and diagnostic facts for one request.
 * Updates synchronize on this object rather than competing with the request lifecycle monitor.
 */
public final class RequestTelemetry {
    private final EnumMap<RoleType, CacheMatchSelection> cacheSelections =
            new EnumMap<>(RoleType.class);
    private final EnumMap<RoleType, Integer> routingAttempts = new EnumMap<>(RoleType.class);
    private Object lastAssignedPrefill;

    private volatile Timing timing =
            new Timing(System.currentTimeMillis(), System.nanoTime(), 0L, 0L, 0L, 0L, 0L, null);
    private volatile PreemptionStatistics preemptionStatistics = new PreemptionStatistics(0L, 0);
    private volatile Map<String, Object> schedulingDiagnostics;
    private volatile Context traceContext;
    private volatile Long requestMessageBytes;

    public Timing timing() {
        return timing;
    }

    public PreemptionStatistics preemptionStatistics() {
        return preemptionStatistics;
    }

    public Map<String, Object> schedulingDiagnostics() {
        return schedulingDiagnostics;
    }

    public Context traceContext() {
        return traceContext;
    }

    public void setTraceContext(Context traceContext) {
        this.traceContext = traceContext;
    }

    public Long requestMessageBytes() {
        return requestMessageBytes;
    }

    public void setRequestMessageBytes(Long requestMessageBytes) {
        this.requestMessageBytes = requestMessageBytes;
    }

    public synchronized void recordRequestArrival(long clientSentAtMs) {
        if (clientSentAtMs > 0L) {
            timing = timing.withArrivalDelayMs(timing.startedAtMs() - clientSentAtMs);
        }
    }

    public synchronized void recordGrpcArrival(long receivedAtMs, long receivedNanos) {
        timing = timing.withGrpcReceivedAtMs(receivedAtMs).withGrpcReceivedNanos(receivedNanos);
    }

    public synchronized void finishRequestTiming() {
        timing = timing.withTotalElapsedUs((System.nanoTime() - timing.startedNanos()) / 1_000L);
    }

    public synchronized void recordCacheSelection(
            RoleType role, String selectedIp, long hitCacheTokens) {
        cacheSelections.put(role, new CacheMatchSelection(role, selectedIp, hitCacheTokens));
    }

    public synchronized void beginRoutingAttempt(RoleType role) {
        routingAttempts.merge(role, 1, Integer::sum);
        cacheSelections.remove(role);
        if (role == RoleType.PREFILL || role == RoleType.PDFUSION) {
            lastAssignedPrefill = null;
        }
    }

    /**
     * Counts a Stage-2 assigned-Prefill attempt only when Stage-1 did not already record this
     * assignment or when the same assignment is retried in place, avoiding map copies on the hot
     * path.
     */
    public synchronized void beginAssignedPrefillAttempt(RoleType role, Object assignment) {
        int attempts = routingAttempts.getOrDefault(role, 0);
        if (attempts == 0 || lastAssignedPrefill == assignment) {
            routingAttempts.merge(role, 1, Integer::sum);
            cacheSelections.remove(role);
        }
        lastAssignedPrefill = assignment;
    }

    public synchronized RoutingTelemetry routingTelemetry() {
        return new RoutingTelemetry(cacheSelections, routingAttempts);
    }

    void setSchedulingDiagnostics(Map<String, Object> diagnostics) {
        schedulingDiagnostics = diagnostics;
    }

    synchronized void recordRegistered(long registeredAtMs) {
        timing = timing.withRegisteredAtMs(registeredAtMs);
    }

    synchronized void recordRouteCommitStart(long startedNanos) {
        timing = timing.withRouteCommitStartedNanos(startedNanos);
    }

    void recordPreemptionStatistics(long cost, int requestCount) {
        preemptionStatistics = new PreemptionStatistics(cost, requestCount);
    }

    /**
     * Request observation times: AtMs values use Unix milliseconds, Nanos values use the monotonic clock.
     * ElapsedUs and DelayMs are durations; zero timestamps mean that the stage has not been recorded.
     */
    @lombok.With
    public record Timing(
            long startedAtMs,
            long startedNanos,
            long grpcReceivedAtMs,
            long grpcReceivedNanos,
            long routeCommitStartedNanos,
            long registeredAtMs,
            long totalElapsedUs,
            Long arrivalDelayMs) {}

    /**
     * Diagnostic score and request count of the committed preemption plan; cost is not a duration.
     */
    public record PreemptionStatistics(long cost, int requestCount) {}

    /**
     * Captures routing diagnostics with copied maps so later decisions cannot change the captured view.
     */
    public record RoutingTelemetry(
            Map<RoleType, CacheMatchSelection> cacheSelections,
            Map<RoleType, Integer> routingAttempts) {
        public RoutingTelemetry {
            cacheSelections = Map.copyOf(cacheSelections);
            routingAttempts = Map.copyOf(routingAttempts);
        }
    }

    public record CacheMatchSelection(RoleType role, String selectedIp, long hitCacheTokens) {}
}
