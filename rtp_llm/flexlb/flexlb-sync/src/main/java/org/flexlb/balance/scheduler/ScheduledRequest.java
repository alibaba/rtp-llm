package org.flexlb.balance.scheduler;

import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.delivery.CapacityBoundary;
import org.flexlb.balance.delivery.RouteDispatchTiming;
import org.flexlb.balance.prediction.DecodeCostFormula;
import org.flexlb.balance.strategy.DecodeSelector;
import org.flexlb.balance.strategy.PrefillTokenWorkload;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.VictimStage;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.util.Prioritized;

import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicLong;

/**
 * A single inference request queued for a priority scheduling decision.
 *
 * <p>Extracted from {@link RequestScheduler} to reduce coupling
 * with {@link WorkerBatcher}. A decision group may be delivered through a
 * batch RPC or returned as individual route decisions.
 *
 * <p>Carries direct {@link PrefillEndpoint} / {@link DecodeEndpoint} references
 * so downstream operations (commit, rollback, ack) avoid repeated
 * {@code EndpointRegistry} lookups by ip+port.
 *
 */
public final class ScheduledRequest implements Prioritized {

    private static final AtomicLong ENQUEUE_SEQUENCE = new AtomicLong();

    private final BalanceContext ctx;
    private final CompletableFuture<Response> future;
    private final RequestExecution execution;
    private volatile RoleType capacityWaitRole;
    private final RouteDispatchTiming dispatchTiming;
    private final PrefillTokenWorkload.Reservation prefillTokenReservation;
    private volatile DecodePreemptionWait pendingDecodePreemption;

    /** One victim-control RPC is in progress. Dispatch may resume only after it settles. */
    static final class DecodePreemptionWait implements CapacityBoundary.Availability {
        private volatile boolean finished;
        private volatile Runnable listener;
        @Override public boolean isAvailable() { return finished; }
        @Override public void addListener(Runnable listener) { this.listener = listener; }
        @Override public void removeListener(Runnable listener) { this.listener = null; }
        private void finish() {
            finished = true;
            Runnable subscribed = listener;
            if (subscribed != null) { subscribed.run(); }
        }
    }

    boolean allowsDecodeEnginePreemption() {
        return decodeBinding().mode() == DecodeMode.PREEMPT_AT_PLACEMENT
                && ctx.getConfig().allowsPreemption(VictimStage.DECODE_ENGINE_OWNED);
    }

    DecodePreemptionWait pendingDecodePreemption() { return pendingDecodePreemption; }

    // Only the owning Prefill worker starts an attempt. The RPC callback finishes it.
    DecodePreemptionWait beginDecodePreemption() {
        DecodePreemptionWait wait = new DecodePreemptionWait();
        pendingDecodePreemption = wait;
        return wait;
    }

    void finishDecodePreemption(DecodePreemptionWait wait) {
        pendingDecodePreemption = null;
        wait.finish();
    }

    static void assignQueueSequence(BalanceContext ctx) {
        if (ctx.getWorkerEnqueueSequence() == 0L) {
            ctx.setWorkerEnqueueSequence(ENQUEUE_SEQUENCE.incrementAndGet());
        }
    }

    public ScheduledRequest(BalanceContext ctx,
                     CompletableFuture<Response> future,
                     Response routeResponse,
                     ServerStatus prefill,
                     ServerStatus decode,
                     PrefillEndpoint prefillEp,
                     DecodeEndpoint decodeEp,
                     DecodeEndpoint.ReservationHandle decodeReservation,
                     long enqueuedAtMs) {
        this(ctx, future, routeResponse, prefill, decode, prefillEp, decodeEp, decodeReservation,
                enqueuedAtMs, DecodeBinding.capture(ctx));
    }

    public ScheduledRequest(BalanceContext ctx,
                     CompletableFuture<Response> future,
                     Response routeResponse,
                     ServerStatus prefill,
                     ServerStatus decode,
                     PrefillEndpoint prefillEp,
                     DecodeEndpoint decodeEp,
                     DecodeEndpoint.ReservationHandle decodeReservation,
                     long enqueuedAtMs,
                     DecodeBinding frozenDecode) {
        this(ctx, future, routeResponse, prefill, decode, prefillEp, decodeEp, decodeReservation,
                enqueuedAtMs, frozenDecode, null);
    }

    ScheduledRequest(BalanceContext ctx,
                     CompletableFuture<Response> future,
                     Response routeResponse,
                     ServerStatus prefill,
                     ServerStatus decode,
                     PrefillEndpoint prefillEp,
                     DecodeEndpoint decodeEp,
                     DecodeEndpoint.ReservationHandle decodeReservation,
                     long enqueuedAtMs,
                     DecodeBinding frozenDecode,
                     PrefillTokenWorkload.Reservation prefillTokenReservation) {
        this.prefillTokenReservation = prefillTokenReservation;
        this.ctx = Objects.requireNonNull(ctx, "ctx");
        this.future = future;
        assignQueueSequence(ctx);
        if (ctx.getFirstWorkerEnqueueTime() == 0L) {
            ctx.setFirstWorkerEnqueueTime(enqueuedAtMs);
        }
        FlexlbConfig schedulingConfig = Objects.requireNonNull(
                ctx.getConfig(), "request scheduling config");
        boolean routeDelivery = schedulingConfig.getDispatcher().getType() == DispatcherConfig.Type.NON_BATCH;
        dispatchTiming = routeDelivery && schedulingConfig.isSingleDecision() ? new RouteDispatchTiming() : null;
        this.execution = new RequestExecution(
                routeResponse, prefill, prefillEp,
                frozenDecode.bind(decode, decodeEp, decodeReservation),
                ctx.getFirstWorkerEnqueueTime(), ctx.getWorkerEnqueueSequence(),
                ctx.getRequestExpiresAtMs(), hitCacheOf(prefill),
                routeDelivery ? 0 : schedulingConfig.getDispatcher().getMaxInflightPerPrefillWorker());
    }

    // -- accessors --

    public RouteDispatchTiming dispatchTiming() { return dispatchTiming; }

    public BalanceContext ctx() { return ctx; }

    public PrefillTokenWorkload.Reservation prefillTokenReservation() { return prefillTokenReservation; }

    /** Stable identity retained by endpoint state and request lifecycle tracking. */
    public RequestExecution execution() { return execution; }
    RoleType capacityWaitRole() { return capacityWaitRole; }
    void recordCapacityWait(RoleType role) { capacityWaitRole = role; }

    /** O(1) wire-size bound; grouping must not parse or copy GenerateInput payloads. */
    public long batchPayloadSizeUpperBound() {
        var input = ctx().getGenerateInputPb();
        // A queued PD request can be grouped before its Decode address is known.
        // Reserve space for a full-length DNS host (also covers IP literals).
        long decodeAddressBytes = decodeBinding().isDeferred()
                ? 64L + 255L : roleAddressSizeUpperBound(decode());
        // Input/external-input/DP-slot envelopes, priority and config length growth.
        // Charge a separate DP envelope per item, which also bounds mixed-DP batches.
        return (input == null ? 0L : input.size()) + 64L
                + roleAddressSizeUpperBound(prefill())
                + decodeAddressBytes;
    }

    private static long roleAddressSizeUpperBound(ServerStatus status) {
        if (status == null) {
            return 0L;
        }
        // Tags, lengths, enum, role name and two int32 ports fit in 64 bytes.
        // UTF-8 requires at most three bytes per Java UTF-16 code unit.
        String ip = status.getServerIp();
        return 64L + (ip == null ? 0L : 3L * ip.length());
    }

    public CompletableFuture<Response> future() { return future; }
    public Response routeResponse() { return execution.routeResponse(); }
    public ServerStatus prefill() { return execution.prefill(); }
    public ServerStatus decode() { return execution.decode(); }
    public PrefillEndpoint prefillEp() { return execution.prefillEp(); }
    public DecodeEndpoint decodeEp() { return execution.decodeEp(); }

    /** Advisory only: delivery still acquires the exact Decode permit. */
    public boolean decodeReadyForDispatch() {
        return execution.decodeReadyForDispatch();
    }
    public DecodeEndpoint.ReservationHandle decodeReservation() {
        return execution.decodeReservation();
    }

    public DecodeBinding decodeBinding() {
        return execution.decodeBinding();
    }
    public long enqueuedAtMs() { return execution.enqueuedAtMs(); }
    public long expiresAtMs() { return execution.expiresAtMs(); }
    public boolean requestExpired(long nowMs) {
        return execution.requestExpired(nowMs);
    }
    public int maxInflightBatchesPerPrefillWorker() {
        return execution.maxInflightBatchesPerPrefillWorker();
    }

    /**
     * Normalized request priority. Satisfies {@link Prioritized#priority()}
     * for the per-worker ordered active index.
     */
    @Override
    public int priority() {
        return execution.priority();
    }

    /**
     * Unique monotonic enqueue sequence used by FIFO and as the same-priority
     * tie-break in {@link org.flexlb.util.PriorityOrdering#STRICT}. A re-offer
     * keeps the original item and therefore the original queue position.
     */
    @Override
    public long enqueueSeq() {
        return execution.enqueueSeq();
    }

    // -- derived accessors --

    public String requestId() {
        return execution.requestId();
    }

    /** Total sequence length of this request. */
    public long seqLen() {
        return execution.seqLen();
    }

    /** Cache-hit tokens on the assigned prefill endpoint. */
    public long hitCache() {
        return execution.hitCache();
    }

    /** Extract cache-hit length from a {@link ServerStatus} debug info. */
    private static long hitCacheOf(ServerStatus ss) {
        return ss != null && ss.getDebugInfo() != null
                ? ss.getDebugInfo().getHitCacheLen() : 0;
    }

    public enum DecodeMode {
        IMMEDIATE,
        WAIT_AT_PLACEMENT,
        PREEMPT_AT_PLACEMENT;

        public static DecodeMode from(FlexlbConfig config) {
            if (config.isDirect()) { return IMMEDIATE; }
            return config.queueScheduler().getOrdering().preemptionPolicy().isPresent()
                    ? PREEMPT_AT_PLACEMENT : WAIT_AT_PLACEMENT;
        }
    }

    /** Request values are frozen before selection; selected ownership is attached once known. */
    public record DecodeBinding(
            ServerStatus status,
            DecodeEndpoint endpoint,
            DecodeEndpoint.ReservationHandle reservation,
            String requestId,
            int priority,
            long hardKvTokens,
            long expectedKvTokens,
            DecodeEndpoint.AdmissionCapacity capacity,
            DecodeMode mode,
            DecodeCostFormula costFormula,
            DecodeSelector decodeSelector,
            String decodeGroup) {
        public DecodeBinding(ServerStatus status, DecodeEndpoint endpoint,
                             DecodeEndpoint.ReservationHandle reservation,
                             String requestId, int priority, long hardKvTokens, long expectedKvTokens,
                             DecodeEndpoint.AdmissionCapacity capacity, DecodeMode mode,
                             DecodeCostFormula costFormula) {
            this(status, endpoint, reservation, requestId, priority, hardKvTokens,
                    expectedKvTokens, capacity, mode, costFormula, null, null);
        }
        public DecodeBinding {
            Objects.requireNonNull(capacity, "capacity");
            Objects.requireNonNull(mode, "mode");
            Objects.requireNonNull(costFormula, "costFormula");
            if (reservation != null && !Objects.equals(reservation.requestId(), requestId)) {
                throw new IllegalArgumentException("Decode reservation belongs to another request");
            }
        }

        public static DecodeBinding capture(BalanceContext context) {
            var request = Objects.requireNonNull(context.getRequest(), "request");
            var config = Objects.requireNonNull(context.getConfig(), "request config");
            var decode = config.getRouter().getRoles().getDecode();
            var availability = decode.getAvailability();
            long promptTokens = Math.max(0L, request.getSeqLen());
            long outputTokens = Math.max(0L, request.getMaxNewTokens());
            long expectedTokens = promptTokens > Long.MAX_VALUE - outputTokens
                    ? Long.MAX_VALUE : promptTokens + outputTokens;
            return new DecodeBinding(null, null, null, request.getRequestId(), context.getPriority(),
                    promptTokens, expectedTokens,
                    new DecodeEndpoint.AdmissionCapacity(
                            availability.getMaxEngineRequests() == null ? 0L : availability.getMaxEngineRequests(),
                            availability.getMaxKvUsagePercent(), availability.getMaxRunningStreamSize()), DecodeMode.from(config),
                    decode.getCostEstimator().compiledFormula());
        }

        DecodeBinding defer(DecodeSelector selector, String group) {
            return new DecodeBinding(null, null, null, requestId, priority, hardKvTokens,
                    expectedKvTokens, capacity, mode, costFormula,
                    Objects.requireNonNull(selector, "Decode selector"), group);
        }

        public DecodeBinding bind(ServerStatus selectedStatus, DecodeEndpoint selectedEndpoint,
                                  DecodeEndpoint.ReservationHandle selectedReservation) {
            return new DecodeBinding(selectedStatus, selectedEndpoint, selectedReservation,
                    requestId, priority, hardKvTokens, expectedKvTokens, capacity, mode,
                    costFormula, decodeSelector, decodeGroup);
        }

        boolean isDeferred() {
            return decodeSelector != null && endpoint == null;
        }

        /** Absence is a topology choice; a partial binding is still an error. */
        boolean isAbsent() {
            return decodeSelector == null && status == null && endpoint == null && reservation == null;
        }
    }
}
