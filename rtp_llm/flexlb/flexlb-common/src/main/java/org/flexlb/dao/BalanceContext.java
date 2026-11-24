package org.flexlb.dao;

import com.google.protobuf.ByteString;
import io.opentelemetry.context.Context;
import lombok.AccessLevel;
import lombok.Data;
import lombok.Getter;
import lombok.Setter;
import lombok.ToString;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.Response;

import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;

/**
 * @author zjw
 * description:
 * date: 2025/3/11
 */
@Data
@ToString
public class BalanceContext {

    //======================== Basic =======================//

    private final FlexlbConfig config;

    private Request request;

    private Response response;

    @ToString.Exclude
    private volatile ByteString generateInputPb;

    /** Captured at RPC entry and carried through asynchronous scheduling. */
    @ToString.Exclude
    private Context traceContext;

    //======================== Queue ========================//

    private CompletableFuture<Response> future;

    //======================== Meters =======================//

    private long startTime = System.currentTimeMillis();

    /** Monotonic timestamp captured when server-side request processing starts. */
    private long serviceStartNanos = System.nanoTime();

    /**
     * Timestamp (ms) when the request entered the gRPC server pipeline,
     * recorded by {@code GrpcServerTimingInterceptor}. Used to split the
     * total arrival delay into network delay and gRPC server processing time.
     * Remains 0 if the interceptor did not set it (e.g. non-gRPC code path).
     */
    private long grpcEntryTime;

    /** Monotonic counterpart of {@link #grpcEntryTime} for duration measurements. */
    private long grpcEntryNanos;

    /** Monotonic timestamp immediately before the request enters its worker batcher. */
    private long routeSubmittedNanos;

    /** Monotonic timestamp immediately before the batch is dispatched to the engine. */
    private long batchDispatchedNanos;

    private long enqueueTime;

    /** First publication on a Prefill, retained across route withdrawals. */
    private long firstWorkerEnqueueTime;
    /** FIFO tie-break assigned on entry to the global queue, before concurrent planning. */
    private long workerEnqueueSequence;

    /**
     * Timestamp (ms) when the engine acknowledges the batch in BATCH mode.
     * Set when RequestScheduler confirms the EnqueueBatch acknowledgement.
     * Used to compute ack_to_response_time_ms in FlexlbServiceImpl.completeSchedule().
     * Remains 0 for non-BATCH paths or when ACK was not received.
     */
    private long ackAtMs;

    /** Monotonic counterpart of {@link #ackAtMs}. */
    private long ackAtNanos;

    private boolean success = true;

    private String errorMessage;

    /** Failure-time scheduling evidence exported in the completed PV log. */
    private volatile Map<String, Object> schedulingDiagnostics;

    //===================== Scheduling =================//

    /**
     * Immutable per-request scheduling metadata. The expiration is an
     * absolute caller-supplied Unix timestamp and is shared by DIRECT, QUEUE,
     * and BATCH without being reset on retry or rescue.
     */
    private SchedulingMetadata schedulingMetadata;

    /**
     * priority scheduling plan type that finally placed the request:
     * normal / decode_evict. Empty when not applicable.
     */
    private String planType = "";

    /** Cost of the committed eviction plan; 0 for normal placement. */
    private long planCost;

    /** Victims preempted to place this request; 0 for normal placement. */
    private int victimCount;

    @Getter(AccessLevel.NONE)
    @Setter(AccessLevel.NONE)
    private boolean prefillComputeCounted;

    //===================== Method ===================//

    public BalanceContext(FlexlbConfig config) {
        this.config = Objects.requireNonNull(config, "config");
    }

    /** Only the first placement with usable cache estimates contributes baseline compute. */
    public synchronized boolean claimPrefillComputeSample() {
        if (prefillComputeCounted) {
            return false;
        }
        prefillComputeCounted = true;
        return true;
    }

    public String getRequestId() {
        return request.getRequestId();
    }

    /**
     * Normalized priority of the request (1-100, higher = more important).
     * Immutable scheduling metadata is authoritative; the request fallback
     * supports manually constructed internal contexts.
     */
    public int getPriority() {
        return schedulingMetadata != null
                ? schedulingMetadata.priority()
                : request.getPriority();
    }

    /**
     * Absolute request expiration timestamp in Unix epoch milliseconds.
     */
    public long getRequestExpiresAtMs() {
        if (schedulingMetadata != null) {
            return schedulingMetadata.expiresAtMs();
        }
        if (config != null && config.isQueue()) {
            return config.queueScheduler().resolveExpiresAtMs(startTime);
        }
        return Long.MAX_VALUE;
    }

    public boolean requestExpired(long nowMs) {
        long expiresAtMs = getRequestExpiresAtMs();
        return expiresAtMs <= 0 || nowMs >= expiresAtMs;
    }

    /** Direct accessor for immutable scheduling metadata. */
    public SchedulingMetadata schedulingMetadata() {
        return schedulingMetadata;
    }

}
