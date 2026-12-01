package org.flexlb.dao.pv;

import lombok.Data;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.telemetry.FlexlbTrace;

import java.util.Map;
import org.flexlb.dao.loadbalance.RequestIdOrder;

/**
 * One completed scheduling decision written to {@code pv.log}, correlated with
 * the saved request trace even when completion runs on another thread.
 */
@Data
public class PvLogData {

    // Keep the historical PV fields for downstream compatibility.
    private Object requestId;
    private long seqLen;
    private Response response;
    private String error;
    private boolean success;
    private long enqueueTime;
    private long startTime;
    private long requestTimeMs;

    // Minimal gRPC scheduling fields needed for incident correlation.
    private int code;
    private String admissionRejectReason;
    private String scheduleOrigin;
    private int priority;
    private long requestExpiresAtMs;
    private long latencyMs;
    private long batchId;
    private String requestState;
    private String realMasterHost;
    private Map<String, Object> schedulingDiagnostics;
    private String traceId;
    private String spanId;
    private Boolean traceSampled;

    public PvLogData(BalanceContext ctx,
                     int code,
                     String admissionRejectReason,
                     String scheduleOrigin,
                     long batchId,
                     String requestState,
                     String realMasterHost,
                     long completedAtMs) {
        String id = ctx.getRequestId();
        Long numeric = RequestIdOrder.canonicalNumber(id);
        this.requestId = numeric == null ? id : numeric;
        this.seqLen = ctx.getRequest().getSeqLen();
        this.response = ctx.getResponse();
        this.error = ctx.getErrorMessage();
        this.success = ctx.isSuccess();
        if (!success) {
            this.schedulingDiagnostics = ctx.getSchedulingDiagnostics();
        }
        var span = FlexlbTrace.spanContext(ctx.getTraceContext());
        if (span != null) {
            this.traceId = span.getTraceId();
            this.spanId = span.getSpanId();
            this.traceSampled = span.isSampled();
        }
        this.enqueueTime = ctx.getEnqueueTime();
        this.startTime = ctx.getStartTime();
        this.requestTimeMs = ctx.getRequest().getRequestTimeMs();
        this.code = code;
        this.admissionRejectReason = admissionRejectReason;
        this.scheduleOrigin = scheduleOrigin;
        this.priority = ctx.getPriority();
        this.requestExpiresAtMs = ctx.getRequestExpiresAtMs();
        this.latencyMs = Math.max(0, completedAtMs - ctx.getStartTime());
        this.batchId = batchId;
        this.requestState = requestState;
        this.realMasterHost = realMasterHost;
    }
}
