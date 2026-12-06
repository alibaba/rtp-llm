package org.flexlb.balance.schedule;

import com.fasterxml.jackson.annotation.JsonProperty;

import java.util.Objects;

/**
 * Immutable request state used by live queries and retained after cleanup.
 */
public record RequestState(
        @JsonProperty("requestId") String requestId,
        @JsonProperty("originalNumericRequestId") long originalNumericRequestId,
        @JsonProperty("requestPhase") RequestPhase requestPhase,
        @JsonProperty("state") State state,
        @JsonProperty("createdAtMs") long createdAtMs,
        @JsonProperty("updatedAtMs") long updatedAtMs,
        @JsonProperty("detail") String detail) {
    public RequestState {
        Objects.requireNonNull(state, "state");
        Objects.requireNonNull(detail, "detail");
    }

    /**
     * Reports request progress or its final outcome; an archived outcome does not imply cleanup is finished.
     */
    public enum State {
        QUEUED,
        ACKNOWLEDGED,
        CANCEL_REQUESTED,
        CANCELLED,
        TIMED_OUT,
        FAILED,
        COMPLETED;
    }
}
