package org.flexlb.dao.embedding;

import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * Per-backend auto-computed weight entry served in {@link EmbeddingWeightSnapshot}.
 */
public record EmbeddingWeightTarget(
        @JsonProperty("address") String address,
        @JsonProperty("http_address") String httpAddress,
        @JsonProperty("group") String group,
        @JsonProperty("weight") double weight,
        @JsonProperty("state") String state,
        @JsonProperty("metrics") Metrics metrics) {

    public record Metrics(
            @JsonProperty("ewma_exec_ms") double ewmaExecMs,
            @JsonProperty("ewma_throughput") double ewmaThroughput,
            @JsonProperty("ewma_waiting") double ewmaWaiting,
            @JsonProperty("observed_steps") long observedSteps) {}
}
