package org.flexlb.dao.embedding;

import com.fasterxml.jackson.annotation.JsonProperty;

import java.util.List;

/**
 * Immutable cluster weight snapshot pulled periodically by Embedding frontends.
 */
public record EmbeddingWeightSnapshot(
        @JsonProperty("model") String model,
        @JsonProperty("version") long version,
        @JsonProperty("generated_at_ms") long generatedAtMs,
        @JsonProperty("ttl_ms") long ttlMs,
        @JsonProperty("targets") List<EmbeddingWeightTarget> targets) {

    public EmbeddingWeightSnapshot {
        targets = targets == null ? List.of() : List.copyOf(targets);
    }

    public static EmbeddingWeightSnapshot empty(String model, long ttlMs) {
        return new EmbeddingWeightSnapshot(
                model == null ? "" : model, 0L, System.currentTimeMillis(), ttlMs, List.of());
    }
}
