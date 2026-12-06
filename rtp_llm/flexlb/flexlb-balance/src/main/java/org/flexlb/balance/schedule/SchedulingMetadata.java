package org.flexlb.balance.schedule;

import org.flexlb.util.PriorityNormalizer;

import static com.google.common.base.Preconditions.checkArgument;

/**
 * Immutable scheduling metadata shared across scheduling modes: normalized priority (1-100, higher
 * first) and absolute Unix epoch expiration timestamp in milliseconds.
 */
public record SchedulingMetadata(int priority, long expiresAtMs) {
    public SchedulingMetadata {
        checkArgument(expiresAtMs > 0, "schedule deadline must be a positive Unix timestamp");
    }

    /**
     * Normalizes the caller priority once and binds it to the absolute expiry timestamp.
     */
    public static SchedulingMetadata of(
            int rawProtoPriority, String qosHeader, long expiresAtMs, int defaultPriority) {
        return new SchedulingMetadata(
                PriorityNormalizer.normalize(rawProtoPriority, qosHeader, defaultPriority),
                expiresAtMs);
    }
}
