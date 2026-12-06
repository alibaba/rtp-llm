package org.flexlb.config.scheduler;

import lombok.Getter;
import lombok.Setter;

/**
 * Configures the two-level QUEUE pipeline between global Prefill assignment and per-worker dispatch.
 */
@Getter
@Setter
public final class PrefillDispatchConfig {
    private PolicyType policy = PolicyType.IMMEDIATE;
    private QueueOrder queueOrder = QueueOrder.FIFO;

    /**
     * Maximum concurrent in-flight Stage-1 Prefill assignment tasks.
     */
    private int decisionBatchSize = 8;

    /**
     * Optional time-to-live in milliseconds for a Prefill assignment held in the Stage-2
     * dispatcher before returning to the global queue for re-selection; {@code -1} disables
     * expiration.
     */
    private long assignmentTtlMs = -1L;

    private SmoothPacingConfig smooth = new SmoothPacingConfig();

    public enum PolicyType {
        IMMEDIATE,
        SMOOTH
    }

    public enum QueueOrder {
        FIFO,
        MIN_COMPUTE
    }

    /**
     * Tunes dynamic token-watermark pacing for {@link PolicyType#SMOOTH}.
     */
    @Getter
    @Setter
    public static final class SmoothPacingConfig {
        /**
         * Optional override for one engine batch token budget; null uses engine-reported
         * {@code maxBatchTokensSize}.
         */
        private Long batchTokens;

        /**
         * Initial pending-token floor fraction when a batch starts running, in [0.0, 1.0].
         */
        private double safetyFloorRatio = 0.25;

        /**
         * Fraction of the EWMA batch duration reserved as lead time before batch completion.
         */
        private double leadTimeRatio = 0.2;

        /**
         * Minimum lead time in milliseconds covering status polling and dispatch RTT.
         */
        private long minLeadTimeMs = 20L;

        /**
         * EWMA smoothing factor for observed Prefill batch execution durations, in (0.0, 1.0].
         */
        private double ewmaAlpha = 0.2;

        /**
         * Request-count cap for pending engine work during smooth pacing.
         */
        private int maxWaitingRequests = 16;
    }
}
