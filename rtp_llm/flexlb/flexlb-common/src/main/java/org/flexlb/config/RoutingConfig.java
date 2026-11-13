package org.flexlb.config;

import com.fasterxml.jackson.annotation.JsonIgnore;
import lombok.AccessLevel;
import lombok.Getter;
import lombok.Setter;
import org.flexlb.balance.prediction.DecodeCostFormula;

/**
 * 角色路由配置：流量分组、各角色成本估计与 Prefill 候选排序策略开关。
 * 所有百分比配置均以 {@link #PERCENTAGE_SCALE} 为满刻度。
 */
@Getter
@Setter
public final class RoutingConfig {

    /** Multiplicative scale for all percentage-valued routing settings. */
    public static final double PERCENTAGE_SCALE = 100.0;

    private volatile TrafficPolicyConfig groupSelector;
    private RolesConfig roles = new RolesConfig();

    @Getter
    @Setter
    public static final class RolesConfig {
        private PrefillConfig prefill = new PrefillConfig();
        private DecodeConfig decode = new DecodeConfig();
        private VitConfig vit = new VitConfig();
    }

    @Getter
    @Setter
    public static final class VitConfig {
        /** Prefer cache within the configured load gap. Disabled by default. */
        private boolean cacheAffinityEnabled;
        /** Maximum extra inflight media inputs accepted for the cache leader. */
        private long maxExtraInflightInputs = 32;
        /** Unknown/expired load must never be interpreted as an idle worker. */
        private long loadMaxAgeMs = 5000;
    }

    @Getter
    @Setter
    public static final class PrefillConfig {
        private ExecutionTimeEstimatorConfig executionTimeEstimator =
                new ExecutionTimeEstimatorConfig();
        private CacheAffinityConfig cacheAffinity;
        /** Select Prefill workers by outstanding uncached token work. */
        private TokenBalanceConfig tokenBalance;
    }

    /** Prefill selection by outstanding uncached tokens with hot/cold cache affinity. */
    @Getter
    @Setter
    public static final class TokenBalanceConfig {
        /** Above this percentage, the largest reusable prefix wins without a TTFT cap. */
        private double minPrefixHitPercent = 50.0;
        /** Token backpressure cap applied to cold Prefill candidates. */
        private long maxPendingComputeTokens = 2_000_000L;
        /** Include recently completed uncached tokens in ranking only; disabled by default. */
        private boolean enableWindow = false;
        private long windowMs = 10_000L;
        /** Engine waiting-queue depth that blocks admission and dispatch; null disables the gate. */
        private Long engineQueueAdmissionThreshold = 10L;
        /** Sustained-above-threshold waiting depth before a worker counts as congested. */
        private long engineQueueOverloadDurationMs = 5_000L;
        /** Opt-in rescue of queued requests away from congested Engines; null disables it. */
        private HotspotRescueConfig hotspotRescue;
    }

    /** Rescue of small, aged queued requests to lightly loaded cache-eligible Prefill workers. */
    @Getter
    @Setter
    public static final class HotspotRescueConfig {
        /** Migrate only when the source Engine reports more waiting streams than this count. */
        private long engineQueueMigrationThreshold = 30L;
        private long minWaitMs = 5_000L;
        /** Total input, not just uncached tokens: a cache miss on the target must stay cheap. */
        private long maxInputTokens = 32_768L;
        /** Target's outstanding uncached tokens (pending plus planned), excluding completed history. */
        private long maxIdlePendingTokens = 0L;
        /** Minimum interval between rescue rounds; unused rounds never accumulate. */
        private long migrationIntervalMs = 1_000L;
        /** Maximum withdrawals per round, shared by all workers in this model scheduler. */
        private int maxMigrationsPerRound = 1;
    }

    @Getter
    @Setter
    public static final class ExecutionTimeEstimatorConfig {
        private EstimatorType type = EstimatorType.FORMULA;
        private String expression =
                "sum(computeTokens) + 0.3*sum(hitCacheTokens)";
    }

    public enum EstimatorType {
        FORMULA,
        LEARNING
    }

    @Getter
    @Setter
    public static final class CacheAffinityConfig {
        /** Maximum TTFT penalty accepted for choosing a cache leader. */
        private long maxExtraTtftMs;

        /** Minimum reusable-prefix percentage required before affinity applies. */
        private double minPrefixHitPercent = 5;
        private double remoteDiscount = 0.2;
    }

    @Getter
    @Setter
    public static final class DecodeConfig {
        private DecodeCostEstimatorConfig costEstimator = new DecodeCostEstimatorConfig();
        private DecodeAvailabilityConfig availability =
                new DecodeAvailabilityConfig();
    }

    @Getter
    @Setter
    public static final class DecodeCostEstimatorConfig {
        private volatile String expression = "kvcache_used_ratio";

        @JsonIgnore
        @Getter(AccessLevel.NONE)
        @Setter(AccessLevel.NONE)
        private volatile DecodeCostFormula compiledCost;

        @JsonIgnore
        public DecodeCostFormula compiledFormula() {
            String currentExpression = expression;
            DecodeCostFormula cached = compiledCost;
            if (cached != null && cached.expression().equals(currentExpression)) {
                return cached;
            }
            synchronized (this) {
                currentExpression = expression;
                cached = compiledCost;
                if (cached == null || !cached.expression().equals(currentExpression)) {
                    cached = DecodeCostFormula.parse(currentExpression);
                    compiledCost = cached;
                }
                return cached;
            }
        }
    }

    @Getter
    @Setter
    public static final class DecodeAvailabilityConfig {
        /** Maximum Decode KV usage percentage, in [1, 100]. */
        private long maxKvUsagePercent = 90;

        /** Master-side cap for all Engine-facing Decode ownership. */
        private Long maxEngineRequests;
    }

}
