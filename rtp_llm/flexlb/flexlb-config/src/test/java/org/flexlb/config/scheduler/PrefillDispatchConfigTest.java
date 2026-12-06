package org.flexlb.config.scheduler;

import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.loading.ConfigValidationException;
import org.flexlb.config.loading.FlexlbConfigMerger;
import org.flexlb.config.loading.FlexlbConfigValidator;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Verifies validation and merge behavior for Stage-2 Prefill dispatch and token admission config.
 */
class PrefillDispatchConfigTest {
    @Test
    void defaultsAreValidForQueueMode() {
        var config = new FlexlbConfig();
        assertDoesNotThrow(() -> FlexlbConfigValidator.validate(config));
        var dispatch = config.queueScheduler().getPrefillDispatch();
        assertEquals(PrefillDispatchConfig.PolicyType.IMMEDIATE, dispatch.getPolicy());
        assertEquals(PrefillDispatchConfig.QueueOrder.FIFO, dispatch.getQueueOrder());
        assertEquals(8, dispatch.getDecisionBatchSize());
        assertEquals(-1L, dispatch.getAssignmentTtlMs());
        assertNull(
                config.getRouter()
                        .getRoles()
                        .getPrefill()
                        .getAdmission()
                        .getMaxPendingComputeTokens());
    }

    @Test
    void supportsTogglingPolicyAndTokenCapViaConfigMerge() {
        var base = new FlexlbConfig();
        var merged =
                FlexlbConfigMerger.merge(
                        base,
                        """
                        {
                          "scheduler": {
                            "prefillDispatch": {
                              "policy": "SMOOTH",
                              "queueOrder": "MIN_COMPUTE",
                              "decisionBatchSize": 4,
                              "assignmentTtlMs": 500,
                              "smooth": {
                                "batchTokens": 16384,
                                "safetyFloorRatio": 0.3,
                                "leadTimeRatio": 0.25,
                                "minLeadTimeMs": 15,
                                "ewmaAlpha": 0.25,
                                "maxWaitingRequests": 12
                              }
                            }
                          },
                          "router": {
                            "roles": {
                              "prefill": {
                                "admission": {
                                  "maxInflightRequests": 64,
                                  "maxPendingComputeTokens": 32768
                                }
                              }
                            }
                          }
                        }
                        """,
                        "test");
        var dispatch = merged.queueScheduler().getPrefillDispatch();
        assertEquals(PrefillDispatchConfig.PolicyType.SMOOTH, dispatch.getPolicy());
        assertEquals(PrefillDispatchConfig.QueueOrder.MIN_COMPUTE, dispatch.getQueueOrder());
        assertEquals(4, dispatch.getDecisionBatchSize());
        assertEquals(500L, dispatch.getAssignmentTtlMs());
        assertEquals(16384L, dispatch.getSmooth().getBatchTokens());
        assertEquals(
                32768L,
                merged.getRouter()
                        .getRoles()
                        .getPrefill()
                        .getAdmission()
                        .getMaxPendingComputeTokens());

        var switchedBack =
                FlexlbConfigMerger.merge(
                        merged,
                        """
                        {
                          "scheduler": {
                            "prefillDispatch": {
                              "policy": "IMMEDIATE"
                            }
                          }
                        }
                        """,
                        "switch-back");
        assertEquals(
                PrefillDispatchConfig.PolicyType.IMMEDIATE,
                switchedBack.queueScheduler().getPrefillDispatch().getPolicy());
        assertEquals(
                16384L,
                switchedBack.queueScheduler().getPrefillDispatch().getSmooth().getBatchTokens());
    }

    @Test
    void rejectsPrefillDispatchUnderDirectMode() {
        var base = new FlexlbConfig();
        assertThrows(
                ConfigValidationException.class,
                () ->
                        FlexlbConfigMerger.merge(
                                base,
                                """
                                {
                                  "scheduler": {
                                    "type": "DIRECT",
                                    "prefillDispatch": {
                                      "policy": "SMOOTH"
                                    }
                                  }
                                }
                                """,
                                "direct-invalid"));
    }

    @Test
    void rejectsInvalidDispatchAndTokenAdmissionBounds() {
        var invalidBatch = new FlexlbConfig();
        invalidBatch.queueScheduler().getPrefillDispatch().setDecisionBatchSize(0);
        assertThrows(
                ConfigValidationException.class,
                () -> FlexlbConfigValidator.validate(invalidBatch));

        var invalidTokenCap = new FlexlbConfig();
        invalidTokenCap
                .getRouter()
                .getRoles()
                .getPrefill()
                .getAdmission()
                .setMaxPendingComputeTokens(0L);
        assertThrows(
                ConfigValidationException.class,
                () -> FlexlbConfigValidator.validate(invalidTokenCap));

        var invalidAlpha = new FlexlbConfig();
        invalidAlpha.queueScheduler().getPrefillDispatch().getSmooth().setEwmaAlpha(0.0);
        assertThrows(
                ConfigValidationException.class,
                () -> FlexlbConfigValidator.validate(invalidAlpha));

        var invalidFloor = new FlexlbConfig();
        invalidFloor.queueScheduler().getPrefillDispatch().getSmooth().setSafetyFloorRatio(1.5);
        assertThrows(
                ConfigValidationException.class,
                () -> FlexlbConfigValidator.validate(invalidFloor));

        var invalidWaitingCap = new FlexlbConfig();
        invalidWaitingCap
                .queueScheduler()
                .getPrefillDispatch()
                .getSmooth()
                .setMaxWaitingRequests(0);
        assertThrows(
                ConfigValidationException.class,
                () -> FlexlbConfigValidator.validate(invalidWaitingCap));

        var validPositiveTtl = new FlexlbConfig();
        validPositiveTtl.queueScheduler().getPrefillDispatch().setAssignmentTtlMs(250L);
        assertDoesNotThrow(() -> FlexlbConfigValidator.validate(validPositiveTtl));

        var zeroTtl = new FlexlbConfig();
        zeroTtl.queueScheduler().getPrefillDispatch().setAssignmentTtlMs(0L);
        assertThrows(
                ConfigValidationException.class, () -> FlexlbConfigValidator.validate(zeroTtl));

        var negativeTtl = new FlexlbConfig();
        negativeTtl.queueScheduler().getPrefillDispatch().setAssignmentTtlMs(-2L);
        assertThrows(
                ConfigValidationException.class, () -> FlexlbConfigValidator.validate(negativeTtl));
    }
}
