package org.flexlb.api.server;

import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.routing.TrafficPolicyConfig;
import org.flexlb.config.service.RoleType;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.provider.Arguments;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Routes mixed-priority RPCs through 32 independent worker groups with one slot per Decode.
 * Excess requests may time out in the scheduling queue while successful routes keep using released slots.
 */
class QueuedGroupPriorityDecodePressureRoutePerformanceTest
        extends QueuedDecodePressureRoutePerformanceTest {
    private static final int GROUP_COUNT = 32;

    @Override
    protected FlexlbConfig createConfig() {
        var config = super.createConfig();
        var priority = config.queueScheduler().getOrdering().getPriority();
        priority.setEnabled(true);
        priority.setPreemption(null);
        var selector = new TrafficPolicyConfig();
        for (int group = 0; group < GROUP_COUNT; group++) {
            var target = new TrafficPolicyConfig.Target();
            target.setGroup(workerGroup(group));
            selector.getDefaultTargets().add(target);
        }
        config.getRouter().setGroupSelector(selector);
        return config;
    }

    @Override
    protected String workerGroup(long dpRank) {
        return "pressure-" + dpRank % GROUP_COUNT;
    }

    @Override
    protected int requestPriority(long requestId) {
        return requestId % 10 == 0 ? 90 : 10;
    }

    static List<Arguments> routeLoads() {
        return List.of(Arguments.of(10_000, 45));
    }

    @BeforeEach
    void verifyGroupCapacity() {
        for (int group = 0; group < GROUP_COUNT; group++) {
            int expected = 750 / GROUP_COUNT + (group < 750 % GROUP_COUNT ? 1 : 0);
            for (var role : List.of(RoleType.PREFILL, RoleType.DECODE)) {
                assertEquals(expected, endpointRegistry.endpoints(role, workerGroup(group)).size());
            }
        }
    }

    @AfterEach
    void stopSchedulingBeforeClosingRpcChannels() {
        // Failed overload runs can still have thousands of pending cancellations.
        if (schedulerRuntime != null) schedulerRuntime.scheduler().stop();
    }
}
