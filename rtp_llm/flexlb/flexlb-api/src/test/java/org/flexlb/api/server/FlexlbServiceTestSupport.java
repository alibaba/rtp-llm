package org.flexlb.api.server;

import org.flexlb.api.ServerScheduleLatencyRecorder;
import org.flexlb.api.metrics.ApiMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.schedule.DirectRequestScheduler;
import org.flexlb.balance.schedule.QueuedRequestScheduler;
import org.flexlb.balance.schedule.RequestLifecycle;
import org.flexlb.balance.schedule.RequestRepository;
import org.flexlb.balance.schedule.RequestRoutingService;
import org.flexlb.balance.schedule.RequestScheduler;
import org.flexlb.balance.schedule.SchedulerTestServices;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.config.ConfigService;
import org.flexlb.master.MasterStatusView;
import org.springframework.test.util.ReflectionTestUtils;

import static org.mockito.Mockito.doCallRealMethod;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.mockingDetails;

/**
 * Assembles API fixtures through the same lifecycle and scheduler wiring as production.
 */
public final class FlexlbServiceTestSupport {
    public static FlexlbServiceImpl create(
            RequestLifecycle lifecycle,
            RequestRepository requests,
            MasterStatusView leadership,
            ApiMetricsReporter health,
            FlexlbGrpcForwarder forwarder,
            ConfigService config,
            ServerScheduleLatencyRecorder latency,
            RequestSchedulerReporter reporter) {
        var bound = SchedulerTestServices.scheduler(lifecycle);
        return create(
                lifecycle,
                bound != null ? bound : mock(RequestScheduler.class),
                requests,
                leadership,
                health,
                forwarder,
                config,
                latency,
                reporter);
    }

    public static FlexlbServiceImpl create(
            RequestScheduler scheduler,
            RequestRepository requests,
            MasterStatusView leadership,
            ApiMetricsReporter health,
            FlexlbGrpcForwarder forwarder,
            ConfigService config,
            ServerScheduleLatencyRecorder latency,
            RequestSchedulerReporter reporter) {
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        return create(
                lifecycle,
                scheduler,
                requests,
                leadership,
                health,
                forwarder,
                config,
                latency,
                reporter);
    }

    public static FlexlbServiceImpl create(
            RequestLifecycle lifecycle,
            RequestScheduler scheduler,
            RequestRepository requests,
            MasterStatusView leadership,
            ApiMetricsReporter health,
            FlexlbGrpcForwarder forwarder,
            ConfigService config,
            ServerScheduleLatencyRecorder latency,
            RequestSchedulerReporter reporter) {
        if (mockingDetails(leadership).isMock()) {
            doCallRealMethod().when(leadership).shouldForwardToMaster();
        }
        var effectiveScheduler = scheduler != null ? scheduler : mock(RequestScheduler.class);
        if (!mockingDetails(lifecycle).isMock()
                && SchedulerTestServices.scheduler(lifecycle) == null
                && scheduler != null) {
            SchedulerTestServices.bindScheduler(lifecycle, scheduler);
        }
        var routingService =
                new RequestRoutingService(
                        lifecycle,
                        effectiveScheduler,
                        requests,
                        selector(scheduler),
                        mock(org.flexlb.cache.match.CacheAwareService.class));
        if (mockingDetails(lifecycle).isMock()) {
            org.mockito.Mockito.clearInvocations(lifecycle);
        }
        return new FlexlbServiceImpl(
                routingService,
                config.loadBalanceConfig(),
                requests,
                leadership,
                health,
                forwarder,
                latency,
                reporter);
    }

    static void configureRouting(FlexlbServiceImpl service, RequestRouteSelector selector) {
        Object entry = ReflectionTestUtils.getField(service, "requestEntry");
        ReflectionTestUtils.setField(entry, "selector", selector);
    }

    static void configureCache(
            FlexlbServiceImpl service, org.flexlb.cache.match.CacheAwareService cache) {
        Object entry = ReflectionTestUtils.getField(service, "requestEntry");
        ReflectionTestUtils.setField(entry, "cacheService", cache);
    }

    private static RequestRouteSelector selector(RequestScheduler scheduler) {
        if (scheduler instanceof DirectRequestScheduler
                || scheduler instanceof QueuedRequestScheduler) {
            return (RequestRouteSelector) ReflectionTestUtils.getField(scheduler, "router");
        }
        return mock(RequestRouteSelector.class);
    }
}
