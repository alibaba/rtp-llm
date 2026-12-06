package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.queue.OrderedRequestQueue;
import org.flexlb.balance.queue.SchedulingQueue;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.strategy.CostBasedPrefillStrategy;
import org.flexlb.balance.strategy.DecodeStrategy;
import org.flexlb.balance.strategy.PrefillSelectionStrategy;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.VitStrategy;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.Lazy;
import org.springframework.context.annotation.Primary;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Assembles the scheduler, Prefill delivery, and Decode preemption from startup config.
 */
@org.springframework.scheduling.annotation.EnableScheduling
@Configuration(proxyBeanMethods = false)
public class SchedulerConfiguration {
    @Bean(name = "taskScheduler")
    public java.util.concurrent.ScheduledThreadPoolExecutor taskScheduler() {
        return new java.util.concurrent.ScheduledThreadPoolExecutor(
                4, new io.micrometer.core.instrument.util.NamedThreadFactory("task-scheduler"));
    }

    @Lazy
    @Bean(destroyMethod = "")
    public ExecutorService requestWorkExecutor() {
        return Executors.newThreadPerTaskExecutor(
                Thread.ofVirtual().name("flexlb-request-cleanup-", 1).factory());
    }

    @Lazy
    @Bean(destroyMethod = "close")
    public java.util.concurrent.ScheduledThreadPoolExecutor cleanupTimerExecutor() {
        return newTimerExecutor(2, "flexlb-request-cleanup-");
    }

    @Lazy
    @Bean(destroyMethod = "close")
    public java.util.concurrent.ScheduledThreadPoolExecutor deadlineTimerExecutor() {
        return newTimerExecutor(1, "request-scheduler-expiration-");
    }

    @Lazy
    @Bean
    @Primary
    public TaskTimer taskTimer(
            @Qualifier("cleanupTimerExecutor")
                    java.util.concurrent.ScheduledThreadPoolExecutor executor) {
        return (task, delayMs) ->
                executor.schedule(task, delayMs, java.util.concurrent.TimeUnit.MILLISECONDS);
    }

    @Lazy
    @Bean
    public TaskTimer deadlineTaskTimer(
            @Qualifier("deadlineTimerExecutor")
                    java.util.concurrent.ScheduledThreadPoolExecutor executor) {
        return (task, delayMs) ->
                executor.schedule(task, delayMs, java.util.concurrent.TimeUnit.MILLISECONDS);
    }

    @Lazy
    @Bean(destroyMethod = "")
    public ExpirationTimer expirationTimer(
            RequestRepository requests, @Qualifier("deadlineTaskTimer") TaskTimer timer) {
        return new ExpirationTimer(requests, timer);
    }

    @Lazy
    @Bean(destroyMethod = "")
    public ResponseDispatcher responseDispatcher(ConfigService config) {
        return new ResponseDispatcher(
                config.loadBalanceConfig().getInternalRuntime().getResponseCompletionThreads());
    }

    @Lazy
    @Bean
    public RouteExecutionTracker routeExecutionTracker(
            RequestRepository requests,
            ExpirationTimer deadlines,
            EngineRequestCanceller engineRequestCanceller,
            @Qualifier("requestWorkExecutor") ExecutorService requestWork) {
        return new RouteExecutionTracker(requests, deadlines, engineRequestCanceller, requestWork);
    }

    @Lazy
    @Bean
    public RequestLifecycle requestLifecycle(
            RequestRepository requests,
            ExpirationTimer deadlines,
            ResponseDispatcher responses,
            RouteExecutionTracker executionTracker,
            TheoryCacheHitReporter cacheTrace) {
        return new RequestLifecycle(requests, deadlines, responses, executionTracker, cacheTrace);
    }

    @Bean
    @Lazy
    @ConditionalOnMissingBean(PrefillSelectionStrategy.class)
    public PrefillSelectionStrategy prefillStrategy(
            ConfigService config,
            EndpointRegistry endpoints,
            org.flexlb.cache.match.CacheAwareService cache,
            org.flexlb.cache.metrics.CacheMetricsReporter metrics) {
        return new CostBasedPrefillStrategy(config, endpoints, cache, metrics);
    }

    @Bean
    @Lazy
    @ConditionalOnMissingBean(DecodeStrategy.class)
    public DecodeStrategy decodeStrategy(ConfigService config, EndpointRegistry endpoints) {
        return new DecodeStrategy(config, endpoints);
    }

    @Bean
    @Lazy
    @ConditionalOnMissingBean(VitStrategy.class)
    public VitStrategy vitStrategy(
            org.flexlb.cache.VitWorkerCacheManager cacheManager, EndpointRegistry endpoints) {
        return new VitStrategy(cacheManager, endpoints);
    }

    @Bean(initMethod = "start", destroyMethod = "")
    @ConditionalOnMissingBean(RequestScheduler.class)
    public RequestScheduler requestScheduler(
            @Lazy RequestRouteSelector router,
            @Lazy RequestPreemption preemption,
            CapacityNotifier availability,
            RequestRepository requests,
            RequestLifecycle lifecycle,
            ConfigService configService,
            @Lazy SchedulingQueue queue) {
        FlexlbConfig config = configService.loadBalanceConfig();
        return config.isQueue()
                ? new QueuedRequestScheduler(
                        config, lifecycle, requests, router, preemption, availability, queue)
                : new DirectRequestScheduler(router, lifecycle);
    }

    @Bean
    @Lazy
    @ConditionalOnMissingBean(SchedulingQueue.class)
    SchedulingQueue schedulingQueue(ConfigService config) {
        return new OrderedRequestQueue(config.loadBalanceConfig().isPriorityOrdering());
    }

    @Bean
    @ConditionalOnMissingBean(RequestPreemption.class)
    @Lazy
    RequestPreemption requestPreemption(
            RequestRepository requests,
            RequestSchedulerReporter reporter,
            ConfigService configService) {
        return new DefaultRequestPreemption(
                requests, reporter, configService, new DecodePreemptionPlanner());
    }

    static java.util.concurrent.ScheduledThreadPoolExecutor newTimerExecutor(
            int threads, String threadName) {
        var executor =
                new java.util.concurrent.ScheduledThreadPoolExecutor(
                        threads, Thread.ofPlatform().daemon().name(threadName, 1).factory());
        executor.setRemoveOnCancelPolicy(true);
        executor.setExecuteExistingDelayedTasksAfterShutdownPolicy(false);
        executor.setContinueExistingPeriodicTasksAfterShutdownPolicy(false);
        return executor;
    }
}
