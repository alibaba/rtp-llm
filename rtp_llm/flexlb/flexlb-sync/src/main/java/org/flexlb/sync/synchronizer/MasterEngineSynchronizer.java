package org.flexlb.sync.synchronizer;

import io.micrometer.core.instrument.util.NamedThreadFactory;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.cache.match.localsync.DynamicCacheIntervalService;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.ModelMetaConfig;
import org.flexlb.dao.route.RoleType;
import org.flexlb.service.address.WorkerAddressService;
import org.flexlb.service.grpc.EngineGrpcService;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.sync.runner.EngineSyncRunner;
import org.flexlb.sync.status.WorkerDirectory;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import javax.annotation.PreDestroy;
import java.util.List;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.RejectedExecutionHandler;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

import static org.flexlb.constant.MetricConstant.ENGINE_BALANCING_THREAD_POOL_INFO;

/**
 * Master engine status synchronizer
 *
 * <p>Periodic discovery and polling use the configured scheduler and separate status/application
 * executors. Per-generation poll leases prevent duplicate work; destruction shuts down the
 * scheduler and both executors rather than creating a second polling lifecycle.
 */
@Component
public final class MasterEngineSynchronizer {
    private static final Logger logger = LoggerFactory.getLogger("syncLogger");

    private final String modelName;
    private final List<RoleType> requiredRoles;
    private final WorkerAddressService workerAddressService;
    private final WorkerDirectory workerDirectory;
    private final EngineHealthReporter engineHealthReporter;
    private final FlexlbConfig flexlbConfig;
    private final EngineGrpcService engineGrpcService;
    private final CacheAwareService cacheAwareService;
    private final DynamicCacheIntervalService cacheIntervalService;

    private final long syncRequestTimeoutMs;

    private final AtomicLong syncCount = new AtomicLong();
    private final Long syncEngineStatusInterval;

    private final long statusStaleAfterUs;

    private final ScheduledThreadPoolExecutor scheduler;
    private final ThreadPoolExecutor statusCheckExecutor;
    private final ThreadPoolExecutor cachePollExecutor;
    private final ThreadPoolExecutor statusApplicationExecutor;
    private final ThreadPoolExecutor engineSyncExecutor;

    public MasterEngineSynchronizer(
            WorkerAddressService workerAddressService,
            EngineHealthReporter engineHealthReporter,
            WorkerDirectory workerDirectory,
            EngineGrpcService engineGrpcService,
            ModelMetaConfig modelMetaConfig,
            CacheAwareService cacheAwareService,
            DynamicCacheIntervalService cacheIntervalService,
            ConfigService configService) {

        this.workerAddressService = workerAddressService;
        this.engineHealthReporter = engineHealthReporter;
        this.workerDirectory = workerDirectory;
        this.flexlbConfig = configService.loadBalanceConfig();
        this.engineGrpcService = engineGrpcService;
        this.cacheAwareService = cacheAwareService;
        this.cacheIntervalService = cacheIntervalService;
        this.modelName = modelMetaConfig.modelName();
        this.requiredRoles = modelMetaConfig.requiredRoles();

        this.syncEngineStatusInterval =
                flexlbConfig.getWorkerRegistry().getHealth().getStatusPollIntervalMs();
        this.syncRequestTimeoutMs =
                flexlbConfig.getWorkerRegistry().getHealth().getStatusRpcTimeoutMs();
        this.statusStaleAfterUs =
                flexlbConfig.getWorkerRegistry().getHealth().getStatusStaleAfterMs() * 1000L;
        int engineThreads = flexlbConfig.getInternalRuntime().getEngineSyncExecutorThreads();
        engineSyncExecutor = executor(engineThreads, "engine-sync-executor");
        int statusThreads = flexlbConfig.getInternalRuntime().getStatusCheckExecutorThreads();
        statusCheckExecutor = executor(statusThreads, "status-checker-executor");
        statusApplicationExecutor = executor(statusThreads, "status-application-executor");
        statusApplicationExecutor.setRejectedExecutionHandler(new ThreadPoolExecutor.AbortPolicy());
        var cacheStatus = flexlbConfig.getWorkerRegistry().getCacheStatus();
        cachePollExecutor =
                executor(
                        cacheStatus.getPollExecutorThreads(),
                        cacheStatus.getPollExecutorQueueCapacity(),
                        "cache-poll-executor",
                        new ThreadPoolExecutor.AbortPolicy());
        this.scheduler =
                new ScheduledThreadPoolExecutor(
                        5,
                        new NamedThreadFactory("sync-status-scheduler"),
                        new ThreadPoolExecutor.AbortPolicy());
        this.scheduler.scheduleAtFixedRate(
                this::syncEngineStatus, 0, syncEngineStatusInterval, TimeUnit.MILLISECONDS);
        this.scheduler.scheduleAtFixedRate(this::reportExecutorMetrics, 2, 2, TimeUnit.SECONDS);
    }

    public void syncEngineStatus() {
        long syncCycleId = syncCount.incrementAndGet();
        logger.debug("sync engine status start, times:{}, modelName:{}", syncCycleId, modelName);
        try {
            for (RoleType roleType : requiredRoles) {
                engineSyncExecutor.submit(
                        new EngineSyncRunner(
                                modelName,
                                workerDirectory,
                                workerAddressService,
                                statusCheckExecutor,
                                cachePollExecutor,
                                statusApplicationExecutor,
                                engineHealthReporter,
                                engineGrpcService,
                                roleType,
                                cacheAwareService,
                                cacheIntervalService,
                                syncRequestTimeoutMs,
                                syncCycleId,
                                syncEngineStatusInterval,
                                flexlbConfig.isKvcmCacheMatching(),
                                flexlbConfig
                                        .getWorkerRegistry()
                                        .getCacheStatus()
                                        .isFullSnapshotDebugMode(),
                                statusStaleAfterUs));
            }
        } catch (Exception e) {
            logger.error("sync engine prefill status error", e);
        }
    }

    public boolean isReady() {
        return requiredRoles.stream().allMatch(role -> workerDirectory.routingCapacity(role) > 0);
    }

    @PreDestroy
    public void destroy() {
        scheduler.shutdown();
        engineSyncExecutor.shutdown();
        statusCheckExecutor.shutdown();
        cachePollExecutor.shutdown();
        statusApplicationExecutor.shutdown();
    }

    private static ThreadPoolExecutor executor(int threads, String name) {
        return executor(threads, 15_000, name, new ThreadPoolExecutor.CallerRunsPolicy());
    }

    private static ThreadPoolExecutor executor(
            int threads,
            int queueCapacity,
            String name,
            RejectedExecutionHandler rejectionHandler) {
        return new ThreadPoolExecutor(
                threads,
                threads,
                60L,
                TimeUnit.SECONDS,
                new LinkedBlockingQueue<>(queueCapacity),
                new NamedThreadFactory(name),
                rejectionHandler);
    }

    private void reportExecutorMetrics() {
        try {
            engineHealthReporter.reportThreadPoolInfo(
                    ENGINE_BALANCING_THREAD_POOL_INFO, "engineSyncExecutor", engineSyncExecutor);
            engineHealthReporter.reportThreadPoolInfo(
                    ENGINE_BALANCING_THREAD_POOL_INFO, "statusCheckExecutor", statusCheckExecutor);
            engineHealthReporter.reportThreadPoolInfo(
                    ENGINE_BALANCING_THREAD_POOL_INFO, "cachePollExecutor", cachePollExecutor);
            engineHealthReporter.reportThreadPoolInfo(
                    ENGINE_BALANCING_THREAD_POOL_INFO,
                    "statusApplicationExecutor",
                    statusApplicationExecutor);
        } catch (Throwable failure) {
            logger.warn("Failed to report worker sync executor metrics", failure);
        }
    }
}
