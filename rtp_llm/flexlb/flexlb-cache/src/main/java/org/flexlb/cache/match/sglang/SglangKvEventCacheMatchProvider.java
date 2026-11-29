package org.flexlb.cache.match.sglang;

import lombok.extern.slf4j.Slf4j;
import org.flexlb.cache.domain.CacheMatchQuery;
import org.flexlb.cache.telemetry.CacheMetricsReporter;
import org.flexlb.config.CacheMatchConfiguration;
import org.flexlb.config.SglangKvEventsConfig;
import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.master.WorkerStatusProvider;
import org.flexlb.dao.route.RoleType;
import org.springframework.stereotype.Component;
import org.zeromq.ZContext;

import javax.annotation.PostConstruct;
import javax.annotation.PreDestroy;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

/**
 * Maintains one subscription per registered single-engine Prefill worker.
 */
@Slf4j
@Component
public final class SglangKvEventCacheMatchProvider {
    private final WorkerStatusProvider workers;
    private final SglangKvEventsConfig config;
    private final CacheMetricsReporter metrics;
    private final Map<Long, Subscription> subscriptions = new ConcurrentHashMap<>();
    private ZContext context;
    private ScheduledExecutorService discovery;
    private ExecutorService readers;

    public SglangKvEventCacheMatchProvider(WorkerStatusProvider workers,
                                           CacheMatchConfiguration configuration,
                                           CacheMetricsReporter metrics) {
        this.workers = workers;
        this.config = configuration.getSglangKvEvents();
        this.metrics = metrics;
    }

    @PostConstruct
    void start() {
        if (config == null) {
            return;
        }
        context = new ZContext();
        context.setLinger(0);
        readers = Executors.newThreadPerTaskExecutor(Thread.ofVirtual().name("sglang-kv-events-", 0).factory());
        discovery = Executors
                .newSingleThreadScheduledExecutor(Thread.ofPlatform().daemon().name("sglang-kv-workers").factory());
        discovery.scheduleWithFixedDelay(this::updateWorkers, 0, config.getReconcileIntervalMs(),
                TimeUnit.MILLISECONDS);
    }

    private void updateWorkers() {
        try {
            Collection<WorkerStatus> statuses = new ArrayList<>(workers.getWorkerStatuses(RoleType.PREFILL, null));
            statuses.addAll(workers.getWorkerStatuses(RoleType.PDFUSION, null));
            Map<String, Integer> workersAtIp = new HashMap<>();
            for (WorkerStatus worker : statuses) {
                if (worker.isActiveGeneration()) {
                    workersAtIp.merge(worker.getIp(), 1, Integer::sum);
                }
            }
            Map<Long, WorkerStatus> wanted = new HashMap<>();
            for (WorkerStatus worker : statuses) {
                if (worker.isActiveGeneration() && worker.getMultiEngineNum() == 1
                        && workersAtIp.getOrDefault(worker.getIp(), 0) == 1) {
                    wanted.put(worker.getGenerationId(), worker);
                }
            }
            subscriptions.entrySet().removeIf(entry -> {
                if (wanted.containsKey(entry.getKey())) {
                    return false;
                }
                entry.getValue().reader().stop();
                return true;
            });
            wanted.forEach((generation, worker) -> subscriptions.computeIfAbsent(generation, key -> {
                SglangWorkerCache cache = new SglangWorkerCache(config.getMaxBlocksPerWorker());
                SglangKvEventSubscription reader = new SglangKvEventSubscription(context, config, worker, cache);
                readers.execute(reader);
                return new Subscription(cache, reader);
            }));
            long complete = 0;
            long partial = 0;
            for (Subscription subscription : subscriptions.values()) {
                switch (subscription.cache().predictionState()) {
                    case COMPLETE -> complete++;
                    case PARTIAL -> partial++;
                    case UNAVAILABLE -> { }
                }
            }
            metrics.reportSglangEventWorkers(statuses.size(), complete, partial);
        } catch (RuntimeException error) {
            log.warn("Could not update SGLang KV event subscriptions", error);
        }
    }

    public Map<Long, HostCacheMatch> findMatchingWorkers(CacheMatchQuery query) {
        if (config == null || query.roleType() == null || !query.roleType().supportsPrefill() || query.blockSize() <= 0
                || query.blockCacheKeys() == null) {
            return Map.of();
        }
        Map<Long, HostCacheMatch> matches = new HashMap<>();
        for (WorkerStatus worker : workers.getWorkerStatuses(query.roleType(), query.group())) {
            Subscription subscription = subscriptions.get(worker.getGenerationId());
            if (subscription != null && worker.isActiveGeneration()) {
                HostCacheMatch match = subscription.cache().findPrefix(query.blockCacheKeys(), query.blockSize());
                if (match != null) {
                    matches.put(worker.getGenerationId(), match);
                }
            }
        }
        return matches;
    }

    @PreDestroy
    void stop() {
        if (discovery != null) {
            discovery.close();
            subscriptions.values().forEach(subscription -> subscription.reader().stop());
            readers.close();
            context.close();
            subscriptions.clear();
        }
    }

    private record Subscription(SglangWorkerCache cache, SglangKvEventSubscription reader) {
    }
}
