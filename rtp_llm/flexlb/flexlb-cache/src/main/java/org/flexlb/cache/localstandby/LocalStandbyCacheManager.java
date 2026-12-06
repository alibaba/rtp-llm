package org.flexlb.cache.localstandby;

import lombok.extern.slf4j.Slf4j;
import org.apache.commons.lang3.StringUtils;
import org.flexlb.cache.metrics.CacheMetricsReporter;
import org.flexlb.config.cache.CacheMatchConfiguration;
import org.flexlb.config.cache.LocalStandbyConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.config.service.ServiceRoute;
import org.flexlb.worker.endpoint.WorkerStatusProvider;
import org.flexlb.worker.status.WorkerStatus;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import javax.annotation.PreDestroy;
import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Coordinates Local Standby cache matching, request-derived metadata updates and index sizing.
 *
 * <p>The underlying metadata is approximate and is not replicated between FlexLB master and
 * follower.
 */
@Component
@Slf4j
public class LocalStandbyCacheManager {
    private static final long CAPACITY_REFRESH_INTERVAL_MS = 60_000;
    private static final long CAPACITY_WARNING_INTERVAL_NANOS = TimeUnit.MINUTES.toNanos(1);

    private final boolean enabled;

    private final WorkerStatusProvider workerStatusProvider;
    private final CacheMetricsReporter cacheMetricsReporter;
    private final Collection<ServiceRoute> serviceRoutes;

    private final long configuredMaximumEntries;
    private final double capacityMultiplier;

    private final LocalStandbyCacheIndex cacheIndex;
    private final AtomicLong nextCapacityWarningNanos = new AtomicLong(Long.MIN_VALUE);

    public LocalStandbyCacheManager(
            CacheMatchConfiguration configuration,
            WorkerStatusProvider workerStatusProvider,
            CacheMetricsReporter cacheMetricsReporter) {
        LocalStandbyConfig config = configuration.getLocalStandbyConfig();
        this.enabled = configuration.isLocalStandbyEnabled();
        this.workerStatusProvider = workerStatusProvider;
        this.cacheMetricsReporter = cacheMetricsReporter;
        this.serviceRoutes = configuration.getServiceRoutes();
        this.configuredMaximumEntries =
                enabled ? config.getMaximumEntries() : LocalStandbyConfig.DEFAULT_MAXIMUM_ENTRIES;
        this.capacityMultiplier =
                enabled
                        ? config.getCapacityMultiplier()
                        : LocalStandbyConfig.DEFAULT_CAPACITY_MULTIPLIER;
        long ttlMs = enabled ? config.getTtlMs() : LocalStandbyConfig.DEFAULT_TTL_MS;
        long minimumTtlMs =
                enabled ? config.getMinimumTtlMs() : LocalStandbyConfig.DEFAULT_MINIMUM_TTL_MS;
        double ttlReductionStartRatio =
                enabled
                        ? config.getTtlReductionStartRatio()
                        : LocalStandbyConfig.DEFAULT_TTL_REDUCTION_START_RATIO;
        this.cacheIndex =
                new LocalStandbyCacheIndex(
                        ttlMs,
                        minimumTtlMs,
                        ttlReductionStartRatio,
                        configuredMaximumEntries,
                        enabled);
    }

    /**
     * Finds prefix matches keyed by logical worker identity in
     * {@code ip:port@engineIndex} format.
     */
    public Map<String, Integer> findMatchingEngines(
            List<Long> blockCacheKeys, RoleType roleType, String group) {
        if (!enabled || blockCacheKeys == null || blockCacheKeys.isEmpty()) {
            return Collections.emptyMap();
        }

        Collection<WorkerStatus> workerStatuses =
                workerStatusProvider.getWorkerStatuses(roleType, group);
        if (workerStatuses == null || workerStatuses.isEmpty()) {
            return Collections.emptyMap();
        }
        Map<String, Integer> prefixMatches =
                calculatePrefixMatchBlockCounts(blockCacheKeys, workerStatuses);
        applyCacheMatchRollback(prefixMatches, workerStatuses);
        return prefixMatches;
    }

    /**
     * Records predicted block ownership for a routed logical worker.
     *
     * @param workerIpPort logical worker identity in {@code ip:port@engineIndex} format; the
     *                     index identifies one independently routable engine behind the physical
     *                     frontend
     * @param blockCacheKeys routed request block hashes
     */
    public void addRoutedRequestBlocks(String workerIpPort, List<Long> blockCacheKeys) {
        int rejectedMappings = cacheIndex.addWorkerBlockMappings(workerIpPort, blockCacheKeys);
        if (rejectedMappings <= 0) {
            return;
        }

        cacheMetricsReporter.reportLocalStandbyCapacityRejected();
        long now = System.nanoTime();
        long nextWarning = nextCapacityWarningNanos.get();
        if (now >= nextWarning
                && nextCapacityWarningNanos.compareAndSet(
                        nextWarning, now + CAPACITY_WARNING_INTERVAL_NANOS)) {
            log.warn(
                    "Local Standby cache reached its capacity limit; rejected {} new "
                            + "mappings while existing mappings remain refreshable, "
                            + "currentMappings={}, maximumEntries={}",
                    rejectedMappings,
                    cacheIndex.mappingCount(),
                    cacheIndex.maximumEntryCount());
        }
    }

    public long mappingCount() {
        return cacheIndex.mappingCount();
    }

    public long maximumEntryCount() {
        return cacheIndex.maximumEntryCount();
    }

    @Scheduled(fixedRate = 20_000)
    public void reportMappingCount() {
        if (enabled) {
            cacheMetricsReporter.reportLocalStandbyMappingCount(cacheIndex.mappingCount());
        }
    }

    @PreDestroy
    public void shutdown() {
        cacheIndex.shutdown();
    }

    @Scheduled(fixedDelay = CAPACITY_REFRESH_INTERVAL_MS)
    void refreshCapacityLimits() {
        if (!enabled) {
            return;
        }

        try {
            long estimatedHbmBlockCapacity = estimateHbmBlockCapacity();
            if (estimatedHbmBlockCapacity <= 0) {
                return;
            }

            long newMaximumEntries = calculateMaximumEntries(estimatedHbmBlockCapacity);
            long previousMaximum = cacheIndex.maximumEntryCount();
            cacheIndex.updateMaximumEntries(newMaximumEntries);
            if (newMaximumEntries != previousMaximum) {
                log.info(
                        "Updated Local Standby cache capacity from {} to {} entries "
                                + "(estimatedHbmBlocks={}, multiplier={}, configuredMaximum={})",
                        previousMaximum,
                        newMaximumEntries,
                        estimatedHbmBlockCapacity,
                        capacityMultiplier,
                        configuredMaximumEntries);
            }
        } catch (RuntimeException e) {
            log.warn(
                    "Failed to update local standby cache capacity; keeping {} entries",
                    cacheIndex.maximumEntryCount(),
                    e);
        }
    }

    private Map<String, Integer> calculatePrefixMatchBlockCounts(
            List<Long> blockCacheKeys, Collection<WorkerStatus> workerStatuses) {
        // A worker remains a candidate until the first block it does not own or whose mapping has
        // expired.
        Set<String> candidateWorkers = new LinkedHashSet<>(workerStatuses.size());
        for (WorkerStatus workerStatus : workerStatuses) {
            if (workerStatus == null) {
                continue;
            }
            String workerIpPort = workerStatus.getLogicalIpPort();
            if (StringUtils.isNotBlank(workerIpPort)) {
                candidateWorkers.add(workerIpPort);
            }
        }
        if (candidateWorkers.isEmpty()) {
            return Collections.emptyMap();
        }

        Map<String, Integer> prefixMatches = new LinkedHashMap<>(candidateWorkers.size());
        long queryTimeNanos = System.nanoTime();
        // Check blocks in order because a miss interrupts the worker's contiguous prefix match.
        for (int blockIndex = 0; blockIndex < blockCacheKeys.size(); blockIndex++) {
            Long blockCacheKey = blockCacheKeys.get(blockIndex);
            Map<String, Long> blockOwners =
                    cacheIndex.getUnexpiredEnginesForBlock(blockCacheKey, queryTimeNanos);

            var candidateIterator = candidateWorkers.iterator();
            while (candidateIterator.hasNext()) {
                String candidateWorker = candidateIterator.next();
                if (blockOwners == null) {
                    // No worker owns the current block, so every remaining prefix ends here.
                    prefixMatches.put(candidateWorker, blockIndex);
                    candidateIterator.remove();
                    continue;
                }

                if (!blockOwners.containsKey(candidateWorker)) {
                    // The worker does not own the current block, so its prefix ends here.
                    prefixMatches.put(candidateWorker, blockIndex);
                    candidateIterator.remove();
                }
            }

            // Later blocks cannot restore an interrupted prefix.
            if (candidateWorkers.isEmpty()) {
                break;
            }
        }

        // Workers still present matched every requested block.
        for (String candidateWorker : candidateWorkers) {
            prefixMatches.put(candidateWorker, blockCacheKeys.size());
        }
        return prefixMatches;
    }

    private void applyCacheMatchRollback(
            Map<String, Integer> prefixMatches, Collection<WorkerStatus> workerStatuses) {
        for (WorkerStatus workerStatus : workerStatuses) {
            if (workerStatus == null || workerStatus.getCacheMatchRollbackBlocks() <= 0) {
                continue;
            }
            String workerIpPort = workerStatus.getLogicalIpPort();
            Integer matchedBlocks = prefixMatches.get(workerIpPort);
            if (matchedBlocks != null) {
                prefixMatches.put(
                        workerIpPort,
                        Math.max(matchedBlocks - workerStatus.getCacheMatchRollbackBlocks(), 0));
            }
        }
    }

    private long estimateHbmBlockCapacity() {
        long totalCapacity = 0;
        for (ServiceRoute serviceRoute : serviceRoutes) {
            for (RoleType roleType : serviceRoute.getAllRoleTypes()) {
                totalCapacity += addRoleCapacity(serviceRoute, roleType);
            }
        }
        return totalCapacity;
    }

    private long addRoleCapacity(ServiceRoute serviceRoute, RoleType roleType) {
        long roleCapacity = 0;
        for (var endpointWithGroup : serviceRoute.getAllEndpointsWithGroup(roleType)) {
            if (endpointWithGroup.getRight() == null) {
                continue;
            }
            String group = StringUtils.defaultString(endpointWithGroup.getLeft());
            Collection<WorkerStatus> workerStatuses =
                    workerStatusProvider.getWorkerStatuses(roleType, group);
            if (workerStatuses == null) {
                continue;
            }
            for (WorkerStatus workerStatus : workerStatuses) {
                long workerCapacity = calculateWorkerBlockCapacity(workerStatus);
                if (workerCapacity <= 0) {
                    continue;
                }
                roleCapacity += workerCapacity;
            }
        }
        return roleCapacity;
    }

    private long calculateWorkerBlockCapacity(WorkerStatus workerStatus) {
        if (workerStatus == null
                || !workerStatus.isAlive()
                || workerStatus.getCacheStatus() == null) {
            return 0;
        }

        var cacheStatus = workerStatus.getCacheStatus();
        if (cacheStatus.getTotalKvCache() <= 0 || cacheStatus.getBlockSize() <= 0) {
            return 0;
        }

        return divideRoundUp(cacheStatus.getTotalKvCache(), cacheStatus.getBlockSize());
    }

    private long divideRoundUp(long value, long divisor) {
        return value / divisor + (value % divisor == 0 ? 0 : 1);
    }

    private long calculateMaximumEntries(long estimatedHbmBlockCapacity) {
        // KVS can retain substantially more metadata than HBM. The multiplier adds that
        // headroom without claiming to model the engine's actual multi-tier eviction policy.
        double capacityWithHeadroom = estimatedHbmBlockCapacity * capacityMultiplier;
        return capacityWithHeadroom >= configuredMaximumEntries
                ? configuredMaximumEntries
                : (long) Math.ceil(capacityWithHeadroom);
    }
}
