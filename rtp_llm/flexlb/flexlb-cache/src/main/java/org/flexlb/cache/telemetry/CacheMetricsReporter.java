package org.flexlb.cache.telemetry;

import lombok.extern.slf4j.Slf4j;
import org.flexlb.cache.domain.CacheMatchSource;
import org.flexlb.dao.route.RoleType;
import org.flexlb.enums.FlexMetricType;
import org.flexlb.enums.FlexPriorityType;
import org.flexlb.metric.FlexMetricTags;
import org.flexlb.metric.FlexMonitor;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

import javax.annotation.PostConstruct;

import static org.flexlb.constant.MetricConstant.CACHE_AFFINITY_DECISION;
import static org.flexlb.constant.MetricConstant.CACHE_AFFINITY_OVER_CAP_MS;
import static org.flexlb.constant.MetricConstant.CACHE_DIFF_ADDED_BLOCKS_SIZE;
import static org.flexlb.constant.MetricConstant.CACHE_DIFF_REMOVED_BLOCKS_SIZE;
import static org.flexlb.constant.MetricConstant.CACHE_ENGINE_LOCAL_BYTES;
import static org.flexlb.constant.MetricConstant.CACHE_ENGINE_LOCAL_COUNT;
import static org.flexlb.constant.MetricConstant.CACHE_ENGINE_VIEWS_MAP_SIZE;
import static org.flexlb.constant.MetricConstant.CACHE_FIND_MATCHING_ENGINES_RT;
import static org.flexlb.constant.MetricConstant.CACHE_GLOBAL_BYTES;
import static org.flexlb.constant.MetricConstant.CACHE_GLOBAL_TOTAL_COUNT;
import static org.flexlb.constant.MetricConstant.CACHE_HIT_COUNT;
import static org.flexlb.constant.MetricConstant.CACHE_HIT_RATIO;
import static org.flexlb.constant.MetricConstant.CACHE_INPUT_TOKENS;
import static org.flexlb.constant.MetricConstant.CACHE_KVCM_PREDICTED_RATIO;
import static org.flexlb.constant.MetricConstant.CACHE_KVCM_PREDICTED_TOKENS;
import static org.flexlb.constant.MetricConstant.CACHE_KVCM_SELECTED_GLOBAL_MATCH_TOKENS;
import static org.flexlb.constant.MetricConstant.CACHE_KVCM_SELECTED_INPUT_TOKENS;
import static org.flexlb.constant.MetricConstant.CACHE_KVCM_SELECTED_LOCAL_MATCH_TOKENS;
import static org.flexlb.constant.MetricConstant.CACHE_LOCAL_STANDBY_BLOCK_SIZE;
import static org.flexlb.constant.MetricConstant.CACHE_LOCAL_STANDBY_CAPACITY_REJECTED_QPS;
import static org.flexlb.constant.MetricConstant.CACHE_LOCAL_STANDBY_MAPPING_COUNT;
import static org.flexlb.constant.MetricConstant.CACHE_LOCAL_STANDBY_PREDICTED_RATIO;
import static org.flexlb.constant.MetricConstant.CACHE_LOCAL_STANDBY_PREDICTED_TOKENS;
import static org.flexlb.constant.MetricConstant.CACHE_MATCH_ACTIVE_SOURCE;
import static org.flexlb.constant.MetricConstant.CACHE_MATCH_SOURCE_CHANGE_QPS;
import static org.flexlb.constant.MetricConstant.CACHE_MATCH_STANDBY_FALLBACK_QPS;
import static org.flexlb.constant.MetricConstant.CACHE_REQUEST_TOTAL;
import static org.flexlb.constant.MetricConstant.CACHE_ROUTING_CANDIDATE_MAX_HIT_TOKENS;
import static org.flexlb.constant.MetricConstant.CACHE_ROUTING_SELECTED_MATCH_HIT_TOKENS;
import static org.flexlb.constant.MetricConstant.CACHE_SGLANG_EVENT_WORKERS;
import static org.flexlb.constant.MetricConstant.CACHE_THEORY_EVICT_AGE_MS_SUM;
import static org.flexlb.constant.MetricConstant.CACHE_THEORY_EVICT_COUNT;
import static org.flexlb.constant.MetricConstant.CACHE_THEORY_HIT_COUNT;
import static org.flexlb.constant.MetricConstant.CACHE_THEORY_HIT_RATIO;
import static org.flexlb.constant.MetricConstant.CACHE_THEORY_POOL_CAPACITY_KEYS;
import static org.flexlb.constant.MetricConstant.CACHE_THEORY_POOL_USED_KEYS;
import static org.flexlb.constant.MetricConstant.CACHE_THEORY_TOTAL_COUNT;
import static org.flexlb.constant.MetricConstant.CACHE_UPDATE_ENGINE_BLOCK_CACHE_RT;

/**
 * Cache metrics reporter
 * Manages registration and reporting of all cache-related monitoring metrics
 *
 * <p>Memory estimation based on the following JVM assumptions:</p>
 * <ul>
 *   <li>64-bit JVM</li>
 *   <li>Compressed Oops enabled (CompressedOops=true)</li>
 *   <li>8-byte memory alignment</li>
 *   <li>Object header structure: Mark Word(8 bytes) + Class Pointer(4 bytes) = 12 bytes</li>
 * </ul>
 *
 * <p>Key object memory footprint:</p>
 * <ul>
 *   <li>Long wrapper object: 24 bytes (object header 12 + long value 8 + padding 4)</li>
 *   <li>String object (15 chars): 72 bytes (String object 24 + char[] array 48)</li>
 *   <li>ConcurrentHashMap.Node: 32 bytes (object header 12 + 4 fields 16 + padding 4)</li>
 * </ul>
 *
 * @author FlexLB
 */
@Slf4j
@Component
public class CacheMetricsReporter {

    /**
     * Bytes occupied by Long type (header 12 + data 8 + padding 4)
     */
    private static final long LONG_OBJECT_BYTES = 24;

    @Autowired
    private FlexMonitor monitor;

    @PostConstruct
    public void init() {
        registerCacheMetrics();
        log.info("CacheMetricsReporter initialized and metrics registered");
    }

    /**
     * Register all cache-related monitoring metrics
     */
    private void registerCacheMetrics() {
        // Engine local cache metrics
        monitor.register(CACHE_ENGINE_LOCAL_COUNT, FlexMetricType.GAUGE);
        monitor.register(CACHE_ENGINE_LOCAL_BYTES, FlexMetricType.GAUGE);

        // Global cache metrics
        monitor.register(CACHE_GLOBAL_TOTAL_COUNT, FlexMetricType.GAUGE);
        monitor.register(CACHE_GLOBAL_BYTES, FlexMetricType.GAUGE);

        // Cache hit rate metrics
        monitor.register(CACHE_HIT_COUNT, FlexMetricType.COUNTER);
        monitor.register(CACHE_HIT_RATIO, FlexMetricType.GAUGE);
        monitor.register(CACHE_KVCM_PREDICTED_TOKENS, FlexMetricType.GAUGE, FlexPriorityType.NORMAL);
        monitor.register(CACHE_KVCM_PREDICTED_RATIO, FlexMetricType.GAUGE, FlexPriorityType.NORMAL);
        monitor.register(CACHE_LOCAL_STANDBY_BLOCK_SIZE, FlexMetricType.GAUGE);
        monitor.register(CACHE_LOCAL_STANDBY_PREDICTED_TOKENS, FlexMetricType.GAUGE, FlexPriorityType.NORMAL);
        monitor.register(CACHE_LOCAL_STANDBY_PREDICTED_RATIO, FlexMetricType.GAUGE, FlexPriorityType.NORMAL);
        monitor.register(CACHE_INPUT_TOKENS, FlexMetricType.COUNTER);
        monitor.register(CACHE_KVCM_SELECTED_LOCAL_MATCH_TOKENS, FlexMetricType.COUNTER);
        monitor.register(CACHE_KVCM_SELECTED_GLOBAL_MATCH_TOKENS, FlexMetricType.COUNTER);
        monitor.register(CACHE_KVCM_SELECTED_INPUT_TOKENS, FlexMetricType.COUNTER);
        monitor.register(CACHE_THEORY_HIT_COUNT, FlexMetricType.COUNTER);
        monitor.register(CACHE_THEORY_TOTAL_COUNT, FlexMetricType.COUNTER);
        monitor.register(CACHE_THEORY_HIT_RATIO, FlexMetricType.GAUGE);
        monitor.register(CACHE_THEORY_POOL_USED_KEYS, FlexMetricType.GAUGE);
        monitor.register(CACHE_THEORY_POOL_CAPACITY_KEYS, FlexMetricType.GAUGE);
        monitor.register(CACHE_THEORY_EVICT_COUNT, FlexMetricType.COUNTER);
        monitor.register(CACHE_THEORY_EVICT_AGE_MS_SUM, FlexMetricType.COUNTER);
        monitor.register(CACHE_ROUTING_SELECTED_MATCH_HIT_TOKENS, FlexMetricType.QPS);
        monitor.register(CACHE_ROUTING_CANDIDATE_MAX_HIT_TOKENS, FlexMetricType.QPS);
        monitor.register(CACHE_AFFINITY_DECISION, FlexMetricType.QPS);
        monitor.register(CACHE_AFFINITY_OVER_CAP_MS, FlexMetricType.TIMER);
        monitor.register(CACHE_REQUEST_TOTAL, FlexMetricType.QPS);
        monitor.register(CACHE_LOCAL_STANDBY_CAPACITY_REJECTED_QPS, FlexMetricType.QPS, FlexPriorityType.NORMAL);
        monitor.register(CACHE_LOCAL_STANDBY_MAPPING_COUNT, FlexMetricType.GAUGE);
        monitor.register(CACHE_SGLANG_EVENT_WORKERS, FlexMetricType.GAUGE);
        monitor.register(CACHE_MATCH_ACTIVE_SOURCE, FlexMetricType.GAUGE, FlexPriorityType.NORMAL);
        monitor.register(CACHE_MATCH_SOURCE_CHANGE_QPS, FlexMetricType.QPS, FlexPriorityType.NORMAL);
        monitor.register(CACHE_MATCH_STANDBY_FALLBACK_QPS, FlexMetricType.QPS, FlexPriorityType.NORMAL);

        // Cache service response time metrics
        monitor.register(CACHE_FIND_MATCHING_ENGINES_RT, FlexMetricType.GAUGE);
        monitor.register(CACHE_UPDATE_ENGINE_BLOCK_CACHE_RT, FlexMetricType.GAUGE);

        // Cache diff related metrics
        monitor.register(CACHE_DIFF_ADDED_BLOCKS_SIZE, FlexMetricType.GAUGE);
        monitor.register(CACHE_DIFF_REMOVED_BLOCKS_SIZE, FlexMetricType.GAUGE);

        // Engine view map size metrics
        monitor.register(CACHE_ENGINE_VIEWS_MAP_SIZE, FlexMetricType.GAUGE);
    }

    /**
     * Report local cache metrics for a single engine
     *
     * @param ipIndex    metrics identity in {@code ip:port@engineIndex} format
     * @param role       Engine role
     * @param cacheCount Cache count
     */
    public void reportEngineLocalMetrics(String ipIndex, String role, int cacheCount) {
        if (ipIndex == null) {
            return;
        }

        // Calculate cache count and bytes
        long cacheBytes = calculateEngineCacheBytes(cacheCount);

        FlexMetricTags tags = FlexMetricTags.of("engineIp", ipIndex, "role", role);

        monitor.report(CACHE_ENGINE_LOCAL_COUNT, tags, cacheCount);
        monitor.report(CACHE_ENGINE_LOCAL_BYTES, tags, cacheBytes);
    }

    /**
     * Report global cache metrics
     *
     * @param totalBlocks   Total global cache block count
     * @param totalMappings Total global cache mapping count
     */
    public void reportGlobalCacheMetrics(long totalBlocks, long totalMappings) {

        // Use statistics-based estimation
        long totalBytes = calculateGlobalCacheBytes(totalBlocks, totalMappings);

        monitor.report(CACHE_GLOBAL_TOTAL_COUNT, totalBlocks);
        monitor.report(CACHE_GLOBAL_BYTES, totalBytes);
    }

    /**
     * Report cache hit rate metrics
     *
     * @param roleType    Role type
     * @param ipIndex     logical engine address in {@code ip:port@engineIndex} format
     * @param hitTokens   Number of hit tokens
     * @param inputTokens Number of input tokens
     * @param hitRatio    Hit fraction for this request
     */
    public void reportCacheHitMetrics(RoleType roleType, String ipIndex, long hitTokens, long inputTokens, double hitRatio) {
        if (roleType == null) {
            return;
        }
        FlexMetricTags baseTags = FlexMetricTags.of("role", roleType.name(), "engineIp", ipIndex);

        // Report hit token count and hit percentage
        monitor.report(CACHE_HIT_RATIO, baseTags, hitRatio);
        if (inputTokens > 0L) {
            monitor.report(CACHE_HIT_COUNT, baseTags, hitTokens);
            monitor.report(CACHE_INPUT_TOKENS, baseTags, inputTokens);
        }
        monitor.report(CACHE_REQUEST_TOTAL, baseTags, 1.0);
    }

    public void reportKvcmPrediction(RoleType roleType, String ipIndex, long hitTokens, long inputTokens) {
        if (roleType == null) {
            return;
        }
        FlexMetricTags tags = FlexMetricTags.of("role", roleType.name(), "engineIp", ipIndex);
        monitor.report(CACHE_KVCM_PREDICTED_TOKENS, tags, hitTokens);
        if (inputTokens > 0) {
            monitor.report(CACHE_KVCM_PREDICTED_RATIO, tags, hitTokens / (double) inputTokens);
        }
    }

    public void reportLocalStandbyPrediction(RoleType roleType, String ipIndex, long hitTokens, long inputTokens) {
        if (roleType == null) {
            return;
        }
        FlexMetricTags tags = FlexMetricTags.of("role", roleType.name(), "engineIp", ipIndex);
        monitor.report(CACHE_LOCAL_STANDBY_PREDICTED_TOKENS, tags, hitTokens);
        if (inputTokens > 0) {
            monitor.report(CACHE_LOCAL_STANDBY_PREDICTED_RATIO, tags, hitTokens / (double) inputTokens);
        }
    }

    /**
     * Count the selected worker's KVCM local and global matches against its input tokens.
     *
     * @param roleType          selected role
     * @param ipIndex           logical engine address
     * @param localMatchTokens  tokens matched in the selected worker's local cache
     * @param globalMatchTokens tokens matched across local and remote caches
     * @param inputTokens       request input tokens
     */
    public void reportKvcmSelectedMatch(RoleType roleType,
                                        String ipIndex,
                                        long localMatchTokens,
                                        long globalMatchTokens,
                                        long inputTokens) {
        if (roleType == null) {
            return;
        }
        FlexMetricTags tags = FlexMetricTags.of("role", roleType.name(), "engineIp", ipIndex);
        if (inputTokens > 0L) {
            monitor.report(CACHE_KVCM_SELECTED_LOCAL_MATCH_TOKENS, tags, localMatchTokens);
            monitor.report(CACHE_KVCM_SELECTED_GLOBAL_MATCH_TOKENS, tags, globalMatchTokens);
            monitor.report(CACHE_KVCM_SELECTED_INPUT_TOKENS, tags, inputTokens);
        }
    }

    public void reportLocalStandbyBlockSize(RoleType roleType, long blockSize) {
        if (roleType == null) {
            return;
        }
        monitor.report(CACHE_LOCAL_STANDBY_BLOCK_SIZE, FlexMetricTags.of("role", roleType.name()), blockSize);
    }

    public void reportLocalStandbyCapacityRejected() {
        monitor.report(CACHE_LOCAL_STANDBY_CAPACITY_REJECTED_QPS, 1.0);
    }

    public void reportLocalStandbyMappingCount(long mappingCount) {
        monitor.report(CACHE_LOCAL_STANDBY_MAPPING_COUNT, mappingCount);
    }

    public void reportSglangEventWorkers(long registered, long complete, long partial) {
        monitor.report(CACHE_SGLANG_EVENT_WORKERS, FlexMetricTags.of("state", "registered"), registered);
        monitor.report(CACHE_SGLANG_EVENT_WORKERS, FlexMetricTags.of("state", "ready"), complete + partial);
        monitor.report(CACHE_SGLANG_EVENT_WORKERS, FlexMetricTags.of("state", "complete"), complete);
        monitor.report(CACHE_SGLANG_EVENT_WORKERS, FlexMetricTags.of("state", "partial"), partial);
    }

    public void reportActiveCacheMatchSource(CacheMatchSource source) {
        for (CacheMatchSource candidate : CacheMatchSource.values()) {
            monitor.report(
                    CACHE_MATCH_ACTIVE_SOURCE,
                    FlexMetricTags.of("source", candidate.name()),
                    candidate == source ? 1.0 : 0.0);
        }
    }

    public void reportCacheMatchSourceChange(CacheMatchSource previousSource,
                                             CacheMatchSource currentSource) {
        reportActiveCacheMatchSource(currentSource);
        monitor.report(
                CACHE_MATCH_SOURCE_CHANGE_QPS,
                FlexMetricTags.of(
                        "from", previousSource.name(),
                        "to", currentSource.name()),
                1.0);
    }

    public void reportStandbyFallback(String reason) {
        monitor.report(
                CACHE_MATCH_STANDBY_FALLBACK_QPS,
                FlexMetricTags.of("reason", reason),
                1.0);
    }

    /**
     * Report request-level routing cache-match token metrics for the selected worker pool.
     */
    public void reportRoutingSelectedCacheMatchMetrics(RoleType roleType, long hitTokens) {
        if (roleType == null) {
            return;
        }
        monitor.report(CACHE_ROUTING_SELECTED_MATCH_HIT_TOKENS,
                FlexMetricTags.of("role", roleType.name()), hitTokens);
    }

    /**
     * Report the request-level maximum cache match across available candidates.
     *
     */
    public void reportRoutingCandidateMaxCacheMatchMetrics(RoleType roleType,
                                                           long hitTokens) {
        if (roleType == null) {
            return;
        }

        FlexMetricTags tags = FlexMetricTags.of(
                "role", roleType.name()
        );
        monitor.report(CACHE_ROUTING_CANDIDATE_MAX_HIT_TOKENS, tags, hitTokens);
    }

    /** Report the outcome of a cache-affinity routing decision. */
    public void reportCacheAffinityDecision(RoleType roleType,
                                            String engineIp,
                                            String decision) {
        if (roleType == null || engineIp == null || decision == null) {
            return;
        }
        FlexMetricTags tags = FlexMetricTags.of(
                "role", roleType.name(),
                "engineIp", engineIp,
                "decision", decision);
        monitor.report(CACHE_AFFINITY_DECISION, tags, 1.0);
    }

    /**
     * Report how far the fastest qualifying higher-hit candidate exceeded the TTFT cutoff.
     */
    public void reportCacheAffinityOverCap(RoleType roleType, String engineIp, long overCapMs) {
        FlexMetricTags tags = FlexMetricTags.of(
                "role", roleType.name(),
                "engineIp", engineIp);
        monitor.report(CACHE_AFFINITY_OVER_CAP_MS, tags, overCapMs);
    }

    /**
     * Report theory cache-hit tokens for one request.
     */
    public void reportTheoryCacheHitMetrics(long hitTokens, long inputTokens) {
        if (inputTokens <= 0L) {
            return;
        }
        FlexMetricTags tags = FlexMetricTags.of();
        monitor.report(CACHE_THEORY_HIT_COUNT, tags, hitTokens);
        monitor.report(CACHE_THEORY_TOTAL_COUNT, tags, inputTokens);
        monitor.report(CACHE_THEORY_HIT_RATIO, tags, (double) hitTokens / inputTokens);
    }

    /**
     * Report current occupancy and capacity (unique keys) of the theory key pool.
     */
    public void reportTheoryPoolMetrics(long usedKeys, long capacityKeys) {
        FlexMetricTags tags = FlexMetricTags.of();
        monitor.report(CACHE_THEORY_POOL_USED_KEYS, tags, usedKeys);
        monitor.report(CACHE_THEORY_POOL_CAPACITY_KEYS, tags, capacityKeys);
    }

    /**
     * Report evictions of the theory key pool: count and summed age (ms).
     */
    public void reportTheoryCacheEvictionMetrics(long evictions, long ageSumMs) {
        if (evictions <= 0L) {
            return;
        }
        FlexMetricTags tags = FlexMetricTags.of();
        monitor.report(CACHE_THEORY_EVICT_COUNT, tags, evictions);
        monitor.report(CACHE_THEORY_EVICT_AGE_MS_SUM, tags, ageSumMs);
    }

    /**
     * Align memory to 8-byte boundary (64-bit JVM standard alignment)
     *
     * @param size Original size
     * @return Aligned size
     */
    private static long alignTo8Bytes(long size) {
        return (size + 7) & ~7L;
    }

    /**
     * Calculate String object memory footprint (based on character count)
     * Total overhead of String object + char array
     *
     * @return Memory footprint in bytes of String object
     */
    private static long getStringObjectSize() {
        // String object: object header(12) + fields(8) + padding(4) = 24 bytes
        long stringObjectSize = 24L;

        // char[] array: array header(16) + data(charCount*2) + alignment
        long charArraySize = alignTo8Bytes(16L + 15 * 2L);

        return stringObjectSize + charArraySize;
    }

    /**
     * Calculate memory footprint of engine cache
     * Precise estimation: KeySetView<Long, Boolean>
     * Based on 64-bit JVM + Compressed Oops memory model
     *
     * @param cacheCount Cache count
     * @return Estimated bytes
     */
    public long calculateEngineCacheBytes(int cacheCount) {
        if (cacheCount <= 0) {
            return 0L;
        }

        // ConcurrentHashMap base structure overhead (object header 12 + fields 44 = 56 bytes aligned)
        long baseStructureSize = 56L;

        // KeySetView instance overhead (object header 12 + reference field 8 + padding 4 = 24 bytes)
        long keySetViewOverhead = 24L;

        // table array overhead (capacity calculated based on 75% load factor)
        int initialCapacity = Math.max(16, (cacheCount * 4 + 3) / 3);
        long tableArraySize = alignTo8Bytes(16L + initialCapacity * 4L); // Reference is 4 bytes with compressed oops

        // Each ConcurrentHashMap.Node overhead (object header 12 + 4 fields 16 + padding 4 = 32 bytes)
        long nodeSize = 32L;

        // Boolean.TRUE not counted

        return baseStructureSize + keySetViewOverhead + tableArraySize +
                cacheCount * (nodeSize + LONG_OBJECT_BYTES);
    }

    /**
     * Calculate memory footprint of global cache
     * Precise estimation: ConcurrentHashMap<Long, Set<String>>
     * Based on 64-bit JVM + Compressed Oops complete memory model
     *
     * @param totalBlocks   Total cache block count
     * @param totalMappings Total mapping count
     * @return Estimated bytes
     */
    public long calculateGlobalCacheBytes(long totalBlocks, long totalMappings) {
        if (totalBlocks <= 0) {
            return 0L;
        }

        // ConcurrentHashMap base structure overhead (object header 12 + fields 44 = 56 bytes aligned)
        long chmBaseSize = 56L;

        // table array overhead (capacity calculated using a 75% load factor and 4-byte compressed references)
        int initialCapacity = Math.max(16, (int) Math.ceil(totalBlocks / 0.75));
        long tableArraySize = alignTo8Bytes(16L + initialCapacity * 4L);

        // Each ConcurrentHashMap.Node overhead (object header 12 + 4 fields 16 + padding 4 = 32 bytes)
        long nodeSize = 32L;

        // Each Set<String> overhead (ConcurrentHashMap.KeySetView)
        long setWrapperSize = 24L; // Set wrapper object overhead
        long setStructureSize = 40L; // Internal ConcurrentHashMap structure overhead

        // Each String value overhead (engine IP:Port)
        // Assume average IP:Port length is 15 characters (e.g., "192.168.1.1:8080")
        long stringSize = getStringObjectSize();

        // Total bytes = base structure + array + all nodes + all keys + all value sets + all strings
        return chmBaseSize + tableArraySize +
                totalBlocks * (nodeSize + LONG_OBJECT_BYTES) +
                totalBlocks * (setWrapperSize + setStructureSize) +
                totalMappings * stringSize;
    }

    /**
     * Report cache-match lookup time in microseconds.
     *
     * @param roleType  Role type
     * @param startTime Start time in microseconds
     * @param success   Whether successful
     */
    public void reportFindMatchingEnginesRT(RoleType roleType, long startTime, String success) {
        FlexMetricTags tags = FlexMetricTags.of("role", roleType.name(), "success", success);

        monitor.report(CACHE_FIND_MATCHING_ENGINES_RT, tags, ((double) System.nanoTime() / 1000) - startTime);
    }

    /**
     * Report local cache metadata update time in microseconds.
     *
     * @param ipIndex   metrics identity in {@code ip:port@engineIndex} format
     * @param role      Engine role
     * @param startTime Start time in microseconds
     * @param success   Whether successful
     */
    public void reportUpdateEngineBlockCacheRT(
            String ipIndex, String role, long startTime, String success) {
        FlexMetricTags tags = FlexMetricTags.of("engineIp", ipIndex, "role", role, "success", success);

        monitor.report(CACHE_UPDATE_ENGINE_BLOCK_CACHE_RT, tags, ((double) System.nanoTime() / 1000) - startTime);
    }

    /**
     * Report cache diff calculation metrics
     *
     * @param ipIndex           metrics identity in {@code ip:port@engineIndex} format
     * @param role              Role
     * @param addedBlocksSize   Number of added blocks
     * @param removedBlocksSize Number of removed blocks
     */
    public void reportCacheDiffMetrics(
            String ipIndex, String role, int addedBlocksSize, int removedBlocksSize) {
        if (ipIndex == null) {
            return;
        }

        FlexMetricTags tags = FlexMetricTags.of(
                "engineIp", ipIndex,
                "role", role != null ? role : "unknown");

        reportCacheDiffMetrics(tags, addedBlocksSize, removedBlocksSize);
    }

    private void reportCacheDiffMetrics(FlexMetricTags tags, int addedBlocksSize, int removedBlocksSize) {

        monitor.report(CACHE_DIFF_ADDED_BLOCKS_SIZE, tags, addedBlocksSize);
        monitor.report(CACHE_DIFF_REMOVED_BLOCKS_SIZE, tags, removedBlocksSize);
    }

    /**
     * Report engine view map size
     *
     * @param mapSize Engine view map size (number of current engines)
     */
    public void reportEngineViewsMapSize(int mapSize) {
        monitor.report(CACHE_ENGINE_VIEWS_MAP_SIZE, mapSize);
    }
}
