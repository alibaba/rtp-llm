package org.flexlb.service;

import org.flexlb.cache.core.RecentCacheKeyWindow;
import org.flexlb.cache.core.ShardedRecentCacheKeyWindow;
import org.flexlb.cache.monitor.CacheHitTheoryStats;
import org.flexlb.cache.monitor.CacheMetricsReporter;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.LocalGlobalCacheMatchingConfig;
import org.flexlb.consistency.MasterElectService;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.util.Logger;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import javax.annotation.PostConstruct;
import javax.annotation.PreDestroy;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.List;
import java.util.Locale;

@Component
public class RecentCacheKeyTraceReporter {

    private static final String DEFAULT_MASTER_THEORY_LOG_PATH = "/home/admin/ai-whale/logs/master_theory_hit.log";
    private static final Object THEORY_LOG_LOCK = new Object();
    private static final DateTimeFormatter THEORY_LOG_TIME_FORMATTER =
            DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ss.SSSXXX").withZone(ZoneId.systemDefault());

    @Autowired(required = false)
    private ShardedRecentCacheKeyWindow shardedRecentCacheKeyWindow;

    @Autowired(required = false)
    private CacheMetricsReporter cacheMetricsReporter;

    @Autowired(required = false)
    private ConfigService configService;

    @Autowired(required = false)
    private MasterElectService masterElectService;

    private final CacheHitTheoryStats theoryStats = new CacheHitTheoryStats();

    private static volatile BufferedWriter theoryLogWriter;
    private static volatile boolean theoryLogOpenFailed;
    private static volatile boolean theoryLogFlushFailed;
    private static volatile String theoryLogPath = DEFAULT_MASTER_THEORY_LOG_PATH;

    private static final long FNV_OFFSET_BASIS = 0xcbf29ce484222325L;
    private static final long FNV_PRIME = 0x100000001b3L;

    public void report(BalanceContext balanceContext) {
        if (balanceContext == null) {
            return;
        }
        FlexlbConfig config = balanceContext.getConfig();
        boolean observe = config == null || config.getObservability().getCacheHit()
                .getRecentKeyWindow().isWriteEnabled();
        boolean retainForRouting = config != null
                && config.getCacheMatching() instanceof LocalGlobalCacheMatchingConfig local
                && local.isRemoteKvsEnabled();
        if (!observe && !retainForRouting) {
            if (shardedRecentCacheKeyWindow != null) {
                shardedRecentCacheKeyWindow.reset();
            }
            return;
        }

        Request request = balanceContext.getRequest();
        if (request == null || shardedRecentCacheKeyWindow == null) {
            return;
        }

        List<Long> cacheKeys = request.getBlockCacheKeys();
        boolean clusterOwner = masterElectService != null
                && masterElectService.isNeedConsistency() && masterElectService.isMaster();
        long epoch = clusterOwner ? masterElectService.getLeadershipEpoch() : 0L;
        RecentCacheKeyWindow.Snapshot snapshot = clusterOwner
                ? shardedRecentCacheKeyWindow.recordForLeader(epoch, cacheKeys)
                : shardedRecentCacheKeyWindow.record(balanceContext.getRequestId(), cacheKeys);
        if (!observe) {
            return;
        }
        long inputTokens = Math.max(0L, request.getSeqLen());
        long hitTokens = theoryHitTokens(
                snapshot.getRequestHitOccurrences(),
                inputTokens,
                request.getCacheKeyBlockSize());
        CacheHitTheoryStats.Snapshot theorySnapshot = theoryStats.record(
                hitTokens,
                inputTokens);
        logTraceIfEnabled(balanceContext, request, snapshot, hitTokens, inputTokens, config);
        logTheoryIfEnabled(balanceContext, request, theorySnapshot, config);

        if (cacheMetricsReporter == null || (config != null
                && !config.getObservability().getCacheHit().isMetricsEnabled())) {
            return;
        }

        cacheMetricsReporter.reportRecentCacheKeyHitMetrics(snapshot.getTimeWindowMs(),
                hitTokens,
                inputTokens);
        cacheMetricsReporter.reportTheoryCacheHitMetrics(theorySnapshot);
        if (clusterOwner && masterElectService.isMaster() && masterElectService.getLeadershipEpoch() == epoch) {
            cacheMetricsReporter.reportClusterRecentCacheKeyHitMetrics(snapshot, hitTokens, inputTokens);
        }
    }

    private static long theoryHitTokens(long hitKeyCount, long inputTokens, long cacheKeyBlockSize) {
        if (hitKeyCount <= 0L || inputTokens <= 0L || cacheKeyBlockSize <= 0L) {
            return 0L;
        }
        long hitTokens = hitKeyCount * cacheKeyBlockSize;
        if (hitTokens < 0L) {
            return inputTokens;
        }
        return Math.min(inputTokens, hitTokens);
    }

    @PostConstruct
    public void initializeTheoryLog() {
        FlexlbConfig config = configService == null ? null : configService.loadBalanceConfig();
        if (!theoryLogEnabled(config)) {
            return;
        }
        theoryLogPath = config.getObservability().getCacheHit().getTheoryLog().getPath();
        synchronized (THEORY_LOG_LOCK) {
            getTheoryLogWriterLocked();
        }
    }

    private void logTraceIfEnabled(BalanceContext balanceContext,
                                   Request request,
                                   RecentCacheKeyWindow.Snapshot snapshot,
                                   long hitTokens,
                                   long inputTokens,
                                   FlexlbConfig config) {
        if (config == null || !config.getObservability().getCacheHit()
                .isRequestTraceLogEnabled()) {
            return;
        }
        List<Long> cacheKeys = request.getBlockCacheKeys();
        Logger.info("Master cache-key trace: masterRequestId={}, requestId={}, "
                        + "seqLen={}, requestTimeMs={}, requestCacheKeys={}, hitCacheKeys={}, hitRatio={}, "
                        + "hitTokens={}, inputTokens={}, tokenHitRatio={}, cacheKeyDigest={}, selectedServers={}, cacheKeys={}",
                balanceContext.getRequestId(),
                request.getRequestId(),
                request.getSeqLen(),
                request.getRequestTimeMs(),
                snapshot.getRequestOccurrences(),
                snapshot.getRequestHitOccurrences(),
                hitRatio(snapshot.getRequestHitOccurrences(), snapshot.getRequestOccurrences()),
                hitTokens,
                inputTokens,
                hitRatio(hitTokens, inputTokens),
                cacheKeyDigest(cacheKeys),
                formatServerStatusList(balanceContext.getResponse()),
                formatCacheKeys(cacheKeys));
    }

    private static double hitRatio(long hitCount, long totalCount) {
        if (totalCount <= 0L) {
            return 0.0D;
        }
        return (double) hitCount / totalCount;
    }

    private void logTheoryIfEnabled(BalanceContext balanceContext,
                                    Request request,
                                    CacheHitTheoryStats.Snapshot snapshot,
                                    FlexlbConfig config) {
        if (!theoryLogEnabled(config)) {
            return;
        }
        if (snapshot == null || snapshot.getRequestTotalCount() <= 0L) {
            return;
        }
        writeTheoryLogLine(formatTheoryLogLine(balanceContext, request, snapshot));
    }

    private static String formatTheoryLogLine(BalanceContext balanceContext,
                                              Request request,
                                              CacheHitTheoryStats.Snapshot snapshot) {
        return String.format(Locale.ROOT,
                "time=%s ts_ms=%d source=master master_request_id=%s request_id=%d seq_len=%d "
                        + "cache_key_block_size=%d request_hit_tokens=%d request_input_tokens=%d request_ratio=%.6f "
                        + "all_hit_tokens=%d all_input_tokens=%d all_ratio=%.6f",
                formatTimestamp(snapshot.getNowMs()),
                snapshot.getNowMs(),
                balanceContext == null ? "" : String.valueOf(balanceContext.getRequestId()),
                request == null ? 0L : request.getRequestId(),
                request == null ? 0L : request.getSeqLen(),
                request == null ? 0L : request.getCacheKeyBlockSize(),
                snapshot.getRequestHitCount(),
                snapshot.getRequestTotalCount(),
                snapshot.getRequestHitRatio(),
                snapshot.getAllHitCount(),
                snapshot.getAllTotalCount(),
                snapshot.getAllHitRatio());
    }

    private static String formatTimestamp(long timestampMs) {
        return THEORY_LOG_TIME_FORMATTER.format(Instant.ofEpochMilli(timestampMs));
    }

    private static void writeTheoryLogLine(String line) {
        if (theoryLogOpenFailed) {
            return;
        }
        synchronized (THEORY_LOG_LOCK) {
            BufferedWriter writer = getTheoryLogWriterLocked();
            if (writer == null) {
                return;
            }
            try {
                writer.write(line);
                writer.newLine();
            } catch (IOException e) {
                Logger.warn("Failed to write master theory hit log: {}", e.getMessage());
            }
        }
    }

    private static BufferedWriter getTheoryLogWriterLocked() {
        if (theoryLogWriter != null || theoryLogOpenFailed) {
            return theoryLogWriter;
        }
        Path logPath = Path.of(theoryLogPath);
        try {
            Path parent = logPath.getParent();
            if (parent != null) {
                Files.createDirectories(parent);
            }
            theoryLogWriter = Files.newBufferedWriter(logPath,
                    StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE,
                    StandardOpenOption.APPEND);
            Logger.info("Master theory hit log path: {}", logPath);
        } catch (IOException e) {
            theoryLogOpenFailed = true;
            Logger.warn("Failed to open master theory hit log path {}: {}", logPath, e.getMessage());
        }
        return theoryLogWriter;
    }

    private static boolean theoryLogEnabled(FlexlbConfig config) {
        return config != null
                && config.getObservability().getCacheHit().getTheoryLog() != null;
    }

    @Scheduled(fixedDelay = 1000L)
    public void flushTheoryLog() {
        if (theoryLogWriter == null) {
            return;
        }
        synchronized (THEORY_LOG_LOCK) {
            BufferedWriter writer = theoryLogWriter;
            if (writer == null) {
                return;
            }
            try {
                writer.flush();
                if (theoryLogFlushFailed) {
                    theoryLogFlushFailed = false;
                    Logger.info("Master theory hit log flush recovered");
                }
            } catch (IOException e) {
                if (!theoryLogFlushFailed) {
                    theoryLogFlushFailed = true;
                    Logger.warn("Failed to flush master theory hit log: {}", e.getMessage());
                }
            }
        }
    }

    @PreDestroy
    public void closeTheoryLog() {
        synchronized (THEORY_LOG_LOCK) {
            if (theoryLogWriter == null) {
                return;
            }
            try {
                theoryLogWriter.close();
            } catch (IOException e) {
                Logger.warn("Failed to close master theory hit log: {}", e.getMessage());
            } finally {
                theoryLogWriter = null;
            }
        }
    }

    private static String cacheKeyDigest(List<Long> cacheKeys) {
        long digest = FNV_OFFSET_BASIS;
        if (cacheKeys == null || cacheKeys.isEmpty()) {
            return Long.toUnsignedString(digest);
        }
        for (Long cacheKey : cacheKeys) {
            if (cacheKey == null) {
                continue;
            }
            long value = cacheKey;
            digest ^= value;
            digest *= FNV_PRIME;
            digest ^= value >>> 32;
            digest *= FNV_PRIME;
        }
        return Long.toUnsignedString(digest);
    }

    private static String formatCacheKeys(List<Long> cacheKeys) {
        return cacheKeys == null ? "[]" : cacheKeys.toString();
    }

    private static String formatServerStatusList(Response response) {
        if (response == null || response.getServerStatus() == null || response.getServerStatus().isEmpty()) {
            return "[]";
        }
        StringBuilder builder = new StringBuilder("[");
        List<ServerStatus> serverStatusList = response.getServerStatus();
        for (int i = 0; i < serverStatusList.size(); i++) {
            if (i > 0) {
                builder.append(", ");
            }
            ServerStatus status = serverStatusList.get(i);
            if (status == null) {
                builder.append("null");
                continue;
            }
            builder.append(status.getRole())
                    .append("@")
                    .append(status.getServerIp())
                    .append(":")
                    .append(status.getGrpcPort())
                    .append("/http:")
                    .append(status.getHttpPort())
                    .append(",group=")
                    .append(status.getGroup())
                    .append(",success=")
                    .append(status.isSuccess())
                    .append(",code=")
                    .append(status.getCode())
                    .append(",message=")
                    .append(status.getMessage());
        }
        return builder.append("]").toString();
    }
}
