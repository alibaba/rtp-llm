package org.flexlb.balance.strategy;

import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.route.RoleType;
import org.flexlb.service.monitor.EngineHealthReporter;

import java.util.Map;

/** The series of scores used by a single selection attempt and their provenance. */
record PrefillCacheMatches(Source source, Map<String, ? extends Number> scores,
                          Map<String, HostCacheMatch> byWorker, int keyCount,
                          long blockSize, double discount) {
    enum Source { KVCM, LOCAL_STANDBY, LOCAL_SYNC, LOCAL_GLOBAL_CACHE, NONE }
    static final PrefillCacheMatches NONE = scored(Source.NONE, Map.of());

    static PrefillCacheMatches scored(Source source, Map<String, ? extends Number> scores) {
        return new PrefillCacheMatches(source, scores, Map.of(), 0, 0, 0);
    }

    Number score(String address) {
        if (source != Source.KVCM && source != Source.LOCAL_STANDBY) {
            return scores == null ? null : scores.get(address);
        }
        HostCacheMatch hit = byWorker.get(address);
        return hit == null ? null : KvcmRoutingCache.scoreMatch(hit, keyCount, discount);
    }

    void reportSelected(EngineHealthReporter reporter, RoleType role, String address, long input) {
        reporter.reportSelectedCacheSource(role, source.name());
        if (source != Source.KVCM || input <= 0) { return; }
        HostCacheMatch hit = byWorker.get(address);
        long local = hit == null ? 0 : tokens(hit.localMatchBlocks(), input);
        long global = hit == null ? 0 : tokens(hit.globalMatchBlocks(), input);
        reporter.reportKvcmSelectedTokens(role, address, local, global, input);
    }

    private long tokens(long blocks, long input) {
        long count = Math.clamp(blocks, 0L, (long) keyCount);
        return count > input / blockSize ? input : count * blockSize;
    }
}
