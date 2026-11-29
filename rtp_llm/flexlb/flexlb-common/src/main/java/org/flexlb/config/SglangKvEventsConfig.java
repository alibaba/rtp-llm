package org.flexlb.config;

import lombok.Getter;
import lombok.Setter;

@Getter
@Setter
public final class SglangKvEventsConfig implements CacheMatchingConfig {
    private boolean shadow = true;
    private CacheMatchingConfig shadowBaseline = new LocalSyncCacheMatchingConfig();
    private int publishPort = 5557;
    private int replayPort = 5558;
    private String topic = "sglang-kv";
    private int maxBlocksPerWorker = 250_000;
    private int reconcileIntervalMs = 1_000;
    private int replayTimeoutMs = 5_000;

    @Override
    public CacheMatchMode getType() {
        return CacheMatchMode.SGLANG_KV_EVENTS;
    }
}
