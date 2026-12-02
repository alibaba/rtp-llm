package org.flexlb.config;

import lombok.Getter;
import lombok.Setter;

/**
 * Uses worker-synced snapshots for local prefix matches and Master's recent cache-key window
 * for theoretical remote KVS prefix matches.
 */
@Getter
@Setter
public final class LocalGlobalCacheMatchingConfig implements CacheMatchingConfig {
    private boolean remoteKvsEnabled = true;
}
