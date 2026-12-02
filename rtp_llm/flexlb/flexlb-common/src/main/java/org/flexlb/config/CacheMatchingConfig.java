package org.flexlb.config;

import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.annotation.JsonSubTypes;
import com.fasterxml.jackson.annotation.JsonTypeInfo;

@JsonTypeInfo(use = JsonTypeInfo.Id.NAME, property = "type")
@JsonSubTypes({
    @JsonSubTypes.Type(value = LocalSyncCacheMatchingConfig.class, name = "LOCAL_SYNC"),
    @JsonSubTypes.Type(value = LocalGlobalCacheMatchingConfig.class, name = "LOCAL_GLOBAL_CACHE"),
    @JsonSubTypes.Type(value = KvcmCacheMatchingConfig.class, name = "KVCM")
})
public sealed interface CacheMatchingConfig
        permits LocalSyncCacheMatchingConfig, LocalGlobalCacheMatchingConfig, KvcmCacheMatchingConfig {

    @JsonIgnore
    default CacheMatchMode mode() {
        return switch (this) {
            case LocalSyncCacheMatchingConfig ignored -> CacheMatchMode.LOCAL_SYNC;
            case LocalGlobalCacheMatchingConfig ignored -> CacheMatchMode.LOCAL_GLOBAL_CACHE;
            case KvcmCacheMatchingConfig ignored -> CacheMatchMode.KVCM;
        };
    }
}
