package org.flexlb.config;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.flexlb.dao.route.KvcmConfig;
import org.flexlb.dao.route.ServiceRoute;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

import java.util.List;

/**
 * Centralized cache-matching configuration derived from the parsed model service routes.
 */
@Getter
@Slf4j
@Component
public class CacheMatchConfiguration {

    private final List<ServiceRoute> serviceRoutes;
    private final ServiceRoute kvcmServiceRoute;
    private final KvcmConfig kvcmConfig;
    private final LocalStandbyConfig localStandbyConfig;
    private volatile KvcmCacheMatchingConfig kvcmRuntimeConfig;
    private final boolean kvcmEnabled;
    private final boolean localSyncEnabled;
    private final boolean localStandbyEnabled;
    private final boolean autoSwitchEnabled;
    private final SglangKvEventsConfig sglangKvEvents;

    @Autowired
    public CacheMatchConfiguration(ModelMetaConfig modelMetaConfig, ConfigService configService) {
        this(modelMetaConfig, configService.loadBalanceConfig());
        if (kvcmEnabled && sglangKvEvents == null) {
            configService.addUpdateListener(this::applyRuntimeConfigUpdate);
        }
    }

    public CacheMatchConfiguration(ModelMetaConfig modelMetaConfig, FlexlbConfig flexlbConfig) {
        this.serviceRoutes = List.copyOf(modelMetaConfig.getServiceRoutes());
        this.kvcmServiceRoute = resolveKvcmServiceRoute(serviceRoutes);
        this.kvcmConfig = kvcmServiceRoute == null ? null : kvcmServiceRoute.getKvcm();
        CacheMatchingConfig matching = flexlbConfig.getCacheMatching();
        this.sglangKvEvents = matching instanceof SglangKvEventsConfig events ? events : null;
        CacheMatchingConfig routingConfig =
                sglangKvEvents != null && sglangKvEvents.isShadow() ? sglangKvEvents.getShadowBaseline() : matching;
        this.kvcmEnabled = routingConfig instanceof KvcmCacheMatchingConfig;
        if (kvcmEnabled && kvcmConfig == null) {
            throw new IllegalStateException("FLEXLB_CONFIG cacheMatching.type=" + routingConfig.getType()
                    + " requires MODEL_SERVICE_CONFIG kvcm topology");
        }
        this.kvcmRuntimeConfig = kvcmEnabled ? (KvcmCacheMatchingConfig) routingConfig : null;
        this.localSyncEnabled = routingConfig.getType() == CacheMatchMode.LOCAL_SYNC;
        this.localStandbyEnabled = kvcmEnabled;
        this.localStandbyConfig = kvcmEnabled
                ? kvcmRuntimeConfig.getLocalStandby()
                : null;
        this.autoSwitchEnabled = localStandbyEnabled
                && localStandbyConfig.isAutoSwitch();
        logInitialization();
    }

    /**
     * Publishes the KVCM runtime parameters of a configuration update. The volatile write makes
     * the freshly deserialized instance safely visible to routing threads.
     */
    private void applyRuntimeConfigUpdate(FlexlbConfig config) {
        if (!config.isKvcmAndStandbyEnabled()) {
            log.warn("Ignored runtime cacheMatching.type change; activating another cache match "
                    + "mode requires a restart");
            return;
        }
        kvcmRuntimeConfig = config.getKvcmAndStandbyConfig();
        log.info("Applied KVCM cache matching configuration update: requestTimeoutMs={}, "
                        + "heartbeatFailureThreshold={}, queryFailureThreshold={}, maxQueryRetryCount={}, "
                        + "recoverySuccessThreshold={}, topKHostCount={}, backendTypes={}, medium={}",
                kvcmRuntimeConfig.getRequestTimeoutMs(),
                kvcmRuntimeConfig.getHeartbeatFailureThreshold(),
                kvcmRuntimeConfig.getQueryFailureThreshold(),
                kvcmRuntimeConfig.getMaxQueryRetryCount(),
                kvcmRuntimeConfig.getRecoverySuccessThreshold(),
                kvcmRuntimeConfig.getTopKHostCount(),
                kvcmRuntimeConfig.getBackendTypes(),
                kvcmRuntimeConfig.getMedium());
    }

    public CacheMatchMode getConfiguredMode() {
        return sglangKvEvents == null ? getRoutingMode() : CacheMatchMode.SGLANG_KV_EVENTS;
    }

    public CacheMatchMode getRoutingMode() {
        if (kvcmEnabled) {
            return kvcmRuntimeConfig.getType();
        }
        return localSyncEnabled ? CacheMatchMode.LOCAL_SYNC : CacheMatchMode.SGLANG_KV_EVENTS;
    }

    private ServiceRoute resolveKvcmServiceRoute(List<ServiceRoute> routes) {
        for (ServiceRoute route : routes) {
            if (route != null && route.getKvcm() != null) {
                return route;
            }
        }
        return null;
    }

    private void logInitialization() {
        log.info(
                "Cache match configuration initialized: configuredMode={}, kvcmEnabled={}, "
                        + "localSyncEnabled={}, localStandbyEnabled={}, autoSwitchEnabled={}",
                getConfiguredMode(), kvcmEnabled, localSyncEnabled, localStandbyEnabled, autoSwitchEnabled);
        if (sglangKvEvents != null) {
            log.info("SGLang KV events: shadow={}, routingMode={}, publishPort={}, replayPort={}, topic={}",
                    sglangKvEvents.isShadow(), getRoutingMode(), sglangKvEvents.getPublishPort(),
                    sglangKvEvents.getReplayPort(), sglangKvEvents.getTopic());
        }
        if (kvcmEnabled) {
            log.info("KVCM cache matching configuration: serviceId={}, address={}, namespace={}, "
                            + "requestTimeoutMs={}, leaderRefreshIntervalMs={}, "
                            + "heartbeatFailureThreshold={}, queryFailureThreshold={}, maxQueryRetryCount={}, "
                            + "recoverySuccessThreshold={}, topKHostCount={}, backendTypes={}, medium={}",
                    kvcmServiceRoute.getServiceId(),
                    kvcmConfig.getAddress(),
                    kvcmConfig.getNamespace(),
                    kvcmRuntimeConfig.getRequestTimeoutMs(),
                    kvcmRuntimeConfig.getLeaderRefreshIntervalMs(),
                    kvcmRuntimeConfig.getHeartbeatFailureThreshold(),
                    kvcmRuntimeConfig.getQueryFailureThreshold(),
                    kvcmRuntimeConfig.getMaxQueryRetryCount(),
                    kvcmRuntimeConfig.getRecoverySuccessThreshold(),
                    kvcmRuntimeConfig.getTopKHostCount(),
                    kvcmRuntimeConfig.getBackendTypes(),
                    kvcmRuntimeConfig.getMedium());
        }
        if (localStandbyEnabled) {
            log.info("Local standby cache configuration: autoSwitch={}, "
                            + "ttlMs={}, minimumTtlMs={}, ttlReductionStartRatio={}, "
                            + "maximumEntries={}, capacityMultiplier={}, asyncQueueCapacity={}",
                    localStandbyConfig.isAutoSwitch(),
                    localStandbyConfig.getTtlMs(),
                    localStandbyConfig.getMinimumTtlMs(),
                    localStandbyConfig.getTtlReductionStartRatio(),
                    localStandbyConfig.getMaximumEntries(),
                    localStandbyConfig.getCapacityMultiplier(),
                    localStandbyConfig.getAsyncQueueCapacity());
        }
    }
}
