package org.flexlb.discovery;

import org.flexlb.config.ModelMetaConfig;
import org.flexlb.dao.master.WorkerHost;
import org.flexlb.dao.route.Endpoint;
import org.springframework.stereotype.Component;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;

@Component
public final class EndpointDiscovery {
    private final Map<ServiceDiscoveryType, ServiceDiscoveryProvider> providers = new EnumMap<>(ServiceDiscoveryType.class);

    private final ServiceDiscovery legacy;

    public EndpointDiscovery(ServiceDiscovery legacy, ModelMetaConfig modelMetaConfig, List<ServiceDiscoveryProvider> plugins) {
        this.legacy = legacy;
        providers.put(ServiceDiscoveryType.STATIC_ENV, new StaticServiceDiscoveryProvider());
        for (ServiceDiscoveryProvider provider : plugins) {
            if (providers.putIfAbsent(provider.getType(), provider) != null) {
                throw new IllegalArgumentException("Duplicate discovery provider: " + provider.getType());
            }
        }
        var endpoints = modelMetaConfig.getServiceRoute().getAllEndpoints();
        if (modelMetaConfig.getServiceRoute().getKvcm() != null) {
            endpoints.add(modelMetaConfig.getServiceRoute().getKvcm().toEndpoint());
        }
        for (Endpoint endpoint : endpoints) {
            ServiceDiscoveryProvider provider = providerFor(endpoint);
            if (provider != null) {
                provider.validate(endpoint);
            }
        }
    }

    private ServiceDiscoveryProvider providerFor(Endpoint endpoint) {
        if (endpoint.getDiscovery() == null) {
            return null;
        }
        ServiceDiscoveryType type = endpoint.getDiscovery().getType();
        if (type == null) {
            throw new IllegalArgumentException("Missing discovery type: " + endpoint.getAddress());
        }
        ServiceDiscoveryProvider provider = providers.get(type);
        if (provider == null && type != ServiceDiscoveryType.VIPSERVER) {
            throw new IllegalArgumentException("No discovery provider for " + type);
        }
        return provider;
    }

    public List<WorkerHost> getHosts(Endpoint endpoint) {
        ServiceDiscoveryProvider provider = providerFor(endpoint);
        return provider == null ? legacy.getHosts(endpoint.getAddress()) : provider.getHosts(endpoint);
    }
}
