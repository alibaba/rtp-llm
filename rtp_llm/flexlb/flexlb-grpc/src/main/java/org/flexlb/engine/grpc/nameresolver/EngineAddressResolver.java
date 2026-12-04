package org.flexlb.engine.grpc.nameresolver;

import lombok.extern.slf4j.Slf4j;
import org.apache.commons.collections4.CollectionUtils;
import org.flexlb.config.ModelMetaConfig;
import org.flexlb.dao.master.WorkerHost;
import org.flexlb.dao.route.DiscoveryConfig;
import org.flexlb.dao.route.Endpoint;
import org.flexlb.discovery.ServiceDiscovery;
import org.flexlb.discovery.ServiceDiscoveryType;
import org.flexlb.discovery.ServiceHostListener;
import org.flexlb.util.Logger;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * Resolves and publishes the complete set of engine addresses.
 *
 * @author saichen.sm
 * date: 2025/9/19
 *
 * <p>Initialization resolves configured service endpoints and installs discovery listeners.
 * Periodic refresh updates the domain hosts, then subscriptions receive immutable host lists
 * through the resolver callbacks.
 */
@Slf4j
@Component
public class EngineAddressResolver {
    /**
     * Time allowed for the discovery client to deliver the first host list of every endpoint.
     */
    private static final long INITIAL_HOST_TIMEOUT_MS = 60_000L;

    /**
     * Interval between two attempts to read the first host list.
     */
    private static final long INITIAL_HOST_RETRY_INTERVAL_MS = 500L;

    private final Map<Endpoint, List<WorkerHost>> domainHostsMap = new ConcurrentHashMap<>();
    private final ServiceDiscovery serviceDiscovery;
    private final CopyOnWriteArrayList<Listener> listeners = new CopyOnWriteArrayList<>();

    private volatile List<WorkerHost> allHosts = List.of();

    private final List<Endpoint> serviceEndpoints;

    @Autowired
    public EngineAddressResolver(
            ServiceDiscovery serviceDiscovery, ModelMetaConfig modelMetaConfig) {
        this(serviceDiscovery, modelMetaConfig, INITIAL_HOST_TIMEOUT_MS);
    }

    /**
     * Creates a resolver that waits up to {@code initialHostTimeoutMs} for the first host list.
     */
    EngineAddressResolver(
            ServiceDiscovery serviceDiscovery,
            ModelMetaConfig modelMetaConfig,
            long initialHostTimeoutMs) {
        this.serviceDiscovery = serviceDiscovery;
        this.serviceEndpoints = initServiceEndpoints(modelMetaConfig);
        log.info("EngineAddressResolver start subscribe endpoints:{} ", serviceEndpoints);
        initializeDomainHosts(initialHostTimeoutMs);
        setupListeners(serviceDiscovery, serviceEndpoints);
    }

    @Scheduled(fixedDelay = 30000) // Execute every 30 seconds
    public void periodicHostUpdate() {
        Logger.info(
                "EngineAddressResolver performing periodic host update for endpoints: {}",
                serviceEndpoints);
        fetchAllDomainsHosts();
    }

    public void subscribe(Listener listener) {
        if (listener == null || !listeners.addIfAbsent(listener)) {
            return;
        }
        notifyListener(listener, allHosts);
    }

    private void setupListeners(ServiceDiscovery serviceDiscovery, List<Endpoint> endpoints) {
        for (Endpoint endpoint : endpoints) {
            ServiceHostListener addressListener = hosts -> updateEndpointHosts(endpoint, hosts);
            serviceDiscovery.listen(endpoint, addressListener);
        }
    }

    /**
     * Update host list for specified address and aggregate all address host lists
     *
     * @param endpoint Service endpoint
     * @param hostList Host list
     */
    private void updateEndpointHosts(Endpoint endpoint, List<WorkerHost> hostList) {
        if (hostList == null || hostList.isEmpty()) {
            // Empty discovery must not retire existing channels or worker caches.
            return;
        }
        domainHostsMap.put(endpoint, List.copyOf(hostList));
        // Aggregate host lists from all addresses
        List<WorkerHost> aggregatedHosts = new ArrayList<>();
        for (List<WorkerHost> hosts : domainHostsMap.values()) {
            aggregatedHosts.addAll(hosts);
        }
        Logger.info(
                "Address {} hosts updated, total aggregated hosts: {}",
                endpoint.getAddress(),
                aggregatedHosts.size());
        // Update global host list and notify listener
        this.allHosts = List.copyOf(aggregatedHosts);
        for (Listener listener : listeners) {
            notifyListener(listener, allHosts);
        }
    }

    private void notifyListener(Listener listener, List<WorkerHost> hosts) {
        try {
            listener.onAddressUpdate(hosts);
        } catch (Exception e) {
            Logger.error("Failed to notify engine address listener", e);
        }
    }

    private void initializeDomainHosts(long initialHostTimeoutMs) {
        long deadline = System.currentTimeMillis() + initialHostTimeoutMs;
        Map<Endpoint, List<WorkerHost>> initialHosts = new LinkedHashMap<>();
        for (Endpoint endpoint : serviceEndpoints) {
            initialHosts.put(endpoint, List.copyOf(waitForInitialHosts(endpoint, deadline)));
        }
        initialHosts.forEach(this::updateEndpointHosts);
    }

    private List<WorkerHost> waitForInitialHosts(Endpoint endpoint, long deadline) {
        while (true) {
            List<WorkerHost> hosts = serviceDiscovery.getHosts(endpoint);
            if (hosts != null && !hosts.isEmpty()) {
                return hosts;
            }
            if (System.currentTimeMillis() >= deadline) {
                throw new IllegalStateException(
                        "No initial engine hosts discovered for endpoint: "
                                + endpoint.getAddress());
            }
            try {
                Thread.sleep(INITIAL_HOST_RETRY_INTERVAL_MS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException(
                        "Interrupted while waiting for initial engine hosts for endpoint: "
                                + endpoint.getAddress(),
                        e);
            }
        }
    }

    private void fetchAllDomainsHosts() {
        for (Endpoint endpoint : serviceEndpoints) {
            try {
                List<WorkerHost> hosts = serviceDiscovery.getHosts(endpoint);
                Logger.info(
                        "Fetched {} hosts for address: {}",
                        hosts != null ? hosts.size() : 0,
                        endpoint.getAddress());
                updateEndpointHosts(endpoint, hosts);
            } catch (Exception e) {
                Logger.error(
                        "Failed to fetch hosts for address: {}, error: {}",
                        endpoint.getAddress(),
                        e.getMessage(),
                        e);
            }
        }
    }

    private List<Endpoint> initServiceEndpoints(ModelMetaConfig modelMetaConfig) {
        Map<AddressSource, Endpoint> uniqueSources = new LinkedHashMap<>();
        modelMetaConfig.getServiceRoutes().stream()
                .flatMap(serviceRoute -> serviceRoute.getAllEndpoints().stream())
                .forEach(
                        endpoint ->
                                uniqueSources.putIfAbsent(AddressSource.from(endpoint), endpoint));
        List<Endpoint> endpoints = List.copyOf(uniqueSources.values());
        if (CollectionUtils.isEmpty(endpoints)) {
            throw new IllegalArgumentException(
                    "MODEL_SERVICE_CONFIG must contain at least one role endpoint");
        }
        return endpoints;
    }

    /**
     * Freezes discovery-provider inputs so equivalent sources share endpoint resolution.
     */
    private record DiscoverySource(ServiceDiscoveryType type, String baseUrl, List<String> hosts) {
        private static DiscoverySource from(DiscoveryConfig discovery) {
            return discovery == null
                    ? null
                    : new DiscoverySource(
                            discovery.getType(),
                            discovery.getBaseUrl(),
                            discovery.getHosts() == null
                                    ? List.of()
                                    : List.copyOf(discovery.getHosts()));
        }
    }

    /**
     * Defines the endpoint fields that distinguish independent discovery subscriptions.
     */
    private record AddressSource(
            String address,
            String protocol,
            String path,
            Integer workerStatusPort,
            int multiEngineNum,
            DiscoverySource discovery) {
        private static AddressSource from(Endpoint endpoint) {
            return new AddressSource(
                    endpoint.getAddress(),
                    endpoint.getProtocol(),
                    endpoint.getPath(),
                    endpoint.getWorkerStatusPort(),
                    endpoint.getMultiEngineNum(),
                    DiscoverySource.from(endpoint.getDiscovery()));
        }
    }

    /**
     * Receives a complete current host list after discovery changes.
     */
    public interface Listener {

        void onAddressUpdate(List<WorkerHost> hosts);
    }
}
