package org.flexlb.worker.rpc;

import lombok.Getter;
import org.flexlb.config.service.WorkerDiscoveryEndpoint;
import org.flexlb.util.discovery.DiscoveredHost;
import org.flexlb.util.network.BackendServiceProtocolEnum;

import java.util.ArrayList;
import java.util.List;

/**
 * Addresses one logical Worker engine and its shared frontend.
 */
@Getter
public class WorkerHost {
    private final String ip;
    private final int httpPort;
    private final int grpcPort;
    private final int httpServerPort;
    private final int workerStatusPort;
    private final int engineIndex;
    private final int multiEngineNum;
    private final String physicalIpPort;
    private final String logicalIpPort;
    private final String site;
    private final String group;
    private final String deploymentName;

    public WorkerHost(
            String ip,
            int httpPort,
            int grpcPort,
            int httpServerPort,
            int workerStatusPort,
            String site,
            String group,
            String deploymentName,
            int engineIndex,
            int multiEngineNum) {
        this.ip = ip;
        this.httpPort = httpPort;
        this.grpcPort = grpcPort;
        this.httpServerPort = httpServerPort;
        this.workerStatusPort = workerStatusPort;
        this.engineIndex = engineIndex;
        this.multiEngineNum = multiEngineNum;
        this.physicalIpPort = ip == null ? null : ip + ":" + httpPort;
        this.logicalIpPort = physicalIpPort == null ? null : physicalIpPort + "@" + engineIndex;
        this.site = site != null ? site : "";
        this.group = group != null ? group : "";
        this.deploymentName = deploymentName != null ? deploymentName : "";
    }

    public String getIpPort() {
        return physicalIpPort;
    }

    public int getPort() {
        return httpPort;
    }

    public static List<WorkerHost> expandWorkerHosts(
            List<DiscoveredHost> discoveredHosts, WorkerDiscoveryEndpoint endpoint) {
        if (discoveredHosts == null || discoveredHosts.isEmpty()) {
            return List.of();
        }
        boolean grpcEndpoint =
                BackendServiceProtocolEnum.GRPC.getName().equals(endpoint.getProtocol());
        int multiEngineNum = endpoint.getMultiEngineNum();
        List<WorkerHost> normalizedHosts = new ArrayList<>(discoveredHosts.size() * multiEngineNum);
        for (DiscoveredHost host : discoveredHosts) {
            int discoveredPort = host.getPort();
            int httpPort = grpcEndpoint ? discoveredPort - 1 : discoveredPort;
            int grpcPort = grpcEndpoint ? discoveredPort : discoveredPort + 1;
            int workerStatusBasePort =
                    endpoint.getWorkerStatusPort() == null
                            ? grpcPort
                            : endpoint.getWorkerStatusPort();
            requireValidPort(httpPort, "httpPort");
            requireValidPort(grpcPort, "grpcPort");
            requireValidPort(httpPort + 5, "httpServerPort");
            requireValidPort(workerStatusBasePort, "workerStatusPort");
            requireValidPort(
                    (long) workerStatusBasePort + multiEngineNum - 1, "lastWorkerStatusPort");
            for (int engineIndex = 0; engineIndex < multiEngineNum; engineIndex++) {
                normalizedHosts.add(
                        new WorkerHost(
                                host.getIp(),
                                httpPort,
                                grpcPort,
                                httpPort + 5,
                                workerStatusBasePort + engineIndex,
                                host.getSite(),
                                endpoint.getGroup(),
                                host.getDeploymentName(),
                                engineIndex,
                                multiEngineNum));
            }
        }
        return normalizedHosts;
    }

    private static void requireValidPort(long port, String name) {
        if (port <= 0 || port > 65535) {
            throw new IllegalArgumentException(name + " must be in [1, 65535], received " + port);
        }
    }
}
