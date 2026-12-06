package org.flexlb.util.discovery;

/**
 * Provider-facing runtime policy shared with external service-discovery providers.
 */
public interface DiscoveryClientPolicy {

    int getConnectTimeoutMs();

    int getReadTimeoutMs();

    long getPollIntervalMs();

    int getMaxIdleConnections();

    long getKeepAliveDurationMs();
}
