package org.flexlb.config;

import org.flexlb.dao.master.WorkerHost;
import org.flexlb.dao.route.DiscoveryConfig;
import org.flexlb.dao.route.Endpoint;
import org.flexlb.discovery.RoutingServiceDiscovery;
import org.flexlb.discovery.ServiceDiscovery;
import org.flexlb.discovery.ServiceDiscoveryType;
import org.flexlb.discovery.StaticServiceDiscoveryProvider;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

/**
 * Checks service discovery provider configuration and selection.
 */
class ServiceDiscoveryConfigurationTest {

    private final ApplicationContextRunner contextRunner =
            new ApplicationContextRunner()
                    .withUserConfiguration(ServiceDiscoveryConfiguration.class);

    @Test
    void createsRouterAndStaticProviderWithoutGlobalStrategy() {
        contextRunner.run(
                context -> {
                    assertThat(context).hasSingleBean(ServiceDiscovery.class);
                    assertThat(context).hasSingleBean(RoutingServiceDiscovery.class);
                    assertThat(context).hasSingleBean(StaticServiceDiscoveryProvider.class);
                });
    }

    @Test
    void resolvesEmbeddingWorkerStatusPortOffsetDefaultsAndValidation() {
        EmbeddingWeightConfig standard = new EmbeddingWeightConfig();
        assertThat(standard.resolveDefaultWorkerStatusPortOffset()).isNull();
        assertThat(standard.resolveAllowEmptyInitialHosts()).isFalse();

        EmbeddingWeightConfig pureEmbedding = new EmbeddingWeightConfig();
        pureEmbedding.setSkipCacheStatusPoll(true);
        assertThat(pureEmbedding.resolveDefaultWorkerStatusPortOffset()).isEqualTo(7);
        assertThat(pureEmbedding.resolveAllowEmptyInitialHosts()).isTrue();

        EmbeddingWeightConfig explicitOverride = new EmbeddingWeightConfig();
        explicitOverride.setWorkerStatusPortOffset(9);
        explicitOverride.setAllowEmptyInitialHosts(true);
        assertThat(explicitOverride.resolveDefaultWorkerStatusPortOffset()).isEqualTo(9);
        assertThat(explicitOverride.resolveAllowEmptyInitialHosts()).isTrue();

        FlexlbConfig valid = new FlexlbConfig();
        valid.setEmbeddingWeight(explicitOverride);
        FlexlbConfigValidator.validate(valid);

        EmbeddingWeightConfig invalidNegative = new EmbeddingWeightConfig();
        invalidNegative.setWorkerStatusPortOffset(-1);
        FlexlbConfig invalid = new FlexlbConfig();
        invalid.setEmbeddingWeight(invalidNegative);
        assertThatThrownBy(() -> FlexlbConfigValidator.validate(invalid))
                .isInstanceOf(ConfigValidationException.class)
                .hasMessageContaining("embeddingWeight.workerStatusPortOffset");
    }

    @Test
    void staticProviderUsesEmbeddingPortOffsetFromRoutingDiscovery() {
        EmbeddingWeightConfig embedding = new EmbeddingWeightConfig();
        embedding.setSkipCacheStatusPoll(true);
        RoutingServiceDiscovery discovery =
                new RoutingServiceDiscovery(
                        List.of(new StaticServiceDiscoveryProvider()),
                        ServiceDiscoveryRuntimeConfig::new,
                        embedding::resolveDefaultWorkerStatusPortOffset);

        DiscoveryConfig discoveryConfig = new DiscoveryConfig();
        discoveryConfig.setType(ServiceDiscoveryType.STATIC_ENV);
        discoveryConfig.setHosts(List.of("10.0.0.1:28930"));
        Endpoint endpoint = new Endpoint();
        endpoint.setAddress("embedding-static");
        endpoint.setProtocol("http");
        endpoint.setDiscovery(discoveryConfig);

        WorkerHost host = discovery.getHosts(endpoint).getFirst();
        assertThat(host.getHttpPort()).isEqualTo(28930);
        assertThat(host.getGrpcPort()).isEqualTo(28931);
        assertThat(host.getWorkerStatusPort()).isEqualTo(28937);
    }
}
