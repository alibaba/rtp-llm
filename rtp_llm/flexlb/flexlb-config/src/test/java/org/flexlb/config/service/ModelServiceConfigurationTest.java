package org.flexlb.config.service;

import org.flexlb.config.ConfigService;
import org.flexlb.config.loading.parser.ModelServiceConfigParser;
import org.flexlb.util.discovery.ServiceDiscoveryProvider;
import org.flexlb.util.discovery.ServiceDiscoveryType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Checks model service configuration loading and validation.
 */
class ModelServiceConfigurationTest {
    private final ApplicationContextRunner contextRunner =
            new ApplicationContextRunner()
                    .withUserConfiguration(
                            ServiceDiscoveryConfiguration.class, ModelServiceConfiguration.class)
                    .withBean("environmentConfigSource", Object.class, Object::new)
                    .withBean("nacosConfigSource", Object.class, Object::new)
                    .withBean("uniConfigConfigSource", Object.class, Object::new);

    @Test
    void failsWhenModelServiceConfigIsMissing() {
        ConfigService configService = mock(ConfigService.class);
        when(configService.modelServiceConfig()).thenReturn(null);

        contextRunner
                .withBean(ConfigService.class, () -> configService)
                .run(
                        context -> {
                            assertThat(context).hasFailed();
                            assertThat(context.getStartupFailure())
                                    .hasRootCauseMessage("MODEL_SERVICE_CONFIG must not be blank");
                        });
    }

    @Test
    void loadsAndValidatesEndpointDiscoveryTopology() {
        withModelConfig(staticModelConfig())
                .run(
                        context -> {
                            assertThat(context).hasNotFailed();
                            ModelMetaConfig config = context.getBean(ModelMetaConfig.class);
                            var endpoint =
                                    config.getServiceRoutes()
                                            .iterator()
                                            .next()
                                            .getAllEndpoints()
                                            .getFirst();
                            assertThat(endpoint.getDiscovery().getType())
                                    .isEqualTo(ServiceDiscoveryType.STATIC_ENV);
                            assertThat(endpoint.getDiscovery().getHosts())
                                    .containsExactly("127.0.0.1:8080");
                            assertThat(endpoint.getWorkerStatusPort()).isEqualTo(18002);
                            assertThat(endpoint.getMultiEngineNum()).isEqualTo(1);
                        });
    }

    @ParameterizedTest
    @ValueSource(strings = {"VipServer", "vipserver"})
    void loadsLegacyVipServerEndpoint(String type) {
        var provider = mock(ServiceDiscoveryProvider.class);
        when(provider.getType()).thenReturn(ServiceDiscoveryType.VIPSERVER);
        String config =
                """
                {"service_id":"test-service","role_endpoints":[{"group":"default",
                "vit_endpoint":{"type":"%s","address":"vit-service","protocol":"http","path":"/"}}]}
                """
                        .formatted(type);
        withModelConfig(config)
                .withBean(ServiceDiscoveryProvider.class, () -> provider)
                .run(
                        context -> {
                            assertThat(context).hasNotFailed();
                            var endpoint =
                                    context.getBean(ModelMetaConfig.class)
                                            .getServiceRoutes()
                                            .iterator()
                                            .next()
                                            .getAllEndpoints()
                                            .getFirst();
                            assertThat(endpoint.getDiscovery().getType())
                                    .isEqualTo(ServiceDiscoveryType.VIPSERVER);
                        });
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void explicitDiscoveryOverridesLegacyTypeRegardlessOfFieldOrder(boolean legacyFirst) {
        String legacy = "\"type\":\"VipServer\"";
        String discovery =
                "\"discovery\":{\"type\":\"dashscope\",\"base_url\":\"http://127.0.0.1:8880\"}";
        String fields = legacyFirst ? legacy + "," + discovery : discovery + "," + legacy;
        var provider = mock(ServiceDiscoveryProvider.class);
        when(provider.getType()).thenReturn(ServiceDiscoveryType.DASHSCOPE);
        withModelConfig(
                        """
                {"service_id":"test-service","role_endpoints":[{"group":"default",
                "vit_endpoint":{"address":"vit-service","protocol":"http","path":"/",%s}}]}
                """
                                .formatted(fields))
                .withBean(ServiceDiscoveryProvider.class, () -> provider)
                .run(
                        context -> {
                            assertThat(context).hasNotFailed();
                            var endpoint =
                                    context.getBean(ModelMetaConfig.class)
                                            .getServiceRoutes()
                                            .iterator()
                                            .next()
                                            .getAllEndpoints()
                                            .getFirst();
                            assertThat(endpoint.getDiscovery().getType())
                                    .isEqualTo(ServiceDiscoveryType.DASHSCOPE);
                            assertThat(endpoint.getDiscovery().getBaseUrl())
                                    .isEqualTo("http://127.0.0.1:8880");
                        });
    }

    @Test
    void rejectsUnknownLegacyDiscoveryType() {
        withModelConfig(
                        """
                {"service_id":"test-service","role_endpoints":[{"group":"default",
                "vit_endpoint":{"type":"unknown","address":"vit-service","protocol":"http","path":"/"}}]}
                """)
                .run(
                        context -> {
                            assertThat(context).hasFailed();
                            assertThat(context.getStartupFailure())
                                    .hasRootCauseMessage(
                                            "endpoint discovery must be configured for address: vit-service");
                        });
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void explicitDiscoveryWithoutTypeIsNotReplacedByLegacyType(boolean legacyFirst) {
        String legacy = "\"type\":\"VipServer\"";
        String discovery = "\"discovery\":{}";
        String fields = legacyFirst ? legacy + "," + discovery : discovery + "," + legacy;
        withModelConfig(
                        """
                {"service_id":"test-service","role_endpoints":[{"group":"default",
                "vit_endpoint":{"address":"vit-service","protocol":"http","path":"/",%s}}]}
                """
                                .formatted(fields))
                .run(
                        context -> {
                            assertThat(context).hasFailed();
                            assertThat(context.getStartupFailure())
                                    .hasRootCauseMessage(
                                            "endpoint discovery type must be configured for address: vit-service");
                        });
    }

    @Test
    void loadsMultiEngineEndpointConfiguration() {
        withModelConfig(
                        staticModelConfig()
                                .replace(
                                        "\"worker_status_port\":18002,",
                                        "\"worker_status_port\":18002,\"multi_engine_num\":2,"))
                .run(
                        context -> {
                            assertThat(context).hasNotFailed();
                            var endpoint =
                                    context.getBean(ModelMetaConfig.class)
                                            .getServiceRoutes()
                                            .iterator()
                                            .next()
                                            .getAllEndpoints()
                                            .getFirst();
                            assertThat(endpoint.getMultiEngineNum()).isEqualTo(2);
                        });
    }

    @ParameterizedTest
    @ValueSource(ints = {0, -1})
    void rejectsNonPositiveMultiEngineCount(int multiEngineNum) {
        assertEndpointRejected(
                "\"worker_status_port\":18002,\"multi_engine_num\":" + multiEngineNum + ",",
                "MODEL_SERVICE_CONFIG endpoint multi_engine_num must be greater than zero: service-a");
    }

    @Test
    void rejectsMultipleVitWorkersSharingOneAddress() {
        String config =
                staticModelConfig()
                        .replace("pd_fusion_endpoint", "vit_endpoint")
                        .replace(
                                "\"worker_status_port\":18002,",
                                "\"worker_status_port\":18002,\"multi_engine_num\":2,");

        withModelConfig(config)
                .run(
                        context ->
                                assertThat(context.getStartupFailure())
                                        .hasRootCauseMessage(
                                                "MODEL_SERVICE_CONFIG vit_endpoint supports one worker per address: service-a"));
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 65_536})
    void rejectsWorkerStatusPortOutsideTcpRange(int workerStatusPort) {
        assertEndpointRejected(
                "\"worker_status_port\":" + workerStatusPort + ",",
                "MODEL_SERVICE_CONFIG endpoint worker_status_port must be between 1 and 65535: service-a");
    }

    @Test
    void acceptsMultiEngineWorkerStatusPortRangeEndingAtMaximumTcpPort() {
        String config =
                staticModelConfig()
                        .replace(
                                "\"worker_status_port\":18002,",
                                "\"worker_status_port\":65534,\"multi_engine_num\":2,");

        withModelConfig(config).run(context -> assertThat(context).hasNotFailed());
    }

    @Test
    void rejectsMultiEngineEndpointWithoutWorkerStatusPort() {
        String config =
                staticModelConfig()
                        .replace("\"worker_status_port\":18002,", "\"multi_engine_num\":2,");

        withModelConfig(config)
                .run(
                        context -> {
                            assertThat(context).hasFailed();
                            assertThat(context.getStartupFailure())
                                    .hasRootCauseMessage(
                                            "MODEL_SERVICE_CONFIG endpoint worker_status_port must be configured "
                                                    + "when multi_engine_num is greater than one: service-a");
                        });
    }

    @Test
    void rejectsMultiEngineWorkerStatusPortOverflow() {
        assertEndpointRejected(
                "\"worker_status_port\":65535,\"multi_engine_num\":2,",
                "MODEL_SERVICE_CONFIG endpoint worker_status_port range exceeds 65535: service-a");
    }

    @Test
    void rejectsEndpointWithoutDiscovery() {
        String config =
                """
                {"service_id":"test-service","role_endpoints":[{"group":"default",
                "pd_fusion_endpoint":{"address":"service-a","protocol":"http","path":"/"}}]}
                """;

        withModelConfig(config)
                .run(
                        context -> {
                            assertThat(context).hasFailed();
                            assertThat(context.getStartupFailure())
                                    .hasRootCauseMessage(
                                            "endpoint discovery must be configured for address: service-a");
                        });
    }

    @Test
    void rejectsDiscoveryTypeWithoutProvider() {
        String config =
                """
                {"service_id":"test-service","role_endpoints":[{"group":"default",
                "pd_fusion_endpoint":{"address":"v-test","protocol":"http","path":"/",
                "discovery":{"type":"dashscope","base_url":"http://127.0.0.1:8880"}}}]}
                """;

        withModelConfig(config)
                .run(
                        context -> {
                            assertThat(context).hasFailed();
                            assertThat(context.getStartupFailure())
                                    .hasRootCauseMessage(
                                            "No service discovery provider available for type: "
                                                    + "dashscope, address: v-test");
                        });
    }

    @Test
    void loadsKvcmTopology() {
        String config =
                """
                {"service_id":"test-service","kvcm":{"address":"kvcm-service",
                "port":7381,
                "discovery":{"type":"static-env","hosts":["127.0.0.1:8080"]}},
                "role_endpoints":[{"group":"default",
                "pd_fusion_endpoint":{"address":"service-a","protocol":"http","path":"/",
                "discovery":{"type":"static-env","hosts":["127.0.0.1:8080"]}}}]}
                """;

        withModelConfig(config)
                .run(
                        context -> {
                            assertThat(context).hasNotFailed();
                            var route =
                                    context.getBean(ModelMetaConfig.class)
                                            .getServiceRoutes()
                                            .iterator()
                                            .next();
                            assertThat(route.getKvcm()).isNotNull();
                            assertThat(route.getKvcm().getPort()).isEqualTo(7381);
                            assertThat(route.getAllEndpoints()).hasSize(1);
                        });
    }

    @Test
    void loadsOptimizerTopology() {
        withModelConfig(modelConfig(validOptimizerConfig()))
                .run(
                        context -> {
                            assertThat(context).hasNotFailed();
                            OptimizerConfig optimizer =
                                    context.getBean(ModelMetaConfig.class)
                                            .getServiceRoutes()
                                            .iterator()
                                            .next()
                                            .getOptimizer();
                            assertThat(optimizer.getAddress()).isEqualTo("optimizer-service");
                            assertThat(optimizer.getPort()).isEqualTo(9090);
                            assertThat(optimizer.getPath()).isEqualTo("/custom/optimizer");
                            assertThat(optimizer.toEndpoint().getProtocol()).isEqualTo("http");
                            assertThat(optimizer.toEndpoint().getDiscovery().getType())
                                    .isEqualTo(ServiceDiscoveryType.STATIC_ENV);
                        });
    }

    @Test
    void appliesOptimizerTopologyDefaults() {
        withModelConfig(
                        modelConfig(
                                validOptimizerConfig()
                                        .replace(
                                                ",\"port\":9090,\"path\":\"/custom/optimizer\"",
                                                "")))
                .run(
                        context -> {
                            assertThat(context).hasNotFailed();
                            OptimizerConfig optimizer =
                                    context.getBean(ModelMetaConfig.class)
                                            .getServiceRoutes()
                                            .iterator()
                                            .next()
                                            .getOptimizer();
                            assertThat(optimizer.getPath()).isEqualTo(OptimizerConfig.DEFAULT_PATH);
                            assertThat(optimizer.getPort()).isEqualTo(OptimizerConfig.DEFAULT_PORT);
                        });
    }

    @Test
    void rejectsOptimizerWithInvalidPathOrDiscovery() {
        assertOptimizerRejected(
                validOptimizerConfig()
                        .replace("\"path\":\"/custom/optimizer\"", "\"path\":\"custom/optimizer\""),
                "MODEL_SERVICE_CONFIG online_optimizer.path must start with '/'");
        assertOptimizerRejected(
                validOptimizerConfig().replace("\"hosts\":[\"127.0.0.1:8082\"]", "\"hosts\":[]"),
                "static-env discovery hosts must be configured for address: optimizer-service");
    }

    private void assertOptimizerRejected(String optimizerConfig, String message) {
        withModelConfig(modelConfig(optimizerConfig))
                .run(
                        context -> {
                            assertThat(context).hasFailed();
                            assertThat(context.getStartupFailure()).hasRootCauseMessage(message);
                        });
    }

    private ApplicationContextRunner withModelConfig(String configJson) {
        ServiceRoute serviceRoute = ModelServiceConfigParser.parse(configJson);
        ConfigService configService = mock(ConfigService.class);
        when(configService.modelServiceConfig()).thenReturn(serviceRoute);
        return contextRunner.withBean(ConfigService.class, () -> configService);
    }

    private String modelConfig(String optimizerConfig) {
        return """
                {"service_id":"test-service","optimizer":%s,
                "role_endpoints":[{"group":"default",
                "pd_fusion_endpoint":{"address":"service-a","protocol":"http","path":"/",
                "discovery":{"type":"static-env","hosts":["127.0.0.1:8080"]}}}]}
                """
                .formatted(optimizerConfig);
    }

    private void assertEndpointRejected(String endpointFields, String message) {
        String config =
                staticModelConfig().replace("\"worker_status_port\":18002,", endpointFields);
        withModelConfig(config)
                .run(
                        context -> {
                            assertThat(context).hasFailed();
                            assertThat(context.getStartupFailure()).hasRootCauseMessage(message);
                        });
    }

    private String staticModelConfig() {
        return """
                {"service_id":"test-service","role_endpoints":[{"group":"default",
                "pd_fusion_endpoint":{"address":"service-a","protocol":"http","path":"/",
                "worker_status_port":18002,
                "discovery":{"type":"static-env","hosts":["127.0.0.1:8080"]}}}]}
                """;
    }

    private String validOptimizerConfig() {
        return """
                {"address":"optimizer-service","port":9090,"path":"/custom/optimizer",
                "discovery":{"type":"static-env","hosts":["127.0.0.1:8082"]}}
                """;
    }
}
