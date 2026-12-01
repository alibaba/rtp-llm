package org.flexlb;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.google.common.net.InetAddresses;
import org.flexlb.config.DeploymentIdentity;
import org.flexlb.consistency.LBStatusConsistencyService;
import org.flexlb.mock.master.LoopbackGrpcServer;
import org.flexlb.mock.master.LoopbackLBStatusConsistencyService;
import org.flexlb.mock.master.LoopbackZookeeperMasterElectService;
import org.flexlb.mock.master.MockGlobalCacheIndex;
import org.flexlb.mock.protocol.ControlHttpServer;
import org.flexlb.mock.protocol.Role;
import org.flexlb.service.grace.ApplicationLifecycle;
import org.flexlb.sync.status.WorkerDirectory;
import org.springframework.beans.factory.support.BeanDefinitionRegistry;
import org.springframework.beans.factory.support.RootBeanDefinition;
import org.springframework.boot.SpringApplication;
import org.springframework.core.SpringProperties;
import org.springframework.core.env.AbstractEnvironment;

import java.net.Inet4Address;
import java.net.InetSocketAddress;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.function.BooleanSupplier;
import java.util.function.Function;
import java.util.stream.Collectors;

/**
 * Runs the production Spring Master and its shared read adapter in the same JVM.
 */
public final class MasterMain {
    public static void main(String[] args) {
        try {
            run();
        } catch (Throwable error) {
            error.printStackTrace(System.err);
            System.exit(1); // Native libraries may leave non-daemon threads after failed
            // initialization.
        }
    }

    private static void run() throws Exception {
        var json = new ObjectMapper();
        var config = json.readTree(Path.of(required("MOCK_CONFIG_FILE")).toFile());
        if (!config.path("component_role").asText().equals("master"))
            throw new IllegalArgumentException("Expected a Master component");
        var directory = Path.of(required("MOCK_OUTPUT_DIR"));
        int port = Integer.parseInt(required("MOCK_MASTER_PORT"));
        String host = required("FLEXLB_ADVERTISED_IP");
        if (!(InetAddresses.forString(host) instanceof Inet4Address ipv4)
                || !ipv4.isLoopbackAddress()) {
            throw new IllegalArgumentException(
                    "Local Mock Master requires an IPv4 loopback address");
        }
        var election = json.readTree(required("FLEXLB_CONFIG")).path("consistency");
        if (!"ZOOKEEPER".equals(election.path("type").asText()))
            throw new IllegalArgumentException("Master requires ZooKeeper election");
        SpringProperties.setFlag(AbstractEnvironment.IGNORE_GETENV_PROPERTY_NAME);
        org.flexlb.OpenTelemetryBootstrap.configureFromEnvironment();
        var application = new SpringApplication(Application.class);
        // Replace the scanned services before Spring initializes their resources.
        application.addInitializers(
                context ->
                        context.addBeanFactoryPostProcessor(
                                factory -> {
                                    var registry = (BeanDefinitionRegistry) factory;
                                    replaceBean(
                                            registry, "flexlbGrpcServer", LoopbackGrpcServer.class);
                                    replaceBean(
                                            registry,
                                            "zookeeperMasterElectService",
                                            LoopbackZookeeperMasterElectService.class);
                                    replaceBean(
                                            registry,
                                            "LBStatusConsistencyService",
                                            LoopbackLBStatusConsistencyService.class);
                                    replaceBean(
                                            registry,
                                            "globalCacheIndex",
                                            MockGlobalCacheIndex.class);
                                }));
        application.setRegisterShutdownHook(false);
        var context =
                application.run(
                        "--server.address=" + host,
                        "--flexlb.monitor.provider=micrometer",
                        "--flexlb.monitor.metric-whitelist=flexlb_",
                        "--server.port=" + port,
                        "--management.server.port=" + port,
                        "--flexlb.log.path=" + directory.resolve("logs"));
        try {
            var lifecycle = context.getBean(ApplicationLifecycle.class);
            var consistency = context.getBean(LBStatusConsistencyService.class);
            var deploymentId = context.getBean(DeploymentIdentity.class).getDeploymentId();
            var workers = context.getBean(WorkerDirectory.class);
            var cacheIndex = context.getBean(MockGlobalCacheIndex.class);
            lifecycle.online();
            long deadline = System.nanoTime() + java.util.concurrent.TimeUnit.SECONDS.toNanos(30);
            while (consistency.getMasterHostIpPort() == null) {
                if (System.nanoTime() >= deadline)
                    throw new IllegalStateException("ZooKeeper leader election timed out");
                Thread.sleep(20);
            }
            String id = required("MOCK_NODE_ID");
            var reads =
                    new MasterReads(
                            id,
                            consistency::isMaster,
                            role ->
                                    workers
                                            .statusSnapshot(
                                                    org.flexlb.dao.route.RoleType.valueOf(
                                                            role.name().toUpperCase(Locale.ROOT)))
                                            .values()
                                            .stream()
                                            .map(s -> s.getIp() + ":" + s.getGrpcPort())
                                            .collect(Collectors.toSet()));
            try (var api =
                    new ControlHttpServer(new InetSocketAddress(host, 0))
                            .route(
                                    "master/leadership/get",
                                    None.class,
                                    MasterSet.class,
                                    reads::leadership)
                            .route(
                                    "master/engine/get",
                                    EngineSelection.class,
                                    PerMasterEngines.class,
                                    reads::engines)
                            .route(
                                    "master/cache/index/get",
                                    None.class,
                                    MockGlobalCacheIndex.Snapshot.class,
                                    args -> cacheIndex.readSnapshot())
                            .start()) {
                String nativeUrl = "http://" + host + ":" + port;
                json.writerWithDefaultPrettyPrinter()
                        .writeValue(
                                directory.resolve("endpoints.json").toFile(),
                                Map.of(
                                        "id",
                                        id,
                                        "role",
                                        "master",
                                        "control",
                                        api.url(),
                                        "http",
                                        nativeUrl,
                                        "rpc",
                                        host + ":" + (port + 2),
                                        "metrics",
                                        nativeUrl + "/prometheus"));
                json.writerWithDefaultPrettyPrinter()
                        .writeValue(
                                directory.resolve("effective-config.json").toFile(),
                                Map.of(
                                        "FLEXLB_CONFIG",
                                        required("FLEXLB_CONFIG"),
                                        "MODEL_SERVICE_CONFIG",
                                        required("MODEL_SERVICE_CONFIG"),
                                        "server_port",
                                        port,
                                        "advertised_ip",
                                        host,
                                        "deployment_id",
                                        deploymentId));
                Runtime.getRuntime()
                        .addShutdownHook(
                                new Thread(
                                        () -> {
                                            api.close();
                                            context.close();
                                        },
                                        "mock-master-close"));
                api.publishReady(Path.of(required("MOCK_READY_FILE")));
                new CountDownLatch(1).await();
            }
        } finally {
            context.close();
        }
    }

    private static String required(String key) {
        return Objects.requireNonNull(System.getenv(key), "Missing " + key);
    }

    private static void replaceBean(BeanDefinitionRegistry registry, String name, Class<?> type) {
        registry.removeBeanDefinition(name);
        registry.registerBeanDefinition(name, new RootBeanDefinition(type));
    }

    public record None() {}

    public record MasterRef(String id) {}

    public record MasterSet(List<MasterRef> instances) {}

    public record PerMasterEngines(Map<String, List<String>> instances) {}

    public record EngineSelection(Role role) {}

    /**
     * Provides the runner with the Master identity, leadership, and observed worker addresses.
     */
    public static final class MasterReads {
        private final String id;
        private final BooleanSupplier leader;
        private final Function<Role, Set<String>> observed;

        public MasterReads(
                String id, BooleanSupplier leader, Function<Role, Set<String>> observed) {
            this.id = Objects.requireNonNull(id);
            this.leader = Objects.requireNonNull(leader);
            this.observed = Objects.requireNonNull(observed);
        }

        public MasterSet leadership(None args) {
            return new MasterSet(leader.getAsBoolean() ? List.of(new MasterRef(id)) : List.of());
        }

        public PerMasterEngines engines(EngineSelection args) {
            return new PerMasterEngines(
                    Map.of(id, observed.apply(args.role()).stream().sorted().toList()));
        }
    }
}
