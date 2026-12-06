package org.flexlb.config.loading;

import com.fasterxml.jackson.databind.JsonNode;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.cache.CacheMatchingConfig;
import org.flexlb.config.cache.KvcmCacheMatchingConfig;
import org.flexlb.config.cache.LocalStandbyConfig;
import org.flexlb.config.master.ConsistencyConfig;
import org.flexlb.config.master.ZookeeperConsistencyConfig;
import org.flexlb.config.monitoring.NettyMemoryReporterConfig;
import org.flexlb.config.monitoring.ObservabilityConfig;
import org.flexlb.config.routing.OptimizerRuntimeConfig;
import org.flexlb.config.routing.RoutingConfig;
import org.flexlb.config.routing.RoutingConfig.CacheAffinityConfig;
import org.flexlb.config.routing.RoutingConfig.DecodeAvailabilityConfig;
import org.flexlb.config.routing.RoutingConfig.DecodeCostEstimatorConfig;
import org.flexlb.config.routing.RoutingConfig.PrefillConfig;
import org.flexlb.config.routing.TrafficPolicyConfig;
import org.flexlb.config.scheduler.PreemptionConfig;
import org.flexlb.config.scheduler.PreemptionStage;
import org.flexlb.config.scheduler.PrefillDispatchConfig;
import org.flexlb.config.scheduler.QueueOrderingConfig;
import org.flexlb.config.scheduler.RequestLifecycleConfig;
import org.flexlb.config.scheduler.SchedulerConfig;
import org.flexlb.config.worker.WorkerRegistryConfig;
import org.flexlb.util.PriorityNormalizer;
import org.flexlb.util.discovery.DiscoveryClientSettings;
import org.flexlb.util.formula.DecodeCostFormula;

/**
 * Cross-field validation for the public configuration contract.
 */
public final class FlexlbConfigValidator {
    private FlexlbConfigValidator() {}

    public static void validateDocumentShape(JsonNode document) {
        validateDocumentShape(document, document);
    }

    public static void validateDocumentShape(JsonNode document, JsonNode effectiveDocument) {
        JsonNode scheduler = document.path("scheduler");
        if (scheduler.isObject()) {
            String type = effectiveDocument.path("scheduler").path("type").asText("QUEUE");
            if ("DIRECT".equals(type)) {
                rejectFieldsExcept(scheduler, "scheduler", "type", "nettyMemoryReporter");
            } else if ("QUEUE".equals(type)) {
                validateOrderingShape(
                        scheduler.path("ordering"),
                        effectiveDocument.path("scheduler").path("ordering"));
            }
        }

        var selection = document.path("router").path("roles").path("prefill").path("selection");
        if (selection.isObject()) {
            var type =
                    effectiveDocument
                            .path("router")
                            .path("roles")
                            .path("prefill")
                            .path("selection")
                            .path("type")
                            .asText("COST_BASED");
            if ("COST_BASED".equals(type))
                rejectFieldsExcept(
                        selection,
                        "router.roles.prefill.selection",
                        "type",
                        "costExpression",
                        "cacheAffinity");
        }

        JsonNode decodeCostEstimator =
                document.path("router").path("roles").path("decode").path("costEstimator");
        if (decodeCostEstimator.isObject() && decodeCostEstimator.has("expression")) {
            require(
                    decodeCostEstimator.path("expression").isTextual(),
                    "router.roles.decode.costEstimator.expression",
                    "must be a string");
        }
    }

    public static void validate(FlexlbConfig config) {
        require(
                config.getSchemaVersion() == FlexlbConfig.CURRENT_SCHEMA_VERSION,
                "schemaVersion",
                "must equal " + FlexlbConfig.CURRENT_SCHEMA_VERSION);
        require(config.getScheduler() != null, "scheduler", "is required");
        require(config.getScheduler().getType() != null, "scheduler.type", "is required");
        validateNettyMemoryReporter(config.getScheduler().getNettyMemoryReporter());
        require(config.getRouter() != null, "router", "is required");
        require(config.getWorkerRegistry() != null, "workerRegistry", "is required");
        require(config.getObservability() != null, "observability", "is required");
        require(config.getServiceDiscovery() != null, "serviceDiscovery", "is required");
        require(config.getCacheMatching() != null, "cacheMatching", "is required");
        require(config.getOptimizer() != null, "optimizer", "is required");
        require(config.getConsistency() != null, "consistency", "is required");

        if (!config.isDirect()) {
            validateQueue(config.queueScheduler());
        }
        validateRequestLifecycle(config.getRequestLifecycle());
        validateRouting(config.getRouter());
        validateWorkerRegistry(config.getWorkerRegistry());
        validateObservability(config.getObservability());
        validateServiceDiscovery(config.getServiceDiscovery());
        validateCacheMatching(config.getCacheMatching());
        validateOptimizer(config.getOptimizer());
        validateConsistency(config.getConsistency());
        FlexlbConfig.GrpcServerConfig grpc = config.getGrpcServer();
        require(grpc != null, "grpcServer", "is required");
        nonNegative(grpc.getExecutorCoreSize(), "grpcServer.executorCoreSize");
        positive(grpc.getExecutorMaxSize(), "grpcServer.executorMaxSize");
        positive(grpc.getExecutorQueueSize(), "grpcServer.executorQueueSize");
        nonNegative(grpc.getReceiveBudgetBytes(), "grpcServer.receiveBudgetBytes");
        nonNegative(grpc.getMaxReceivingRequests(), "grpcServer.maxReceivingRequests");
        nonNegative(
                grpc.getMaxReceivingControlRequests(), "grpcServer.maxReceivingControlRequests");
        positive(grpc.getReceiveTimeoutMs(), "grpcServer.receiveTimeoutMs");
        positive(grpc.getShutdownQuietPeriodMs(), "grpcServer.shutdownQuietPeriodMs");
        require(
                grpc.getExecutorMaxSize() >= grpc.getExecutorCoreSize(),
                "grpcServer.executorMaxSize",
                "must be at least executorCoreSize");
    }

    private static void validateOrderingShape(JsonNode ordering, JsonNode effectiveOrdering) {
        if (!ordering.isObject()) {
            return;
        }
        rejectFieldsExcept(ordering, "scheduler.ordering", "priority", "policy");
        var priority = ordering.path("priority");
        if (priority.isObject()) {
            boolean enabled = effectiveOrdering.path("priority").path("enabled").asBoolean(false);
            if (enabled) {
                rejectFieldsExcept(
                        priority,
                        "scheduler.ordering.priority",
                        "enabled",
                        "defaultPriority",
                        "preemption");
                validatePreemptionShape(priority.path("preemption"));
            } else {
                rejectFieldsExcept(
                        priority, "scheduler.ordering.priority", "enabled", "defaultPriority");
            }
        }
    }

    private static void rejectFieldsExcept(JsonNode object, String path, String... allowed) {
        java.util.Set<String> names = java.util.Set.of(allowed);
        object.fieldNames()
                .forEachRemaining(
                        field -> {
                            if (!names.contains(field)) {
                                throw new ConfigValidationException(
                                        path + "." + field, "is not supported by the active mode");
                            }
                        });
    }

    private static void validatePreemptionShape(JsonNode preemption) {
        if (!preemption.isObject()
                || !preemption.has("timeoutMs")
                || !preemption.has("allowedVictimStages")) {
            return;
        }
        for (JsonNode stage : preemption.path("allowedVictimStages")) {
            if (PreemptionStage.DECODE_ENGINE_OWNED.name().equals(stage.asText())) {
                return;
            }
        }
        throw new ConfigValidationException(
                "scheduler.ordering.priority.preemption.timeoutMs",
                "is supported only when DECODE_ENGINE_OWNED is enabled");
    }

    private static void validateNettyMemoryReporter(NettyMemoryReporterConfig memory) {
        String path = "scheduler.nettyMemoryReporter";
        require(memory != null, path, "is required");
        require(memory.getIntervalMs() >= 1_000L, path + ".intervalMs", "must be at least 1000 ms");
        var capture = memory.getAutoCapture();
        require(capture != null, path + ".autoCapture", "is required");
        positive(capture.getThresholdBytes(), path + ".autoCapture.thresholdBytes");
        require(
                capture.getCooldownMs() >= 1_000L,
                path + ".autoCapture.cooldownMs",
                "must be at least 1000 ms");
        require(
                !capture.isEnabled() || memory.isEnabled(),
                path + ".autoCapture.enabled",
                "requires nettyMemoryReporter.enabled=true");
    }

    private static void require(boolean condition, String field, String message) {
        if (!condition) {
            throw new ConfigValidationException(field, message);
        }
    }

    private static void positive(long value, String field) {
        require(value > 0, field, "must be greater than zero");
    }

    private static void validateQueue(SchedulerConfig queue) {
        positive(queue.getCapacityCheckIntervalMs(), "scheduler.capacityCheckIntervalMs");
        require(
                Double.isFinite(queue.getScanBudgetMultiplier())
                        && queue.getScanBudgetMultiplier() >= 1.0,
                "scheduler.scanBudgetMultiplier",
                "must be finite and at least 1.0");
        require(queue.getOrdering() != null, "scheduler.ordering", "is required for QUEUE");
        QueueOrderingConfig ordering = queue.getOrdering();
        require(ordering.getPriority() != null, "scheduler.ordering.priority", "is required");
        require(
                ordering.getPolicy() != null && ordering.getPolicy().getType() != null,
                "scheduler.ordering.policy.type",
                "is required");
        if (ordering.getPriority().isEnabled()) {
            range(
                    ordering.getPriority().getDefaultPriority(),
                    PriorityNormalizer.MIN_PRIORITY,
                    PriorityNormalizer.MAX_PRIORITY,
                    "scheduler.ordering.priority.defaultPriority");
            PreemptionConfig preemption = ordering.getPriority().getPreemption();
            if (preemption != null) {
                require(
                        preemption.getAllowedPreemptionStages() != null
                                && !preemption.getAllowedPreemptionStages().isEmpty(),
                        "scheduler.ordering.priority.preemption.allowedVictimStages",
                        "must contain at least one stage when preemption is configured");
                positive(
                        preemption.getTimeoutMs(),
                        "scheduler.ordering.priority.preemption.timeoutMs");
            }
        } else {
            require(
                    ordering.getPriority().getPreemption() == null,
                    "scheduler.ordering.priority.preemption",
                    "is supported only with PRIORITY");
        }
        validatePrefillDispatch(queue.getPrefillDispatch());
    }

    private static void range(long value, long minimum, long maximum, String field) {
        require(
                value >= minimum && value <= maximum,
                field,
                "must be in [" + minimum + ", " + maximum + "]");
    }

    private static void range(double value, double minimum, double maximum, String field) {
        require(
                Double.isFinite(value) && value >= minimum && value <= maximum,
                field,
                "must be finite and in [" + minimum + ", " + maximum + "]");
    }

    private static void validatePrefillDispatch(PrefillDispatchConfig dispatch) {
        String path = "scheduler.prefillDispatch";
        require(dispatch != null, path, "is required for QUEUE");
        require(dispatch.getPolicy() != null, path + ".policy", "is required");
        require(dispatch.getQueueOrder() != null, path + ".queueOrder", "is required");
        positive(dispatch.getDecisionBatchSize(), path + ".decisionBatchSize");
        long assignmentTtlMs = dispatch.getAssignmentTtlMs();
        require(
                assignmentTtlMs == -1L || assignmentTtlMs > 0L,
                path + ".assignmentTtlMs",
                "must be -1 (disabled) or greater than zero");
        var smooth = dispatch.getSmooth();
        require(smooth != null, path + ".smooth", "is required");
        if (smooth.getBatchTokens() != null) {
            positive(smooth.getBatchTokens(), path + ".smooth.batchTokens");
        }
        range(smooth.getSafetyFloorRatio(), 0.0, 1.0, path + ".smooth.safetyFloorRatio");
        range(smooth.getLeadTimeRatio(), 0.0, 1.0, path + ".smooth.leadTimeRatio");
        nonNegative(smooth.getMinLeadTimeMs(), path + ".smooth.minLeadTimeMs");
        require(
                Double.isFinite(smooth.getEwmaAlpha())
                        && smooth.getEwmaAlpha() > 0.0
                        && smooth.getEwmaAlpha() <= 1.0,
                path + ".smooth.ewmaAlpha",
                "must be finite and in (0.0, 1.0]");
        positive(smooth.getMaxWaitingRequests(), path + ".smooth.maxWaitingRequests");
    }

    private static void nonNegative(long value, String field) {
        require(value >= 0, field, "must be non-negative");
    }

    private static void validateRouting(RoutingConfig routing) {
        require(routing.getRoles() != null, "router.roles", "is required");
        require(routing.getRoles().getEncoder() != null, "router.roles.encoder", "is required");
        positive(
                routing.getRoles().getEncoder().getMaxRequests(),
                "router.roles.encoder.maxRequests");
        PrefillConfig prefill = routing.getRoles().getPrefill();
        require(prefill != null, "router.roles.prefill", "is required");
        require(prefill.getSelection() != null, "router.roles.prefill.selection", "is required");
        require(
                prefill.getSelection().getType() != null,
                "router.roles.prefill.selection.type",
                "is required");
        require(prefill.getAdmission() != null, "router.roles.prefill.admission", "is required");
        positive(
                prefill.getAdmission().getMaxInflightRequests(),
                "router.roles.prefill.admission.maxInflightRequests");
        if (prefill.getAdmission().getMaxPendingComputeTokens() != null) {
            positive(
                    prefill.getAdmission().getMaxPendingComputeTokens(),
                    "router.roles.prefill.admission.maxPendingComputeTokens");
        }
        range(prefill.getRemoteDiscount(), 0, 1, "router.roles.prefill.remoteDiscount");
        try {
            new org.flexlb.util.formula.PrefillTimePredictor(
                    prefill.getSelection().getCostExpression());
        } catch (IllegalArgumentException error) {
            throw new ConfigValidationException(
                    "router.roles.prefill.selection.costExpression",
                    "contains an invalid formula: " + error.getMessage(),
                    error);
        }
        CacheAffinityConfig affinity = prefill.getSelection().getCacheAffinity();
        if (affinity != null) {
            range(
                    affinity.getMinPrefixHitPercent(),
                    0,
                    RoutingConfig.PERCENTAGE_SCALE,
                    "router.roles.prefill.selection.cacheAffinity.minPrefixHitPercent");
        }

        require(routing.getRoles().getDecode() != null, "router.roles.decode", "is required");
        DecodeCostEstimatorConfig costEstimator = routing.getRoles().getDecode().getCostEstimator();
        require(costEstimator != null, "router.roles.decode.costEstimator", "is required");
        require(
                costEstimator.getExpression() != null && !costEstimator.getExpression().isBlank(),
                "router.roles.decode.costEstimator.expression",
                "must not be blank");
        DecodeCostFormula costFormula;
        try {
            costFormula = costEstimator.compiledFormula();
        } catch (IllegalArgumentException error) {
            throw new ConfigValidationException(
                    "router.roles.decode.costEstimator.expression",
                    "contains an invalid formula: " + error.getMessage(),
                    error);
        }
        DecodeAvailabilityConfig decodeAvailability =
                routing.getRoles().getDecode().getAvailability();
        require(decodeAvailability != null, "router.roles.decode.availability", "is required");
        long maxKvUsagePercent = decodeAvailability.getMaxKvUsagePercent();
        require(
                maxKvUsagePercent == -1L
                        || (maxKvUsagePercent >= 1L
                                && maxKvUsagePercent <= RoutingConfig.PERCENTAGE_SCALE),
                "router.roles.decode.availability.maxKvUsagePercent",
                "must be -1 or in [1, " + (long) RoutingConfig.PERCENTAGE_SCALE + "]");
        Long maxEngineRequests = decodeAvailability.getMaxEngineRequests();
        if (maxEngineRequests != null) {
            require(
                    maxEngineRequests == -1L || maxEngineRequests > 0L,
                    "router.roles.decode.availability.maxEngineRequests",
                    "must be -1 or > 0");
        }
        Long maxRunningStreamSize = decodeAvailability.getMaxRunningStreamSize();
        if (maxRunningStreamSize != null) {
            require(
                    maxRunningStreamSize == -1L || maxRunningStreamSize > 0L,
                    "router.roles.decode.availability.maxRunningStreamSize",
                    "must be -1 or > 0");
        }
        if (costFormula.requiresMaxRunningSize()) {
            boolean hasRunningLimit =
                    (maxRunningStreamSize != null && maxRunningStreamSize > 0L)
                            || (maxEngineRequests != null && maxEngineRequests > 0L);
            require(
                    hasRunningLimit,
                    "router.roles.decode.availability.maxRunningStreamSize",
                    "or maxEngineRequests must be positive when costEstimator.expression uses max_running_size");
        }
        if (routing.getGroupSelector() != null) {
            TrafficPolicyConfig.validate(routing.getGroupSelector());
        }
    }

    private static void validateRequestLifecycle(RequestLifecycleConfig lifecycle) {
        require(lifecycle != null, "requestLifecycle", "is required");
        positive(lifecycle.getDispatchTimeoutMs(), "requestLifecycle.dispatchTimeoutMs");
        positive(lifecycle.getInactivityTimeoutMs(), "requestLifecycle.inactivityTimeoutMs");
        require(
                Double.isFinite(lifecycle.getEngineVisibilityMultiplier())
                        && lifecycle.getEngineVisibilityMultiplier() >= 1.0,
                "requestLifecycle.engineVisibilityMultiplier",
                "must be finite and at least 1.0");
    }

    private static void validateWorkerRegistry(WorkerRegistryConfig workers) {
        require(workers.getHealth() != null, "workerRegistry.health", "is required");
        positive(
                workers.getHealth().getStatusPollIntervalMs(),
                "workerRegistry.health.statusPollIntervalMs");
        positive(
                workers.getHealth().getStatusRpcTimeoutMs(),
                "workerRegistry.health.statusRpcTimeoutMs");
        positive(
                workers.getHealth().getCleanupIntervalMs(),
                "workerRegistry.health.cleanupIntervalMs");
        require(workers.getCacheStatus() != null, "workerRegistry.cacheStatus", "is required");
        positive(
                workers.getCacheStatus().getTargetDiffSize(),
                "workerRegistry.cacheStatus.targetDiffSize");
        positive(
                workers.getCacheStatus().getMinRefreshIntervalMs(),
                "workerRegistry.cacheStatus.minRefreshIntervalMs");
        require(
                workers.getCacheStatus().getMaxRefreshIntervalMs()
                        >= workers.getCacheStatus().getMinRefreshIntervalMs(),
                "workerRegistry.cacheStatus.maxRefreshIntervalMs",
                "must be greater than or equal to minRefreshIntervalMs");
    }

    private static void validateObservability(ObservabilityConfig observability) {
        require(observability.getLogging() != null, "observability.logging", "is required");
        require(
                observability.getLogging().getLevel() != null,
                "observability.logging.level",
                "is required");
        require(observability.getCacheHit() != null, "observability.cacheHit", "is required");
        ObservabilityConfig.CacheHitConfig cacheHit = observability.getCacheHit();
        require(
                cacheHit.getRecentKeyWindow() != null,
                "observability.cacheHit.recentKeyWindow",
                "is required");
        positive(
                cacheHit.getRecentKeyWindow().getDurationMs(),
                "observability.cacheHit.recentKeyWindow.durationMs");
        positive(
                cacheHit.getRecentKeyWindow().getMaxKeyOccurrences(),
                "observability.cacheHit.recentKeyWindow.maxKeyOccurrences");
        if (cacheHit.getTheoryLog() != null) {
            require(
                    cacheHit.getTheoryLog().getPath() != null
                            && !cacheHit.getTheoryLog().getPath().isBlank(),
                    "observability.cacheHit.theoryLog.path",
                    "must not be blank");
        }
    }

    private static void validateServiceDiscovery(DiscoveryClientSettings serviceDiscovery) {
        positive(serviceDiscovery.getConnectTimeoutMs(), "serviceDiscovery.connectTimeoutMs");
        positive(serviceDiscovery.getReadTimeoutMs(), "serviceDiscovery.readTimeoutMs");
        positive(serviceDiscovery.getPollIntervalMs(), "serviceDiscovery.pollIntervalMs");
        positive(serviceDiscovery.getMaxIdleConnections(), "serviceDiscovery.maxIdleConnections");
        positive(serviceDiscovery.getKeepAliveDurationMs(), "serviceDiscovery.keepAliveDurationMs");
    }

    private static void validateCacheMatching(CacheMatchingConfig cacheMatching) {
        if (!(cacheMatching instanceof KvcmCacheMatchingConfig kvcm)) {
            return;
        }
        positive(kvcm.getRequestTimeoutMs(), "cacheMatching.requestTimeoutMs");
        positive(kvcm.getLeaderRefreshIntervalMs(), "cacheMatching.leaderRefreshIntervalMs");
        positive(kvcm.getHeartbeatFailureThreshold(), "cacheMatching.heartbeatFailureThreshold");
        positive(kvcm.getQueryFailureThreshold(), "cacheMatching.queryFailureThreshold");
        nonNegative(kvcm.getMaxQueryRetryCount(), "cacheMatching.maxQueryRetryCount");
        positive(kvcm.getRecoverySuccessThreshold(), "cacheMatching.recoverySuccessThreshold");
        nonNegative(kvcm.getGlobalKvsHostCount(), "cacheMatching.globalKvsHostCount");
        require(
                kvcm.getLocalStandby() != null,
                "cacheMatching.localStandby",
                "is required for KVCM");
        validateLocalStandby(kvcm.getLocalStandby());
    }

    private static void validateLocalStandby(LocalStandbyConfig localStandby) {
        positive(localStandby.getTtlMs(), "cacheMatching.localStandby.ttlMs");
        positive(localStandby.getMinimumTtlMs(), "cacheMatching.localStandby.minimumTtlMs");
        require(
                localStandby.getMinimumTtlMs() <= localStandby.getTtlMs(),
                "cacheMatching.localStandby.minimumTtlMs",
                "must be less than or equal to ttlMs");
        require(
                Double.isFinite(localStandby.getTtlReductionStartRatio())
                        && localStandby.getTtlReductionStartRatio() >= 0
                        && localStandby.getTtlReductionStartRatio() <= 1,
                "cacheMatching.localStandby.ttlReductionStartRatio",
                "must be finite and in [0, 1]");
        positive(localStandby.getMaximumEntries(), "cacheMatching.localStandby.maximumEntries");
        require(
                Double.isFinite(localStandby.getCapacityMultiplier())
                        && localStandby.getCapacityMultiplier() >= 1,
                "cacheMatching.localStandby.capacityMultiplier",
                "must be finite and greater than or equal to 1");
        positive(
                localStandby.getAsyncQueueCapacity(),
                "cacheMatching.localStandby.asyncQueueCapacity");
    }

    private static void validateOptimizer(OptimizerRuntimeConfig optimizer) {
        positive(optimizer.getDiscoveryPollIntervalMs(), "optimizer.discoveryPollIntervalMs");
    }

    private static void validateConsistency(ConsistencyConfig consistency) {
        if (!(consistency instanceof ZookeeperConsistencyConfig zookeeper)) {
            return;
        }
        require(
                zookeeper.getConnectString() != null && !zookeeper.getConnectString().isBlank(),
                "consistency.connectString",
                "must not be blank for ZOOKEEPER");
        positive(zookeeper.getSessionTimeoutMs(), "consistency.sessionTimeoutMs");
        positive(zookeeper.getConnectionTimeoutMs(), "consistency.connectionTimeoutMs");
        positive(zookeeper.getMasterRefreshIntervalMs(), "consistency.masterRefreshIntervalMs");
    }
}
