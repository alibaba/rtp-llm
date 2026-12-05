package org.flexlb.sync.weight;

import io.micrometer.core.instrument.util.NamedThreadFactory;
import org.flexlb.config.ConfigService;
import org.flexlb.config.EmbeddingWeightConfig;
import org.flexlb.config.ModelMetaConfig;
import org.flexlb.dao.embedding.EmbeddingWeightSnapshot;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.sync.status.WorkerDirectory;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import javax.annotation.PreDestroy;
import java.util.Collection;
import java.util.Objects;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Periodically computes and serves immutable auto-weighted backend snapshots for separated
 * Embedding frontends.
 */
@Service
public final class EmbeddingWeightSnapshotService {
    private static final Logger logger = LoggerFactory.getLogger("syncLogger");

    private final WorkerDirectory workerDirectory;
    private final String modelName;
    private final EmbeddingWeightConfig config;
    private final AutoWeightCalculator calculator;
    private final AtomicReference<EmbeddingWeightSnapshot> latestSnapshot;
    private final ScheduledExecutorService scheduler;

    public EmbeddingWeightSnapshotService(
            WorkerDirectory workerDirectory,
            ModelMetaConfig modelMetaConfig,
            ConfigService configService) {
        this.workerDirectory = Objects.requireNonNull(workerDirectory, "workerDirectory");
        this.modelName =
                modelMetaConfig != null && modelMetaConfig.modelName() != null
                        ? modelMetaConfig.modelName()
                        : "";
        this.config = configService.loadBalanceConfig().getEmbeddingWeight();
        this.calculator = new AutoWeightCalculator(this.config);
        this.latestSnapshot =
                new AtomicReference<>(
                        EmbeddingWeightSnapshot.empty(this.modelName, this.config.getSnapshotTtlMs()));

        if (this.config.isEnabled()) {
            ScheduledThreadPoolExecutor executor =
                    new ScheduledThreadPoolExecutor(
                            1, new NamedThreadFactory("embedding-weight-snapshot"));
            executor.setRemoveOnCancelPolicy(true);
            executor.scheduleAtFixedRate(
                    this::refreshSafely,
                    0L,
                    this.config.getRefreshIntervalMs(),
                    TimeUnit.MILLISECONDS);
            this.scheduler = executor;
        } else {
            this.scheduler = null;
        }
    }

    public EmbeddingWeightSnapshot getSnapshot() {
        return latestSnapshot.get();
    }

    public String getModelName() {
        return modelName;
    }

    public EmbeddingWeightSnapshot refreshNow() {
        Collection<WorkerStatus> workers = workerDirectory.statusSnapshot(RoleType.PDFUSION).values();
        EmbeddingWeightSnapshot snapshot =
                calculator.compute(modelName, workers, System.currentTimeMillis());
        latestSnapshot.set(snapshot);
        return snapshot;
    }

    private void refreshSafely() {
        try {
            refreshNow();
        } catch (Throwable t) {
            logger.warn("Failed to refresh embedding auto-weight snapshot", t);
        }
    }

    @PreDestroy
    public void destroy() {
        if (scheduler != null) {
            scheduler.shutdownNow();
        }
    }
}
