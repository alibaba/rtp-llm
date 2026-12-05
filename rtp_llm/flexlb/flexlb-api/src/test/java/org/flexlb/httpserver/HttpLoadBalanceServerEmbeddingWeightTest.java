package org.flexlb.httpserver;

import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.scheduler.RequestScheduler;
import org.flexlb.config.ConfigService;
import org.flexlb.consistency.LBStatusConsistencyService;
import org.flexlb.dao.embedding.EmbeddingWeightSnapshot;
import org.flexlb.dao.embedding.EmbeddingWeightTarget;
import org.flexlb.sync.status.WorkerDirectory;
import org.flexlb.sync.synchronizer.MasterEngineSynchronizer;
import org.flexlb.sync.weight.EmbeddingWeightSnapshotService;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.test.web.reactive.server.WebTestClient;

import java.util.List;

import static org.mockito.Mockito.RETURNS_DEEP_STUBS;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

class HttpLoadBalanceServerEmbeddingWeightTest {

    @Test
    void servesSnapshotSupports304AndValidatesModel() {
        EmbeddingWeightSnapshotService snapshotService =
                mock(EmbeddingWeightSnapshotService.class);
        EmbeddingWeightSnapshot snapshot =
                new EmbeddingWeightSnapshot(
                        "mainse_sku_relevance_llm_v2",
                        42L,
                        1_700_000_000_000L,
                        15_000L,
                        List.of(
                                new EmbeddingWeightTarget(
                                        "10.0.0.1:29437",
                                        "10.0.0.1:29430",
                                        "na175_MI308X",
                                        1.52,
                                        "ACTIVE",
                                        new EmbeddingWeightTarget.Metrics(3.57, 0.28, 0.1, 100L))));
        when(snapshotService.getSnapshot()).thenReturn(snapshot);

        HttpLoadBalanceServer server =
                new HttpLoadBalanceServer(
                        mock(LBStatusConsistencyService.class),
                        mock(ConfigService.class, RETURNS_DEEP_STUBS),
                        mock(RequestScheduler.class),
                        mock(EndpointRegistry.class),
                        mock(WorkerDirectory.class),
                        mock(MasterEngineSynchronizer.class),
                        new ServerScheduleLatencyRecorder(),
                        snapshotService);
        WebTestClient client =
                WebTestClient.bindToRouterFunction(server.loadBalancePrefill()).build();

        client.get()
                .uri("/rtp_llm/embedding/weight_snapshot?model=mainse_sku_relevance_llm_v2")
                .accept(MediaType.APPLICATION_JSON)
                .exchange()
                .expectStatus()
                .isOk()
                .expectBody()
                .jsonPath("$.model")
                .isEqualTo("mainse_sku_relevance_llm_v2")
                .jsonPath("$.version")
                .isEqualTo(42)
                .jsonPath("$.targets[0].address")
                .isEqualTo("10.0.0.1:29437")
                .jsonPath("$.targets[0].weight")
                .isEqualTo(1.52);

        client.get()
                .uri("/rtp_llm/embedding/weight_snapshot?since_version=42")
                .exchange()
                .expectStatus()
                .isEqualTo(HttpStatus.NOT_MODIFIED);

        client.get()
                .uri("/rtp_llm/embedding/weight_snapshot?model=wrong_model")
                .exchange()
                .expectStatus()
                .isNotFound();
    }

    @Test
    void returnsServiceUnavailableWhenSnapshotServiceMissing() {
        HttpLoadBalanceServer server =
                new HttpLoadBalanceServer(
                        mock(LBStatusConsistencyService.class),
                        mock(ConfigService.class, RETURNS_DEEP_STUBS),
                        mock(RequestScheduler.class),
                        mock(EndpointRegistry.class),
                        mock(WorkerDirectory.class),
                        mock(MasterEngineSynchronizer.class),
                        new ServerScheduleLatencyRecorder());
        WebTestClient client =
                WebTestClient.bindToRouterFunction(server.loadBalancePrefill()).build();

        client.get()
                .uri("/rtp_llm/embedding/weight_snapshot")
                .exchange()
                .expectStatus()
                .isEqualTo(HttpStatus.SERVICE_UNAVAILABLE);
    }
}
