package org.flexlb.balance.strategy;

import io.grpc.Status;
import org.flexlb.balance.endpoint.EndpointRegistry.PrefillRoutingEntry;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.cache.match.localstandby.LocalStandbyCacheManager;
import org.flexlb.config.CacheMatchConfiguration;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.engine.grpc.client.KvcmGrpcClient;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.Mockito.*;

class KvcmRoutingCacheTest {
    private final KvcmGrpcClient client = mock(KvcmGrpcClient.class);
    private final LocalStandbyCacheManager standby = mock(LocalStandbyCacheManager.class);
    private final KvcmRoutingCache cache = new KvcmRoutingCache(mock(CacheMatchConfiguration.class), client, standby);
    private final List<Long> keys = List.of(1L, 2L, 3L, 4L);
    private final List<PrefillRoutingEntry> candidates = List.of(worker(0), worker(1));

    private static PrefillRoutingEntry worker(int index) {
        WorkerStatus worker = WorkerStatus.createDiscovered(RoleType.PREFILL,
                new WorkerStatus.TopologySnapshot("g", "127.0.0.1", 8000, 8001, "", 9000 + index, index, 2, ""));
        PrefillEndpoint endpoint = mock(PrefillEndpoint.class);
        when(endpoint.getStatus()).thenReturn(worker);
        return new PrefillRoutingEntry(worker.getIpPort(), endpoint);
    }

    private BalanceContext request() {
        BalanceContext context = new BalanceContext(new FlexlbConfig());
        Request request = new Request();
        request.setRequestId("id");
        request.setCacheKeyBlockSize(16);
        request.setBlockCacheKeys(keys);
        context.setRequest(request);
        return context;
    }

    @Test
    void sharedPhysicalMatchCannotSelectTheOtherEngine() {
        when(client.findMatchingEngines("id", keys, 16, RoleType.PREFILL, "g"))
                .thenReturn(Map.of("127.0.0.1:8000", new HostCacheMatch(4, 4),
                        "127.0.0.1:8000@0", new HostCacheMatch(1, 3)));
        assertEquals(Map.of("127.0.0.1:8000@0", 1.4), cache.match(request(), RoleType.PREFILL, "g", candidates));
        verifyNoInteractions(standby);
    }

    @Test
    void transportFailureUsesOnlyTheStandbyLogicalMatch() {
        when(client.findMatchingEngines("id", keys, 16, RoleType.PREFILL, "g"))
                .thenThrow(Status.UNAVAILABLE.asRuntimeException());
        when(standby.findMatchingEngines(keys, RoleType.PREFILL, "g"))
                .thenReturn(Map.of("127.0.0.1:8000@1", 2));
        assertEquals(Map.of("127.0.0.1:8000@1", 2.0), cache.match(request(), RoleType.PREFILL, "g", candidates));
    }
}
