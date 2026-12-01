package org.flexlb.config;

import org.flexlb.dao.route.RoleType;
import org.flexlb.discovery.ServiceDiscoveryType;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class EndpointCompatibilityTest {
    private ModelMetaConfig config(String fields) {
        return new ModelMetaConfig("""
                {"service_id":"aigc.text-generation.generation.test","role_endpoints":[{
                 "group":"group","vit_endpoint":{"address":"vit","protocol":"http",%s}}]}
                """.formatted(fields));
    }

    @Test
    void explicitDiscoveryWinsInBothFieldOrders() {
        String legacy = "\"type\":\"VipServer\"";
        String explicit = "\"discovery\":{\"type\":\"static-env\"}";
        for (String fields : java.util.List.of(legacy + "," + explicit, explicit + "," + legacy)) {
            var endpoint = config(fields).getServiceRoute().getRoleEndpoints(RoleType.VIT).getFirst();
            assertEquals(ServiceDiscoveryType.STATIC_ENV, endpoint.getDiscovery().getType());
        }
        assertEquals(ServiceDiscoveryType.VIPSERVER,
                config(legacy).getServiceRoute().getRoleEndpoints(RoleType.VIT).getFirst().getDiscovery().getType());
    }

    @Test
    void rejectsAmbiguousVitAndUnknownLegacyConfiguration() {
        assertThrows(IllegalArgumentException.class,
                () -> config("\"worker_status_port\":9000,\"multi_engine_num\":2"));
        assertThrows(IllegalArgumentException.class, () -> config("\"type\":\"typo\""));
    }
}
