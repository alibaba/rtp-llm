package org.flexlb.balance.schedule;

import org.flexlb.balance.request.Response;
import org.flexlb.worker.endpoint.AdmissionRejectReason;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.status.DebugInfo;
import org.flexlb.worker.status.ServerStatus;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;

/**
 * Checks error response factories and deep copying of server status snapshots.
 */
class ResponseCopyTest {
    @Test
    void responseErrorFactoryPreservesErrorDetails() {
        StrategyErrorType type = StrategyErrorType.DISPATCH_FAILED;
        Response failure = Response.buildErrorResponse(type, "delivery failed");
        assertFalse(failure.isSuccess());
        assertEquals(type.getErrorCode(), failure.getCode());
        assertEquals(type.buildErrorMessage("delivery failed"), failure.getErrorMessage());
        assertEquals(AdmissionRejectReason.UNSPECIFIED, failure.getAdmissionRejectReason());
        assertEquals(
                type.buildErrorMessage(null),
                Response.buildErrorResponse(type, null).getErrorMessage());
    }

    @Test
    void copiesSelectedLogicalEngineIdentity() {
        ServerStatus sourceStatus = new ServerStatus();
        sourceStatus.setServerIp("10.0.0.8");
        sourceStatus.setHttpPort(8080);
        sourceStatus.setSelectedEngineIndex(1, 2);

        ServerStatus copy = ServerStatus.copyOf(sourceStatus);

        assertEquals(1, copy.getEngineIndex());
        assertEquals(
                2,
                (int)
                        org.springframework.test.util.ReflectionTestUtils.getField(
                                copy, "routingMultiEngineNum"));
        assertEquals("10.0.0.8:8080@1", copy.getLogicalIpPort());
    }

    @Test
    void preservesNullSourcesAndNestedValues() {
        assertNull(ServerStatus.copyOf(null));
        assertNull(DebugInfo.copyOf(null));
        assertNull(ServerStatus.copyOf(new ServerStatus()).getDebugInfo());
    }
}
