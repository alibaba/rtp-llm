package org.flexlb.balance.schedule;

import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.DecodeResources;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Verifies that failed resource cleanup ends the placement attempt and reports its failure.
 */
class RoutingCleanupTest {
    @Test
    void selectionCompletionFailureIsPropagatedToTheCaller() {
        var context = RequestProtocolTestSupport.context(SchedulingTestConfig.newConfig(), 3L);
        var handle = RequestProtocolTestSupport.admissionHandle(context);
        var route = mock(RequestRoute.class);
        when(route.requestId()).thenReturn(context.getRequestId());
        var failure = new IllegalStateException("completion failed");
        var owner = RequestProtocolTestSupport.placementLifecycle(handle);
        owner.cancel(context, CancelReason.CLIENT_CANCELLED);
        doThrow(failure).when(owner).endSelection(any(), any());

        assertSame(
                failure,
                assertThrows(IllegalStateException.class, () -> owner.commitRoute(handle, route)));
    }

    @Test
    void cleanupFailureFinishesAdmissionAsFailed() {
        var context = RequestProtocolTestSupport.context(SchedulingTestConfig.newConfig(), 2L);
        var route = mock(RequestRoute.class);
        when(route.requestId()).thenReturn(context.getRequestId());
        var endpoint = mock(DecodeEndpoint.class);
        var reservation = new DecodeEndpoint.RequestRegistration(1L, String.valueOf(2L));
        var failure = new IllegalStateException("cleanup failed");
        var handle = RequestProtocolTestSupport.admissionHandle(context);
        var owner = RequestProtocolTestSupport.placementLifecycle(handle);
        when(route.prefillEndpoint()).thenReturn(mock(PrefillEndpoint.class));
        when(route.decodeEndpoint()).thenReturn(endpoint);
        when(route.decodeRegistration()).thenReturn(reservation);
        when(endpoint.registrationState(reservation))
                .thenReturn(DecodeResources.RegistrationState.UNCONFIRMED);
        owner.cancel(context, CancelReason.CLIENT_CANCELLED);
        doThrow(failure).when(endpoint).rollbackSelection(reservation);

        assertSame(
                failure,
                assertThrows(IllegalStateException.class, () -> owner.commitRoute(handle, route)));

        verify(owner).endSelection(org.mockito.ArgumentMatchers.same(handle), any());
        verify(owner, never())
                .endSelection(
                        org.mockito.ArgumentMatchers.same(handle),
                        org.mockito.ArgumentMatchers.isNull());
    }
}
