package org.flexlb.balance.schedule;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Keeps global resource shutdown out of the scheduler interface.
 */
class SchedulingLifecycleTest {
    @Test
    void schedulerDoesNotExposeGlobalShutdown() {
        assertThrows(
                NoSuchMethodException.class,
                () -> RequestLifecycle.class.getMethod("shutdown", long.class));
    }

    @Test
    void localShutdownCancelsOnlyItsRequestsAndLeavesSharedResourcesOpen() {
        var requests = org.mockito.Mockito.mock(RequestRepository.class);
        var tasks = org.mockito.Mockito.mock(java.util.concurrent.ExecutorService.class);
        var timer = org.mockito.Mockito.mock(ExpirationTimer.class);
        var dispatcher = org.mockito.Mockito.mock(EngineRequestCanceller.class);
        var responses = org.mockito.Mockito.mock(ResponseDispatcher.class);
        var endpoints = org.mockito.Mockito.mock(org.flexlb.worker.endpoint.EndpointRegistry.class);
        var tracker = org.mockito.Mockito.mock(RouteExecutionTracker.class);
        var lifecycle =
                org.mockito.Mockito.spy(
                        new RequestLifecycle(
                                requests,
                                timer,
                                responses,
                                tracker,
                                org.mockito.Mockito.mock(
                                        org.flexlb.balance.requestlog.TheoryCacheHitReporter
                                                .class)));
        var other = org.mockito.Mockito.mock(RequestLifecycle.class);
        var ownRequest = org.mockito.Mockito.mock(RequestContext.class);
        var otherRequest = org.mockito.Mockito.mock(RequestContext.class);
        org.mockito.Mockito.when(
                        requests.snapshotActiveForOwner(
                                org.mockito.ArgumentMatchers.same(lifecycle),
                                org.mockito.ArgumentMatchers.any()))
                .thenAnswer(
                        call -> {
                            java.util.function.Predicate<RequestContext> filter =
                                    call.getArgument(1);
                            return java.util.List.of(ownRequest).stream().filter(filter).toList();
                        });
        org.mockito.Mockito.doReturn(null)
                .when(lifecycle)
                .cancel(ownRequest, CancelReason.SHUTDOWN);

        lifecycle.cancelActiveRequestsOnShutdown();

        org.mockito.Mockito.verify(lifecycle).cancel(ownRequest, CancelReason.SHUTDOWN);
        org.mockito.Mockito.verify(lifecycle, org.mockito.Mockito.never())
                .cancel(otherRequest, CancelReason.SHUTDOWN);
        org.mockito.Mockito.verify(requests, org.mockito.Mockito.never()).stopAccepting();
        org.mockito.Mockito.verify(requests, org.mockito.Mockito.never()).closeRegistration();
        org.mockito.Mockito.verifyNoInteractions(
                other, tasks, timer, dispatcher, responses, endpoints, tracker);
    }
}
