package org.flexlb.api;

import org.flexlb.balance.schedule.EngineRequestCanceller;
import org.flexlb.balance.schedule.ExpirationTimer;
import org.flexlb.balance.schedule.RequestLifecycle;
import org.flexlb.balance.schedule.RequestRepository;
import org.flexlb.balance.schedule.RequestScheduler;
import org.flexlb.balance.schedule.ResponseDispatcher;
import org.flexlb.balance.schedule.RouteExecutionTracker;
import org.flexlb.balance.schedule.SchedulerTestServices;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.junit.jupiter.api.Test;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.inOrder;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;

/**
 * Verifies shared scheduling shutdown, including cleanup failures and real in-flight work.
 */
class SchedulingResourceShutdownTest {
    @Test
    void stopsSchedulingBeforeSettlementAndClosesAllExecutorsAfterSettlement() {
        var f = new Fixture(mock(java.util.concurrent.ExecutorService.class));
        f.lifecycle.offline();
        assertTrue(f.requests.isClosed());
        var order =
                inOrder(
                        f.scheduler,
                        f.requestLifecycle,
                        f.executions,
                        f.endpoints,
                        f.deadlines,
                        f.tasks,
                        f.dispatcher,
                        f.completions);
        order.verify(f.scheduler).close();
        order.verify(f.dispatcher).awaitStops();
        order.verify(f.executions).awaitWork();
        order.verify(f.endpoints).close();
        order.verify(f.deadlines).close();
        order.verify(f.executions).awaitWork();
        order.verify(f.requestLifecycle).closeRemainingRequestsOnShutdown();
        order.verify(f.executions).awaitWork();
        order.verify(f.dispatcher).awaitStops();
        order.verify(f.tasks).close();
        order.verify(f.completions).close();
        order.verify(f.requestLifecycle).throwIfRequestFailed();
        f.lifecycle.offline();
        verify(f.scheduler).close();
    }

    @Test
    void cleanupFailureStillClosesExecutorsAndIsReported() {
        var f = new Fixture(mock(java.util.concurrent.ExecutorService.class));
        var first = new IllegalStateException("endpoint release failed");
        var second = new IllegalArgumentException("completion close failed");
        doThrow(first).when(f.endpoints).close();
        doThrow(second).when(f.completions).close();
        assertSame(first, assertThrows(IllegalStateException.class, () -> f.lifecycle.offline()));
        assertArrayEquals(new Throwable[] {second}, first.getSuppressed());
        verify(f.tasks).close();
        verify(f.requestLifecycle).throwIfRequestFailed();
    }

    @Test
    void waitsForRealRequestWorkBeforeClosingEndpoints() throws Exception {
        var tasks = java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor();
        var f = new Fixture(tasks);
        var entered = new CountDownLatch(1);
        var release = new CountDownLatch(1);
        SchedulerTestServices.submitRequestWork(
                f.executions,
                () -> {
                    entered.countDown();
                    try {
                        release.await();
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                });
        assertTrue(entered.await(2, TimeUnit.SECONDS));
        var shutdown = CompletableFuture.runAsync(() -> f.lifecycle.offline());
        try {
            assertThrows(TimeoutException.class, () -> shutdown.get(100, TimeUnit.MILLISECONDS));
            verify(f.endpoints, never()).close();
            verify(f.requestLifecycle, never()).closeRemainingRequestsOnShutdown();
            verify(f.completions, never()).close();
        } finally {
            release.countDown();
            shutdown.get(3, TimeUnit.SECONDS);
            tasks.close();
        }
        verify(f.requestLifecycle).closeRemainingRequestsOnShutdown();
        verify(f.completions).close();
    }

    @Test
    void rejectsShutdownFromAnOwnedTaskBeforeClosingAdmission() throws Exception {
        var tasks = java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor();
        var f = new Fixture(tasks);
        var result = new CompletableFuture<Throwable>();
        try {
            SchedulerTestServices.submitRequestWork(
                    f.executions,
                    () -> {
                        try {
                            f.lifecycle.offline();
                            result.complete(null);
                        } catch (Throwable failure) {
                            result.complete(failure);
                        }
                    });
            assertInstanceOf(IllegalStateException.class, result.get(2, TimeUnit.SECONDS));
            assertFalse(f.requests.isClosed());
            verify(f.scheduler, never()).close();
            f.lifecycle.offline();
        } finally {
            tasks.close();
        }
    }

    /**
     * Combines a request executor with observed shutdown collaborators to check ordering and failure cleanup.
     */
    private static class Fixture {
        final RequestRepository requests = new RequestRepository();
        final RequestScheduler scheduler;
        final RouteExecutionTracker executions;
        final RequestLifecycle requestLifecycle;
        final EndpointRegistry endpoints = mock(EndpointRegistry.class);
        final java.util.concurrent.ExecutorService tasks;
        final ExpirationTimer deadlines = mock(ExpirationTimer.class);
        final ResponseDispatcher completions = mock(ResponseDispatcher.class);
        final EngineRequestCanceller dispatcher = mock(EngineRequestCanceller.class);
        final ApplicationLifecycle lifecycle;

        Fixture(java.util.concurrent.ExecutorService tasks) {
            this.tasks = tasks;
            executions =
                    org.mockito.Mockito.spy(
                            new RouteExecutionTracker(requests, deadlines, dispatcher, tasks));
            requestLifecycle =
                    org.mockito.Mockito.spy(
                            new RequestLifecycle(
                                    requests,
                                    deadlines,
                                    completions,
                                    executions,
                                    mock(
                                            org.flexlb.balance.requestlog.TheoryCacheHitReporter
                                                    .class)));
            scheduler =
                    org.mockito.Mockito.spy(
                            new SchedulerTestServices.PassiveScheduler(
                                    org.flexlb.worker.endpoint.StrategyErrorType
                                            .SCHEDULING_DEADLINE_EXCEEDED));
            lifecycle =
                    new ApplicationLifecycle(
                            mock(org.flexlb.master.MasterStatusService.class),
                            mock(org.flexlb.api.server.FlexlbGrpcServer.class),
                            mock(org.flexlb.api.metrics.ApiMetricsReporter.class),
                            new org.springframework.mock.env.MockEnvironment(),
                            new org.flexlb.util.ApplicationWarmupState(),
                            scheduler,
                            requestLifecycle,
                            executions,
                            requests,
                            tasks,
                            deadlines,
                            dispatcher,
                            completions,
                            endpoints,
                            0L);
        }
    }
}
