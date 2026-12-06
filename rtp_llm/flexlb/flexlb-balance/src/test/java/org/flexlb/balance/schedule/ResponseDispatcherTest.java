package org.flexlb.balance.schedule;

import org.flexlb.balance.request.Response;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.concurrent.CompletionException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies asynchronous response delivery, shutdown draining, rejection handling, and external
 * future arbitration on {@link ResponseDispatcher}.
 */
@Timeout(15)
class ResponseDispatcherTest {
    @Test
    void dispatchesResponseOffCallerThread() throws Exception {
        try (var dispatcher = new ResponseDispatcher(1)) {
            var future =
                    new ResponseDispatcher.RequestFuture(
                            dispatcher, (kind, value, failure) -> false);
            var callbackThread = new AtomicReference<String>();
            var observed = new CountDownLatch(1);
            future.thenAccept(
                    value -> {
                        callbackThread.set(Thread.currentThread().getName());
                        observed.countDown();
                    });
            var response = Response.error(StrategyErrorType.RESOURCE_EXHAUSTED);
            dispatcher.dispatchResponse(future, response);
            assertTrue(observed.await(5, TimeUnit.SECONDS));
            assertSame(response, future.join());
            assertNotEquals(Thread.currentThread().getName(), callbackThread.get());
        }
    }

    @Test
    void dispatchAfterCloseFailsFutureAndThrowsRejected() {
        var dispatcher = new ResponseDispatcher(1);
        dispatcher.close();
        var future =
                new ResponseDispatcher.RequestFuture(dispatcher, (kind, value, failure) -> false);
        var rejected =
                assertThrows(
                        RejectedExecutionException.class,
                        () ->
                                dispatcher.dispatchResponse(
                                        future, Response.error(StrategyErrorType.DISPATCH_FAILED)));
        assertSame(rejected, assertThrows(CompletionException.class, future::join).getCause());
    }

    @Test
    void closeRejectsExternalCancellationBeforeLifecycleMutation() {
        var dispatcher = new ResponseDispatcher(1);
        var future =
                new ResponseDispatcher.RequestFuture(
                        dispatcher,
                        (kind, value, error) -> {
                            throw new AssertionError(
                                    "closed dispatcher admitted a new cancellation");
                        });
        dispatcher.close();

        assertFalse(future.cancel(false));
        assertFalse(future.isDone());
    }

    @Test
    void closeWaitsForInFlightCallbackAndRejectsSelfClose() throws Exception {
        var dispatcher = new ResponseDispatcher(1);
        var future =
                new ResponseDispatcher.RequestFuture(dispatcher, (kind, value, failure) -> false);
        var started = new CountDownLatch(1);
        var release = new CountDownLatch(1);
        var selfCloseError = new AtomicReference<Throwable>();
        future.thenRun(
                () -> {
                    started.countDown();
                    try {
                        dispatcher.close();
                    } catch (Throwable error) {
                        selfCloseError.set(error);
                    }
                    try {
                        release.await(5, TimeUnit.SECONDS);
                    } catch (InterruptedException interrupted) {
                        Thread.currentThread().interrupt();
                    }
                });
        dispatcher.dispatchResponse(future, Response.error(StrategyErrorType.REQUEST_CANCELLED));
        assertTrue(started.await(5, TimeUnit.SECONDS));

        var closer = Thread.ofVirtual().start(dispatcher::close);
        Thread.sleep(50L);
        assertTrue(closer.isAlive(), "close must wait until in-flight callback finishes");
        release.countDown();
        closer.join(5_000L);
        assertFalse(closer.isAlive());
        assertEquals(IllegalStateException.class, selfCloseError.get().getClass());
    }

    @Test
    void externalFutureMutationsRouteThroughArbitrator() {
        try (var dispatcher = new ResponseDispatcher(1)) {
            var kindRef = new AtomicReference<ResponseDispatcher.RequestFuture.Completion>();
            var future =
                    new ResponseDispatcher.RequestFuture(
                            dispatcher,
                            (kind, value, failure) -> {
                                kindRef.set(kind);
                                return false;
                            });
            assertFalse(future.complete(Response.error(StrategyErrorType.DISPATCH_FAILED)));
            assertEquals(ResponseDispatcher.RequestFuture.Completion.RESPONSE, kindRef.get());
            assertFalse(future.completeExceptionally(new IllegalStateException("boom")));
            assertEquals(ResponseDispatcher.RequestFuture.Completion.FAILURE, kindRef.get());
            assertFalse(future.cancel(false));
            assertEquals(ResponseDispatcher.RequestFuture.Completion.CANCELLATION, kindRef.get());
            assertFalse(future.isDone());
        }
    }

    @Test
    void closeWaitsForNestedCompletionCallbacksAndSharesConcurrentCloseResult() throws Exception {
        var dispatcher = new ResponseDispatcher(2);
        var future =
                new ResponseDispatcher.RequestFuture(dispatcher, (kind, value, failure) -> false);
        var nestedEntered = new CountDownLatch(1);
        var allowNestedFinish = new CountDownLatch(1);
        var nestedCompleted = new CountDownLatch(1);

        var nested =
                new ResponseDispatcher.RequestFuture(
                        dispatcher,
                        (kind, value, failure) -> {
                            nestedEntered.countDown();
                            try {
                                assertTrue(allowNestedFinish.await(5, TimeUnit.SECONDS));
                            } catch (InterruptedException interrupted) {
                                Thread.currentThread().interrupt();
                            }
                            nestedCompleted.countDown();
                            return true;
                        });
        future.thenRun(() -> assertTrue(nested.cancel(false)));

        dispatcher.dispatchResponse(future, Response.error(StrategyErrorType.REQUEST_CANCELLED));
        assertTrue(nestedEntered.await(5, TimeUnit.SECONDS));

        var closer1Done = new CountDownLatch(1);
        var closer2Done = new CountDownLatch(1);
        var closer2InterruptedPreserved = new AtomicReference<Boolean>();
        var closer1 =
                Thread.ofVirtual()
                        .start(
                                () -> {
                                    dispatcher.close();
                                    closer1Done.countDown();
                                });
        var closer2 =
                Thread.ofVirtual()
                        .start(
                                () -> {
                                    dispatcher.close();
                                    closer2InterruptedPreserved.set(
                                            Thread.currentThread().isInterrupted());
                                    closer2Done.countDown();
                                });

        Thread.sleep(50L);
        assertFalse(closer1Done.await(20, TimeUnit.MILLISECONDS));
        assertFalse(closer2Done.await(20, TimeUnit.MILLISECONDS));
        closer2.interrupt();
        Thread.sleep(30L);
        assertFalse(closer2Done.await(20, TimeUnit.MILLISECONDS));

        allowNestedFinish.countDown();
        assertTrue(nestedCompleted.await(5, TimeUnit.SECONDS));
        assertTrue(closer1Done.await(5, TimeUnit.SECONDS));
        assertTrue(closer2Done.await(5, TimeUnit.SECONDS));
        assertEquals(Boolean.TRUE, closer2InterruptedPreserved.get());
        closer1.join(5_000L);
        closer2.join(5_000L);
    }
}
