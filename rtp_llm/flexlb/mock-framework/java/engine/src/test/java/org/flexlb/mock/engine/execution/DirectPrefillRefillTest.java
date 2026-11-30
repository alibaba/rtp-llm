package org.flexlb.mock.engine.execution;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import org.flexlb.mock.engine.scheduler.AbstractRtpScheduler.RefillLoad;
import org.flexlb.mock.engine.scheduler.EngineScheduler.RequestFailure;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class DirectPrefillRefillTest {
    @Test void waitsForForecastLeadAndWakesOnForwardStateChange() throws Exception {
        var empty = new RefillLoad(0, 0, 0, 0, 8, 1000);
        var end = new AtomicLong(System.nanoTime() + TimeUnit.SECONDS.toNanos(2));
        var readForecast = new CountDownLatch(1);
        var refill = new DirectPrefillRefill(new Object(), () -> empty, () -> {
            long forecast = end.get();
            readForecast.countDown();
            return forecast;
        });
        try (var worker = Executors.newVirtualThreadPerTaskExecutor()) {
            var offer = worker.submit(() -> refill.await(8, -1, () -> false));
            assertTrue(readForecast.await(1, TimeUnit.SECONDS));
            assertFalse(offer.isDone());
            refill.observeUntaggedPreparation(System.nanoTime() - TimeUnit.MILLISECONDS.toNanos(200));
            end.set(System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(100));
            refill.signal();
            assertNotNull(offer.get(1, TimeUnit.SECONDS));
        } finally { refill.close(); }
    }

    @Test void grantLatchesExpectedCountAndCancelledReceiptStillCounts() throws Exception {
        var empty = new RefillLoad(0, 0, 0, 0, 8, 1000);
        var refill = new DirectPrefillRefill(new Object(), () -> empty, () -> 0);
        assertNull(refill.await(2, 2, () -> true));
        var first = refill.await(2, 2, () -> false);
        assertNotNull(first);
        refill.abandonUnsent(first);

        var next = refill.await(2, 2, () -> false);
        assertNotEquals(first.id(), next.id());
        refill.reserve(next.id(), 2, 1).close();
        assertThrows(RequestFailure.class, () -> refill.reserve(next.id(), 1, 2));
        try (var last = refill.reserve(next.id(), 2, 2)) {
            last.admit(System.nanoTime() + TimeUnit.SECONDS.toNanos(1), () -> {});
        }
        assertThrows(RequestFailure.class, () -> refill.reserve(next.id(), 2, 3));
        refill.close();
    }

    @Test void stagedAdmissionWaitsForHardCapacityAndRejectsReplay() throws Exception {
        var empty = new RefillLoad(0, 0, 0, 0, 8, 1000);
        var full = new RefillLoad(1, 1, 1, 100, 8, 1000);
        var load = new AtomicReference<>(empty);
        var blocked = new CountDownLatch(1);
        var refill = new DirectPrefillRefill(new Object(), () -> {
            var current = load.get();
            if (current == full) blocked.countDown();
            return current;
        }, () -> 0);
        var offer = refill.await(1, 1, () -> false);
        assertNotNull(offer);
        assertEquals(1, offer.maxRequests());
        assertThrows(RequestFailure.class, () -> refill.reserve(offer.id(), 2, 10));
        try (var reservation = refill.reserve(offer.id(), 1, 10);
             var worker = Executors.newVirtualThreadPerTaskExecutor()) {
            var admitted = new AtomicBoolean();
            load.set(full);
            var done = worker.submit(() -> reservation.admit(
                System.nanoTime() + TimeUnit.SECONDS.toNanos(3), () -> admitted.set(true)));
            assertTrue(blocked.await(1, TimeUnit.SECONDS));
            assertFalse(admitted.get());
            assertThrows(RequestFailure.class, () -> refill.reserve(offer.id(), 1, 10));
            load.set(empty);
            refill.signal();
            done.get(1, TimeUnit.SECONDS);
            assertTrue(admitted.get());
        }
        assertThrows(RequestFailure.class, () -> refill.reserve(offer.id(), 1, 11));
        assertNotEquals(offer.id(), refill.await(1, 1, () -> false).id());
        refill.close();
    }
}
