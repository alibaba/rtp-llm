package org.flexlb.mock.engine.execution;

import java.util.HashSet;
import java.util.Set;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BooleanSupplier;
import java.util.function.LongSupplier;
import java.util.function.Supplier;
import org.flexlb.mock.engine.scheduler.AbstractRtpScheduler.RefillLoad;
import org.flexlb.mock.engine.scheduler.EngineScheduler.RequestFailure;

/** A single bounded group of direct Prefill requests. All state shares the scheduler lock. */
public final class DirectPrefillRefill {
    private static final long GRANT_NANOS = TimeUnit.SECONDS.toNanos(5);
    private static final long POLL_NANOS = TimeUnit.SECONDS.toNanos(4);
    private static final int MAX_STAGED = 32;
    private static final AtomicLong NEXT_ID = new AtomicLong(System.currentTimeMillis() << 12);

    public record Offer(long id, int maxRequests, long computeTokens) {}

    private final Object lock;
    private final Supplier<RefillLoad> load;
    private final LongSupplier forwardEnd;
    private Pending pending;
    private long leadNanos;
    private volatile boolean observing;
    private boolean closed;

    private static final class Pending {
        final Offer offer;
        final int maxWaiting, maxStreams;
        final long issued, expires;
        final Set<Long> seen = new HashSet<>();
        int expected, reservations;

        Pending(Offer offer, int maxWaiting, int maxStreams, long now) {
            this.offer = offer;
            this.maxWaiting = maxWaiting;
            this.maxStreams = maxStreams;
            issued = now;
            expires = now + GRANT_NANOS;
        }
    }

    DirectPrefillRefill(Object lock, Supplier<RefillLoad> load, LongSupplier forwardEnd) {
        this.lock = lock;
        this.load = load;
        this.forwardEnd = forwardEnd;
    }

    public Offer await(int maxWaiting, int maxStreams, BooleanSupplier cancelled) throws InterruptedException {
        if (maxWaiting < -1 || maxStreams < -1) throw new IllegalArgumentException("Invalid Prefill refill limits");
        long deadline = System.nanoTime() + POLL_NANOS;
        synchronized (lock) {
            if (closed || cancelled.getAsBoolean()) return null;
            observing = true;
            while (!closed && !cancelled.getAsBoolean()) {
                long now = System.nanoTime();
                if (now >= deadline) return null;
                prune(now);
                long end = forwardEnd.getAsLong();
                long readyAt = end == 0 ? now : end - leadNanos;
                if (pending == null && now >= readyAt) {
                    var state = load.get();
                    int futureWaiting = end == 0 ? state.waiting() : Math.max(0, state.waiting() - state.schedulable());
                    int room = Math.min(MAX_STAGED, Math.min(state.maxBatchRequests() - state.waiting(),
                        Math.min(room(maxWaiting, futureWaiting), room(maxStreams, state.active()))));
                    long computeRoom = (long) state.maxBatchCompute() - state.waitingCompute();
                    if (room > 0 && (state.maxBatchCompute() == 0 || computeRoom > 0)) {
                        var offer = new Offer(NEXT_ID.incrementAndGet(), room, state.maxBatchCompute() == 0 ? 0 : computeRoom);
                        pending = new Pending(offer, maxWaiting, maxStreams, now);
                        return offer;
                    }
                }
                long next = pending != null ? pending.expires : readyAt;
                TimeUnit.NANOSECONDS.timedWait(lock, Math.min(deadline, next > now ? next : deadline) - now);
            }
            return null;
        }
    }

    public void abandonUnsent(Offer offer) {
        synchronized (lock) {
            if (pending != null && pending.offer == offer && pending.expected == 0) {
                pending = null;
                lock.notifyAll();
            }
        }
    }

    public Reservation reserve(long grantId, int expected, long requestId) {
        synchronized (lock) {
            long now = System.nanoTime();
            prune(now);
            if (closed || pending == null || pending.offer.id() != grantId || now >= pending.expires)
                throw unavailable("Prefill refill grant expired or unavailable");
            if (expected <= 0 || expected > pending.offer.maxRequests()
                || pending.expected != 0 && pending.expected != expected)
                throw new RequestFailure(RequestFailure.Reason.INVALID, "Inconsistent Prefill refill request count");
            if (pending.seen.size() >= expected || !pending.seen.add(requestId))
                throw unavailable("Prefill refill request already received");
            pending.expected = expected;
            pending.reservations++;
            return new Reservation(pending);
        }
    }

    public final class Reservation implements AutoCloseable {
        private final Pending owner;
        private boolean open = true;

        private Reservation(Pending owner) { this.owner = owner; }

        public long remainingNanos() { return Math.max(0, owner.expires - System.nanoTime()); }

        public boolean expired() {
            synchronized (lock) {
                return open && remainingNanos() == 0;
            }
        }

        public void admit(long deadline, Runnable admission) {
            synchronized (lock) {
                long ready = System.nanoTime();
                if (open && !closed && ready < owner.expires) observeLead(ready - owner.issued);
                try {
                    while (open && !closed) {
                        long now = System.nanoTime();
                        if (now >= deadline) throw new RequestFailure(RequestFailure.Reason.TIMEOUT, "Prefill request deadline expired");
                        if (now >= owner.expires) break;
                        var state = load.get();
                        if (room(owner.maxWaiting, state.waiting()) > 0 && room(owner.maxStreams, state.active()) > 0) {
                            admission.run();
                            close();
                            return;
                        }
                        TimeUnit.NANOSECONDS.timedWait(lock, Math.min(deadline, owner.expires) - now);
                    }
                    throw unavailable("Prefill refill grant expired before admission");
                } catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                    throw new RequestFailure(RequestFailure.Reason.CANCELLED, "Prefill refill admission interrupted", interrupted);
                }
            }
        }

        @Override public void close() {
            synchronized (lock) {
                if (!open) return;
                open = false;
                owner.reservations--;
                prune(System.nanoTime());
                lock.notifyAll();
            }
        }
    }

    private void observeLead(long nanos) {
        synchronized (lock) {
            long bounded = Math.min(Math.max(1, nanos), GRANT_NANOS / 2);
            leadNanos = leadNanos == 0 ? bounded : (leadNanos * 7 + bounded) / 8;
        }
    }

    public void observeUntaggedPreparation(long started) {
        if (observing) observeLead(System.nanoTime() - started);
    }

    public void signal() { synchronized (lock) { lock.notifyAll(); } }

    void close() {
        synchronized (lock) {
            closed = true;
            pending = null;
            lock.notifyAll();
        }
    }

    private void prune(long now) {
        if (pending != null && pending.reservations == 0
            && (pending.expires <= now || pending.expected != 0 && pending.seen.size() == pending.expected))
            pending = null;
    }

    private static int room(int limit, int occupied) {
        return limit < 0 ? Integer.MAX_VALUE : Math.max(0, limit - occupied);
    }

    private static RequestFailure unavailable(String reason) {
        return new RequestFailure(RequestFailure.Reason.CLOSED, reason);
    }
}
