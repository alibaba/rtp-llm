package org.flexlb.mock.frontend;

import java.io.IOException;
import java.util.ArrayList;
import java.util.concurrent.TimeUnit;
import org.flexlb.mock.frontend.FrontendProtocol.InitialRate;

/**
 * Maps request ordinals or source timestamps to local monotonic deadlines. Each rate starts at the
 * source position reached by the preceding rate, so warmup and online switches keep playback continuous.
 */
final class ReplayClock {
    private final long startNanos, warmupEndMillis;
    private final int initialRateCount;
    private final boolean fixedQps;

    private final ArrayList<Rate> rates = new ArrayList<>();

    ReplayClock(long startNanos, Double qps, Double speed, InitialRate initialRate) {
        this.startNanos = startNanos;
        fixedQps = qps != null;
        double positionsPerMs = fixedQps ? qps / 1000 : speed;
        warmupEndMillis = initialRate == null ? 0 : initialRate.duration_ms();
        if (initialRate != null) {
            rates.add(new Rate(0, 0, positionsPerMs * initialRate.rate_scale()));
        }
        appendRate(warmupEndMillis, positionsPerMs);
        initialRateCount = rates.size();
    }

    synchronized double setRate(long elapsedMillis, double positionsPerMs) {
        long now = System.nanoTime() - startNanos;
        long elapsed = TimeUnit.MILLISECONDS.toNanos(elapsedMillis);
        if (elapsedMillis < warmupEndMillis || elapsed <= now || elapsed - now > TimeUnit.SECONDS.toNanos(30)
                || rates.size() > initialRateCount && TimeUnit.MILLISECONDS.toNanos(rates.getLast().elapsedMillis()) > now)
            throw new IllegalArgumentException("Rate change must follow warmup and be the next pending switch");
        double position = appendRate(elapsedMillis, positionsPerMs);
        notifyAll();
        return position;
    }

    synchronized void awaitArrival(long index, long arrivalMs) throws InterruptedException, IOException {
        long remaining;
        while ((remaining = deadline(index, arrivalMs) - (System.nanoTime() - startNanos)) > 0)
            TimeUnit.NANOSECONDS.timedWait(this, remaining);
    }

    synchronized long deadline(long index, long arrivalMs) throws IOException {
        long position = fixedQps ? index : arrivalMs;
        for (int i = rates.size() - 1; i >= 0; i--) {
            Rate rate = rates.get(i);
            if (position >= rate.position()) return rate.deadline(position);
        }
        throw new IOException("Negative playback position");
    }

    synchronized void checkPlaybackEnd(long lastIndex, long lastArrivalMs) throws IOException {
        if (deadline(lastIndex, lastArrivalMs) < TimeUnit.MILLISECONDS.toNanos(warmupEndMillis))
            throw new IOException("Dataset ends during warmup; no requests remain at the formal rate");
    }

    private double appendRate(long elapsedMillis, double positionsPerMs) {
        double position = rates.isEmpty() ? 0 : rates.getLast().positionAt(elapsedMillis);
        rates.add(new Rate(elapsedMillis, position, positionsPerMs));
        return position;
    }

    /**
     * Maps elapsed wall time and source position within one constant-rate interval.
     */
    private record Rate(long elapsedMillis, double position, double positionsPerMs) {
        double positionAt(long targetMillis) {
            return position + (targetMillis - elapsedMillis) * positionsPerMs;
        }

        long deadline(long requestPosition) throws IOException {
            double deadlineMs = elapsedMillis;
            if (requestPosition > position) {
                deadlineMs += (requestPosition - position) / positionsPerMs;
            }
            if (!Double.isFinite(deadlineMs) || deadlineMs > TimeUnit.HOURS.toMillis(24))
                throw new IOException("Playback exceeds 24 hours");
            return (long) (deadlineMs * 1_000_000);
        }
    }
}
