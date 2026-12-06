package org.flexlb.worker.endpoint;

import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.routing.RoutingConfig;
import org.flexlb.worker.endpoint.DecodeEndpoint.RequestRegistration;
import org.flexlb.worker.status.DecodeTaskPhase;

import java.util.Map;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.math.LongMath.saturatedAdd;

/**
 * Immutable Decode resource identities, capacity arithmetic, snapshots and observed facts.
 */
public final class DecodeResources {
    private DecodeResources() {}

    /**
     * A cheap, exact resource query; it never grants a reservation or dispatch right.
     */
    public enum RegistrationState {
        NOT_REGISTERED,
        UNCONFIRMED,
        CONFIRMED;

        public boolean registered() {
            return this != NOT_REGISTERED;
        }
    }

    /**
     * Request status and receiver captured together under the ledger lock for later publication.
     * The receiver is null if selection had not been confirmed when the status was captured.
     */
    public record DecodeRequestStatus(
            Kind kind, RequestRegistration reservation, WorkerEventSink events, long errorCode) {
        public DecodeRequestStatus {
            java.util.Objects.requireNonNull(kind, "kind");
            java.util.Objects.requireNonNull(reservation, "reservation");
            checkArgument(
                    kind == Kind.FINISHED || errorCode == 0L,
                    "only a finished Decode request status may carry an error code");
        }

        public static DecodeRequestStatus confirmed(
                RequestRegistration reservation, WorkerEventSink events) {
            return new DecodeRequestStatus(Kind.CONFIRMED, reservation, events, 0L);
        }

        public static DecodeRequestStatus finished(
                RequestRegistration reservation, WorkerEventSink events, long errorCode) {
            return new DecodeRequestStatus(Kind.FINISHED, reservation, events, errorCode);
        }

        public enum Kind {
            CONFIRMED,
            FINISHED
        }
    }

    /**
     * One immutable request table and capacity view captured in one Endpoint lock.
     */
    public record ResourceSnapshot(
            DecodeEndpoint.SelectionSnapshot selection, Map<String, DecodeRequestView> requests) {
        public ResourceSnapshot {
            requests = Map.copyOf(requests);
        }
    }

    /**
     * Freezes one active Decode request's priority, KV demand, execution phase, and exact
     * reservation for preemption planning.
     */
    public record DecodeRequestView(
            String requestId,
            int priority,
            long kvTokens,
            long expectedKvTokens,
            DecodeTaskPhase phase,
            RequestRegistration reservation) {
        public Capacity releasedCapacity() {
            long runningRequests =
                    phase == DecodeTaskPhase.RUNNING || phase == DecodeTaskPhase.LOCAL_RESERVED
                            ? 1L
                            : 0L;
            return new Capacity(1L, runningRequests, kvTokens, expectedKvTokens);
        }
    }

    /**
     * Computes request, running-stream, and KV deficits against configured limits, accounting for
     * exact releases. Zero (normalized from {@code -1}) disables a dimension.
     */
    public record AdmissionCapacity(
            long maxEngineRequests, long maxKvUsagePercent, long maxRunningStreamSize) {
        public AdmissionCapacity {
            checkArgument(
                    maxEngineRequests >= -1L
                            && maxRunningStreamSize >= -1L
                            && maxKvUsagePercent >= -1L
                            && maxKvUsagePercent <= RoutingConfig.PERCENTAGE_SCALE,
                    "Decode admission limits are outside their domain");
            if (maxEngineRequests < 0L) maxEngineRequests = 0L;
            if (maxKvUsagePercent < 0L) maxKvUsagePercent = 0L;
            if (maxRunningStreamSize < 0L) maxRunningStreamSize = 0L;
        }

        public static AdmissionCapacity fromConfig(FlexlbConfig config) {
            var availability = config.getRouter().getRoles().getDecode().getAvailability();
            return new AdmissionCapacity(
                    availability.getMaxEngineRequests() == null
                            ? 0L
                            : availability.getMaxEngineRequests(),
                    availability.getMaxKvUsagePercent(),
                    availability.getMaxRunningStreamSize() == null
                            ? 0L
                            : availability.getMaxRunningStreamSize());
        }

        public long effectiveMaxRunningSize() {
            return maxRunningStreamSize > 0L ? maxRunningStreamSize : maxEngineRequests;
        }

        /**
         * Use the same occupancy scope for the observation and every exact request selected for
         * preemption release.
         */
        public Capacity evaluate(
                CapacityUsage usage, long hardKvTokens, long expectedKvTokens, Capacity release) {
            java.util.Objects.requireNonNull(usage, "usage");
            java.util.Objects.requireNonNull(release, "release");
            checkArgument(
                    hardKvTokens >= 0L && expectedKvTokens >= hardKvTokens,
                    "Decode demand must satisfy expected >= hard >= 0");
            long requests =
                    !hasRequestLimit()
                            ? 0L
                            : shortfall(
                                    Math.max(0L, usage.occupiedRequests - release.requests),
                                    1L,
                                    maxEngineRequests,
                                    0L);
            long runningRequests =
                    !hasRunningStreamLimit()
                            ? 0L
                            : shortfall(
                                    Math.max(
                                            0L,
                                            usage.occupiedRunningRequests
                                                    - release.runningRequests),
                                    1L,
                                    maxRunningStreamSize,
                                    0L);
            if (!hasKvLimit() || usage.totalKvTokens == 0L) {
                return requests == 0L && runningRequests == 0L
                        ? Capacity.NONE
                        : new Capacity(requests, runningRequests, 0L, 0L);
            }
            long hard =
                    shortfall(
                            usage.hardReservedKvTokens,
                            hardKvTokens,
                            usage.availableKvTokens,
                            release.hardKvTokens);
            long expected =
                    shortfall(
                            Math.max(0L, usage.expectedKvUsed - release.expectedKvTokens),
                            expectedKvTokens,
                            kvBudget(usage.totalKvTokens),
                            0L);
            return requests == 0L && runningRequests == 0L && hard == 0L && expected == 0L
                    ? Capacity.NONE
                    : new Capacity(requests, runningRequests, hard, expected);
        }

        public boolean hasRequestLimit() {
            return maxEngineRequests > 0L;
        }

        public boolean hasRunningStreamLimit() {
            return maxRunningStreamSize > 0L;
        }

        public boolean hasKvLimit() {
            return maxKvUsagePercent > 0L;
        }

        /**
         * Integer arithmetic never rounds the configured KV budget up. Returns
         * {@link Long#MAX_VALUE} when KV admission limits are disabled.
         */
        public long kvBudget(long totalKv) {
            checkArgument(totalKv >= 0L, "negative KV capacity");
            if (!hasKvLimit()) return Long.MAX_VALUE;
            return totalKv / 100L * maxKvUsagePercent + totalKv % 100L * maxKvUsagePercent / 100L;
        }

        private static long shortfall(long used, long incoming, long capacity, long released) {
            long remainingUsed = Math.max(0L, used - released);
            long remainingCapacity =
                    Capacity.saturatedAddNonNegative(capacity, Math.max(0L, released - used));
            return remainingUsed > remainingCapacity
                    ? Capacity.saturatedAddNonNegative(remainingUsed - remainingCapacity, incoming)
                    : Math.max(0L, incoming - (remainingCapacity - remainingUsed));
        }
    }

    /**
     * Describes occupied requests, running streams, and KV tokens used by Decode admission checks;
     * all quantities are nonnegative.
     */
    public record CapacityUsage(
            long occupiedRequests,
            long occupiedRunningRequests,
            long totalKvTokens,
            long availableKvTokens,
            long hardReservedKvTokens,
            long expectedKvUsed) {
        public CapacityUsage {
            checkArgument(
                    occupiedRequests >= 0L
                            && occupiedRunningRequests >= 0L
                            && totalKvTokens >= 0L
                            && availableKvTokens >= 0L
                            && hardReservedKvTokens >= 0L
                            && expectedKvUsed >= 0L,
                    "Decode occupancy must be non-negative");
        }
    }

    /**
     * Request slots, running-stream slots, and KV token amounts used for occupancy, release
     * estimates and capacity gaps. Each dimension is nonnegative; hard and expected gaps are
     * independent.
     */
    public record Capacity(
            long requests, long runningRequests, long hardKvTokens, long expectedKvTokens) {
        public static final Capacity NONE = new Capacity(0L, 0L, 0L, 0L);

        public Capacity {
            checkArgument(
                    requests >= 0L
                            && runningRequests >= 0L
                            && hardKvTokens >= 0L
                            && expectedKvTokens >= 0L,
                    "Decode capacity must be non-negative");
        }

        public Capacity plus(Capacity other) {
            return new Capacity(
                    saturatedAdd(requests, other.requests),
                    saturatedAdd(runningRequests, other.runningRequests),
                    saturatedAdd(hardKvTokens, other.hardKvTokens),
                    saturatedAdd(expectedKvTokens, other.expectedKvTokens));
        }

        public boolean isZero() {
            return requests == 0L && runningRequests == 0L && !hasKv();
        }

        public boolean hasKv() {
            return hardKvTokens > 0L || expectedKvTokens > 0L;
        }

        public long kvTokens() {
            return Math.max(hardKvTokens, expectedKvTokens);
        }

        static long saturatedAddNonNegative(long left, long right) {
            checkArgument(left >= 0 && right >= 0, "KV admission counters must be non-negative");
            return saturatedAdd(left, right);
        }
    }
}
