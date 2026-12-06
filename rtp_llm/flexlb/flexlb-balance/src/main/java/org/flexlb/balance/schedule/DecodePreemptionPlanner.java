package org.flexlb.balance.schedule;

import com.google.common.math.LongMath;
import org.flexlb.balance.request.Request;
import org.flexlb.config.scheduler.PreemptionConfig;
import org.flexlb.config.scheduler.PreemptionStage;
import org.flexlb.util.PriorityNormalizer;
import org.flexlb.worker.endpoint.DecodeResources.AdmissionCapacity;
import org.flexlb.worker.endpoint.DecodeResources.Capacity;
import org.flexlb.worker.endpoint.DecodeResources.DecodeRequestView;
import org.flexlb.worker.endpoint.DecodeResources.ResourceSnapshot;
import org.flexlb.worker.status.DecodeTaskPhase;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static com.google.common.base.Preconditions.checkArgument;

/**
 * Selects lower-priority requests whose released capacity can admit the incoming request.
 */
final class DecodePreemptionPlanner {
    private static final int MIN_PRIORITY_RANK = 0;
    private static final int MAX_PRIORITY_RANK = 4;
    private static final int PRIORITY_RANK_BASE = 30;
    private static final int PRIORITY_POINTS_PER_RANK = 10;
    private static final long COST_RADIX = 1_024L;
    private static final long KV_TOKENS_PER_COST_BUCKET = 1_024L;
    private static final long MASTER_QUEUED_STAGE_WEIGHT = 1L;
    private static final long ACCEPTED_STAGE_WEIGHT = 16L;
    private static final long RUNNING_STAGE_WEIGHT = 64L;
    private static final long H_DECODE_SLOT_FULL = 4L;
    private static final long H_DECODE_KV_FULL = 8L;

    /**
     * Candidate preference for slot preemption (first = preempted first):
     * priority asc → stage asc (reserved before accepted) → requestId asc.
     */
    static final Comparator<DecodeRequestView> DECODE_SLOT_ORDER =
            Comparator.comparingInt(DecodeRequestView::priority)
                    .thenComparingInt(v -> v.phase().ordinal())
                    .thenComparing(DecodeRequestView::requestId);

    /**
     * Candidate preference for KV preemption: priority asc → stage asc (reserved before accepted)
     * → kvBucket desc (bigger releases first, fewer requests selected) → requestId asc.
     */
    static final Comparator<DecodeRequestView> DECODE_KV_ORDER =
            Comparator.comparingInt(DecodeRequestView::priority)
                    .thenComparingInt(v -> v.phase().ordinal())
                    .thenComparing(v -> kvBucket(v.kvTokens()), Comparator.reverseOrder())
                    .thenComparing(DecodeRequestView::requestId);

    /**
     * Selects a low-cost cancellation plan for the snapshot's request and KV deficit.
     */
    DecodePreemptionDecision planDecode(
            Request request,
            int incomingPriority,
            AdmissionCapacity capacity,
            ResourceSnapshot ep,
            PreemptionConfig preemption,
            Map<String, String> failures) {
        var deficit = deficit(request, capacity, ep, Capacity.NONE);
        if (deficit.isZero()) {
            failures.put(ep.selection().address(), "decode_capacity_sufficient");
            return new DecodePreemptionDecision(deficit, null);
        }
        boolean engineCancelEnabled =
                preemption != null && preemption.allows(PreemptionStage.DECODE_ENGINE_OWNED);
        Selection proposal =
                engineCancelEnabled
                        ? selectPlan(
                                request,
                                capacity,
                                ep,
                                deficit,
                                candidates(ep, incomingPriority),
                                failures)
                        : null;
        return new DecodePreemptionDecision(deficit, proposal == null ? null : proposal.result());
    }

    /**
     * Try slot and KV prefixes separately, then a disjoint combination if neither fits.
     */
    private static Selection selectPlan(
            Request request,
            AdmissionCapacity capacity,
            ResourceSnapshot ep,
            Capacity deficit,
            List<DecodeRequestView> candidates,
            Map<String, String> failures) {
        boolean needSlots = deficit.requests() > 0L || deficit.runningRequests() > 0L;
        var slotCandidates =
                needSlots && deficit.hasKv() ? new ArrayList<>(candidates) : candidates;
        var kvCandidates = needSlots && deficit.hasKv() ? new ArrayList<>(candidates) : candidates;
        var slots =
                needSlots
                        ? selectRequestsToPreempt(
                                request, capacity, ep, Capacity.NONE, slotCandidates, false)
                        : null;
        var kv =
                deficit.hasKv()
                        ? selectRequestsToPreempt(
                                request, capacity, ep, Capacity.NONE, kvCandidates, true)
                        : null;
        var single =
                cheaper(
                        proposalIfFits(
                                request, capacity, ep, slots, DecodePreemptionPlan.CASE_SLOT),
                        proposalIfFits(request, capacity, ep, kv, DecodePreemptionPlan.CASE_KV));
        if (single != null) return single;
        var combined =
                slots == null
                        ? kv
                        : kv == null
                                ? slots
                                : combinePreemptionSelections(
                                        request, capacity, ep, slots, kv, candidates);
        var result =
                proposalIfFits(
                        request, capacity, ep, combined, DecodePreemptionPlan.CASE_SLOT_AND_KV);
        if (result == null)
            failures.put(
                    ep.selection().address(),
                    combined.ok() ? "insufficient_releasable_capacity" : combined.failReason());
        return result;
    }

    /**
     * Mutate this private candidate list into the selected ordered prefix.
     */
    private static PreemptionSelection selectRequestsToPreempt(
            Request request,
            AdmissionCapacity capacity,
            ResourceSnapshot ep,
            Capacity priorRelease,
            List<DecodeRequestView> candidates,
            boolean reclaimKv) {
        if (!reclaimKv) {
            return selectSlotRequestsToPreempt(request, capacity, ep, priorRelease, candidates);
        }
        candidates.removeIf(requestToPreempt -> requestToPreempt.expectedKvTokens() <= 0L);
        candidates.sort(DECODE_KV_ORDER);
        Capacity release = Capacity.NONE;
        var harm = PriorityHarmProfile.builder();
        int selected = 0;
        while (selected < candidates.size()) {
            if (!deficit(request, capacity, ep, priorRelease.plus(release)).hasKv()) break;
            var requestToPreempt = candidates.get(selected++);
            long length = lengthWasteCost(requestToPreempt.kvTokens());
            harm.add(
                    requestToPreempt.priority(),
                    BigInteger.valueOf(H_DECODE_KV_FULL)
                            .multiply(BigInteger.valueOf(stageWeight(requestToPreempt.phase())))
                            .multiply(BigInteger.valueOf(length)));
            release = release.plus(requestToPreempt.releasedCapacity());
        }
        if (deficit(request, capacity, ep, priorRelease.plus(release)).hasKv())
            return PreemptionSelection.fail("insufficient_releasable_kv");
        return new PreemptionSelection(
                candidates.subList(0, selected), harm.build(), release, null);
    }

    private static PreemptionSelection selectSlotRequestsToPreempt(
            Request request,
            AdmissionCapacity capacity,
            ResourceSnapshot ep,
            Capacity priorRelease,
            List<DecodeRequestView> candidates) {
        var remaining = deficit(request, capacity, ep, priorRelease);
        long requiredRunning = remaining.runningRequests();
        long requiredRequests = remaining.requests();
        candidates.sort(DECODE_SLOT_ORDER);
        List<DecodeRequestView> picked = new ArrayList<>();
        Capacity release = Capacity.NONE;
        var harm = PriorityHarmProfile.builder();
        if (requiredRunning > 0L) {
            var iterator = candidates.iterator();
            while (iterator.hasNext() && release.runningRequests() < requiredRunning) {
                var candidate = iterator.next();
                if (candidate.releasedCapacity().runningRequests() <= 0L) continue;
                iterator.remove();
                picked.add(candidate);
                harm.add(
                        candidate.priority(),
                        BigInteger.valueOf(H_DECODE_SLOT_FULL)
                                .multiply(BigInteger.valueOf(stageWeight(candidate.phase()))));
                release = release.plus(candidate.releasedCapacity());
            }
            if (release.runningRequests() < requiredRunning)
                return PreemptionSelection.fail("insufficient_lower_priority_candidates");
        }
        int index = 0;
        while (index < candidates.size() && release.requests() < requiredRequests) {
            var candidate = candidates.get(index++);
            picked.add(candidate);
            harm.add(
                    candidate.priority(),
                    BigInteger.valueOf(H_DECODE_SLOT_FULL)
                            .multiply(BigInteger.valueOf(stageWeight(candidate.phase()))));
            release = release.plus(candidate.releasedCapacity());
        }
        if (release.requests() < requiredRequests)
            return PreemptionSelection.fail("insufficient_lower_priority_candidates");
        return new PreemptionSelection(picked, harm.build(), release, null);
    }

    private static Capacity deficit(
            Request request, AdmissionCapacity capacity, ResourceSnapshot ep, Capacity release) {
        return capacity.evaluate(
                ep.selection().usage(),
                request.getHardKvTokens(),
                request.getExpectedKvTokens(),
                release);
    }

    private static long stageWeight(DecodeTaskPhase stage) {
        return switch (stage) {
            case LOCAL_RESERVED -> MASTER_QUEUED_STAGE_WEIGHT;
            case ACCEPTED_NOT_RUNNING -> ACCEPTED_STAGE_WEIGHT;
            case RUNNING -> RUNNING_STAGE_WEIGHT;
        };
    }

    private static long lengthWasteCost(long kvTokens) {
        return Math.max(1L, Math.round(Math.sqrt((double) kvBucket(kvTokens))));
    }

    private static long kvBucket(long kvTokens) {
        return Math.ceilDiv(Math.max(0L, kvTokens), KV_TOKENS_PER_COST_BUCKET);
    }

    private static Selection cheaper(Selection first, Selection second) {
        return first == null
                ? second
                : second == null
                        ? first
                        : Selection.ORDER.compare(first, second) <= 0 ? first : second;
    }

    private static Selection proposalIfFits(
            Request request,
            AdmissionCapacity capacity,
            ResourceSnapshot ep,
            PreemptionSelection requestsToPreempt,
            String preemptionReason) {
        if (requestsToPreempt == null
                || !requestsToPreempt.ok()
                || !deficit(request, capacity, ep, requestsToPreempt.release()).isZero())
            return null;
        String tieBreak =
                requestsToPreempt.requestsToPreempt().stream()
                        .map(DecodeRequestView::requestId)
                        .min(String::compareTo)
                        .orElse("");
        return new Selection(
                ep.selection().address(),
                requestsToPreempt.requestsToPreempt(),
                preemptionReason,
                requestsToPreempt.freedKvTokens(),
                requestsToPreempt.harmProfile(),
                tieBreak);
    }

    private static PreemptionSelection combinePreemptionSelections(
            Request request,
            AdmissionCapacity capacity,
            ResourceSnapshot ep,
            PreemptionSelection slots,
            PreemptionSelection kv,
            List<DecodeRequestView> candidates) {
        var required = deficit(request, capacity, ep, Capacity.NONE);
        double requestPressure =
                capacity.hasRequestLimit()
                        ? (double) required.requests() / Math.max(1L, capacity.maxEngineRequests())
                        : 0.0;
        double runningPressure =
                capacity.hasRunningStreamLimit()
                        ? (double) required.runningRequests()
                                / Math.max(1L, capacity.maxRunningStreamSize())
                        : 0.0;
        double slotPressure = Math.max(requestPressure, runningPressure);
        double kvPressure =
                capacity.hasKvLimit() && ep.selection().usage().totalKvTokens() > 0L
                        ? (double) required.kvTokens()
                                / Math.max(
                                        1L,
                                        capacity.kvBudget(ep.selection().usage().totalKvTokens()))
                        : 0.0;
        var first = kvPressure >= slotPressure ? kv : slots;
        if (!first.ok()) return first;
        Set<String> excluded = new java.util.HashSet<>(first.requestsToPreempt().size());
        for (var requestToPreempt : first.requestsToPreempt())
            excluded.add(requestToPreempt.requestId());
        var remaining = new ArrayList<>(candidates);
        remaining.removeIf(requestToPreempt -> excluded.contains(requestToPreempt.requestId()));
        var second =
                selectRequestsToPreempt(
                        request,
                        capacity,
                        ep,
                        first.release(),
                        remaining,
                        kvPressure < slotPressure);
        if (!second.ok()) return second;
        var requestsToPreempt = new ArrayList<>(first.requestsToPreempt());
        requestsToPreempt.addAll(second.requestsToPreempt());
        return new PreemptionSelection(
                requestsToPreempt,
                first.harmProfile().plus(second.harmProfile()),
                first.release().plus(second.release()),
                null);
    }

    private static List<DecodeRequestView> candidates(ResourceSnapshot ep, int incomingPriority) {
        List<DecodeRequestView> candidates = new ArrayList<>();
        for (var entry : ep.requests().values()) {
            if (entry.phase().requiresEngineCancel()
                    && PriorityNormalizer.hasPriority(entry.priority())
                    && entry.priority() < incomingPriority) {
                candidates.add(entry);
            }
        }
        return candidates;
    }

    private static long priorityWeight(int priority) {
        int rank =
                Math.clamp(
                        (priority - PRIORITY_RANK_BASE) / PRIORITY_POINTS_PER_RANK,
                        MIN_PRIORITY_RANK,
                        MAX_PRIORITY_RANK);
        return LongMath.pow(COST_RADIX, rank);
    }

    /**
     * request selection outcome for one dimension of a decode plan: either the
     * requests selected for preemption plus their h-weighted cost part, or a failure reason.
     */
    private record PreemptionSelection(
            List<DecodeRequestView> requestsToPreempt,
            PriorityHarmProfile harmProfile,
            Capacity release,
            String failReason) {

        static PreemptionSelection fail(String reason) {
            return new PreemptionSelection(
                    null, PriorityHarmProfile.empty(), Capacity.NONE, reason);
        }

        long freedKvTokens() {
            return release.hardKvTokens();
        }

        boolean ok() {
            return failReason == null;
        }
    }

    /**
     * Default policy ranking stays private; custom policies return only their chosen plan.
     */
    private record Selection(
            String endpointId,
            List<DecodeRequestView> requestsToPreempt,
            String preemptionReason,
            long freedKvTokens,
            PriorityHarmProfile harm,
            String tieBreak) {
        private static final Comparator<Selection> ORDER =
                Comparator.comparing(Selection::harm)
                        .thenComparingInt(value -> value.requestsToPreempt().size())
                        .thenComparing(Selection::tieBreak)
                        .thenComparing(Selection::endpointId);

        DecodePreemptionPlan result() {
            return new DecodePreemptionPlan(
                    endpointId,
                    requestsToPreempt,
                    preemptionReason,
                    freedKvTokens,
                    harm.totalCost());
        }
    }

    /**
     * Exact, overflow-free priority harm of a preemption plan.
     *
     * <p>Each valid priority (1-100) holds an independent bucket. Plans compare buckets from
     * priority 100 down to 1, so any positive harm at a higher priority is worse than any amount
     * of harm at lower priorities.
     */
    static final class PriorityHarmProfile implements Comparable<PriorityHarmProfile> {
        private static final PriorityHarmProfile EMPTY =
                new PriorityHarmProfile(new BigInteger[PriorityNormalizer.MAX_PRIORITY + 1]);

        private final BigInteger[] harmByPriority;

        private PriorityHarmProfile(BigInteger[] harmByPriority) {
            this.harmByPriority = harmByPriority;
        }

        @Override
        public int compareTo(PriorityHarmProfile other) {
            for (int priority = PriorityNormalizer.MAX_PRIORITY;
                    priority >= PriorityNormalizer.MIN_PRIORITY;
                    priority--) {
                int comparison =
                        valueOrZero(harmByPriority[priority])
                                .compareTo(valueOrZero(other.harmByPriority[priority]));
                if (comparison != 0) {
                    return comparison;
                }
            }
            return 0;
        }

        @Override
        public boolean equals(Object object) {
            return object instanceof PriorityHarmProfile other
                    && Arrays.equals(harmByPriority, other.harmByPriority);
        }

        @Override
        public int hashCode() {
            return Arrays.hashCode(harmByPriority);
        }

        static PriorityHarmProfile empty() {
            return EMPTY;
        }

        static Builder builder() {
            return new Builder();
        }

        PriorityHarmProfile plus(PriorityHarmProfile other) {
            BigInteger[] sum = new BigInteger[PriorityNormalizer.MAX_PRIORITY + 1];
            for (int priority = PriorityNormalizer.MIN_PRIORITY;
                    priority <= PriorityNormalizer.MAX_PRIORITY;
                    priority++) {
                BigInteger left = harmByPriority[priority];
                BigInteger right = other.harmByPriority[priority];
                if (left != null || right != null) {
                    sum[priority] = valueOrZero(left).add(valueOrZero(right));
                }
            }
            return new PriorityHarmProfile(sum);
        }

        /**
         * Diagnostic scalar derived from exact weighted harm; plan ordering stays lexicographic.
         */
        long totalCost() {
            BigInteger cost = BigInteger.ZERO;
            BigInteger maximum = BigInteger.valueOf(Long.MAX_VALUE);
            for (int priority = PriorityNormalizer.MIN_PRIORITY;
                    priority <= PriorityNormalizer.MAX_PRIORITY;
                    priority++) {
                if (harmByPriority[priority] != null) {
                    cost =
                            cost.add(
                                    harmByPriority[priority].multiply(
                                            BigInteger.valueOf(priorityWeight(priority))));
                    if (cost.compareTo(maximum) >= 0) {
                        return Long.MAX_VALUE;
                    }
                }
            }
            return cost.longValueExact();
        }

        private static BigInteger valueOrZero(BigInteger value) {
            return value == null ? BigInteger.ZERO : value;
        }

        /**
         * Mutable accumulator used only while one immutable plan is built.
         */
        static final class Builder {

            private final BigInteger[] harmByPriority =
                    new BigInteger[PriorityNormalizer.MAX_PRIORITY + 1];

            private Builder() {}

            Builder add(int priority, BigInteger harm) {
                checkArgument(
                        PriorityNormalizer.isValid(priority),
                        "priority must be in ["
                                + PriorityNormalizer.MIN_PRIORITY
                                + ", "
                                + PriorityNormalizer.MAX_PRIORITY
                                + "]: %s",
                        priority);
                if (harm.signum() < 0) {
                    throw new IllegalArgumentException("harm must be non-negative: " + harm);
                }
                if (harm.signum() != 0) {
                    harmByPriority[priority] = valueOrZero(harmByPriority[priority]).add(harm);
                }
                return this;
            }

            PriorityHarmProfile build() {
                return new PriorityHarmProfile(
                        Arrays.copyOf(harmByPriority, harmByPriority.length));
            }
        }
    }

    /**
     * One snapshot's capacity decision and its optional preemption plan.
     */
    record DecodePreemptionDecision(Capacity deficit, DecodePreemptionPlan proposal) {
        String preemptionReason() {
            boolean slotShortage = deficit.requests() > 0L || deficit.runningRequests() > 0L;
            if (slotShortage && deficit.hasKv()) {
                return DecodePreemptionPlan.CASE_SLOT_AND_KV;
            }
            if (slotShortage) {
                return DecodePreemptionPlan.CASE_SLOT;
            }
            return deficit.hasKv() ? DecodePreemptionPlan.CASE_KV : null;
        }
    }

    /**
     * Holds the lower-priority requests selected for preemption and the capacity shortage they
     * address; cancelling an engine request does not itself establish that its resources have been
     * released.
     */
    record DecodePreemptionPlan(
            String endpointId,
            List<DecodeRequestView> requestsToPreempt,
            String preemptionReason,
            long freedKvTokens,
            long diagnosticCost) {
        static final String CASE_SLOT = "decode_slot_full";
        static final String CASE_KV = "decode_kv_full";
        static final String CASE_SLOT_AND_KV = "decode_slot_and_kv_full";

        DecodePreemptionPlan {
            requestsToPreempt = List.copyOf(requestsToPreempt);
            checkArgument(
                    requestsToPreempt.stream()
                            .allMatch(
                                    requestToPreempt ->
                                            requestToPreempt.phase().requiresEngineCancel()),
                    "decode proposal requires engine-cancel requests");
        }
    }
}
