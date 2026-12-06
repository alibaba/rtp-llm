package org.flexlb.balance.schedule;

import org.flexlb.balance.queue.SchedulingQueue;
import org.flexlb.balance.queue.SchedulingQueue.WaitScope;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.WorkerEndpoint;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.BiConsumer;
import java.util.function.Predicate;
import java.util.function.ToIntFunction;

/**
 * Lock-confined per-scope slot-budget state machine for {@link QueuedRequestScheduler}. Holds no
 * locks, threads, lifecycle, or dispatcher references; computes lock-free slot hints via {@link
 * #freeSlotsHint}.
 */
final class ScopeThrottleTable {
    private final SchedulingQueue orderedQueue;

    private final boolean priorityOrdering;
    private final int wakeCap;

    private final Map<WaitScope, Entry> entries = new HashMap<>();
    private final Map<WaitScope, Long> latestScopeCapacitySeq = new HashMap<>();
    private final Map<RoleType, Long> latestUnscopedCapacitySeq = new EnumMap<>(RoleType.class);

    private volatile long capacityChangeSequence;
    private long nextProbeRound;

    ScopeThrottleTable(SchedulingQueue orderedQueue, boolean priorityOrdering, int wakeCap) {
        this.orderedQueue = orderedQueue;
        this.priorityOrdering = priorityOrdering;
        this.wakeCap = wakeCap;
    }

    /**
     * Lock-free slot availability hint derived from the endpoint snapshot outside the lock.
     */
    static int freeSlotsHint(
            WorkerEndpoint endpoint, PrefillEndpoint.SelectionSnapshot prefillSnapshot) {
        if (endpoint instanceof DecodeEndpoint decode) {
            var snap = decode.selectionSnapshot();
            if (snap == null) return 1;
            var cap = snap.admissionCapacity();
            var u = snap.usage();
            long free =
                    cap.hasRequestLimit()
                            ? Math.max(0L, cap.maxEngineRequests() - u.occupiedRequests())
                            : Long.MAX_VALUE;
            if (cap.hasRunningStreamLimit()) {
                long freeRun =
                        Math.max(0L, cap.maxRunningStreamSize() - u.occupiedRunningRequests());
                free = Math.min(free, freeRun);
            }
            if (free == 0L) return 0;
            if (cap.hasKvLimit()
                    && u.totalKvTokens() > 0L
                    && (u.availableKvTokens() - u.hardReservedKvTokens() <= 0L
                            || cap.kvBudget(u.totalKvTokens()) - u.expectedKvUsed() <= 0L)) {
                return 1;
            }
            return free == Long.MAX_VALUE ? 1 : (int) Math.min(Integer.MAX_VALUE, free);
        }
        if (endpoint instanceof PrefillEndpoint) {
            if (prefillSnapshot == null
                    || !prefillSnapshot.acceptingRequests()
                    || prefillSnapshot.admissionBlocked()) {
                return 0;
            }
            long free =
                    prefillSnapshot.maxInflightRequests() - prefillSnapshot.outstandingRequests();
            return free <= 0L ? 0 : (int) Math.min(Integer.MAX_VALUE, free);
        }
        return 1;
    }

    boolean isEmpty() {
        return entries.isEmpty();
    }

    boolean contains(WaitScope scope) {
        return entries.containsKey(scope);
    }

    long capacitySequence() {
        return capacityChangeSequence;
    }

    void clear() {
        entries.clear();
        latestScopeCapacitySeq.clear();
        latestUnscopedCapacitySeq.clear();
    }

    void removeIfEmpty(WaitScope scope) {
        if (!orderedQueue.hasParked(scope)) entries.remove(scope);
    }

    void ensureTracked(WaitScope scope) {
        entries.computeIfAbsent(scope, ignored -> new Entry());
    }

    boolean notifyCapacity(
            RoleType role,
            String group,
            int freeSlotsHint,
            boolean endpointClosed,
            int queuedDepth) {
        long seq = ++capacityChangeSequence;
        latestScopeCapacitySeq.put(new WaitScope(role, null), seq);
        if (group != null) latestScopeCapacitySeq.put(new WaitScope(role, group), seq);
        else latestUnscopedCapacitySeq.put(role, seq);
        int maxBudget = Math.max(wakeCap, queuedDepth);
        boolean woke = false;
        for (var e : entries.entrySet()) {
            var scope = e.getKey();
            if (scope.role() != role || !groupMatches(scope.group(), group)) continue;
            var entry = e.getValue();
            int nextBudget =
                    endpointClosed
                            ? (entry.budget == 0 && orderedQueue.hasParked(scope) ? 1 : 0)
                            : (int) Math.min(maxBudget, (long) entry.budget + freeSlotsHint);
            if (nextBudget > 0) {
                openEntry(entry, nextBudget, seq, false);
                woke = true;
            }
        }
        return woke;
    }

    static boolean groupMatches(String a, String b) {
        return a == null || b == null || Objects.equals(a, b);
    }

    void brakeOnBlocked(WaitScope scope, long attemptSeq, boolean createIfAbsent) {
        var entry =
                createIfAbsent
                        ? entries.computeIfAbsent(scope, ignored -> new Entry())
                        : entries.get(scope);
        if (entry == null) return;
        long latestSeq = latestCapacitySeqFor(scope);
        if (latestSeq > entry.openSeq) openEntry(entry, entry.budget, latestSeq, false);
        if (attemptSeq >= entry.openSeq) openEntry(entry, 0, entry.openSeq, false);
        else if (createIfAbsent) entry.budget = Math.max(entry.budget, 1);
    }

    void creditSingleProbeIfZero(WaitScope scope) {
        var entry = scope == null ? null : entries.get(scope);
        if (entry == null) return;
        if (!orderedQueue.hasParked(scope)) entries.remove(scope, entry);
        else if (entry.budget == 0) openEntry(entry, 1, ++capacityChangeSequence, false);
    }

    void releaseBarrierForDeparted(
            RoleType role, String group, RequestContext departed, long nowMs) {
        if (!priorityOrdering
                || entries.isEmpty()
                || departed == null
                || (role != RoleType.DECODE && role != RoleType.VIT)) {
            return;
        }
        int prio = SchedulingQueue.priority(departed);
        Predicate<RequestContext> ok = w -> canPlan(w, nowMs);
        if (orderedQueue.highestParkedPriority(new WaitScope(role, null), ok) >= prio
                || (group != null
                        && orderedQueue.highestParkedPriority(new WaitScope(role, group), ok)
                                >= prio)) {
            return;
        }
        for (var e : entries.entrySet()) {
            var scope = e.getKey();
            if (scope.role() != role || !groupMatches(scope.group(), group)) continue;
            int top = orderedQueue.highestParkedPriority(scope, ok);
            if (top > Integer.MIN_VALUE && prio > top && e.getValue().budget == 0) {
                openEntry(e.getValue(), 1, ++capacityChangeSequence, false);
            }
        }
    }

    static boolean canPlan(RequestContext request, long nowMs) {
        return !request.isResponseDone()
                && nowMs < request.getRequestExpiresAtMs()
                && request.isOpenForPlanning();
    }

    void preparePeriodicProbes(
            Predicate<RequestContext> eligible,
            Predicate<WaitScope> hasExecuting,
            ToIntFunction<WaitScope> scopeBarrier) {
        long periodicSeq = ++capacityChangeSequence;
        entries.keySet().removeIf(scope -> !orderedQueue.hasParked(scope));
        for (var e : entries.entrySet()) {
            var scope = e.getKey();
            var entry = e.getValue();
            if (entry.budget > 0 || hasExecuting.test(scope)) continue;
            int top = unblockedTop(scope, eligible, scopeBarrier);
            if (top == Integer.MIN_VALUE) continue;
            if (top != entry.periodicProbePriority
                    || entry.activeProbeRound == 0L
                    || !orderedQueue.hasUnprobedParked(
                            scope, top, entry.activeProbeRound, eligible)) {
                entry.activeProbeRound = ++nextProbeRound;
                entry.periodicProbePriority = top;
            }
            openEntry(entry, 1, periodicSeq, true);
        }
    }

    void pumpReadyScopes(
            int maxPumps,
            Predicate<RequestContext> eligible,
            Predicate<RequestContext> parkedEligible,
            ToIntFunction<WaitScope> scopeBarrier,
            ToIntFunction<WaitScope> activeForScope,
            BiConsumer<RequestContext, WaitScope> onPolled) {
        entries.keySet().removeIf(scope -> !orderedQueue.hasParked(scope));
        List<Ready> readyScopes = null;
        for (var e : entries.entrySet()) {
            if (e.getValue().budget <= 0) continue;
            int top =
                    priorityOrdering ? orderedQueue.highestParkedPriority(e.getKey(), eligible) : 0;
            if (priorityOrdering && top == Integer.MIN_VALUE) continue;
            if (readyScopes == null) readyScopes = new ArrayList<>(entries.size());
            readyScopes.add(new Ready(e.getKey(), e.getValue(), top));
        }
        if (readyScopes == null) return;
        if (priorityOrdering && readyScopes.size() > 1) {
            readyScopes.sort(Comparator.comparingInt(Ready::top).reversed());
        }
        int remaining = maxPumps;
        for (var ready : readyScopes) {
            var scope = ready.scope();
            var entry = ready.entry();
            long round = entry.periodicProbe ? entry.activeProbeRound : 0L;
            int active = activeForScope.applyAsInt(scope);
            while (entry.budget > 0 && active < wakeCap && remaining > 0) {
                int top = unblockedTop(scope, eligible, scopeBarrier);
                if (top == Integer.MIN_VALUE) break;
                var parked = orderedQueue.pollHighestParked(scope, round, parkedEligible);
                if (parked != null) {
                    entry.budget--;
                    active++;
                    remaining--;
                    onPolled.accept(parked, scope);
                    continue;
                }
                if (entry.periodicProbe
                        && !orderedQueue.hasUnprobedParked(scope, top, round, eligible)) {
                    openEntry(entry, 0, entry.openSeq, false);
                }
                break;
            }
        }
    }

    private int unblockedTop(
            WaitScope scope,
            Predicate<RequestContext> eligible,
            ToIntFunction<WaitScope> scopeBarrier) {
        if (!priorityOrdering) return 0;
        int top = orderedQueue.highestParkedPriority(scope, eligible);
        return top == Integer.MIN_VALUE || top < scopeBarrier.applyAsInt(scope)
                ? Integer.MIN_VALUE
                : top;
    }

    private long latestCapacitySeqFor(WaitScope scope) {
        long seq = latestScopeCapacitySeq.getOrDefault(scope, 0L);
        return scope.group() == null
                ? seq
                : Math.max(seq, latestUnscopedCapacitySeq.getOrDefault(scope.role(), 0L));
    }

    private static void openEntry(Entry entry, int budget, long seq, boolean periodicProbe) {
        entry.budget = budget;
        entry.openSeq = seq;
        entry.periodicProbe = periodicProbe;
    }

    private record Ready(WaitScope scope, Entry entry, int top) {}

    /**
     * Per-scope slot budget and periodic probe cursor.
     */
    private static final class Entry {
        private int budget;
        private long openSeq;
        private boolean periodicProbe;
        private long activeProbeRound;
        private int periodicProbePriority = -1;
    }
}
