package org.flexlb.balance.queue;

import org.flexlb.balance.schedule.RequestContext;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Predicate;

/**
 * Independent test implementation: no intrusive links or default-queue delegation.
 */
public final class ListSchedulingQueue implements SchedulingQueue {
    private static final Comparator<RequestContext> ORDER =
            Comparator.comparingLong(RequestContext::getPlacementSequence);

    private final List<RequestContext> entries = new ArrayList<>();
    private final Set<RequestContext> pending = new HashSet<>();
    private final Map<RequestContext, WaitScope> parked = new HashMap<>();

    private long sequence;

    @Override
    public boolean contains(RequestContext request) {
        return entries.contains(request);
    }

    @Override
    public void add(RequestContext entry) {
        entry.setPlacementSequence(++sequence);
        entries.add(entry);
        pending.add(entry);
    }

    @Override
    public void restore(RequestContext entry) {
        entries.add(entry);
        for (var candidate : entries) {
            if (!parked.containsKey(candidate)
                    && candidate.getPlacementSequence() >= entry.getPlacementSequence()) {
                pending.add(candidate);
            }
        }
    }

    @Override
    public List<RequestContext> scanForPlanningCandidates(
            int limit, int budget, Predicate<RequestContext> eligible) {
        var ordered = new ArrayList<>(pending);
        ordered.sort(ORDER);
        var result = new ArrayList<RequestContext>();
        int examined = 0;
        for (var entry : ordered) {
            if (result.size() >= limit || examined++ >= budget) break;
            pending.remove(entry);
            if (!parked.containsKey(entry) && eligible.test(entry)) result.add(entry);
        }
        return result;
    }

    @Override
    public void park(RequestContext request, WaitScope scope) {
        if (!entries.contains(request) || scope == null) return;
        pending.remove(request);
        parked.put(request, scope);
    }

    @Override
    public void unpark(RequestContext request) {
        if (parked.remove(request) != null && entries.contains(request)) {
            pending.add(request);
        }
    }

    @Override
    public boolean isParked(RequestContext request) {
        return parked.containsKey(request);
    }

    @Override
    public WaitScope parkedScope(RequestContext request) {
        return parked.get(request);
    }

    @Override
    public boolean hasParked(WaitScope scope) {
        return scope != null && parked.containsValue(scope);
    }

    @Override
    public RequestContext pollHighestParked(
            WaitScope scope, long probeRound, Predicate<RequestContext> eligible) {
        if (scope == null) return null;
        var candidates = new ArrayList<RequestContext>();
        for (var entry : parked.entrySet()) {
            if (scope.equals(entry.getValue())) candidates.add(entry.getKey());
        }
        candidates.sort(ORDER);
        for (var candidate : candidates) {
            if (probeRound != 0L && candidate.getLastProbeRound() == probeRound) continue;
            if (eligible != null && !eligible.test(candidate)) continue;
            parked.remove(candidate);
            if (probeRound != 0L) candidate.setLastProbeRound(probeRound);
            return candidate;
        }
        return null;
    }

    @Override
    public void beginScan() {
        for (var entry : entries) {
            if (!parked.containsKey(entry)) pending.add(entry);
        }
    }

    @Override
    public void retry(RequestContext request) {
        if (entries.contains(request) && !parked.containsKey(request)) pending.add(request);
    }

    @Override
    public boolean hasUnscannedRequests() {
        return !pending.isEmpty();
    }

    @Override
    public int size() {
        return entries.size();
    }

    @Override
    public int[] priorityCounts() {
        int[] counts = new int[org.flexlb.util.PriorityNormalizer.MAX_PRIORITY + 1];
        for (var entry : entries) counts[SchedulingQueue.priority(entry)]++;
        return counts;
    }

    @Override
    public List<RequestContext> drain() {
        var result = new ArrayList<>(entries);
        for (var entry : result) remove(entry);
        return result;
    }

    @Override
    public boolean remove(RequestContext entry) {
        if (!entries.remove(entry)) return false;
        pending.remove(entry);
        parked.remove(entry);
        return true;
    }
}
