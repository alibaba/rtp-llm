package org.flexlb.balance.queue;

import org.flexlb.balance.schedule.RequestContext;
import org.flexlb.config.service.RoleType;
import org.flexlb.util.PriorityNormalizer;

import java.util.List;
import java.util.function.Predicate;

/**
 * Holds requests awaiting scheduling in fixed FIFO or priority order, separating ready entries
 * from capacity-parked entries indexed by {@link WaitScope}. The caller owns synchronization.
 * Removal never ends or archives a request. Restore preserves the original sequence. Membership is
 * keyed by request identity; queue nodes are private implementation details.
 */
public interface SchedulingQueue {
    void add(RequestContext entry);

    boolean contains(RequestContext request);

    void restore(RequestContext entry);

    boolean remove(RequestContext entry);

    List<RequestContext> scanForPlanningCandidates(
            int candidateLimit, int scanBudget, Predicate<RequestContext> eligible);

    default void park(RequestContext request, WaitScope scope) {
        retry(request);
    }

    void retry(RequestContext request);

    default void unpark(RequestContext request) {}

    default boolean isParked(RequestContext request) {
        return false;
    }

    default WaitScope parkedScope(RequestContext request) {
        return null;
    }

    default boolean hasParked(WaitScope scope) {
        return false;
    }

    default List<WaitScope> parkedScopes(RoleType role) {
        return List.of();
    }

    default int highestEligiblePriority(Predicate<RequestContext> eligible) {
        return Integer.MIN_VALUE;
    }

    default int highestParkedPriority(WaitScope scope, Predicate<RequestContext> eligible) {
        return Integer.MIN_VALUE;
    }

    default boolean hasUnprobedParked(
            WaitScope scope,
            int targetPriority,
            long probeRound,
            Predicate<RequestContext> eligible) {
        return false;
    }

    default RequestContext pollHighestParked(
            WaitScope scope, long probeRound, Predicate<RequestContext> eligible) {
        return null;
    }

    void beginScan();

    boolean hasUnscannedRequests();

    int size();

    int[] priorityCounts();

    List<RequestContext> drain();

    static int priority(RequestContext request) {
        int priority = request.getPriority();
        return PriorityNormalizer.isValid(priority)
                ? priority
                : PriorityNormalizer.DEFAULT_PRIORITY;
    }

    /**
     * Role/group wait scope under which a capacity-blocked queue node is parked.
     */
    record WaitScope(RoleType role, String group) {}
}
