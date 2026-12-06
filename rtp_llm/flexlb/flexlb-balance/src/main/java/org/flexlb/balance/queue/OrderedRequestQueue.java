package org.flexlb.balance.queue;

import org.flexlb.balance.schedule.RequestContext;
import org.flexlb.config.service.RoleType;
import org.flexlb.util.PriorityNormalizer;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.Comparator;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Predicate;

import static com.google.common.base.Preconditions.checkState;

/**
 * Maintains the model queue with optional priority buckets, FIFO ordering within each priority,
 * and O(1) separation between ready requests and capacity-parked requests indexed by
 * {@link WaitScope}.
 *
 * <p>The QueuedRequestScheduler lock is the sole synchronization boundary. Private nodes let
 * completion, cancellation, parking, and unparking unlink an arbitrary request in O(1) without
 * scanning parked entries during planning. Ready buckets keep a scan cursor per bucket.</p>
 */
public final class OrderedRequestQueue implements SchedulingQueue {
    private static final int PRIORITY_LEVELS = PriorityNormalizer.MAX_PRIORITY + 1;

    private final boolean priorityOrdering;

    private final Comparator<RequestContext> order;
    private final Bucket[] readyBuckets;
    private final BitSet readyNonEmpty = new BitSet(PRIORITY_LEVELS);
    private final BitSet pendingPriorities = new BitSet(PRIORITY_LEVELS);
    private final int[] priorityCounts = new int[PRIORITY_LEVELS];
    private final Map<RequestContext, Node> members = new IdentityHashMap<>();
    private final Map<WaitScope, ParkedBucketIndex> parkedByScope = new HashMap<>();

    private long nextSequence;
    private int totalParked;

    public OrderedRequestQueue(boolean priorityOrdering) {
        this.priorityOrdering = priorityOrdering;
        this.order =
                priorityOrdering
                        ? Comparator.comparingInt(SchedulingQueue::priority)
                                .reversed()
                                .thenComparingLong(RequestContext::getPlacementSequence)
                        : Comparator.comparingLong(RequestContext::getPlacementSequence);
        this.readyBuckets = new Bucket[priorityOrdering ? PRIORITY_LEVELS : 1];
    }

    @Override
    public void add(RequestContext request) {
        checkState(!members.containsKey(request), "request is already queued");
        request.setPlacementSequence(++nextSequence);
        insertNew(request);
    }

    @Override
    public int[] priorityCounts() {
        return priorityCounts.clone();
    }

    @Override
    public int size() {
        return members.size();
    }

    /**
     * Restores a previously queued request to its original sequence position without issuing a new
     * sequence.
     */
    @Override
    public void restore(RequestContext request) {
        checkState(
                request.getPlacementSequence() > 0L,
                "only a previously queued request can be restored");
        insertNew(request);
    }

    /**
     * Scans only unparked ready requests in FIFO or priority order within the budget. Eligibility
     * may remove entries, but must not requeue an already selected entry.
     */
    @Override
    public List<RequestContext> scanForPlanningCandidates(
            int candidateLimit, int scanBudget, Predicate<RequestContext> eligible) {
        if (candidateLimit <= 0) return List.of();
        var selected = new ArrayList<RequestContext>(Math.min(candidateLimit, members.size()));
        while (scanBudget > 0 && selected.size() < candidateLimit && !pendingPriorities.isEmpty()) {
            var node = nextReadyNodeToScan();
            scanBudget--;
            if (!eligible.test(node.request)) continue;
            selected.add(node.request);
        }
        selected.sort(order);
        return selected;
    }

    @Override
    public void retry(RequestContext request) {
        var entry = members.get(request);
        if (entry == null || entry.waitScope != null) return;
        int index = bucketIndex(request);
        var bucket = readyBuckets[index];
        if (bucket == null) return;
        if (bucket.nextToScan == null
                || request.getPlacementSequence()
                        < bucket.nextToScan.request.getPlacementSequence()) {
            bucket.nextToScan = entry;
        }
        pendingPriorities.set(index);
    }

    @Override
    public void park(RequestContext request, WaitScope scope) {
        Objects.requireNonNull(scope, "scope");
        var node = members.get(request);
        if (node == null || scope.equals(node.waitScope)) return;
        if (node.waitScope != null) {
            removeFromParked(node);
        } else {
            removeFromReady(node);
        }
        insertIntoParked(node, scope);
    }

    @Override
    public void unpark(RequestContext request) {
        var node = members.get(request);
        if (node == null || node.waitScope == null) return;
        removeFromParked(node);
        insertIntoReady(node, true);
    }

    @Override
    public boolean isParked(RequestContext request) {
        var node = members.get(request);
        return node != null && node.waitScope != null;
    }

    @Override
    public WaitScope parkedScope(RequestContext request) {
        var node = members.get(request);
        return node == null ? null : node.waitScope;
    }

    @Override
    public boolean hasParked(WaitScope scope) {
        if (totalParked <= 0 || scope == null) return false;
        var parked = parkedByScope.get(scope);
        return parked != null && parked.count > 0;
    }

    @Override
    public List<WaitScope> parkedScopes(RoleType role) {
        if (totalParked <= 0 || role == null) return List.of();
        List<WaitScope> active = null;
        for (var entry : parkedByScope.entrySet()) {
            if (entry.getKey().role() == role && entry.getValue().count > 0) {
                if (active == null) active = new ArrayList<>(4);
                active.add(entry.getKey());
            }
        }
        return active == null ? List.of() : active;
    }

    @Override
    public int highestEligiblePriority(Predicate<RequestContext> eligible) {
        if (!priorityOrdering || readyNonEmpty.isEmpty()) return Integer.MIN_VALUE;
        for (int p = readyNonEmpty.previousSetBit(readyBuckets.length - 1);
                p >= 0;
                p = readyNonEmpty.previousSetBit(p - 1)) {
            var bucket = readyBuckets[p];
            for (var node = bucket.head; node != null; node = node.next) {
                if (eligible.test(node.request)) return p;
            }
        }
        return Integer.MIN_VALUE;
    }

    @Override
    public int highestParkedPriority(WaitScope scope, Predicate<RequestContext> eligible) {
        if (!priorityOrdering || totalParked <= 0 || scope == null || scope.role() == null) {
            return Integer.MIN_VALUE;
        }
        var parked = parkedByScope.get(scope);
        if (parked == null || parked.nonEmpty.isEmpty()) return Integer.MIN_VALUE;
        for (int p = parked.nonEmpty.previousSetBit(parked.buckets.length - 1);
                p >= 0;
                p = parked.nonEmpty.previousSetBit(p - 1)) {
            var bucket = parked.buckets[p];
            for (var node = bucket.head; node != null; node = node.next) {
                if (eligible == null || eligible.test(node.request)) return p;
            }
        }
        return Integer.MIN_VALUE;
    }

    @Override
    public boolean hasUnprobedParked(
            WaitScope scope,
            int targetPriority,
            long probeRound,
            Predicate<RequestContext> eligible) {
        if (totalParked <= 0 || scope == null || probeRound == 0L) return false;
        var parked = parkedByScope.get(scope);
        if (parked == null || parked.count <= 0) return false;
        int index = priorityOrdering ? targetPriority : 0;
        if (index < 0 || index >= parked.buckets.length) return false;
        var bucket = parked.buckets[index];
        if (bucket == null) return false;
        for (var node = bucket.head; node != null; node = node.next) {
            if (node.request.getLastProbeRound() != probeRound
                    && (eligible == null || eligible.test(node.request))) {
                return true;
            }
        }
        return false;
    }

    @Override
    public RequestContext pollHighestParked(
            WaitScope scope, long probeRound, Predicate<RequestContext> eligible) {
        if (totalParked <= 0 || scope == null) return null;
        var parked = parkedByScope.get(scope);
        if (parked == null || parked.nonEmpty.isEmpty()) return null;
        for (int p = parked.nonEmpty.previousSetBit(parked.buckets.length - 1);
                p >= 0;
                p = parked.nonEmpty.previousSetBit(p - 1)) {
            var bucket = parked.buckets[p];
            boolean sawEligibleAtPriority = false;
            for (var node = bucket.head; node != null; node = node.next) {
                if (eligible != null && !eligible.test(node.request)) continue;
                sawEligibleAtPriority = true;
                if (probeRound != 0L && node.request.getLastProbeRound() == probeRound) continue;
                removeFromParked(node);
                if (probeRound != 0L) node.request.setLastProbeRound(probeRound);
                insertIntoReady(node, false);
                return node.request;
            }
            if (probeRound != 0L && priorityOrdering && sawEligibleAtPriority) {
                return null;
            }
        }
        return null;
    }

    @Override
    public void beginScan() {
        for (int index = readyNonEmpty.nextSetBit(0);
                index >= 0;
                index = readyNonEmpty.nextSetBit(index + 1)) {
            var bucket = readyBuckets[index];
            bucket.nextToScan = bucket.head;
            pendingPriorities.set(index, bucket.head != null);
        }
    }

    @Override
    public boolean hasUnscannedRequests() {
        return !pendingPriorities.isEmpty();
    }

    @Override
    public List<RequestContext> drain() {
        List<RequestContext> entries = new ArrayList<>(members.size());
        for (var node : members.values()) {
            node.previous = null;
            node.next = null;
            node.waitScope = null;
            entries.add(node.request);
        }
        members.clear();
        for (int i = 0; i < readyBuckets.length; i++) {
            readyBuckets[i] = null;
        }
        readyNonEmpty.clear();
        pendingPriorities.clear();
        parkedByScope.clear();
        java.util.Arrays.fill(priorityCounts, 0);
        totalParked = 0;
        entries.sort(order);
        checkState(members.isEmpty(), "ordered queue drain left active entries");
        checkState(totalParked == 0, "ordered queue drain left parked entries");
        return entries;
    }

    @Override
    public boolean remove(RequestContext request) {
        Node entry = members.remove(request);
        if (entry == null) return false;
        if (entry.waitScope != null) {
            removeFromParked(entry);
        } else {
            removeFromReady(entry);
        }
        priorityCounts[SchedulingQueue.priority(request)]--;
        return true;
    }

    @Override
    public boolean contains(RequestContext request) {
        return members.containsKey(request);
    }

    private void insertNew(RequestContext request) {
        checkState(!members.containsKey(request), "request is already queued");
        Node entry = new Node(request);
        members.put(request, entry);
        priorityCounts[SchedulingQueue.priority(request)]++;
        insertIntoReady(entry, true);
    }

    private void insertIntoReady(Node entry, boolean rewindScan) {
        int index = bucketIndex(entry.request);
        Bucket bucket = readyBuckets[index];
        if (bucket == null) readyBuckets[index] = bucket = new Bucket();
        bucket.insertOrdered(entry);
        readyNonEmpty.set(index);
        if (rewindScan
                && (bucket.nextToScan == null
                        || entry.request.getPlacementSequence()
                                < bucket.nextToScan.request.getPlacementSequence())) {
            bucket.nextToScan = entry;
            pendingPriorities.set(index);
        }
    }

    /**
     * FIFO uses bucket zero; PRIORITY uses the request's priority as its bucket.
     */
    private int bucketIndex(RequestContext request) {
        return priorityOrdering ? SchedulingQueue.priority(request) : 0;
    }

    private void removeFromReady(Node entry) {
        int index = bucketIndex(entry.request);
        Bucket bucket = readyBuckets[index];
        bucket.remove(entry);
        if (bucket.nextToScan == null) pendingPriorities.clear(index);
        if (bucket.head == null) readyNonEmpty.clear(index);
    }

    private void insertIntoParked(Node entry, WaitScope scope) {
        var parked =
                parkedByScope.computeIfAbsent(
                        scope, ignored -> new ParkedBucketIndex(readyBuckets.length));
        int index = bucketIndex(entry.request);
        Bucket bucket = parked.buckets[index];
        if (bucket == null) parked.buckets[index] = bucket = new Bucket();
        bucket.insertOrdered(entry);
        parked.nonEmpty.set(index);
        parked.count++;
        entry.waitScope = scope;
        totalParked++;
    }

    private void removeFromParked(Node entry) {
        var scope = entry.waitScope;
        if (scope == null) return;
        entry.waitScope = null;
        totalParked = Math.max(0, totalParked - 1);
        var parked = parkedByScope.get(scope);
        if (parked == null) return;
        int index = bucketIndex(entry.request);
        Bucket bucket = parked.buckets[index];
        if (bucket != null) {
            bucket.remove(entry);
            if (bucket.head == null) parked.nonEmpty.clear(index);
        }
        parked.count = Math.max(0, parked.count - 1);
        if (parked.count == 0) parkedByScope.remove(scope);
    }

    private Node nextReadyNodeToScan() {
        int index = pendingPriorities.previousSetBit(readyBuckets.length - 1);
        var bucket = readyBuckets[index];
        var entry = bucket.nextToScan;
        bucket.nextToScan = entry.next;
        if (entry.next == null) pendingPriorities.clear(index);
        return entry;
    }

    /**
     * Links one queued request to its neighbors and tracks its parked scope.
     */
    private static final class Node {
        private final RequestContext request;
        private Node previous;
        private Node next;
        private WaitScope waitScope;

        private Node(RequestContext request) {
            this.request = request;
        }
    }

    /**
     * Per-WaitScope priority-bucket index enabling O(1) highest-priority queries and extraction.
     */
    private static final class ParkedBucketIndex {
        private final Bucket[] buckets;
        private final BitSet nonEmpty;
        private int count;

        private ParkedBucketIndex(int bucketCount) {
            this.buckets = new Bucket[bucketCount];
            this.nonEmpty = new BitSet(bucketCount);
        }
    }

    /**
     * Retains sequence-ordered doubly linked FIFO nodes and an optional scan cursor.
     */
    private static final class Bucket {
        private Node head;
        private Node tail;
        private Node nextToScan;

        private void insertOrdered(Node entry) {
            long seq = entry.request.getPlacementSequence();
            if (tail == null || tail.request.getPlacementSequence() <= seq) {
                entry.previous = tail;
                entry.next = null;
                if (tail == null) head = entry;
                else tail.next = entry;
                tail = entry;
                return;
            }
            if (seq < head.request.getPlacementSequence()) {
                entry.previous = null;
                entry.next = head;
                head.previous = entry;
                head = entry;
                return;
            }
            Node after = head.next;
            while (after != null && after.request.getPlacementSequence() < seq) {
                after = after.next;
            }
            Node previous = after == null ? tail : after.previous;
            entry.previous = previous;
            entry.next = after;
            previous.next = entry;
            if (after == null) tail = entry;
            else after.previous = entry;
        }

        private void remove(Node entry) {
            Node previous = entry.previous;
            Node next = entry.next;
            if (nextToScan == entry) {
                nextToScan = next;
            }
            if (previous == null) {
                checkState(head == entry, "ordered queue head linkage is inconsistent");
                head = next;
            } else {
                previous.next = next;
            }
            if (next == null) {
                checkState(tail == entry, "ordered queue tail linkage is inconsistent");
                tail = previous;
            } else {
                next.previous = previous;
            }
            entry.previous = null;
            entry.next = null;
        }
    }
}
