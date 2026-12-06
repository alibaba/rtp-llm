package org.flexlb.balance.schedule;

import org.flexlb.balance.schedule.ResponseDispatcher.RequestFuture;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import java.util.function.Predicate;

/**
 * Shared identity directory; request decisions remain with the exact context and its owner.
 */
@Component
public final class RequestRepository {
    private final Object registrationLock = new Object();
    private final EnumMap<RequestPhase, ConcurrentMap<String, ActiveRequest>> activeByPhase =
            new EnumMap<>(RequestPhase.class);
    private final EnumMap<RequestPhase, ConcurrentMap<String, ArchivedRequest>> archivedByPhase =
            new EnumMap<>(RequestPhase.class);

    private volatile boolean closed;
    private volatile boolean stopping;

    public RequestRepository() {
        for (RequestPhase phase : RequestPhase.values()) {
            activeByPhase.put(phase, new ConcurrentHashMap<>());
            archivedByPhase.put(phase, new ConcurrentHashMap<>());
        }
    }

    @org.springframework.scheduling.annotation.Scheduled(fixedRate = 60_000L)
    public void maintainExpiration() {
        if (!closed) expireArchivedRecords(System.currentTimeMillis() - 10_000L);
    }

    public boolean retainsIdentity(String requestId) {
        return activeByPhase.values().stream().anyMatch(map -> map.containsKey(requestId))
                || archivedByPhase.values().stream().anyMatch(map -> map.containsKey(requestId));
    }

    public boolean isClosed() {
        return closed;
    }

    public long oldestLiveRequestAgeMs() {
        long oldest = Long.MAX_VALUE;
        for (RequestContext context : snapshotActive()) {
            oldest = Math.min(oldest, context.telemetry().timing().registeredAtMs());
        }
        return oldest == Long.MAX_VALUE ? 0L : Math.max(0L, System.currentTimeMillis() - oldest);
    }

    public List<RequestState> snapshotActiveRequests() {
        List<RequestState> snapshots = new ArrayList<>(liveRequestCount());
        for (RequestContext context :
                snapshotActive(request -> request.phase() != RequestContext.Phase.CLOSED)) {
            synchronized (context) {
                if (isCurrent(context) && context.phase() != RequestContext.Phase.CLOSED) {
                    var state = context.toRequestState();
                    if (state != null) snapshots.add(state);
                }
            }
        }
        snapshots.sort(
                (left, right) -> {
                    int createdOrder = Long.compare(left.createdAtMs(), right.createdAtMs());
                    return createdOrder != 0
                            ? createdOrder
                            : left.requestId().compareTo(right.requestId());
                });
        return List.copyOf(snapshots);
    }

    public int liveRequestCount() {
        return activeByPhase.values().stream().mapToInt(Map::size).sum();
    }

    public RequestState getRequestState(String requestId) {
        return getRequestState(requestId, RequestPhase.GENERATION);
    }

    public RequestState getRequestState(String requestId, RequestPhase phase) {
        RequestContext context = findActive(requestId, phase);
        RequestState archived = findArchived(requestId, phase);
        return context != null ? context.toRequestState() : archived;
    }

    public RequestContext findActive(String requestId) {
        return findActive(requestId, RequestPhase.GENERATION);
    }

    public RequestContext findActive(String requestId, RequestPhase phase) {
        var active = activeByPhase.get(phase).get(requestId);
        return active == null ? null : active.context();
    }

    public boolean closeRegistration() {
        synchronized (registrationLock) {
            if (closed) {
                return false;
            }
            closed = true;
            return true;
        }
    }

    public void stopAccepting() {
        synchronized (registrationLock) {
            stopping = true;
        }
    }

    /**
     * Wait only for accepted response futures; resource cleanup follows separately.
     */
    public boolean awaitResponses(long deadlineNanos) {
        if (!stopping) throw new IllegalStateException("stop accepting requests before draining");
        for (var context : snapshotActive(request -> !request.getFuture().isDone())) {
            var response = context.getFuture();
            if (response.isDone()) continue;
            long remaining =
                    deadlineNanos == Long.MAX_VALUE
                            ? Long.MAX_VALUE
                            : deadlineNanos - System.nanoTime();
            if (remaining <= 0L) return false;
            try {
                response.get(remaining, java.util.concurrent.TimeUnit.NANOSECONDS);
            } catch (java.util.concurrent.ExecutionException
                    | java.util.concurrent.CancellationException completed) {
                // A failed or cancelled response is finished; the scheduler still owns request
                // cleanup.
            } catch (java.util.concurrent.TimeoutException timeout) {
                return false;
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                return false;
            }
        }
        return true;
    }

    RequestState findArchived(String requestId, RequestPhase phase) {
        var archived = archivedByPhase.get(phase).get(requestId);
        return archived == null ? null : archived.state();
    }

    RequestState findArchived(String requestId, RequestPhase phase, RequestLifecycle owner) {
        var archived = archivedByPhase.get(phase).get(requestId);
        return archived != null && archived.owner() == owner ? archived.state() : null;
    }

    List<RequestContext> snapshotActive() {
        return snapshotActive(request -> true);
    }

    /**
     * Filters before collecting request references. Request state may change after filtering;
     * callers must recheck it before committing changes.
     */
    List<RequestContext> snapshotActive(Predicate<RequestContext> filter) {
        return activeByPhase.values().stream()
                .flatMap(map -> map.values().stream())
                .map(ActiveRequest::context)
                .filter(filter)
                .toList();
    }

    List<RequestContext> snapshotActiveForOwner(
            RequestLifecycle owner, Predicate<RequestContext> filter) {
        return activeByPhase.values().stream()
                .flatMap(map -> map.values().stream())
                .filter(active -> active.owner() == owner && filter.test(active.context()))
                .map(ActiveRequest::context)
                .toList();
    }

    boolean isOwnedBy(RequestContext exact, RequestLifecycle owner) {
        return owner != null && ownerOf(exact) == owner;
    }

    RequestLifecycle ownerOf(RequestContext exact) {
        if (exact == null || exact.getRequest() == null) return null;
        var phase = exact.getPhase();
        var requestId = exact.getRequestId();
        if (phase == null || requestId == null) return null;
        var active = activeByPhase.get(phase).get(requestId);
        return active != null && active.context() == exact ? active.owner() : null;
    }

    int pendingRequestCount() {
        int pending = 0;
        for (var requests : activeByPhase.values()) {
            for (var active : requests.values()) {
                if (active.context().phase() == RequestContext.Phase.OPEN) {
                    pending++;
                }
            }
        }
        return pending;
    }

    boolean isStopping() {
        return stopping;
    }

    boolean isCurrent(RequestContext exact) {
        return ownerOf(exact) != null;
    }

    RegistrationResult register(
            RequestContext context,
            RequestLifecycle owner,
            RequestFuture response,
            long inactivityTimeoutMs,
            StrategyErrorType schedulingTimeoutError) {
        java.util.Objects.requireNonNull(context);
        java.util.Objects.requireNonNull(owner);
        java.util.Objects.requireNonNull(response);
        if (inactivityTimeoutMs <= 0L) {
            throw new IllegalArgumentException("positive request inactivity timeout required");
        }
        synchronized (registrationLock) {
            if (closed || stopping) {
                return RegistrationResult.CLOSED;
            }
            synchronized (context) {
                String id = context.getRequestId();
                var activeRequests = activeByPhase.get(context.getPhase());
                var archivedRecords = archivedByPhase.get(context.getPhase());
                if (activeRequests.containsKey(id) || archivedRecords.containsKey(id)) {
                    return RegistrationResult.DUPLICATE_ID;
                }
                if (context.isRegistered()) {
                    return RegistrationResult.CONTEXT_BOUND;
                }
                context.register(
                        response,
                        System.currentTimeMillis(),
                        inactivityTimeoutMs,
                        schedulingTimeoutError);
                activeRequests.put(id, new ActiveRequest(context, owner));
            }
            return RegistrationResult.REGISTERED;
        }
    }

    void archive(RequestContext exact, RequestState archivedState) {
        synchronized (registrationLock) {
            var activeRequests = activeByPhase.get(exact.getPhase());
            var active = activeRequests.get(exact.getRequestId());
            if (active == null || active.context() != exact) {
                return;
            }
            archivedByPhase
                    .get(exact.getPhase())
                    .put(exact.getRequestId(), new ArchivedRequest(archivedState, active.owner()));
            activeRequests.remove(exact.getRequestId(), active);
            exact.releaseSchedulingInput();
        }
    }

    void expireArchivedRecords(long before) {
        archivedByPhase
                .values()
                .forEach(
                        map ->
                                map.forEach(
                                        (id, record) ->
                                                removeExactArchived(record.state(), before)));
    }

    boolean removeExactArchived(RequestState exact, long before) {
        if (exact == null || exact.updatedAtMs() >= before) {
            return false;
        }
        synchronized (registrationLock) {
            var archived = archivedByPhase.get(exact.requestPhase()).get(exact.requestId());
            if (archived == null || archived.state() != exact) {
                return false;
            }
            return archivedByPhase.get(exact.requestPhase()).remove(exact.requestId(), archived);
        }
    }

    private record ActiveRequest(RequestContext context, RequestLifecycle owner) {}

    private record ArchivedRequest(RequestState state, RequestLifecycle owner) {}

    enum RegistrationResult {
        REGISTERED,
        DUPLICATE_ID,
        CONTEXT_BOUND,
        CLOSED
    }
}
