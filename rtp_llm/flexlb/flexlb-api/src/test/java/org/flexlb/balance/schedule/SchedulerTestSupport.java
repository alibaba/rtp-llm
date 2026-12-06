package org.flexlb.balance.schedule;

import org.flexlb.balance.schedule.RequestContext.SelectionAttempt;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.DecodeResources;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.Map;
import java.util.WeakHashMap;

import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Builds and inspects request ownership for API tests.
 */
public final class SchedulerTestSupport {
    private static final Map<RequestLifecycle, RequestRepository> mockRepositories =
            new WeakHashMap<>();
    private static final Map<RequestContext, RequestLifecycle> testOwners =
            java.util.Collections.synchronizedMap(new WeakHashMap<>());

    public static DecodeEndpoint.RequestRegistration decodeRegistration(
            DecodeEndpoint endpoint, long requestId) {
        return endpoint.hasStoppedAcceptingRequests()
                ? null
                : decodeRegistration(endpoint.resourceSnapshot(), requestId);
    }

    public static void bindOwner(RequestContext context, RequestLifecycle owner) {
        if (context != null && owner != null) {
            testOwners.put(context, owner);
        }
    }

    public static SelectionAttempt claim(
            RequestLifecycle lifecycle,
            String id,
            java.util.concurrent.CompletableFuture<?> future) {
        var context = repository(lifecycle).findActive(id);
        return context != null && context.getFuture() == future
                ? lifecycle.tryBeginSelection(context)
                : null;
    }

    public static synchronized RequestRepository repository(RequestLifecycle owner) {
        if (owner == null) return null;
        var repo = (RequestRepository) ReflectionTestUtils.getField(owner, "repository");
        return repo != null
                ? repo
                : mockRepositories.computeIfAbsent(owner, SchedulerTestSupport::mockRepository);
    }

    public static synchronized RequestRepository repository(RequestScheduler owner) {
        return repository(SchedulerTestServices.lifecycle(owner));
    }

    private static DecodeEndpoint.RequestRegistration decodeRegistration(
            DecodeResources.ResourceSnapshot snapshot, long requestId) {
        var request = snapshot.requests().get(String.valueOf(requestId));
        if (request == null) return null;
        return switch (request.phase()) {
            case LOCAL_RESERVED -> request.reservation();
            default -> null;
        };
    }

    private static RequestRepository mockRepository(RequestLifecycle owner) {
        var repository = mock(RequestRepository.class);
        when(repository.findActive(org.mockito.ArgumentMatchers.anyString()))
                .thenAnswer(
                        call -> {
                            var context = mock(RequestContext.class);
                            bindOwner(context, owner);
                            return context;
                        });
        when(repository.ownerOf(org.mockito.ArgumentMatchers.any()))
                .thenAnswer(call -> testOwners.get(call.getArgument(0)));
        when(repository.isOwnedBy(
                        org.mockito.ArgumentMatchers.any(), org.mockito.ArgumentMatchers.any()))
                .thenAnswer(call -> testOwners.get(call.getArgument(0)) == call.getArgument(1));
        return repository;
    }
}
