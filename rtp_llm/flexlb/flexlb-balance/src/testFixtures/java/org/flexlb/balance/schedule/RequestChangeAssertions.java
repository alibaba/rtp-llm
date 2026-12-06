package org.flexlb.balance.schedule;

import java.util.function.Function;

/**
 * Captures before/after request state views for transition assertions.
 */
public final class RequestChangeAssertions {
    private RequestChangeAssertions() {}

    public static Update record(
            RequestContext request, Function<RequestContext, RequestState> change) {
        synchronized (request) {
            var before = request.toRequestState();
            var after = change.apply(request);
            return new Update(
                    after == null
                            ? UpdateKind.STALE
                            : after.equals(before) ? UpdateKind.NO_CHANGE : UpdateKind.APPLIED,
                    before,
                    after == null ? before : after);
        }
    }

    public enum UpdateKind {
        APPLIED,
        NO_CHANGE,
        STALE
    }

    public record Update(UpdateKind kind, RequestState before, RequestState after) {}
}
