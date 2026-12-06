package org.flexlb.balance.schedule;

import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.RequestEventType;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.endpoint.WorkerRequestEvent;
import org.flexlb.worker.rpc.EngineGrpcClient;

/**
 * Builds role observations and remote-cleanup replies for request lifecycle scenarios.
 */
public final class WorkerEventTestSupport {
    static void publish(RequestLifecycle lifecycle, RequestContext context, RequestEvent event) {
        var tracker = SchedulerTestServices.executionTracker(lifecycle);
        if (event.type() == RequestEventType.REMOTE_CLEANED) {
            tracker.onEngineCancelReply(
                    context, event.route(), EngineGrpcClient.CancelReply.REQUEST_CLEANED);
        } else if (event.type() == RequestEventType.REMOTE_FENCED) {
            tracker.onEngineCancelReply(
                    context, event.route(), EngineGrpcClient.CancelReply.FAILED);
        } else {
            tracker.onWorkerRequestEvent(context, event.route(), event.workerEvent());
        }
    }

    static void publish(RequestScheduler scheduler, RequestContext context, RequestEvent event) {
        publish(SchedulerTestServices.lifecycle(scheduler), context, event);
    }

    static boolean record(RequestContext context, RequestEvent event) {
        if (event == null || event.route() == null) return false;
        if (event.type() == RequestEventType.REMOTE_CLEANED) {
            synchronized (context) {
                var e = context.activeExecution();
                return e != null
                        && e.route() == event.route()
                        && e.markRemoteCleaned(event.nowMs());
            }
        }
        return applyWorkerEvent(context, event.route(), event.workerEvent());
    }

    static boolean applyWorkerEvent(
            RequestContext ctx, RequestRoute route, WorkerRequestEvent event) {
        synchronized (ctx) {
            var e = ctx.activeExecution();
            if (e == null || !e.matches(route, event)) return false;
            var prevDeadlines = ctx.deadlines();
            e.applyWorkerEvent(event);
            var archived = ctx.archiveExecution(e, event.nowMs());
            ctx.refreshDeadlines();
            return archived != null || e.isEnding() || prevDeadlines != ctx.deadlines();
        }
    }

    /**
     * Captures a synthetic worker request event for scheduler lifecycle tests.
     */
    public record RequestEvent(
            RequestRoute route,
            DecodeEndpoint.RequestRegistration reservation,
            RoleType role,
            WorkerEndpoint endpoint,
            RequestEventType type,
            long errorCode,
            String detail,
            long nowMs) {
        WorkerRequestEvent workerEvent() {
            var registration =
                    role == RoleType.DECODE
                            ? reservation
                            : route == null
                                    ? null
                                    : role == RoleType.ENCODER
                                            ? route.encoderRegistration()
                                            : route.prefillRegistration();
            var source = endpoint;
            if (source == null
                    && route != null
                    && type != RequestEventType.ENDPOINT_CLOSED
                    && role != null) {
                source =
                        switch (role) {
                            case DECODE -> route.decodeEndpoint();
                            case ENCODER -> route.encoderEndpoint();
                            case PREFILL, PDFUSION -> route.prefillEndpoint();
                            default -> null;
                        };
            }
            return new WorkerRequestEvent(
                    registration, role, source, type, errorCode, detail, nowMs);
        }
    }
}
