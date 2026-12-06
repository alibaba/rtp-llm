package org.flexlb.balance.schedule;

import org.flexlb.worker.endpoint.StrategyErrorType;

/**
 * Defines replaceable scheduling decisions and triggers.
 */
public interface RequestScheduler extends AutoCloseable {
    /**
     * Start this implementation's scheduling triggers.
     */
    void start();

    /**
     * Schedule a newly registered request or one whose previous route has been fully released.
     * The implementation decides when to run it and preserves its original ordering on retry.
     */
    void scheduleRequest(RequestContext request);

    /**
     * Remove this exact request from any scheduler-owned waiting queues. Implementations that hold
     * pending requests subscribe via {@link RequestLifecycle#addPendingEndListener}.
     */
    default void removeRequest(RequestContext request) {}

    /**
     * Error code reported when a scheduling deadline expires before route commit.
     */
    default StrategyErrorType schedulingTimeoutError() {
        return StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED;
    }

    /**
     * Number of queued requests not yet handed to delivery; immediate schedulers report zero.
     */
    default int queuedRequestCount() {
        return 0;
    }

    /**
     * Number of registered queued requests without an active decision or pending preemption result.
     */
    default int blockedRequestCount() {
        return 0;
    }

    /**
     * Rejects shutdown calls from threads executing scheduler-owned work before draining starts.
     */
    default void checkShutdownThread() {}

    /**
     * Stop producing scheduling work and cancel owned timers; do not close shared facilities.
     */
    void stop();

    /**
     * Wait for accepted scheduling work, using an absolute System.nanoTime deadline.
     */
    boolean awaitStopped(long deadlineNanos);

    /**
     * Stop, drain scheduler-owned work and release scheduler-owned resources.
     */
    @Override
    void close();
}
