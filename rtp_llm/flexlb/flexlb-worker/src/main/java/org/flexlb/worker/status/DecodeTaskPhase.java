package org.flexlb.worker.status;

/**
 * Decode admission phase of one request tracked by the Master. Ordinal order is the preemption
 * stage order: earlier phases are cheaper to preempt.
 */
public enum DecodeTaskPhase {

    /**
     * Route resources reserved locally; no delivery has been published.
     */
    LOCAL_RESERVED,

    /**
     * Engine accepted the request and allocated KV, but has not started it.
     */
    ACCEPTED_NOT_RUNNING,

    /**
     * Engine is running the request. Preemption requires Cancel and release confirmation.
     */
    RUNNING;

    /**
     * Whether preemption must go through the engine Cancel path.
     */
    public boolean requiresEngineCancel() {
        return this == ACCEPTED_NOT_RUNNING || this == RUNNING;
    }
}
