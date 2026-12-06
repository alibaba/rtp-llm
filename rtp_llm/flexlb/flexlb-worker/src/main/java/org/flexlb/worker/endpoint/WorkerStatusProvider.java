package org.flexlb.worker.endpoint;

import org.flexlb.config.service.RoleType;
import org.flexlb.worker.status.WorkerStatus;

import java.util.Collection;

/**
 * Provides in-memory worker statuses for a role and group.
 */
public interface WorkerStatusProvider {
    /**
     * Get in-memory worker statuses for a role and group.
     */
    Collection<WorkerStatus> getWorkerStatuses(RoleType roleType, String group);
}
