package org.flexlb.balance.preemption;

/** Authoritative terminal proof for one exact preemption victim. */
public record VictimTerminal(String requestId) {

    public VictimTerminal {
        if (!org.flexlb.dao.loadbalance.RequestIdOrder.validPreemptionId(requestId)) {
            throw new IllegalArgumentException(
                    "requestId must be nonblank");
        }
    }
}
