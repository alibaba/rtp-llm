package org.flexlb.balance.schedule;

import org.flexlb.worker.rpc.protocol.EngineRpcService;

/**
 * First cause asking the scheduling master to cancel a request.
 */
public enum CancelReason {
    CLIENT_CANCELLED("request cancelled by client"),
    DEADLINE_EXCEEDED("request deadline exceeded"),
    SHUTDOWN("request cancelled during shutdown"),
    PRIORITY_PREEMPTED("preempted by a higher-priority request");

    private final String message;

    CancelReason(String message) {
        this.message = message;
    }

    public String getMessage() {
        return message;
    }

    EngineRpcService.CancelRequestPB toRequest(String requestId, String prefillAddress) {
        int errorCode =
                switch (this) {
                    case CLIENT_CANCELLED, SHUTDOWN -> EngineRpcService.ErrorCodePB.CANCELLED_VALUE;
                    case DEADLINE_EXCEEDED -> EngineRpcService.ErrorCodePB.DEADLINE_EXCEEDED_VALUE;
                    case PRIORITY_PREEMPTED -> 0;
                };
        return EngineRpcService.CancelRequestPB.newBuilder()
                .setRequestId(org.flexlb.worker.rpc.RequestId.toEngineRequestId(requestId))
                .setPrefillAddress(prefillAddress)
                .setCancelErrorCode(errorCode)
                .setCancelErrorMessage(message)
                .build();
    }
}
