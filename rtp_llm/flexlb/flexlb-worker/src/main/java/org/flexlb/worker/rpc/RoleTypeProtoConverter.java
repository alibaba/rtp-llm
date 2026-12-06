package org.flexlb.worker.rpc;

import org.flexlb.config.service.RoleType;
import org.flexlb.worker.rpc.protocol.EngineRpcService;

import static com.google.common.base.Preconditions.checkArgument;

/**
 * Bidirectional converter between {@link RoleType} (domain enum) and
 * {@link EngineRpcService.RoleTypePB} (proto-generated enum).
 *
 * <p>Lives in flexlb-grpc (not flexlb-common) to avoid a reverse dependency:
 * flexlb-common must not depend on flexlb-grpc.</p>
 */
public final class RoleTypeProtoConverter {
    private RoleTypeProtoConverter() {}

    /**
     * Read WorkerStatusPB across the legacy string and typed enum schemas.
     */
    public static RoleType fromWorkerStatus(EngineRpcService.WorkerStatusPB status) {
        RoleType resolved = null;
        if (status.getRoleType() != EngineRpcService.RoleTypePB.ROLE_TYPE_PDFUSION) {
            resolved =
                    requireKnown(
                            fromProto(status.getRoleType()), "role_type=" + status.getRoleType());
        }
        String name = status.getRole();
        if (name != null && !name.isEmpty()) {
            resolved =
                    merge(
                            resolved,
                            requireKnown(RoleType.fromString(name), "role='" + name + "'"),
                            "role='" + name + "'");
        }
        // The original proto3 enum omitted PDFUSION=0 from the wire.
        return resolved != null ? resolved : RoleType.PDFUSION;
    }

    /**
     * Convert proto enum to domain {@link RoleType}.
     */
    public static RoleType fromProto(EngineRpcService.RoleTypePB proto) {
        return switch (proto) {
            case ROLE_TYPE_PDFUSION -> RoleType.PDFUSION;
            case ROLE_TYPE_PREFILL -> RoleType.PREFILL;
            case ROLE_TYPE_DECODE -> RoleType.DECODE;
            case ROLE_TYPE_VIT -> RoleType.VIT;
            case ROLE_TYPE_FRONTEND -> RoleType.FRONTEND;
            case ROLE_TYPE_ENCODER -> RoleType.ENCODER;
            default -> null;
        };
    }

    private static RoleType requireKnown(RoleType role, String source) {
        checkArgument(role != null, "unknown RoleAddrPB %s", source);
        return role;
    }

    private static RoleType merge(RoleType resolved, RoleType candidate, String source) {
        checkArgument(
                resolved == null || resolved == candidate,
                "conflicting RoleAddrPB role from %s: resolved=%s, candidate=%s",
                source,
                resolved,
                candidate);
        return candidate;
    }
}
