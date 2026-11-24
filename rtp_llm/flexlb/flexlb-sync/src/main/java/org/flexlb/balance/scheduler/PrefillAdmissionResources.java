package org.flexlb.balance.scheduler;

import org.flexlb.balance.delivery.CapacityBoundary;
import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.PrefillState;
import org.flexlb.balance.projection.RouteProjection;
import org.flexlb.dao.route.RoleType;
import org.flexlb.util.Logger;

import java.util.IdentityHashMap;
import java.util.List;
import java.util.Objects;

/**
 * Shared endpoint-capability mechanics for the two delivery transactions.
 *
 * <p>This class deliberately has no dispatcher selection logic. The active
 * transaction decides which Prefill reservation is prepared; this class owns the
 * optional per-request Decode permit, identity validation, and the canonical
 * post-commit cleanup state machine.</p>
 */
final class PrefillAdmissionResources {

    static final RouteProjection.AdmissionBlockSemantics
            DECODE_BLOCK = new RouteProjection.AdmissionBlockSemantics(
                    "DELIVERY_CAPACITY_DECODE_ENGINE",
                    RouteProjection.AfterProbeAdmission.INDEPENDENT,
                    "");
    private PrefillAdmissionResources() {
    }

    enum MemberOwnership {
        ADMISSION_OWNED,
        ENDPOINT_OWNED,
        OWNERSHIP_LOST
    }

    static final class Member {
        final ScheduledRequest item;
        final DecodeEndpoint.EngineDispatchPermit decode;
        final ScheduledRequest.DecodeBinding selectedDecode;
        MemberOwnership ownership = MemberOwnership.ADMISSION_OWNED;

        Member(
                ScheduledRequest item,
                DecodeEndpoint.EngineDispatchPermit permit) {
            this(item, permit, null);
        }

        Member(ScheduledRequest item, DecodeEndpoint.EngineDispatchPermit permit,
               ScheduledRequest.DecodeBinding selectedDecode) {
            this.selectedDecode = selectedDecode;
            this.item = Objects.requireNonNull(item, "item");
            this.decode = permit;
        }
    }

    static CapacityBoundary.Attempt<Member> prepareMember(
            ScheduledRequest item) {
        ScheduledRequest.DecodeBinding binding = item.decodeBinding();
        if (binding.isDeferred()) {
            var control = item.pendingDecodePreemption();
            if (control != null) {
                return rejected(CapacityBoundary.unavailable(control, DECODE_BLOCK));
            }
            var attempt = binding.decodeSelector().tryDispatch(binding, binding.decodeGroup(), item.allowsDecodeEnginePreemption());
            if (!attempt.accepted()) {
                CapacityBoundary boundary = attempt.boundary();
                return rejected(boundary.unavailable()
                        ? CapacityBoundary.unavailable(boundary.availability(), DECODE_BLOCK) : boundary);
            }
            var dispatch = attempt.value();
            try {
                var selected = binding.bind(dispatch.status(), dispatch.endpoint(), dispatch.reservation());
                return accepted(new Member(item, dispatch.permit(), selected));
            } catch (Throwable failure) {
                return failed(rollbackDispatch(dispatch.permit(), dispatch.endpoint(), dispatch.reservation(), failure));
            }
        }
        if (binding.isAbsent()) {
            // The committed topology has no independent Decode resource.
            // Its Prefill/PDFUSION reservation still follows the same handoff.
            return captureMember(item, null);
        }
        DecodeEndpoint decode = binding.endpoint();
        if (decode == null || binding.reservation() == null) {
            return failed(missingEndpoint("Decode reservation", item));
        }
        DecodeEndpoint.EngineDispatchPermitAcquisition acquisition;
        try {
            acquisition = decode.acquireDispatchPermit(binding.reservation(), binding.capacity());
        } catch (RuntimeException | Error failure) {
            return failed(failure);
        }
        return switch (acquisition.status()) {
            case ACQUIRED, ALREADY_ACCEPTED -> captureMember(item, acquisition.permit());
            case CAPACITY_FULL -> decodeCapacityFull(item);
            case NOT_OWNED, NOT_QUEUED -> rejected(
                    CapacityBoundary.OWNERSHIP_LOST);
            case ENDPOINT_RETIRED -> failed(retired("Decode", item));
            case ALREADY_ACQUIRED -> failed(new IllegalStateException(
                    "Decode dispatch permit already acquired: request_id="
                            + item.requestId()));
        };
    }

    private static CapacityBoundary.Attempt<Member> decodeCapacityFull(
            ScheduledRequest item) {
        return rejected(CapacityBoundary.unavailable(
                new DecodeAvailability(item),
                DECODE_BLOCK));
    }

    /**
     * Capture the acquired Decode permit into its first owning value. Neither
     * {@link Member} nor the accepted-result wrapper exists before acquisition,
     * so both allocation windows are guarded by the exact permit rollback.
     */
    private static CapacityBoundary.Attempt<Member> captureMember(
            ScheduledRequest item,
            DecodeEndpoint.EngineDispatchPermit permit) {
        Member member = null;
        try {
            member = new Member(item, permit);
            return accepted(member);
        } catch (Throwable captureFailure) {
            Throwable failure = member == null
                    ? rollbackPermit(permit, captureFailure)
                    : rollbackMember(member, captureFailure);
            return failed(failure);
        }
    }

    static <T> CapacityBoundary.Attempt<T> rejectedPrefill(
            ScheduledRequest item,
            PrefillState.CapacityStatus status,
            CapacityBoundary capacityFull) {
        return switch (status) {
            case CAPACITY_FULL -> rejected(capacityFull);
            case REQUEST_NOT_ACTIVE -> rejected(
                    CapacityBoundary.OWNERSHIP_LOST);
            case ENDPOINT_RETIRED -> failed(retired("Prefill", item));
            case REQUEST_ALREADY_RESERVED, BATCH_ID_ALREADY_RESERVED ->
                    failed(new IllegalStateException(
                            "Prefill admission owns another reservation: "
                                    + "request_id=" + item.requestId()
                                    + " status=" + status));
            case ACQUIRED -> throw new IllegalArgumentException(
                    "ACQUIRED must carry a reservation");
        };
    }

    static IllegalStateException missingEndpoint(
            String role,
            ScheduledRequest item) {
        return new IllegalStateException(
                role + " is unavailable: request_id=" + item.requestId());
    }

    static IllegalStateException retired(
            String role,
            ScheduledRequest item) {
        return new IllegalStateException(
                role + " endpoint generation retired: request_id="
                        + item.requestId());
    }

    static <T> CapacityBoundary.Attempt<T> accepted(T value) {
        return CapacityBoundary.Attempt.accepted(value);
    }

    static <T> CapacityBoundary.Attempt<T> rejected(
            CapacityBoundary boundary) {
        return CapacityBoundary.Attempt.rejected(boundary);
    }

    static <T> CapacityBoundary.Attempt<T> failed(Throwable cause) {
        return rejected(CapacityBoundary.failed(cause));
    }

    static Throwable rollbackReservation(
            PrefillState.Reservation reservation,
            Throwable priorFailure) {
        if (reservation == null) {
            return priorFailure;
        }
        try {
            reservation.close();
        } catch (Throwable failure) {
            return combine(priorFailure, failure);
        }
        return priorFailure;
    }

    static Throwable rollbackPermit(
            DecodeEndpoint.EngineDispatchPermit permit,
            Throwable priorFailure) {
        if (permit == null) {
            return priorFailure;
        }
        try {
            permit.release();
        } catch (Throwable failure) {
            return combine(priorFailure, failure);
        }
        return priorFailure;
    }

    static Throwable rollbackMember(
            Member member,
            Throwable priorFailure) {
        if (member == null
                || member.ownership != MemberOwnership.ADMISSION_OWNED) {
            return priorFailure;
        }
        ScheduledRequest.DecodeBinding selected = member.selectedDecode;
        Throwable failure = selected == null ? rollbackPermit(member.decode, priorFailure)
                : rollbackDispatch(member.decode, selected.endpoint(), selected.reservation(), priorFailure);
        member.ownership = MemberOwnership.OWNERSHIP_LOST;
        return failure;
    }

    private static Throwable rollbackDispatch(DecodeEndpoint.EngineDispatchPermit permit, DecodeEndpoint endpoint,
                                              DecodeEndpoint.ReservationHandle reservation, Throwable priorFailure) {
        Throwable failure = rollbackPermit(permit, priorFailure);
        try {
            endpoint.release(reservation, DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK);
        } catch (Throwable releaseFailure) {
            failure = combine(failure, releaseFailure);
        }
        return failure;
    }

    static void preserveRejectedCause(
            Throwable rollbackFailure,
            CapacityBoundary boundary) {
        if (boundary.status() == CapacityBoundary.Status.FAILED
                && boundary.cause() != rollbackFailure) {
            rollbackFailure.addSuppressed(boundary.cause());
        }
    }

    static void throwRollbackFailure(Throwable failure) {
        if (failure instanceof RuntimeException runtime) {
            throw runtime;
        }
        if (failure instanceof Error error) {
            throw error;
        }
        throw new IllegalStateException(
                "admission rollback failed", failure);
    }

    static boolean sameIdentitySequence(
            List<Member> expected,
            List<ScheduledRequest> supplied) {
        if (expected.size() != supplied.size()) {
            return false;
        }
        for (int index = 0; index < expected.size(); index++) {
            if (expected.get(index).item != supplied.get(index)) {
                return false;
            }
        }
        return true;
    }

    static CommittedAdmissionOwner createCommittedOwner(
            List<Member> exactMembers) {
        return new CommittedAdmissionOwner(exactMembers);
    }

    private static void releaseCommittedHandoff(
            PrefillState.CommittedHandoff handoff) {
        if (handoff == null) {
            return;
        }
        try {
            handoff.close();
        } catch (Throwable failure) {
            Logger.error(
                    "Committed Prefill handoff cleanup isolated", failure);
        }
    }

    private static Throwable combine(
            Throwable aggregate,
            Throwable next) {
        if (aggregate == null) {
            return next;
        }
        if (aggregate != next) {
            aggregate.addSuppressed(next);
        }
        return aggregate;
    }

    /**
     * Fully allocated before the ledger crosses its canonical commit point.
     * Binding the returned handoff only assigns its reference.
     */
    static final class CommittedAdmissionOwner implements AutoCloseable {
        private final IdentityHashMap<ScheduledRequest, Member> membersByIdentity;
        private final Member[] members;
        private PrefillState.CommittedHandoff handoff;
        private boolean bound;
        private boolean closed;

        private CommittedAdmissionOwner(
                List<Member> exactMembers) {
            if (exactMembers.isEmpty()) {
                throw new IllegalArgumentException(
                        "committed admission requires members");
            }
            membersByIdentity = new IdentityHashMap<>(exactMembers.size());
            members = exactMembers.toArray(Member[]::new);
            for (int index = 0; index < members.length; index++) {
                Member member = members[index];
                if (member.ownership != MemberOwnership.ADMISSION_OWNED) {
                    throw new IllegalStateException(
                            "committed admission member is not admission-owned");
                }
                membersByIdentity.put(member.item, member);
            }
        }

        /** No-throw bind after one Prefill group has committed. */
        synchronized void bindPrefillHandoff(
                PrefillState.CommittedHandoff exactHandoff) {
            handoff = exactHandoff;
            bound = true;
        }

        public synchronized boolean transferToEndpoint(
                ScheduledRequest exactItem) {
            if (closed) {
                throw new IllegalStateException(
                        "committed admission is closed");
            }
            if (!bound) {
                throw new IllegalStateException(
                        "committed admission is not bound");
            }
            Member member = membersByIdentity.get(exactItem);
            if (member == null) {
                throw new IllegalArgumentException(
                        "item does not belong to committed admission");
            }
            if (member.ownership != MemberOwnership.ADMISSION_OWNED) {
                throw new IllegalStateException(
                        "committed item was already transferred");
            }
            if (member.decode == null) {
                member.ownership = MemberOwnership.ENDPOINT_OWNED;
                return true;
            }
            DecodeEndpoint.EngineDispatchPermitTransferStatus transfer =
                    member.decode.dispatch();
            return switch (transfer) {
                case TRANSFERRED -> {
                    if (member.selectedDecode != null) {
                        exactItem.execution().commitDecodeBinding(member.selectedDecode);
                    }
                    member.ownership = MemberOwnership.ENDPOINT_OWNED;
                    yield true;
                }
                case OWNERSHIP_LOST -> {
                    member.ownership = MemberOwnership.OWNERSHIP_LOST;
                    yield false;
                }
                case ENDPOINT_RETIRED -> {
                    member.ownership = MemberOwnership.OWNERSHIP_LOST;
                    throw retired("Decode", member.item);
                }
            };
        }

        public void close() {
            synchronized (this) {
                if (closed) {
                    return;
                }
                closed = true;
            }
            for (int index = 0; index < members.length; index++) {
                Member member = members[index];
                if (member.ownership == MemberOwnership.ADMISSION_OWNED) {
                    Throwable failure = rollbackMember(member, null);
                    if (failure != null) {
                        Logger.error("Committed admission cleanup isolated", failure);
                    }
                }
            }
            releaseCommittedHandoff(handoff);
        }
    }

    /** Decode is the exact event source for its request-scoped permit. */
    private static final class DecodeAvailability
            implements CapacityBoundary.Availability {
        private final ScheduledRequest.DecodeBinding binding;
        private Runnable subscribedListener;

        private DecodeAvailability(ScheduledRequest item) {
            this.binding = item.decodeBinding();
        }

        @Override
        public RoleType exhaustedRole() { return RoleType.DECODE; }

        @Override
        public boolean isAvailable() {
            return binding.endpoint().shouldRetryDispatch(binding.requestId(), binding.capacity());
        }

        @Override
        public synchronized void addListener(Runnable listener) {
            if (subscribedListener != null && subscribedListener != listener) {
                throw new IllegalStateException(
                        "Decode availability already has a listener");
            }
            if (subscribedListener == listener) {
                return;
            }
            subscribedListener = listener;
            binding.endpoint().addEngineDispatchCapacityListener(listener);
        }

        @Override
        public synchronized void removeListener(Runnable listener) {
            if (subscribedListener != listener) {
                return;
            }
            binding.endpoint().removeEngineDispatchCapacityListener(listener);
            subscribedListener = null;
        }
    }

}
