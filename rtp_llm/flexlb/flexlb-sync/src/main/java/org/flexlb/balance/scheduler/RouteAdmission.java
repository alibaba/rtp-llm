package org.flexlb.balance.scheduler;

import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.delivery.CapacityBoundary;
import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.endpoint.PrefillState;
import org.flexlb.balance.endpoint.WorkerEndpoint;
import org.flexlb.balance.projection.WorkSnapshot;
import org.flexlb.balance.scheduler.RequestSlot.AdmissionHandle;
import org.flexlb.balance.scheduler.RequestSlot.DeliveryClaim;
import org.flexlb.balance.scheduler.ScheduledRequest.DecodeBinding;
import org.flexlb.balance.strategy.HotspotRedirect;
import org.flexlb.balance.strategy.PrefillTokenWorkload;
import org.flexlb.balance.strategy.SelectedRole;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.dao.route.RoleType;
import org.flexlb.telemetry.FlexlbTrace;

import java.util.List;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.function.BooleanSupplier;

/** Exact selected route and its provisional resources, shared by both scheduling modes. */
public final class RouteAdmission implements AutoCloseable {
    private enum Ownership { PROVISIONAL, COMMITTED, CLOSED }

    private final String requestId;
    private final Response response;
    private final Selection selection;
    private DecodeBinding decodeBinding;
    private WorkerEndpoint blockedEndpoint;
    private Ownership ownership = Ownership.PROVISIONAL;

    private RouteAdmission(String requestId, Response response, Selection selection,
                           DecodeBinding decodeRequest) {
        this.requestId = requestId;
        this.response = Objects.requireNonNull(response, "response");
        this.selection = Objects.requireNonNull(selection, "selection");
        this.decodeBinding = Objects.requireNonNull(decodeRequest, "decodeRequest");
        if (!Objects.equals(decodeRequest.requestId(), requestId)) {
            throw new IllegalArgumentException("Decode admission belongs to another request");
        }
    }

    static RouteAdmission prepare(
            BalanceContext context,
            List<SelectedRole> selectedRoles,
            Response response,
            DecodeBinding decodeRequest) {
        String requestId = context.getRequestId();

        PrefillEndpoint prefillEndpoint = null;
        WorkerEndpoint.GenerationPin prefillPin = null;
        ServerStatus prefillStatus = null;
        long prefillPlacementVersion = 0L;
        long prefillWorkMs = 0L;
        DecodeEndpoint decodeEndpoint = null;
        WorkerEndpoint.GenerationPin decodePin = null;
        ServerStatus decodeStatus = null;
        long decodePlacementVersion = 0L;
        PrefillTokenWorkload.Reservation prefillTokenReservation = null;
        HotspotRedirect hotspotRedirect = null;

        try {
            for (SelectedRole selected : selectedRoles) {
                ServerStatus status = selected.serverStatus();
                if (!Objects.equals(status.getRequestId(), requestId)) {
                    throw new IllegalStateException(
                            "selected role belongs to another request");
                }
                RoleType role = status.getRole();
                long placementVersion = selected.placementVersion();
                WorkerEndpoint.GenerationPin pin =
                        selected.takeGenerationPin();
                PrefillTokenWorkload.Reservation tokenReservation =
                        selected.takeTokenReservation();
                WorkerEndpoint endpoint = pin.endpoint();
                if (role != null && role.supportsPrefill()) {
                    if (prefillPin != null
                            || !(endpoint instanceof PrefillEndpoint prefill)) {
                        pin.close();
                        if (tokenReservation != null) {
                            tokenReservation.close();
                        }
                        throw new IllegalStateException(
                                "route requires one exact Prefill selection");
                    }
                    prefillEndpoint = prefill;
                    prefillPin = pin;
                    prefillTokenReservation = tokenReservation;
                    hotspotRedirect = selected.takeHotspotRedirect();
                    prefillStatus = status;
                    prefillPlacementVersion = placementVersion;
                    prefillWorkMs = selected.prefillWorkMs();
                    continue;
                }
                if (tokenReservation != null) {
                    tokenReservation.close();
                }
                if (role == RoleType.DECODE) {
                    if (decodePin != null
                            || !(endpoint instanceof DecodeEndpoint decode)) {
                        pin.close();
                        throw new IllegalStateException(
                                "route requires at most one exact Decode selection");
                    }
                    decodeEndpoint = decode;
                    decodePin = pin;
                    decodeStatus = status;
                    decodePlacementVersion = placementVersion;
                    continue;
                }
                // Stateless roles need no owner after their response metadata
                // has been frozen.
                pin.close();
            }
            if (prefillPin == null || prefillEndpoint == null
                    || prefillStatus == null) {
                throw new IllegalStateException(
                        "route has no Prefill endpoint generation");
            }
            return new RouteAdmission(
                    requestId,
                    response,
                    new Selection(
                            prefillEndpoint,
                            prefillPin,
                            prefillStatus,
                            prefillPlacementVersion,
                            prefillWorkMs,
                            decodePin,
                            decodePlacementVersion,
                            prefillTokenReservation,
                            hotspotRedirect),
                    decodeRequest.bind(decodeStatus, decodeEndpoint, null));
        } catch (RuntimeException | Error failure) {
            WorkerEndpoint.GenerationPin ownedPrefillPin = prefillPin;
            WorkerEndpoint.GenerationPin ownedDecodePin = decodePin;
            try (ownedPrefillPin; ownedDecodePin; var tokens = prefillTokenReservation; var redirect = hotspotRedirect) {
                throw failure;
            }
        }
    }

    static RouteAdmission prepare(BalanceContext context, List<SelectedRole> selections, Response response) {
        return prepare(context, selections, response, DecodeBinding.capture(context));
    }

    static RouteAdmission prepareMigration(ScheduledRequest original, SelectedRole target) {
        var from = original.prefill();
        var to = target.serverStatus();
        if (to.getRole() != from.getRole() || !Objects.equals(to.getGroup(), from.getGroup())
                || Objects.equals(to.getServerIp(), from.getServerIp()) && to.getHttpPort() == from.getHttpPort()) {
            return null;
        }
        Response response = Response.copyOf(original.execution().routeResponse());
        var roles = response.getServerStatus();
        for (int i = 0; i < roles.size(); i++) {
            if (roles.get(i).getRole() == from.getRole()) {
                roles.set(i, ServerStatus.copyOf(to));
                return prepare(original.ctx(), List.of(target), response, original.decodeBinding());
            }
        }
        throw new IllegalStateException("queued route has no source Prefill");
    }

    boolean offerMigration(ScheduledRequest replacement) {
        return prefillEndpoint().offerPinned(prefillPin(), replacement, PrefillQueueFlow.Event.MIGRATION_IN);
    }

    WorkerEndpoint blockedEndpoint() { return blockedEndpoint; }

    boolean blockedEndpointChanged() {
        requireProvisional();
        if (blockedEndpoint == prefillEndpoint()) {
            return prefillPlacementVersion() != prefillEndpoint().placementVersion();
        }
        return blockedEndpoint == decodeEndpoint() && decodeEndpoint() != null
                && decodePlacementVersion() != decodeEndpoint().placementVersion();
    }

    public PlacementResult<ScheduledRequest, PlacementKey> tryEnqueue(
            BalanceContext context, CompletableFuture<Response> future, RequestRegistry lifecycle) {
        requireProvisional();
        blockedEndpoint = null;
        if (!reserveDecode()) {
            blockedEndpoint = decodeEndpoint();
            return PlacementResult.blocked(decodePlacementKey());
        }
        ScheduledRequest item = createScheduledRequest(context, future, System.currentTimeMillis());
        context.setRouteSubmittedNanos(System.nanoTime());
        PlacementResult.Status result = lifecycle.commitRoute(item,
                () -> prefillEndpoint().offerPinned(prefillPin(), item));
        return switch (result) {
            case SUCCESS -> {
                markCommitted();
                FlexlbTrace.event(context.getTraceContext(), "flexlb.prefill_queue.enqueued");
                yield PlacementResult.success(item);
            }
            case BLOCKED -> {
                noteHotspotAbandon("PREFILL_ADMISSION_BLOCKED");
                blockedEndpoint = prefillEndpoint();
                yield PlacementResult.blocked(PlacementKey.exact(prefillStatus().getRole(),
                        prefillStatus().getGroup(), prefillEndpoint().ipPort()));
            }
            case CLOSED -> {
                noteHotspotAbandon("REQUEST_CLOSED");
                yield PlacementResult.closed();
            }
            case REJECTED, REPLAN -> throw new IllegalStateException("unexpected route commit result: " + result);
        };
    }

    public boolean commitQueuedRequest(RequestRegistry lifecycle, ScheduledRequest item) {
        requireProvisional();
        var result = lifecycle.commitRoute(item, () -> prefillEndpoint().offerPinned(prefillPin(), item));
        if (result != PlacementResult.Status.SUCCESS) {
            noteHotspotAbandon(result == PlacementResult.Status.CLOSED ? "REQUEST_CLOSED" : "PREFILL_ADMISSION_BLOCKED");
            return false;
        }
        markCommitted();
        return true;
    }

    Response response() { return response; }
    public PrefillEndpoint prefillEndpoint() { return selection.prefillEndpoint(); }
    public DecodeEndpoint decodeEndpoint() { return decodeBinding.endpoint(); }
    private WorkerEndpoint.GenerationPin prefillPin() { return selection.prefillPin(); }
    private WorkerEndpoint.GenerationPin decodePin() { return selection.decodePin(); }
    ServerStatus prefillStatus() { return selection.prefillStatus(); }
    private ServerStatus decodeStatus() { return decodeBinding.status(); }
    private long prefillPlacementVersion() { return selection.prefillPlacementVersion(); }
    private long decodePlacementVersion() { return selection.decodePlacementVersion(); }
    public DecodeBinding decodeBinding() { return decodeBinding; }

    boolean reserveDecode() {
        requireProvisional();
        if (decodeEndpoint() == null || decodeBinding.reservation() != null) { return true; }
        var capacity = decodeBinding.mode() == ScheduledRequest.DecodeMode.IMMEDIATE ? null : decodeBinding.capacity();
        var reservation = decodeEndpoint().reserve(decodePin(), requestId, decodeBinding.hardKvTokens(),
                decodeBinding.expectedKvTokens(), decodeBinding.priority(), capacity, decodePlacementVersion());
        if (reservation == null) {
            noteHotspotAbandon("DECODE_RESERVATION_FAILED");
            return false;
        }
        try {
            decodeBinding = decodeBinding.bind(decodeStatus(), decodeEndpoint(), reservation);
            return true;
        } catch (RuntimeException | Error failure) {
            decodeEndpoint().release(reservation, DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK);
            throw failure;
        }
    }

    public boolean adoptDecodeReservation(DecodeEndpoint endpoint, DecodeEndpoint.ReservationHandle reservation) {
        requireProvisional();
        if (endpoint == null || endpoint != decodeEndpoint() || reservation == null || !Objects.equals(reservation.requestId(), requestId)
                || decodeBinding.reservation() != null) {
            if (endpoint != null && reservation != null) { endpoint.release(reservation, DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK); }
            return false;
        }
        try {
            endpoint.requirePinnedGeneration(decodePin());
            if (!endpoint.markQueued(decodePin(), reservation)) {
                endpoint.release(reservation, DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK);
                return false;
            }
            decodeBinding = decodeBinding.bind(decodeStatus(), decodeEndpoint(), reservation);
            return true;
        } catch (RuntimeException | Error failure) {
            endpoint.release(reservation, DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK);
            throw failure;
        }
    }

    public ScheduledRequest createScheduledRequest(BalanceContext context, CompletableFuture<Response> future, long enqueuedAtMs) {
        requireProvisional();
        if (!Objects.equals(context.getRequestId(), requestId)) {
            throw new IllegalArgumentException("admission cannot build another request");
        }
        return new ScheduledRequest(context, future, response,
                ServerStatus.copyOf(prefillStatus()), ServerStatus.copyOf(decodeStatus()),
                prefillEndpoint(), decodeEndpoint(), decodeBinding.reservation(), enqueuedAtMs, decodeBinding,
                selection.prefillTokenReservation());
    }

    /** The caller has registered the same canonical request before selecting this route. */
    record RouteDelivery(DeliveryClaim claim, WorkSnapshot precedingWork, long unstartedWorkMs) {
        RouteDelivery {
            Objects.requireNonNull(claim, "claim");
            Objects.requireNonNull(precedingWork, "precedingWork");
        }
    }

    PlacementResult<RouteDelivery, PlacementKey> tryCommitDirectRoute(
            BalanceContext context, RequestRegistry lifecycle) {
        requireProvisional();
        try (AdmissionHandle handle = lifecycle.claimAdmissionHandle(requestId, context.getFuture())) {
            if (handle == null) {
                noteHotspotAbandon("REQUEST_CLOSED");
                return PlacementResult.closed();
            }
            if (!reserveDecode()) {
                if (decodePlacementVersion() != decodeEndpoint().placementVersion()) { return PlacementResult.replan(); }
                return PlacementResult.blocked(decodePlacementKey());
            }
            ScheduledRequest item = createScheduledRequest(context, context.getFuture(), context.getEnqueueTime());
            CapacityBoundary.Attempt<PrefillAdmissionResources.Member> attempt =
                    PrefillAdmissionResources.prepareMember(item);
            if (!attempt.accepted()) {
                noteHotspotAbandon("ADMISSION_PREPARATION_FAILED");
                return switch (attempt.boundary().status()) {
                    case UNAVAILABLE -> PlacementResult.blocked(decodePlacementKey());
                    case OWNERSHIP_LOST -> PlacementResult.rejected(
                            Response.error(StrategyErrorType.RESOURCE_EXHAUSTED).withExhaustedRole(RoleType.DECODE));
                    case FAILED -> throw new IllegalStateException("route admission failed", attempt.boundary().cause());
                };
            }
            PrefillAdmissionResources.Member member = attempt.value();
            try {
                return commitImmediateRoute(lifecycle, item, member);
            } finally {
                Throwable cleanup = PrefillAdmissionResources.rollbackMember(member, null);
                if (cleanup != null) { PrefillAdmissionResources.throwRollbackFailure(cleanup); }
            }
        }
    }

    private PlacementResult<RouteDelivery, PlacementKey> commitImmediateRoute(
            RequestRegistry lifecycle, ScheduledRequest item,
            PrefillAdmissionResources.Member member) {
        var reservationAttempt = new PrefillReservationAttempt(item);
        try (PrefillEndpoint.RouteCommitAdmission routeCommit = prefillEndpoint().tryBeginRouteCommitAdmission()) {
            if (routeCommit == null) {
                noteHotspotAbandon("PREFILL_COMMIT_UNAVAILABLE");
                return PlacementResult.rejected(Response.error(StrategyErrorType.DISPATCH_FAILED));
            }
            try (var admission = PrefillAdmissionResources.createCommittedOwner(List.of(member))) {
                PlacementResult.Status result = lifecycle.commitRoute(item, reservationAttempt);
                if (result != PlacementResult.Status.SUCCESS) {
                    noteHotspotAbandon(result == PlacementResult.Status.CLOSED ? "REQUEST_CLOSED" : "PREFILL_ADMISSION_BLOCKED");
                    return result == PlacementResult.Status.CLOSED ? PlacementResult.closed()
                            : PlacementResult.rejected(Response.error(reservationAttempt.failure())
                                    .withExhaustedRole(prefillStatus().getRole()));
                }
                var handoff = routeCommit.commit(List.of(item), List.of(reservationAttempt.reservation()));
                admission.bindPrefillHandoff(handoff);
                var claim = lifecycle.claimRouteDelivery(item, admission);
                if (claim == null) {
                    noteHotspotAbandon("REQUEST_CLOSED");
                    return PlacementResult.closed();
                }
                markCommitted();
                return PlacementResult.success(new RouteDelivery(claim, handoff.precedingWork(), selection.prefillWorkMs()));
            }
        } finally {
            if (reservationAttempt.reservation() != null) { reservationAttempt.reservation().close(); }
        }
    }

    private PlacementKey decodePlacementKey() {
        return PlacementKey.exact(decodeStatus().getRole(), decodeStatus().getGroup(), decodeEndpoint().ipPort());
    }

    /** Holds acquisition output without mixing a failed publication with capacity pressure. */
    private final class PrefillReservationAttempt implements BooleanSupplier {
        private final ScheduledRequest item;
        private PrefillState.ReservationResult<PrefillState.RouteReservation> result;

        private PrefillReservationAttempt(ScheduledRequest item) {
            this.item = item;
        }

        @Override
        public boolean getAsBoolean() {
            result = prefillEndpoint().reserveUnqueuedRoute(prefillPin(), item,
                    selection.prefillWorkMs());
            return result.status() == PrefillState.CapacityStatus.ACQUIRED;
        }

        private PrefillState.RouteReservation reservation() {
            return result == null ? null : result.reservation();
        }

        private StrategyErrorType failure() {
            if (result == null) { return StrategyErrorType.REQUEST_CANCELLED; }
            return switch (result.status()) {
                case CAPACITY_FULL -> StrategyErrorType.RESOURCE_EXHAUSTED;
                case ENDPOINT_RETIRED -> StrategyErrorType.DISPATCH_FAILED;
                case REQUEST_ALREADY_RESERVED, REQUEST_NOT_ACTIVE, BATCH_ID_ALREADY_RESERVED ->
                        StrategyErrorType.RESOURCE_EXHAUSTED;
                case ACQUIRED -> throw new IllegalStateException("successful admission cannot be rejected");
            };
        }
    }

    void noteHotspotAbandon(String reason) {
        if (selection.hotspotRedirect() != null) { selection.hotspotRedirect().onAbandon(reason); }
    }

    void markCommitted() {
        requireProvisional();
        ownership = Ownership.COMMITTED;
        try {
            if (selection.hotspotRedirect() != null) { selection.hotspotRedirect().commit(); }
        } finally {
            closePins();
        }
    }

    private void requireProvisional() {
        if (ownership != Ownership.PROVISIONAL) { throw new IllegalStateException("route admission already resolved"); }
    }

    @Override
    public void close() {
        if (ownership != Ownership.PROVISIONAL) { return; }
        ownership = Ownership.CLOSED;
        try {
            if (decodeBinding.reservation() != null) { decodeEndpoint().release(
                    decodeBinding.reservation(),
                    DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK); }
        } finally {
            closePins();
        }
    }

    private void closePins() {
        try (var prefill = prefillPin(); var decode = decodePin();
                var tokens = selection.prefillTokenReservation(); var redirect = selection.hotspotRedirect()) { }
    }

    private record Selection(PrefillEndpoint prefillEndpoint, WorkerEndpoint.GenerationPin prefillPin,
                             ServerStatus prefillStatus, long prefillPlacementVersion, long prefillWorkMs,
                             WorkerEndpoint.GenerationPin decodePin, long decodePlacementVersion,
                             PrefillTokenWorkload.Reservation prefillTokenReservation,
                             HotspotRedirect hotspotRedirect) { }
}
