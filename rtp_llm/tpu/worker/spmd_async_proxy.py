# -*- coding: utf-8 -*-
"""Lockstep multi-host SPMD async forward and speculative round proxy adapters (L3)."""

from __future__ import annotations

from concurrent.futures import FIRST_EXCEPTION, wait
import logging
import threading
from typing import Any, Callable, Dict, List, Optional

from .. import protocol
from .runtime import async_chain as ad

LOGGER = logging.getLogger("rtp_llm.tpu.worker.spmd_async_proxy")
_SUBMIT_FAIL_GRACE_S = 0.5


def _peer_handle(coord: Any, raw_handle: Any, peer_idx: int) -> int:
    hdl = int(raw_handle)
    for proxy in (coord._async_proxy, coord._spec_proxy):
        if proxy is not None:
            with proxy._map_lock:
                peers = proxy._peer_handles[hdl] if hdl in proxy._peer_handles else None
            if peers is not None and 0 <= peer_idx < len(peers):
                return int(peers[peer_idx])
    return hdl


def _peer_inputs_for_rank(coord: Any, inputs: Dict[str, Any], peer_idx: int) -> Dict[str, Any]:
    p_hdl = inputs[protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE] if protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE in inputs else None
    s_hdl = inputs[protocol.MTP_INPUT_SEED_HIDDENS_HANDLE] if protocol.MTP_INPUT_SEED_HIDDENS_HANDLE in inputs else None
    if p_hdl is None and s_hdl is None:
        return inputs
    out = dict(inputs)
    for h_key, t_key, hdl in ((protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE, protocol.MTP_INPUT_PAIRED_HIDDENS, p_hdl), (protocol.MTP_INPUT_SEED_HIDDENS_HANDLE, protocol.MTP_INPUT_SEED_HIDDENS, s_hdl)):
        if hdl is not None:
            out[h_key] = _peer_handle(coord, hdl, peer_idx)
            if t_key in out and type(out[t_key]) is not tuple:
                out.pop(t_key, None)
    return out


def _peer_mtp_commit_and_propose(client: Any, inputs: Dict[str, Any]) -> Dict[str, Any]:
    return client.send_request(protocol.METHOD_MTP_COMMIT_AND_PROPOSE, {"inputs": inputs, "omit_outputs": True})

def _peer_mtp_round_submit(client: Any, inputs: Dict[str, Any]) -> Dict[str, Any]:
    return client.send_request(protocol.METHOD_MTP_ROUND_SUBMIT, {"inputs": inputs})

def _peer_mtp_round_fetch(client: Any, peer_handle: int, *, block: bool, timeout_ms: int, probe_only: bool = False) -> Dict[str, Any]:
    params: Dict[str, Any] = {ad.FETCH_PARAM_HANDLE: int(peer_handle), ad.FETCH_PARAM_BLOCK: bool(block), ad.FETCH_PARAM_TIMEOUT_MS: int(timeout_ms), "omit_outputs": True}
    if probe_only: params["probe_only"] = True
    return client.send_request(protocol.METHOD_MTP_ROUND_FETCH, params)

def _peer_forward_fetch(client: Any, peer_handle: int, *, block: bool, timeout_ms: int, probe_only: bool = False) -> Dict[str, Any]:
    if not probe_only:
        return client.forward_fetch(peer_handle, block=block, timeout_ms=timeout_ms, omit_outputs=True)
    return client.send_request(protocol.METHOD_FORWARD_FETCH, {ad.FETCH_PARAM_HANDLE: int(peer_handle), ad.FETCH_PARAM_BLOCK: False, ad.FETCH_PARAM_TIMEOUT_MS: 0, "omit_outputs": True, "probe_only": True})


class _SpmdHandleProxyMixin:
    """Shared lockstep handle-map, fail-fast submit, and deadlock-free fetch coordination."""

    _coord: Any
    _local: Any
    _map_lock: threading.Lock
    _peer_handles: Dict[int, List[int]]
    _ready_peers: Dict[int, Dict[int, Dict[str, Any]]]
    _ready_local: Dict[int, Dict[str, Any]]

    def _init_proxy_maps(self, coordinator: Any, local_obj: Any) -> None:
        self._coord, self._local = coordinator, local_obj
        self._map_lock = threading.Lock()
        self._peer_handles, self._ready_peers, self._ready_local = {}, {}, {}

    @property
    def max_in_flight(self) -> int: return self._local.max_in_flight
    def describe(self, handle: int) -> Dict[str, Any]: return self._local.describe(handle)
    def stats(self) -> Dict[str, Any]: return self._local.stats()

    def _clear_maps(self) -> None:
        with self._map_lock:
            self._peer_handles.clear()
            self._ready_peers.clear()
            self._ready_local.clear()

    def _pop_handle_maps(self, handle: int) -> None:
        with self._map_lock:
            self._peer_handles.pop(handle, None)
            self._ready_peers.pop(handle, None)
            self._ready_local.pop(handle, None)

    def _submit_lockstep(self, op_name: str, local_submit: Callable[[], int], peer_submit: Any, *, peer_reset_method: Optional[str] = None) -> int:
        self._coord._require_not_tainted(op_name)
        executor = self._coord._ensure_executor()
        peer_fns = peer_submit if type(peer_submit) is list else [peer_submit for _ in self._coord._clients]
        if len(peer_fns) != len(self._coord._clients):
            raise RuntimeError(f"{op_name}: expected {len(self._coord._clients)} peers, got {len(peer_fns)}")
        futs = [executor.submit(local_submit)] + [executor.submit(fn, c) for c, fn in zip(self._coord._clients, peer_fns)]
        rank_by_fut = {fut: rank for rank, fut in enumerate(futs)}
        remaining, results_by_rank, failed_ranks, first_exc = set(futs), {}, set(), None
        while remaining and first_exc is None:
            done, remaining = wait(remaining, return_when=FIRST_EXCEPTION)
            for fut in done:
                rank, exc = rank_by_fut[fut], fut.exception()
                if exc is not None:
                    failed_ranks.add(rank)
                    if first_exc is None:
                        first_exc = exc
                    LOGGER.error("SPMD %s failed on rank %d: %s", op_name, rank, exc)
                    continue
                res = fut.result()
                if rank > 0 and (type(res) is not dict or "handle" not in res):
                    err = protocol.ProtocolError(f"peer {rank} {op_name} invalid ack: {res!r}")
                    failed_ranks.add(rank)
                    if first_exc is None:
                        first_exc = err
                    LOGGER.error("SPMD %s failed on rank %d: %s", op_name, rank, err)
                    continue
                results_by_rank[rank] = res
        if first_exc is not None:
            for fut in remaining:
                fut.cancel()
            if remaining:
                late_done, _ = wait(remaining, timeout=_SUBMIT_FAIL_GRACE_S)
                for fut in late_done:
                    if fut.cancelled() or fut.exception() is not None:
                        failed_ranks.add(rank_by_fut[fut])
            self._coord._mark_tainted(f"partial {op_name} failure: {type(first_exc).__name__}: {first_exc}")
            if 0 not in failed_ranks:
                try:
                    self._local.reset()
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("SPMD rank-0 reset after partial %s failure failed: %s", op_name, exc)
            if peer_reset_method is not None:
                for idx, client in enumerate(self._coord._clients):
                    if (idx + 1) not in failed_ranks:
                        try:
                            client.send_request(peer_reset_method, timeout=2.0)
                        except Exception as exc:  # noqa: BLE001
                            LOGGER.warning("SPMD peer %d reset after partial %s failure failed: %s", idx + 1, op_name, exc)
            self._clear_maps()
            raise first_exc
        local_handle = int(results_by_rank[0])
        peer_handles = [int(results_by_rank[r]["handle"]) for r in range(1, len(futs))]
        with self._map_lock:
            self._peer_handles[local_handle] = peer_handles
        return local_handle

    def _fetch_lockstep(
        self, op_name: str, handle: int, local_fetch: Callable[[], Dict[str, Any]],
        peer_fetch: Callable[[Any, int], Dict[str, Any]],
    ) -> Dict[str, Any]:
        self._coord._require_not_tainted(op_name)
        with self._map_lock:
            peer_handles = self._peer_handles[handle] if handle in self._peer_handles else None
        if peer_handles is None:
            return local_fetch()
        peer_fns = [(lambda c, ph=ph: peer_fetch(c, ph)) for ph in peer_handles]
        try:
            results = self._coord._fanout_per_peer(local_fetch, peer_fns, op_name=op_name)
        finally:
            self._pop_handle_maps(handle)
        return dict(results[0])

    def _try_fetch_lockstep(
        self, op_name: str, handle: int,
        local_probe: Callable[[], Dict[str, Any]], peer_probe: Callable[[Any, int], Dict[str, Any]],
        local_fetch: Callable[[], Dict[str, Any]], peer_fetch: Callable[[Any, int], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Two-phase non-blocking fetch preventing multi-host process_allgather deadlocks."""
        self._coord._require_not_tainted(op_name)
        with self._map_lock:
            peer_handles = self._peer_handles[handle] if handle in self._peer_handles else None
        if peer_handles is None:
            probe_ack = local_probe()
            if not bool(probe_ack["ready"] if "ready" in probe_ack else False):
                return {"ready": False, "handle": handle, "in_flight": probe_ack["in_flight"] if "in_flight" in probe_ack else 0, "unconfirmed": probe_ack["unconfirmed"] if "unconfirmed" in probe_ack else 0}
            return local_fetch()
        probe_fns = [(lambda c, ph=ph: peer_probe(c, ph)) for ph in peer_handles]
        try:
            probe_results = self._coord._fanout_per_peer(local_probe, probe_fns, op_name=f"{op_name}:probe")
        except BaseException:
            self._pop_handle_maps(handle)
            raise
        local_probe_ack = probe_results[0]
        if not (bool(local_probe_ack["ready"] if "ready" in local_probe_ack else False) and all(bool(r["ready"] if "ready" in r else False) for r in probe_results[1:])):
            return {
                "ready": False, "handle": handle,
                "in_flight": local_probe_ack["in_flight"] if "in_flight" in local_probe_ack else 0,
                "unconfirmed": local_probe_ack["unconfirmed"] if "unconfirmed" in local_probe_ack else 0,
            }
        return self._fetch_lockstep(op_name, handle, local_fetch, peer_fetch)

    def _probe_lockstep(
        self, op_name: str, handle: int,
        local_probe: Callable[[], Dict[str, Any]], peer_probe: Callable[[Any, int], Dict[str, Any]],
    ) -> Dict[str, Any]:
        self._coord._require_not_tainted(op_name)
        with self._map_lock:
            peer_handles = self._peer_handles[handle] if handle in self._peer_handles else None
        if peer_handles is None:
            return local_probe()
        probe_fns = [(lambda c, ph=ph: peer_probe(c, ph)) for ph in peer_handles]
        results = self._coord._fanout_per_peer(local_probe, probe_fns, op_name=op_name)
        local_ack = results[0]
        return {
            "ready": bool(local_ack["ready"] if "ready" in local_ack else False) and all(bool(r["ready"] if "ready" in r else False) for r in results[1:]),
            "handle": handle, "in_flight": local_ack["in_flight"] if "in_flight" in local_ack else 0, "unconfirmed": local_ack["unconfirmed"] if "unconfirmed" in local_ack else 0,
        }


class _SpmdAsyncChainProxy(_SpmdHandleProxyMixin, ad.AsyncForwardChain):
    """AsyncForwardChain adapter that mirrors submit/fetch/reset lockstep across SPMD peers."""

    def __init__(self, coordinator: Any, local_chain: ad.AsyncForwardChain) -> None:
        super().__init__(name=f"spmd:{local_chain.name}", max_in_flight=local_chain.max_in_flight, dispatch_fn=lambda _inputs: None, spec_cache=local_chain.spec_cache)
        self._init_proxy_maps(coordinator, local_chain)

    def submit(self, inputs: Dict[str, Any]) -> int:
        window = int((inputs[protocol.INPUT_CLIENT_WINDOW] if protocol.INPUT_CLIENT_WINDOW in inputs else protocol.DEFAULT_CLIENT_WINDOW) or protocol.DEFAULT_CLIENT_WINDOW)
        peer_fns = [(lambda c, pi=i: c.forward_submit(_peer_inputs_for_rank(self._coord, inputs, pi), client_window=window)) for i in range(len(self._coord._clients))]
        return self._submit_lockstep("forward_submit", lambda: self._local.submit(inputs), peer_fns, peer_reset_method=protocol.METHOD_FORWARD_RESET)

    def fetch(self, handle: int, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        timeout_ms = ad.FETCH_TIMEOUT_MS_DEFAULT if timeout_s is None else max(1, int(round(float(timeout_s) * 1000.0)))
        return self._fetch_lockstep("forward_fetch", handle, lambda: self._local.fetch(handle, timeout_s=timeout_s), lambda c, ph: _peer_forward_fetch(c, ph, block=True, timeout_ms=timeout_ms))

    def try_fetch(self, handle: int) -> Dict[str, Any]:
        return self._try_fetch_lockstep("forward_fetch(nonblock)", handle, lambda: self._local.probe_ready(handle), lambda c, ph: _peer_forward_fetch(c, ph, block=False, timeout_ms=0, probe_only=True), lambda: self._local.fetch(handle, timeout_s=None), lambda c, ph: _peer_forward_fetch(c, ph, block=True, timeout_ms=ad.FETCH_TIMEOUT_MS_DEFAULT))

    def probe_ready(self, handle: int) -> Dict[str, Any]:
        return self._probe_lockstep("forward_probe", handle, lambda: self._local.probe_ready(handle), lambda c, ph: _peer_forward_fetch(c, ph, block=False, timeout_ms=0, probe_only=True))

    def reset(self) -> List[int]:
        results = self._coord._fanout_all(lambda: self._local.reset(), lambda client: client.send_request(protocol.METHOD_FORWARD_RESET), op_name="forward_reset")
        self._clear_maps()
        return list(results[0])

    def pending_snapshot(self) -> List[Dict[str, Any]]: return self._local.pending_snapshot()
    def mark_recovery_required(self, reason: str) -> None: self._local.mark_recovery_required(reason)
    def clear_recovery_required(self) -> None: self._local.clear_recovery_required()


class _SpmdSpecPipelineProxy(_SpmdHandleProxyMixin, ad.AsyncSpecPipeline):
    """AsyncSpecPipeline adapter mirroring mtp_round_submit/fetch/reset lockstep across SPMD peers."""

    def __init__(self, coordinator: Any, local_pipe: ad.AsyncSpecPipeline) -> None:
        super().__init__(dispatch_fn=lambda _inputs: ad.SpecDispatchResult(round_future={}, batch=0, num_tokens=0), spec_cache=local_pipe.spec_cache, max_in_flight=local_pipe.max_in_flight, name=f"spmd:{local_pipe.name}")
        self._init_proxy_maps(coordinator, local_pipe)

    def submit(self, inputs: Dict[str, Any]) -> int:
        peer_fns = [(lambda c, pi=i: _peer_mtp_round_submit(c, _peer_inputs_for_rank(self._coord, inputs, pi))) for i in range(len(self._coord._clients))]
        return self._submit_lockstep("mtp_round_submit", lambda: self._local.submit(inputs), peer_fns, peer_reset_method=protocol.METHOD_FORWARD_RESET)

    def fetch(self, handle: int, timeout_s: Optional[float] = 30.0, poll_interval_s: float = 0.0005) -> Dict[str, Any]:
        timeout_ms = ad.FETCH_TIMEOUT_MS_DEFAULT if timeout_s is None else max(1, int(round(float(timeout_s) * 1000.0)))
        return self._fetch_lockstep("mtp_round_fetch", handle, lambda: self._local.fetch(handle, timeout_s=timeout_s, poll_interval_s=poll_interval_s), lambda c, ph: _peer_mtp_round_fetch(c, ph, block=True, timeout_ms=timeout_ms))

    def try_fetch(self, handle: int) -> Dict[str, Any]:
        return self._try_fetch_lockstep("mtp_round_fetch(nonblock)", handle, lambda: self._local.probe_ready(handle), lambda c, ph: _peer_mtp_round_fetch(c, ph, block=False, timeout_ms=0, probe_only=True), lambda: self._local.fetch(handle, timeout_s=None), lambda c, ph: _peer_mtp_round_fetch(c, ph, block=True, timeout_ms=ad.FETCH_TIMEOUT_MS_DEFAULT))

    def probe_ready(self, handle: int) -> Dict[str, Any]:
        return self._probe_lockstep("mtp_round_probe", handle, lambda: self._local.probe_ready(handle), lambda c, ph: _peer_mtp_round_fetch(c, ph, block=False, timeout_ms=0, probe_only=True))

    def reset(self) -> List[int]:
        if self._coord._clients:
            dropped = list(self._coord._fanout_all(lambda: self._local.reset(), lambda client: client.send_request(protocol.METHOD_FORWARD_RESET), op_name="spec_pipeline_reset")[0])
        else:
            dropped = list(self._local.reset())
        self._clear_maps()
        return dropped
