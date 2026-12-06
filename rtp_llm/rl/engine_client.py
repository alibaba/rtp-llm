"""Single-owner replica controller and lightweight multi-DP request router.

``RlEngineClient`` is a plain async Python object (NOT a Ray actor itself)
so a serving framework (e.g. veRL's ``RTPGrpcServer``) can host it in-process
with zero extra Ray hops and zero reverse dependency from ``rtp_llm.rl`` on veRL.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from rtp_llm.rl.control_client import ControlRpcClient, ControlRpcError
from rtp_llm.rl.token_client import TokenResult, TokenRpcClient, TokenSamplingParams
from rtp_llm.rl.topology import BackendTopology, validate_manifests


@dataclass(frozen=True)
class UpdateTxn:
    """Explicit transaction token binding begin -> push -> commit."""

    incarnation: str
    update_id: str
    global_step: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping) -> "UpdateTxn":
        return cls(
            incarnation=str(value["incarnation"]),
            update_id=str(value["update_id"]),
            global_step=int(value["global_step"]),
        )


def _load_model_token_metadata(
    model_path: str, enable_return_routed_experts: bool
) -> tuple[int, list[int], Optional[tuple[int, int]]]:
    """Read vocab_size, eos_token_ids, and optional routed_expert_shape from local JSON."""
    ckpt = Path(model_path)
    config = json.loads((ckpt / "config.json").read_text())
    text_cfg = config.get("text_config", config)
    vocab_size = int(text_cfg["vocab_size"])

    eos_raw = None
    gen_path = ckpt / "generation_config.json"
    if gen_path.is_file():
        eos_raw = json.loads(gen_path.read_text()).get("eos_token_id")
    if eos_raw is None:
        eos_raw = text_cfg.get("eos_token_id", config.get("eos_token_id"))
    if eos_raw is None:
        eos_ids: list[int] = []
    elif isinstance(eos_raw, list):
        eos_ids = [int(x) for x in eos_raw]
    else:
        eos_ids = [int(eos_raw)]

    route_shape = None
    if enable_return_routed_experts:
        route_shape = (
            int(text_cfg["num_hidden_layers"]),
            int(text_cfg["num_experts_per_tok"]),
        )
    return vocab_size, eos_ids, route_shape


async def _call_supervisor(supervisor: Any, method: str, *args, **kwargs):
    """Invoke a method on either a Ray actor handle or a local async object."""
    attr = getattr(supervisor, method)
    remote = getattr(attr, "remote", None)
    if callable(remote):
        return await remote(*args, **kwargs)
    return await attr(*args, **kwargs)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * q))))
    return float(ordered[rank])


def _imbalance_ratio(counts: Mapping[int, int]) -> float:
    if not counts:
        return 1.0
    total = sum(counts.values())
    if total <= 0:
        return 1.0
    mean = total / float(len(counts))
    return float(max(counts.values())) / mean


class RlEngineClient:
    """Sole owner of replica control state, Refit transactions, and DP entry routing."""

    def __init__(
        self,
        topology: Mapping | BackendTopology,
        supervisors: Sequence[Any],
        *,
        model_path: str,
        enable_return_routed_experts: bool = False,
        vmm_sleep_level: int = 0,
        control_timeout_s: float = 300.0,
        token_timeout_s: float = 600.0,
        sticky_cache_size: int = 10000,
        sticky_max_imbalance: Optional[int] = 2,
        audit_dir: Optional[str] = None,
        control_client_factory: Optional[Callable[..., ControlRpcClient]] = None,
        token_client_factory: Optional[Callable[..., TokenRpcClient]] = None,
    ):
        self.topology = (
            topology
            if isinstance(topology, BackendTopology)
            else BackendTopology.from_dict(topology)
        )
        if vmm_sleep_level not in (0, 2):
            raise ValueError(
                "vmm_sleep_level must be 0 (resident pause) or 2 (VMM sleep)"
            )
        if len(supervisors) != len(self.topology.node_groups):
            raise ValueError("one supervisor per topology node group is required")

        self.supervisors = tuple(supervisors)
        self.model_path = str(model_path)
        self.enable_return_routed_experts = bool(enable_return_routed_experts)
        self.vmm_sleep_level = int(vmm_sleep_level)
        self.control_timeout_s = float(control_timeout_s)
        self.token_timeout_s = float(token_timeout_s)
        self.sticky_cache_size = max(1, int(sticky_cache_size))
        self.sticky_max_imbalance: Optional[int] = (
            None
            if sticky_max_imbalance is None or int(sticky_max_imbalance) < 0
            else int(sticky_max_imbalance)
        )
        self.audit_dir = Path(audit_dir).resolve() if audit_dir else None
        self._control_factory = control_client_factory or ControlRpcClient
        self._token_factory = token_client_factory or TokenRpcClient

        self._lifecycle_lock = asyncio.Lock()
        self._admission_lock = asyncio.Lock()
        self._inflight_zero = asyncio.Event()
        self._inflight_zero.set()

        self.incarnation: Optional[str] = None
        self._started: bool = False
        self._poisoned: bool = False
        self._generation_ready: bool = False
        self._model_version: Optional[str] = None
        self._global_step: int = 0
        self._active_txn: Optional[UpdateTxn] = None
        self._in_flight_pushes: int = 0

        self._control: Optional[ControlRpcClient] = None
        self._manifests: dict[int, dict] = {}
        self._required_source_names: set[str] = set()
        self._entry_ranks: tuple[int, ...] = ()
        self._entry_clients: dict[int, TokenRpcClient] = {}
        self._inflight: dict[int, int] = {}
        self._inflight_tokens: dict[int, int] = {}
        self._sticky: OrderedDict[str, int] = OrderedDict()
        self._rr_cursor: int = 0
        self._requests_completed: int = 0
        self._step_metrics: dict[str, Any] = self._new_step_metrics()

    def _new_step_metrics(self) -> dict[str, Any]:
        return {
            "requests": 0,
            "prompt_tokens": 0,
            "response_tokens": 0,
            "total_reuse_tokens": 0,
            "local_reuse_tokens": 0,
            "sticky_hits": 0,
            "sticky_overflows": 0,
            "entry_requests": {r: 0 for r in self._entry_ranks},
            "entry_tokens": {r: 0 for r in self._entry_ranks},
            "wait_ms": [],
            "ttft_ms": [],
            "tpot_ms": [],
            "cost_ms": [],
        }

    def _snapshot_step_metrics(self) -> dict[str, Any]:
        m = self._step_metrics
        prompt_tokens = int(m["prompt_tokens"])
        total_reuse = int(m["total_reuse_tokens"])
        local_reuse = int(m["local_reuse_tokens"])
        entry_requests = {int(k): int(v) for k, v in m["entry_requests"].items()}
        entry_tokens = {int(k): int(v) for k, v in m["entry_tokens"].items()}
        return {
            "replica_id": self.topology.replica_id,
            "incarnation": self.incarnation,
            "model_version": self._model_version,
            "global_step": self._global_step,
            "requests": int(m["requests"]),
            "prompt_tokens": prompt_tokens,
            "response_tokens": int(m["response_tokens"]),
            "total_reuse_tokens": total_reuse,
            "local_reuse_tokens": local_reuse,
            "prefix_cache_hit_rate": (
                float(total_reuse) / float(prompt_tokens) if prompt_tokens > 0 else 0.0
            ),
            "local_prefix_cache_hit_rate": (
                float(local_reuse) / float(prompt_tokens) if prompt_tokens > 0 else 0.0
            ),
            "sticky_hits": int(m["sticky_hits"]),
            "sticky_overflows": int(m["sticky_overflows"]),
            "entry_requests": entry_requests,
            "entry_tokens": entry_tokens,
            "dp_request_imbalance_ratio": _imbalance_ratio(entry_requests),
            "dp_token_imbalance_ratio": _imbalance_ratio(entry_tokens),
            "wait_ms_p50": _percentile(m["wait_ms"], 0.50),
            "wait_ms_p95": _percentile(m["wait_ms"], 0.95),
            "ttft_ms_p50": _percentile(m["ttft_ms"], 0.50),
            "ttft_ms_p95": _percentile(m["ttft_ms"], 0.95),
            "tpot_ms_p50": _percentile(m["tpot_ms"], 0.50),
            "tpot_ms_p95": _percentile(m["tpot_ms"], 0.95),
            "cost_ms_p50": _percentile(m["cost_ms"], 0.50),
            "cost_ms_p95": _percentile(m["cost_ms"], 0.95),
        }

    def _write_step_metrics_audit(self, summary: dict[str, Any]) -> None:
        if self.audit_dir is not None and summary["requests"] > 0:
            self.audit_dir.mkdir(parents=True, exist_ok=True)
            path = (
                self.audit_dir
                / f"rtp_step_metrics_{self.topology.replica_id}.jsonl"
            )
            with path.open("a") as stream:
                stream.write(json.dumps(summary) + "\n")

    def get_step_metrics(self, *, reset: bool = False) -> dict[str, Any]:
        summary = self._snapshot_step_metrics()
        if reset:
            try:
                self._write_step_metrics_audit(summary)
            finally:
                self._step_metrics = self._new_step_metrics()
        return summary

    @property
    def model_version(self) -> Optional[str]:
        return self._model_version

    @property
    def global_step(self) -> int:
        return self._global_step

    @property
    def generation_ready(self) -> bool:
        return self._generation_ready

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    def get_topology(self) -> dict:
        return self.topology.to_dict()

    def get_manifests(self) -> dict[int, dict]:
        return {rank: dict(record) for rank, record in self._manifests.items()}

    def get_incarnation(self) -> Optional[str]:
        return self.incarnation

    def get_entry_ranks(self) -> list[int]:
        return list(self._entry_ranks)

    def clear_sticky_cache(self) -> dict:
        cleared = len(self._sticky)
        self._sticky.clear()
        return {"cleared_entries": cleared, "entry_inflight": dict(self._inflight)}

    def _poison_locked(self) -> None:
        self._poisoned = True
        self._generation_ready = False
        self._active_txn = None

    async def start(self) -> dict:
        async with self._lifecycle_lock:
            if self._poisoned:
                raise RuntimeError(
                    "RlEngineClient has been permanently shut down or poisoned"
                )
            if self._started:
                return {
                    "incarnation": self.incarnation,
                    "model_version": self._model_version,
                    "global_step": self._global_step,
                    "entry_ranks": list(self._entry_ranks),
                }

            incarnation = uuid.uuid4().hex
            self.incarnation = incarnation
            results = await asyncio.gather(
                *[
                    _call_supervisor(sup, "start", incarnation)
                    for sup in self.supervisors
                ],
                return_exceptions=True,
            )
            if any(isinstance(r, BaseException) for r in results):
                await asyncio.gather(
                    *[
                        _call_supervisor(sup, "terminate", incarnation)
                        for sup in self.supervisors
                    ],
                    return_exceptions=True,
                )
                self._poison_locked()
                raise RuntimeError(f"native replica startup failed: {results}")

            try:
                raw_manifests = [row for node in results for row in node["manifests"]]
                manifests_by_rank, required_names, entry_ranks = validate_manifests(
                    raw_manifests, self.topology, incarnation
                )
                control = self._control_factory(
                    self.topology.addresses,
                    timeout=self.control_timeout_s,
                    topology=self.topology.control_topology_dict(),
                )
                try:
                    statuses = await control.status()
                except BaseException:
                    await control.close()
                    raise
                if statuses[0].phase != "running":
                    await control.close()
                    raise RuntimeError(
                        f"native replica did not start in running phase: {statuses[0].phase!r}"
                    )

                vocab_size, eos_ids, route_shape = _load_model_token_metadata(
                    self.model_path, self.enable_return_routed_experts
                )
                member_by_rank = {m.world_rank: m for m in self.topology.members}
                entry_clients: dict[int, TokenRpcClient] = {}
                for wr in entry_ranks:
                    entry_clients[wr] = self._token_factory(
                        member_by_rank[wr].control_address,
                        vocab_size=vocab_size,
                        eos_token_ids=eos_ids,
                        timeout=self.token_timeout_s,
                        routed_expert_shape=route_shape,
                    )

                self._control = control
                self._manifests = manifests_by_rank
                self._required_source_names = required_names
                self._entry_ranks = tuple(entry_ranks)
                self._entry_clients = entry_clients
                self._inflight = {wr: 0 for wr in entry_ranks}
                self._inflight_tokens = {wr: 0 for wr in entry_ranks}
                self._sticky.clear()
                self._step_metrics = self._new_step_metrics()
                self._model_version = statuses[0].model_version
                self._global_step = int(statuses[0].global_step)
                self._started = True
                self._generation_ready = True
                return {
                    "incarnation": self.incarnation,
                    "model_version": self._model_version,
                    "global_step": self._global_step,
                    "entry_ranks": list(self._entry_ranks),
                    "manifest_count": len(self._manifests),
                }
            except BaseException:
                await self._close_clients()
                await asyncio.gather(
                    *[
                        _call_supervisor(sup, "terminate", incarnation)
                        for sup in self.supervisors
                    ],
                    return_exceptions=True,
                )
                self._poison_locked()
                raise

    async def _close_clients(self) -> None:
        clients = list(self._entry_clients.values())
        self._entry_clients = {}
        for client in clients:
            try:
                await client.close()
            except BaseException:
                pass
        if self._control is not None:
            try:
                await self._control.close()
            except BaseException:
                pass
            self._control = None

    def _require_live_control(self) -> ControlRpcClient:
        if self._poisoned or not self._started or self._control is None:
            raise RuntimeError("RlEngineClient is unavailable")
        return self._control

    def _select_entry_locked(self, session_id: Optional[str]) -> tuple[int, bool, bool]:
        """Select a DP entry rank.

        Returns ``(entry_rank, sticky_hit, sticky_overflow)``.
        When a sticky rank exceeds ``min_inflight + sticky_max_imbalance``,
        overflow this turn to the least-loaded rank by ``(inflight, inflight_tokens)``
        while preserving the primary sticky mapping for prefix-cache affinity.
        """
        if len(self._entry_ranks) == 1:
            return self._entry_ranks[0], False, False

        n = len(self._entry_ranks)
        ordered = [self._entry_ranks[(self._rr_cursor + i) % n] for i in range(n)]

        if session_id is not None and session_id in self._sticky:
            chosen = self._sticky[session_id]
            self._sticky.move_to_end(session_id)
            min_inflight = min(self._inflight[r] for r in self._entry_ranks)
            if (
                self.sticky_max_imbalance is None
                or (self._inflight[chosen] - min_inflight) <= self.sticky_max_imbalance
            ):
                return chosen, True, False
            # Bounded sticky overflow: spill this request to the least-loaded DP rank.
            overflow = min(
                ordered,
                key=lambda r: (self._inflight[r], self._inflight_tokens[r]),
            )
            self._rr_cursor = (self._rr_cursor + 1) % n
            return overflow, False, True

        # Pick least-loaded entry by (inflight_requests, inflight_tokens) with RR tie-breaking.
        chosen = min(
            ordered,
            key=lambda r: (self._inflight[r], self._inflight_tokens[r]),
        )
        self._rr_cursor = (self._rr_cursor + 1) % n
        if session_id is not None:
            self._sticky[session_id] = chosen
            if len(self._sticky) > self.sticky_cache_size:
                self._sticky.popitem(last=False)
        return chosen, False, False

    async def generate(
        self,
        request_id: Any,
        *,
        prompt_ids: list[int],
        sampling_params: Mapping[str, Any],
        session_id: Optional[str] = None,
        **kwargs,
    ) -> tuple[TokenResult, dict]:
        if any(kwargs.get(key) for key in ("image_data", "video_data", "audio_data")):
            raise NotImplementedError("this RTP RL controller is text-only")

        params = dict(sampling_params)
        temperature = float(params.pop("temperature", 1.0))
        top_p = float(params.pop("top_p", 1.0))
        top_k = int(params.pop("top_k", 0))
        budget = int(params.pop("max_tokens", params.pop("max_new_tokens", 2048)))
        requested_logprobs = params.pop("logprobs", 1)
        if requested_logprobs not in (1, True):
            raise ValueError("RTP RL rollout requires selected-token logprobs")
        seed = params.pop("seed", params.pop("random_seed", None))
        ignore_eos = bool(params.pop("ignore_eos", False))
        min_new_tokens = int(params.pop("min_new_tokens", 0))
        reuse_cache = bool(params.pop("reuse_cache", True))
        return_routed_experts = bool(
            params.pop("return_routed_experts", self.enable_return_routed_experts)
        )
        if params:
            raise ValueError(f"unsupported RTP sampling parameters: {sorted(params)}")

        estimated_tokens = max(0, len(prompt_ids))

        # Short critical section: admit, select DP entry, increment inflight, snapshot version/step.
        async with self._admission_lock:
            if self._poisoned or not self._started or not self._generation_ready:
                raise RuntimeError("RTP replica is not ready for generation")
            if self._model_version is None:
                raise RuntimeError("RTP replica has no published model version")
            entry_rank, sticky_hit, sticky_overflow = self._select_entry_locked(
                str(session_id) if session_id is not None else None
            )
            client = self._entry_clients[entry_rank]
            expected_version = self._model_version
            expected_step = self._global_step
            metrics_window = self._step_metrics
            self._inflight[entry_rank] += 1
            self._inflight_zero.clear()
            self._inflight_tokens[entry_rank] = (
                self._inflight_tokens.get(entry_rank, 0) + estimated_tokens
            )

        native_params = TokenSamplingParams(
            max_new_tokens=budget,
            min_new_tokens=min(min_new_tokens, budget),
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            ignore_eos=ignore_eos,
            logprobs=True,
            logprobs_mode="raw_logprobs",
            require_raw_logprobs=True,
            return_routed_experts=return_routed_experts,
            reuse_cache=reuse_cache,
            enable_device_cache=reuse_cache,
            stop_token_ids=() if ignore_eos else tuple(sorted(client.eos_token_ids)),
        )
        native_request_id = uuid.uuid4().int & ((1 << 63) - 1)
        prompt_tokens = len(prompt_ids)
        result: Optional[TokenResult] = None
        valid_result = False
        try:
            result = await client.generate(
                native_request_id,
                prompt_ids,
                native_params,
                expected_version=expected_version,
            )
            if (
                result.model_version != expected_version
                or result.global_step != expected_step
                or not result.log_probs
                or not result.has_raw_logprobs
            ):
                raise RuntimeError(
                    f"RTP returned inconsistent policy metadata: "
                    f"got (version={result.model_version!r}, step={result.global_step}), "
                    f"expected (version={expected_version!r}, step={expected_step})"
                )
            valid_result = True
        finally:
            async with self._admission_lock:
                if valid_result and result is not None:
                    response_tokens = len(result.token_ids)
                    self._requests_completed += 1
                    m = metrics_window
                    m["requests"] += 1
                    m["prompt_tokens"] += prompt_tokens
                    m["response_tokens"] += response_tokens
                    m["total_reuse_tokens"] += int(result.total_reuse_len)
                    m["local_reuse_tokens"] += int(result.local_reuse_len)
                    if sticky_hit:
                        m["sticky_hits"] += 1
                    if sticky_overflow:
                        m["sticky_overflows"] += 1
                    m["entry_requests"][entry_rank] = (
                        m["entry_requests"].get(entry_rank, 0) + 1
                    )
                    m["entry_tokens"][entry_rank] = (
                        m["entry_tokens"].get(entry_rank, 0)
                        + prompt_tokens
                        + response_tokens
                    )
                    if (
                        result.cost_time_us > 0
                        or result.first_token_cost_time_us > 0
                        or result.wait_time_us > 0
                    ):
                        m["wait_ms"].append(result.wait_time_us / 1000.0)
                        m["ttft_ms"].append(result.first_token_cost_time_us / 1000.0)
                        m["cost_ms"].append(result.cost_time_us / 1000.0)
                        decode_steps = (
                            int(result.iter_count) - 1
                            if int(result.iter_count) > 1
                            else max(0, response_tokens - 1)
                        )
                        if (
                            decode_steps > 0
                            and result.cost_time_us > result.first_token_cost_time_us
                        ):
                            m["tpot_ms"].append(
                                (result.cost_time_us - result.first_token_cost_time_us)
                                / 1000.0
                                / float(decode_steps)
                            )
                if entry_rank in self._inflight:
                    self._inflight[entry_rank] = max(0, self._inflight[entry_rank] - 1)
                if entry_rank in self._inflight_tokens:
                    self._inflight_tokens[entry_rank] = max(
                        0, self._inflight_tokens[entry_rank] - estimated_tokens
                    )
                if sum(self._inflight.values()) == 0:
                    self._inflight_zero.set()

        assert result is not None
        response_tokens = len(result.token_ids)

        meta = {
            "engine": "rtp-llm",
            "request_id": str(request_id),
            "session_id": str(session_id) if session_id is not None else None,
            "replica_id": self.topology.replica_id,
            "entry_world_rank": entry_rank,
            "incarnation": self.incarnation,
            "model_version": result.model_version,
            "global_step": result.global_step,
            "global_steps": result.global_step,
            "native_request_id": native_request_id,
            "prompt_tokens": prompt_tokens,
            "response_tokens": response_tokens,
            "total_reuse_len": result.total_reuse_len,
            "local_reuse_len": result.local_reuse_len,
            "prefix_len": result.prefix_len,
            "wait_time_us": result.wait_time_us,
            "first_token_cost_time_us": result.first_token_cost_time_us,
            "cost_time_us": result.cost_time_us,
            "iter_count": result.iter_count,
            "sticky_hit": sticky_hit,
            "sticky_overflow": sticky_overflow,
            "logprobs_mode": result.logprobs_mode,
        }
        if self.audit_dir is not None:
            self.audit_dir.mkdir(parents=True, exist_ok=True)
            path = self.audit_dir / f"rtp_generations_{self.topology.replica_id}.jsonl"
            with path.open("a") as stream:
                stream.write(json.dumps(meta) + "\n")
        return result, meta

    async def _drain_and_finalize_step_metrics(self) -> dict[str, Any]:
        """Wait for all admitted in-flight calls to settle, then snapshot & reset step metrics."""
        try:
            await asyncio.wait_for(
                self._inflight_zero.wait(), timeout=self.control_timeout_s
            )
        except BaseException:
            self._poison_locked()
            raise
        async with self._admission_lock:
            self._sticky.clear()
            step_metrics = self._snapshot_step_metrics()
            try:
                self._write_step_metrics_audit(step_metrics)
            except Exception:
                # Optional audit file write failure must not abort pause/sleep.
                pass
            finally:
                self._step_metrics = self._new_step_metrics()
        return step_metrics

    async def pause(self) -> dict:
        async with self._lifecycle_lock:
            control = self._require_live_control()
            async with self._admission_lock:
                self._generation_ready = False
            try:
                statuses = await control.pause()
            except BaseException:
                self._poison_locked()
                raise
            step_metrics = await self._drain_and_finalize_step_metrics()
            return {
                "paused": True,
                "incarnation": self.incarnation,
                "model_version": statuses[0].model_version,
                "global_step": int(statuses[0].global_step),
                "kv_cache_ready": bool(statuses[0].kv_cache_ready),
                "step_metrics": step_metrics,
            }

    async def start_profile(
        self,
        *,
        start_step: int = 0,
        num_steps: int = 3,
        trace_name: str = "rtp_rollout",
        ranks: Optional[Sequence[int]] = None,
    ) -> dict:
        """Arm the native timeline profiler on the selected ranks of this replica.

        Each armed rank writes ``<torch_cuda_profiler_dir>/<trace_name>_wr<rank>_*.json``
        after ``start_step`` of its own model forwards. A rank that already has an
        active window keeps it. Errors are returned per rank and do not poison the
        replica or any weight transaction.

        ``ranks`` restricts profiling to a subset, e.g. ``ranks=[0]`` to keep one
        timeline instead of one per rank; ``None`` arms every rank.
        """
        async with self._lifecycle_lock:
            control = self._require_live_control()
            armed = await control.start_profile(
                start_step=start_step,
                num_steps=num_steps,
                trace_name=trace_name,
                ranks=ranks,
            )
        return {
            "trace_name": trace_name,
            "start_step": start_step,
            "num_steps": num_steps,
            "ok": all(rank["ok"] for rank in armed),
            "ranks": armed,
        }

    async def sleep(self, *, level: Optional[int] = None) -> dict:
        async with self._lifecycle_lock:
            control = self._require_live_control()
            async with self._admission_lock:
                self._generation_ready = False
            effective_level = self.vmm_sleep_level if level is None else int(level)
            try:
                if effective_level:
                    statuses = await control.sleep(level=effective_level)
                else:
                    statuses = await control.pause()
            except BaseException:
                self._poison_locked()
                raise
            step_metrics = await self._drain_and_finalize_step_metrics()
            return {
                "paused": True,
                "sleep_level": effective_level,
                "incarnation": self.incarnation,
                "model_version": statuses[0].model_version,
                "global_step": int(statuses[0].global_step),
                "kv_cache_ready": bool(statuses[0].kv_cache_ready),
                "released_vmm_bytes_by_rank": [
                    int(s.released_vmm_bytes) for s in statuses
                ],
                # Allocator trim after unmap (zero for a resident pause).
                "sleep_trim_released_bytes_by_rank": [
                    int(s.sleep_trim_reserved_before_bytes)
                    - int(s.sleep_trim_reserved_after_bytes)
                    for s in statuses
                ],
                "sleep_trim_reserved_after_bytes_by_rank": [
                    int(s.sleep_trim_reserved_after_bytes) for s in statuses
                ],
                "sleep_trim_wall_ns_by_rank": [
                    int(s.sleep_trim_wall_ns) for s in statuses
                ],
                "step_metrics": step_metrics,
            }

    async def wake_up(
        self,
        tags: Sequence[str] = ("kv_cache",),
        expected_step: Optional[int] = None,
        expected_version: Optional[str] = None,
    ) -> dict:
        tags_tuple = tuple(tags)
        async with self._lifecycle_lock:
            control = self._require_live_control()
            if self._active_txn is not None:
                raise RuntimeError("cannot wake_up while a Refit transaction is active")
            try:
                if self.vmm_sleep_level:
                    statuses = await control.wake_up(tags=tags_tuple)
                else:
                    statuses = await control.status()
                if "kv_cache" not in tags_tuple:
                    return {
                        "resumed": False,
                        "phase": statuses[0].phase,
                        "incarnation": self.incarnation,
                        "tags": list(tags_tuple),
                    }
                for status in statuses:
                    if (
                        not status.weights_ready
                        or not status.kv_cache_ready
                        or (
                            expected_version is not None
                            and status.model_version != expected_version
                        )
                        or (
                            expected_step is not None
                            and int(status.global_step) != int(expected_step)
                        )
                    ):
                        raise RuntimeError(
                            "RTP did not acknowledge refitted weights or KV residency before resume"
                        )
                if statuses[0].phase == "paused":
                    statuses = await control.resume()
                if any(s.phase != "running" for s in statuses):
                    raise RuntimeError("RTP did not transition all ranks to running")
            except BaseException:
                self._poison_locked()
                raise

            async with self._admission_lock:
                self._model_version = statuses[0].model_version
                self._global_step = int(statuses[0].global_step)
                self._generation_ready = True
            return {
                "resumed": True,
                "phase": "running",
                "incarnation": self.incarnation,
                "model_version": self._model_version,
                "global_step": self._global_step,
            }

    async def begin_update(
        self,
        *,
        global_step: int,
        max_buffer_bytes: int = 16 * 1024**3,
        expected_source_names: Optional[Sequence[str]] = None,
    ) -> UpdateTxn:
        async with self._lifecycle_lock:
            control = self._require_live_control()
            if self._active_txn is not None:
                raise RuntimeError(
                    "a Refit transaction is already active on this replica"
                )
            async with self._admission_lock:
                self._generation_ready = False
            try:
                if (
                    control._observed_common
                    and control._observed_common["phase"] == "running"
                ):
                    await control.pause()
                await self._drain_and_finalize_step_metrics()
                replies = await control.begin_update(
                    global_step=int(global_step),
                    max_buffer_bytes=int(max_buffer_bytes),
                    expected_source_names=expected_source_names,
                )
            except BaseException:
                self._poison_locked()
                raise
            txn = UpdateTxn(
                incarnation=str(self.incarnation),
                update_id=str(replies[0].update_id),
                global_step=int(global_step),
            )
            self._active_txn = txn
            self._in_flight_pushes = 0
            return txn

    async def push_weight(
        self, txn: UpdateTxn | Mapping, name: str, metadata_per_rank: Sequence[bytes]
    ) -> None:
        token = txn if isinstance(txn, UpdateTxn) else UpdateTxn.from_dict(txn)
        async with self._lifecycle_lock:
            control = self._require_live_control()
            if self._active_txn is None or token != self._active_txn:
                raise ControlRpcError(
                    f"stale or mismatched UpdateTxn {token!r}; active={self._active_txn!r}"
                )
            self._in_flight_pushes += 1
            try:
                await control.push_weight(name, metadata_per_rank)
            except BaseException:
                self._poison_locked()
                raise
            finally:
                self._in_flight_pushes = max(0, self._in_flight_pushes - 1)

    async def commit_update(self, txn: UpdateTxn | Mapping) -> dict:
        token = txn if isinstance(txn, UpdateTxn) else UpdateTxn.from_dict(txn)
        async with self._lifecycle_lock:
            control = self._require_live_control()
            if self._active_txn is None or token != self._active_txn:
                raise ControlRpcError(
                    f"stale or mismatched UpdateTxn {token!r}; active={self._active_txn!r}"
                )
            if self._in_flight_pushes != 0:
                raise ControlRpcError(
                    "cannot commit while a weight push is still in flight"
                )
            before_version = self._model_version
            try:
                replies = await control.commit_update()
            except BaseException:
                self._poison_locked()
                raise

            committed = replies[0]
            if (
                committed.model_version == before_version
                or int(committed.global_step) != token.global_step
            ):
                self._poison_locked()
                raise ControlRpcError(
                    "commit did not advance model_version or global_step"
                )

            self._active_txn = None
            async with self._admission_lock:
                self._model_version = committed.model_version
                self._global_step = int(committed.global_step)
                self._sticky.clear()
            return {
                "incarnation": self.incarnation,
                "before_model_version": before_version,
                "model_version": self._model_version,
                "global_step": self._global_step,
                "received_weights": int(committed.received_weights),
                "applied_weights_by_rank": [int(r.applied_weights) for r in replies],
                "kv_cache_ready": bool(committed.kv_cache_ready),
            }

    async def release_kv_cache(self) -> dict:
        raise NotImplementedError(
            "native RTP-LLM RlControl does not implement standalone RELEASE_KV_CACHE; use sleep(level=2)"
        )

    async def resume_kv_cache(self) -> dict:
        raise NotImplementedError(
            "native RTP-LLM RlControl does not implement standalone RESTORE_KV_CACHE; use wake_up(tags=('kv_cache',))"
        )

    async def shutdown(self, expected_incarnation: Optional[str] = None) -> dict:
        async with self._lifecycle_lock:
            if (
                expected_incarnation is not None
                and self.incarnation != expected_incarnation
            ):
                return {
                    "process_tree_terminated": False,
                    "incarnation_mismatch": True,
                    "expected_incarnation": expected_incarnation,
                    "actual_incarnation": self.incarnation,
                    "replica_id": self.topology.replica_id,
                    "nodes": [],
                }
            self._poison_locked()
            incarnation = self.incarnation
            await self._close_clients()
            receipts = await asyncio.gather(
                *[
                    _call_supervisor(sup, "terminate", incarnation)
                    for sup in self.supervisors
                ],
                return_exceptions=True,
            )
            failed = [
                r
                for r in receipts
                if isinstance(r, BaseException)
                or not isinstance(r, dict)
                or not r.get("process_tree_terminated")
                or r.get("incarnation_mismatch")
            ]
            terminated = len(failed) == 0 and len(receipts) == len(self.supervisors)
            return {
                "process_tree_terminated": terminated,
                "replica_id": self.topology.replica_id,
                "incarnation": incarnation,
                "expected_node_count": len(self.supervisors),
                "nodes": [
                    repr(r) if isinstance(r, BaseException) else r for r in receipts
                ],
                "finished_at_unix": time.time(),
            }
