"""Ray launcher helpers for NodeProcessManager actors and standalone RL replicas."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

from rtp_llm.rl.process_manager import LaunchConfig, NodeProcessManager
from rtp_llm.rl.engine_client import RlEngineClient
from rtp_llm.rl.topology import BackendTopology


def process_manager_actor_name(replica_id: int, node_index: int) -> str:
    return f"rtp_proc_mgr_{replica_id}_{node_index}"


def launch_process_managers(
    topology: Mapping | BackendTopology,
    node_ids: Sequence[str],
    launch_config: LaunchConfig,
    *,
    namespace: Optional[str] = None,
) -> list:
    """Spawn one NodeProcessManager Ray actor per host outside any service actor."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    topo = topology if isinstance(topology, BackendTopology) else BackendTopology.from_dict(topology)
    if not ray.is_initialized():
        raise RuntimeError("Ray must be initialized before launching RTP supervisors")
    if len(node_ids) != len(topo.node_groups) or len(set(node_ids)) != len(node_ids):
        raise ValueError("each topology node group requires a distinct live Ray node_id")

    supervisor_cls = ray.remote(num_cpus=1, num_gpus=0)(NodeProcessManager)
    runtime_env = {"env_vars": {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"}}
    handles = []
    for node_index, node_id in enumerate(node_ids):
        opts = {
            "name": process_manager_actor_name(topo.replica_id, node_index),
            "max_concurrency": 16,
            "scheduling_strategy": NodeAffinitySchedulingStrategy(node_id, soft=False),
            "runtime_env": runtime_env,
        }
        if namespace:
            opts["namespace"] = namespace
        handles.append(
            supervisor_cls.options(**opts).remote(topo.to_dict(), node_index, launch_config)
        )
    return handles


class StandaloneEngineActor:
    """Optional thin Ray actor wrapper for non-veRL callers of RlEngineClient."""

    def __init__(
        self,
        topology: Mapping,
        supervisors: Sequence,
        *,
        model_path: str,
        enable_return_routed_experts: bool = False,
        vmm_sleep_level: int = 0,
        control_timeout_s: float = 300.0,
        token_timeout_s: float = 600.0,
        audit_dir: Optional[str] = None,
    ):
        self._controller = RlEngineClient(
            topology,
            supervisors,
            model_path=model_path,
            enable_return_routed_experts=enable_return_routed_experts,
            vmm_sleep_level=vmm_sleep_level,
            control_timeout_s=control_timeout_s,
            token_timeout_s=token_timeout_s,
            audit_dir=audit_dir,
        )

    async def start(self) -> dict:
        return await self._controller.start()

    async def generate(self, request_id, *, prompt_ids, sampling_params, session_id=None, **kwargs):
        return await self._controller.generate(
            request_id,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            session_id=session_id,
            **kwargs,
        )

    async def pause(self) -> dict:
        return await self._controller.pause()

    async def sleep(self, *, level: Optional[int] = None) -> dict:
        return await self._controller.sleep(level=level)

    async def start_profile(
        self,
        *,
        start_step: int = 0,
        num_steps: int = 3,
        trace_name: str = "rtp_rollout",
        ranks: Optional[Sequence[int]] = None,
    ) -> dict:
        return await self._controller.start_profile(
            start_step=start_step,
            num_steps=num_steps,
            trace_name=trace_name,
            ranks=ranks,
        )

    async def wake_up(self, tags=("kv_cache",), expected_step=None, expected_version=None) -> dict:
        return await self._controller.wake_up(tags, expected_step, expected_version)

    async def begin_update(self, *, global_step: int, max_buffer_bytes: int = 16 * 1024**3, expected_source_names=None):
        return await self._controller.begin_update(
            global_step=global_step,
            max_buffer_bytes=max_buffer_bytes,
            expected_source_names=expected_source_names,
        )

    async def push_weight(self, txn, name: str, metadata_per_rank):
        return await self._controller.push_weight(txn, name, metadata_per_rank)

    async def commit_update(self, txn):
        return await self._controller.commit_update(txn)

    async def get_manifests(self) -> dict[int, dict]:
        return self._controller.get_manifests()

    async def get_topology(self) -> dict:
        return self._controller.get_topology()

    async def get_incarnation(self) -> Optional[str]:
        return self._controller.get_incarnation()

    async def shutdown(self) -> dict:
        return await self._controller.shutdown()


def launch_standalone_engine(
    topology: Mapping | BackendTopology,
    node_ids: Sequence[str],
    launch_config: LaunchConfig,
    *,
    control_timeout_s: float = 300.0,
    token_timeout_s: float = 600.0,
    audit_dir: Optional[str] = None,
):
    """Launch named supervisors and a standalone Ray actor wrapping RlEngineClient."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    topo = topology if isinstance(topology, BackendTopology) else BackendTopology.from_dict(topology)
    supervisors = launch_process_managers(topo, node_ids, launch_config)
    actor_cls = ray.remote(num_cpus=1, num_gpus=0)(StandaloneEngineActor)
    controller = actor_cls.options(
        name=f"rtp_engine_{topo.replica_id}",
        max_concurrency=128,
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_ids[0], soft=False),
        runtime_env={"env_vars": {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"}},
    ).remote(
        topo.to_dict(),
        supervisors,
        model_path=launch_config.model_path,
        enable_return_routed_experts=launch_config.enable_return_routed_experts,
        vmm_sleep_level=launch_config.vmm_sleep_level,
        control_timeout_s=control_timeout_s,
        token_timeout_s=token_timeout_s,
        audit_dir=audit_dir,
    )
    return controller, supervisors
