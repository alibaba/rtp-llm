import logging
import os
import uuid
from datetime import timedelta


def initialize_pdfusion_coordination(py_env_configs) -> None:
    """Allocate one control identity per backend launch, before spawning ranks."""
    config = py_env_configs.runtime_config.fifo_scheduler_config
    adaptive = os.environ.get("PDFUSION_CADENCE_ADAPTIVE", "0")
    if (
        not adaptive.isascii()
        or not adaptive.isdecimal()
        or int(adaptive) not in (0, 1)
    ):
        raise ValueError("PDFUSION_CADENCE_ADAPTIVE must be 0 or 1")
    if config.pdfusion_coord_mode != "cadence" and int(adaptive) == 0:
        return

    # Even if the same config is reused, a new launch must not join an old group.
    # Pass this field through the existing config pickle, never per-rank env/PIDs.
    config.pdfusion_coord_group_id = uuid.uuid4().hex
    parallel = py_env_configs.parallelism_config
    if parallel.local_world_size >= parallel.world_size:
        logging.info(
            "PDFUSION_COORD_BOOTSTRAP group=%s", config.pdfusion_coord_group_id
        )


def _resolve_coord_backend(torch, dist) -> str:
    raw = os.environ.get("PDFUSION_COORD_BACKEND")
    if raw is None:
        if (
            torch.cuda.is_available()
            and dist.is_initialized()
            and dist.get_backend() == "nccl"
        ):
            return "nccl"
        return "gloo"
    if raw not in ("nccl", "gloo"):
        raise ValueError(
            f"PDFUSION_COORD_BACKEND must be 'nccl' or 'gloo', got {raw!r}"
        )
    return raw


def initialize_pdfusion_control_group(py_env_configs) -> None:
    """Share the launch identity over a dedicated control group on multi-host runs."""
    config = py_env_configs.runtime_config.fifo_scheduler_config
    parallel = py_env_configs.parallelism_config
    if (
        not config.pdfusion_coord_group_id
        or parallel.local_world_size >= parallel.world_size
    ):
        return

    import torch
    import torch.distributed as dist

    backend = _resolve_coord_backend(torch, dist)
    if backend == "nccl":
        if not torch.cuda.is_available():
            raise RuntimeError("PDFUSION_COORD_BACKEND=nccl requires CUDA")
        device = torch.device("cuda", torch.cuda.current_device())
        group = dist.new_group(backend="nccl", timeout=timedelta(minutes=5))
        if parallel.world_rank == 0:
            identity = torch.tensor(
                list(bytes.fromhex(config.pdfusion_coord_group_id)),
                dtype=torch.uint8,
                device=device,
            )
        else:
            identity = torch.empty(16, dtype=torch.uint8, device=device)
        dist.broadcast(identity, src=0, group=group)
        group_id = bytes(identity.cpu().tolist()).hex()
    else:
        group = dist.new_group(backend="gloo", timeout=timedelta(minutes=5))
        identity = torch.empty(16, dtype=torch.uint8, device="cpu")
        if parallel.world_rank == 0:
            identity[:] = torch.tensor(
                list(bytes.fromhex(config.pdfusion_coord_group_id)),
                dtype=torch.uint8,
                device="cpu",
            )
        dist.broadcast(identity, src=0, group=group)
        group_id = bytes(identity.tolist()).hex()
    config.pdfusion_coord_group_id = group_id
    torch._C._distributed_c10d._register_process_group(group_id, group)
    if parallel.world_rank == 0:
        logging.info(
            "PDFUSION_COORD_BOOTSTRAP group=%s backend=%s", group_id, backend
        )
