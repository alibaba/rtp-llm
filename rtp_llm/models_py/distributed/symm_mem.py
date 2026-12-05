# Adapted from https://github.com/vllm-project/vllm/blob/bf214ca22625e311a2c4c0dfbf7af19128f4919c/vllm/distributed/device_communicators/symm_mem.py
import logging
import math
import os
from datetime import timedelta
from typing import Optional, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

MiB = 1024 * 1024

TORCH_SYMM_MEM_ALL_REDUCE_MAX_SIZES = {
    9: {
        2: 64 * MiB,  # 64 MB
        4: 64 * MiB,  # 64 MB
        6: 128 * MiB,  # 128 MB
        8: 128 * MiB,  # 128 MB
    },
    10: {
        2: 64 * MiB,  # 64 MB
        4: 64 * MiB,  # 64 MB
        6: 128 * MiB,  # 128 MB
        8: 128 * MiB,  # 128 MB
    },
}

try:
    import torch.distributed._symmetric_memory as torch_symm_mem

    torch_symm_mem_available = False
    if torch.cuda.is_available() and torch.version.cuda:
        torch_symm_mem_available = True
except ImportError:
    torch_symm_mem_available = False


# Bounded on purpose. The process groups built by init_distributed_environment
# carry a 100-year timeout so that idle workers park instead of crashing, which
# means anything that waits on a peer there can never fail loudly. The symmetric
# memory handshake below waits on the rendezvous store instead, with a real
# deadline, so a genuinely stuck peer reports itself rather than hanging forever.
_AGREE_TIMEOUT_S = 120

# Bumped once per agreement so a second initialize() on the same group cannot
# read the previous round's keys. Every rank runs the same init sequence, so the
# counter advances in lockstep and the keys stay aligned across ranks.
_agree_epoch = 0

# torch's symm_mem IpcChannel binds an AF_UNIX socket at
# "<TMPDIR|TEMP|TEMPDIR, else /tmp>/symm_mem-<id>" and passes the full path
# length to bind(), so a directory whose path plus torch's suffix would exceed
# the kernel's 107-byte sun_path limit makes the kernel reject the sockaddr
# with EINVAL ("Failed to bind socket: Invalid argument") and every rank dies
# inside torch_symm_mem.rendezvous(). Remote-execution sandboxes (nativelink)
# run with TMPDIR paths well over 150 bytes. "_symm_mem-" plus a uuid-sized
# suffix is the slack we leave when deciding whether the inherited directory
# fits.
_SYMM_MEM_SOCK_SUFFIX_SLACK = 46


def _symm_mem_short_socket_dir() -> Optional[str]:
    """Redirect torch's symm_mem IPC socket dir when TMPDIR is too long.

    Returns a short shared directory the caller should point TMPDIR/TEMP/
    TEMPDIR at for the duration of the rendezvous, or None when the
    inherited directory already fits. The directory is keyed on uid+ppid:
    ranks of one group are siblings of the same parent (same ppid), so they
    all compute the same directory and the group stays rendezvous-
    consistent, while separate test actions on one worker land in separate
    directories instead of fighting over the same socket.
    """
    inherited = (
        os.environ.get("TMPDIR")
        or os.environ.get("TEMP")
        or os.environ.get("TEMPDIR")
        or "/tmp"
    )
    if len(os.fsencode(inherited)) + _SYMM_MEM_SOCK_SUFFIX_SLACK <= 107:
        return None
    short_dir = f"/tmp/rtp_symm_{os.getuid()}_{os.getppid()}"
    try:
        os.makedirs(short_dir, mode=0o700, exist_ok=True)
    except OSError as e:
        logging.warning(
            "TorchSymmMemCommunicator: cannot create short socket dir %s (%s); "
            "trying torch rendezvous with the inherited TMPDIR %s",
            short_dir,
            e,
            inherited,
        )
        return None
    return short_dir


def _agree_across_group(group: ProcessGroup, local_ok: bool, tag: str) -> bool:
    """AND-reduce `local_ok` across every rank of `group`.

    Symmetric-memory setup is collective: torch_symm_mem.rendezvous() only
    returns once *every* rank of the group has called it. So the decision to use
    symmetric memory has to be unanimous and has to be made before anybody
    rendezvouses -- a rank that quietly opts out after its peers are already
    inside the rendezvous leaves them blocked for the group timeout (100 years).

    The vote goes through the rendezvous store rather than an all_reduce: the
    thing we are usually voting on is a CUDA/driver failure, and issuing another
    device collective to decide whether the device is usable just reintroduces
    the same failure inside the recovery path.
    """
    global _agree_epoch
    _agree_epoch += 1
    epoch = _agree_epoch

    store = dist.distributed_c10d._get_default_store()
    group_size = dist.get_world_size(group)
    group_rank = dist.get_rank(group)
    group_name = getattr(group, "group_name", None) or "default"

    prefix = f"rtp_llm/symm_mem/{tag}/{group_name}/{epoch}/"
    store.set(prefix + str(group_rank), b"1" if local_ok else b"0")
    keys = [prefix + str(r) for r in range(group_size)]
    store.wait(keys, timedelta(seconds=_AGREE_TIMEOUT_S))

    votes = [store.get(k) == b"1" for k in keys]
    if not all(votes):
        logging.warning(
            "TorchSymmMemCommunicator: group %s declined %s across %d rank(s); "
            "rank(s) %s voted against it.",
            group_name,
            tag,
            group_size,
            [r for r, ok in enumerate(votes) if not ok],
        )
        return False
    return True


class TorchSymmMemCommunicator:
    """
    Thin wrapper around torch-symmetric-memory collectives.

    This communicator:
      - Validates device capability and world size.
      - Allocates a shared symmetric buffer.
      - Selects a multicast, one-shot, or two-shot all-reduce.
      - Exposes a fast-path all_reduce() compatible with bfloat16 inputs.

    If any prerequisite is not met, the instance remains disabled and will
    decline to perform symmetric-memory all-reduce.
    """

    # Mapping: compute capability major -> supported world sizes for multimem
    # If the current (cc_major, world_size) is not listed, we fall back
    # to the two-shot path.
    _WORLD_SIZES_MULTIMEM = {
        9: [4, 6, 8],
        10: [6, 8],
    }
    # One-shot avoids separate staging and output copies for small TP2 tensors.
    _H20_TP2_ONE_SHOT_MAX_BYTES = 320 * 1024
    _has_multicast: bool = True

    def __init__(self, group: ProcessGroup, device: Union[int, str, torch.device]):
        """
        Args:
            group: Torch process group used for rendezvous and naming.
            device: Target CUDA device (index, 'cuda:X', or torch.device).
        """

        self.disabled = True
        self.buffer = None

        if not torch_symm_mem_available:
            # Build-level property, identical on every rank of the job, so
            # returning here cannot split the group.
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)

        # _create_process_groups calls this once per TP group for *every* world
        # rank, so with dp_size > 1 a non-member of `group` lands here. It has
        # nothing to allocate and no vote to cast, and it never enters the
        # rendezvous, so returning early cannot split the group.
        non_member = getattr(dist.GroupMember, "NON_GROUP_MEMBER", None)
        if group is None or group is non_member:
            return
        if dist.get_rank(group) < 0:
            return

        torch.cuda.set_device(device)
        self.dtype = torch.bfloat16
        self.device = device
        self.group = group
        self.world_size = dist.get_world_size(self.group)
        self.device_capability = torch.cuda.get_device_capability(device)[0]

        # Everything below is a *local* verdict. Collect it instead of returning,
        # so the group can agree on one answer before anyone rendezvouses.
        local_ok = True
        reason = ""

        if self.device_capability not in TORCH_SYMM_MEM_ALL_REDUCE_MAX_SIZES:
            local_ok = False
            reason = f"device capability {self.device_capability} not supported"
        elif (
            self.world_size
            not in TORCH_SYMM_MEM_ALL_REDUCE_MAX_SIZES[self.device_capability]
        ):
            local_ok = False
            reason = f"world size {self.world_size} not supported"

        if local_ok:
            self.max_size = TORCH_SYMM_MEM_ALL_REDUCE_MAX_SIZES[self.device_capability][
                self.world_size
            ]
            try:
                self.buffer = torch_symm_mem.empty(
                    self.max_size // self.dtype.itemsize,
                    device=self.device,
                    dtype=self.dtype,
                )
            except Exception as e:
                # Multicast allocation is the flaky step under memory pressure
                # ("CUDA driver error: unknown error"). Record it and let the
                # vote below take the whole group down the fallback path; do NOT
                # raise, or the peers stay parked in the rendezvous.
                local_ok = False
                reason = f"symmetric buffer allocation failed: {e}"
                self.buffer = None

        if reason:
            logging.warning(
                "TorchSymmMemCommunicator: %s, voting to disable for this group.",
                reason,
            )

        # Barrier #1: unanimous go/no-go *before* the collective rendezvous.
        if not _agree_across_group(self.group, local_ok, "alloc"):
            self.buffer = None
            self.disabled = True
            return

        # Sandboxes with oversized TMPDIR paths kill the rendezvous's IPC
        # socket bind with EINVAL before the exchange even starts (see
        # _symm_mem_short_socket_dir). Scope the redirect to this call:
        # torch probes the env when it builds the channel, all ranks run
        # this same code, and restoring afterwards keeps the inherited
        # TMPDIR for everything else the process does.
        sock_dir = _symm_mem_short_socket_dir()
        sock_env_vars = ("TMPDIR", "TEMP", "TEMPDIR")
        sock_env_saved = {v: os.environ.get(v) for v in sock_env_vars}
        try:
            if sock_dir is not None:
                for v in sock_env_vars:
                    os.environ[v] = sock_dir
            handle = torch_symm_mem.rendezvous(self.buffer, group=self.group.group_name)
        finally:
            for v, old in sock_env_saved.items():
                if old is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = old

        # The post-rendezvous checks are local verdicts too. If they split the
        # group, some ranks would call multimem_all_reduce_ while others fall
        # back to NCCL, which diverges at request time instead of at startup.
        requires_multicast = (
            self.world_size in self._WORLD_SIZES_MULTIMEM[self.device_capability]
        )
        symm_mem_ops = torch.ops.symm_mem
        try:
            _ = symm_mem_ops.multimem_all_gather_out
            has_multimem_all_gather = True
        except AttributeError:
            has_multimem_all_gather = False
        local_multicast_ok = handle.multicast_ptr != 0 and has_multimem_all_gather
        local_ok = True
        if requires_multicast:
            if handle.multicast_ptr == 0:
                local_ok = False
                reason = "torch symmetric memory multicast operations are not supported"
            elif not has_multimem_all_gather:
                local_ok = False
                reason = (
                    "torch.ops.symm_mem.multimem_all_gather_out is not available in "
                    "this PyTorch build"
                )
        else:
            try:
                _ = symm_mem_ops.two_shot_all_reduce_
                has_two_shot_all_reduce = True
            except AttributeError:
                has_two_shot_all_reduce = False
            if not has_two_shot_all_reduce:
                local_ok = False
                reason = (
                    "torch.ops.symm_mem.two_shot_all_reduce_ is not available in "
                    "this PyTorch build"
                )
        if not local_ok:
            logging.warning(
                "TorchSymmMemCommunicator: %s, voting to disable for this group.",
                reason,
            )

        # Barrier #2: unanimous go/no-go before anyone takes the fast path.
        if not _agree_across_group(self.group, local_ok, "rendezvous"):
            self.buffer = None
            self.disabled = True
            return

        self._has_multicast = _agree_across_group(
            self.group, local_multicast_ok, "multicast"
        )
        if not self._has_multicast:
            try:
                group_name = self.group.group_name
            except AttributeError:
                group_name = "default"
            logging.info(
                "TorchSymmMemCommunicator: multicast unavailable on group %s "
                "(world_size=%d); enabling P2P symmetric-memory all_reduce only.",
                group_name,
                self.world_size,
            )

        self._one_shot_copy_out = None
        if self.world_size == 2:
            try:
                one_shot = symm_mem_ops.one_shot_all_reduce_copy_out
            except AttributeError:
                one_shot = None
            if _agree_across_group(
                self.group,
                one_shot is not None and self.device_capability == 9,
                "one-shot",
            ):
                self._one_shot_copy_out = one_shot
        self.disabled = False

    def should_torch_symm_mem_allreduce(self, inp: torch.Tensor):
        """
        Fast-path eligibility check for a given tensor.

        Conditions:
          - Communicator must be enabled.
          - dtype must be bfloat16 (matches kernel + buffer dtype).
          - Total byte size must be 4-byte aligned (hardware requirement).
          - Payload must be smaller than the symmetric-memory max size.

        Returns:
            True if the symmetric-memory path can handle this tensor.
        """
        if self.disabled:
            return False
        if inp.dtype != self.dtype:
            return False
        inp_size = inp.numel() * inp.element_size()
        # enforce 4-byte alignment
        if inp_size % 4 != 0:
            return False
        return inp_size < self.max_size

    def all_reduce(
        self, inp: torch.Tensor, *, out: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """
        Perform an in-place sum all-reduce via torch symmetric memory.

        Args:
            inp: Input tensor on the target CUDA device (bfloat16).
            out: Optional output tensor; if omitted, a new tensor is allocated.

        Returns:
            The reduced tensor (same shape as inp), or None if disabled.

        Stages 'inp' into symmetric memory and writes the result into 'out'.
        """
        if out is None:
            out = torch.empty_like(inp)
        staged = self.buffer[: inp.numel()]
        local = inp.view(-1)
        size = local.numel() * local.element_size()
        if (
            self._one_shot_copy_out is not None
            and inp.dtype == self.dtype
            and 0 < size <= self._H20_TP2_ONE_SHOT_MAX_BYTES
            and size % 16 == 0
        ):
            # Keep the collective choice rank-invariant. Normalize a local
            # strided or unaligned view instead of changing the collective.
            if local.device != staged.device:
                local = local.to(staged.device)
            if (
                not local.is_contiguous()
                or local.data_ptr() % 16
                or local.storage_offset() * local.element_size() % 16
            ):
                local = local.clone(memory_format=torch.contiguous_format)
            out_ptr = out.data_ptr()
            local_ptr = local.data_ptr()
            direct = (
                out.is_contiguous()
                and out.numel() == local.numel()
                and out.dtype == self.dtype
                and out.device == self.device
                and out_ptr % 16 == 0
                and (out_ptr == local_ptr or abs(out_ptr - local_ptr) >= size)
            )
            target = out.view(-1) if direct else torch.empty_like(staged)
            self._one_shot_copy_out(
                staged, local, "sum", self.group.group_name, target
            )
            if not direct:
                out.copy_(target.view(out.shape))
            return out

        staged.copy_(local)
        if self.world_size in self._WORLD_SIZES_MULTIMEM[self.device_capability]:
            torch.ops.symm_mem.multimem_all_reduce_(
                staged, "sum", self.group.group_name
            )
        else:
            torch.ops.symm_mem.two_shot_all_reduce_(
                staged, "sum", self.group.group_name
            )
        out.copy_(staged.view(out.shape))
        return out

    # adapter from torch/distributed/_symmetric_memory/__init__.py
    def should_torch_symm_mem_allgather(self, shard: torch.Tensor) -> bool:
        """
        Fast-path eligibility check for all_gather.

        Aligns with torch.distributed._symmetric_memory constraints for
        multimem_all_gather_out:
          - Communicator must be enabled (implies multicast support).
          - dtype must be bfloat16.
          - Shard must be contiguous (op requirement).
          - Shard byte size must be 4-byte aligned (hardware requirement).
          - Gather is along dim 0 only; leading_dims * world_size <= 2048
            (empirical heuristic from PyTorch fused_all_gather_matmul).
          - Total gathered size (shard * world_size) must fit in the buffer.
        """
        if (
            self.disabled
            or not self._has_multicast
            or shard.dtype != self.dtype
            or not shard.is_contiguous()
        ):
            return False
        shard_bytes = shard.numel() * shard.element_size()
        if shard_bytes % 4 != 0:
            return False
        leading_numel = math.prod(shard.shape[:-1]) if shard.dim() >= 2 else 1
        if leading_numel * self.world_size > 2048:
            return False
        return shard_bytes * self.world_size < self.max_size

    def all_gather(
        self, shard: torch.Tensor, *, out: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """
        Gather shards from all ranks into a single concatenated tensor.

        Each rank contributes its local 'shard'; the result on every rank is
        the concatenation [shard_rank0, shard_rank1, ..., shard_rank_{N-1}].

        Args:
            shard: Local input shard (bfloat16, any shape).
            out:   Optional pre-allocated output tensor of shape
                   (world_size * shard.numel(),); allocated if omitted.

        Returns:
            Gathered tensor of shape (world_size, *shard.shape), or None if
            disabled.

        Implementation details:
            - Uses multimem_all_gather_out which requires multicast support
              (already validated during __init__).
            - Output is staged through the symmetric buffer and then copied
              to a regular tensor.
        """
        shard_numel = shard.numel()
        total_numel = shard_numel * self.world_size
        if out is None:
            out = torch.empty(
                (self.world_size, *shard.shape), dtype=self.dtype, device=self.device
            )
        buf_out = self.buffer[:total_numel]
        torch.ops.symm_mem.multimem_all_gather_out(
            shard.view(-1), self.group.group_name, buf_out
        )
        out.copy_(buf_out.view(self.world_size, *shard.shape))
        return out


# Use lazy initialization instead of module-level initialization
_symm_mem_comm: Optional[TorchSymmMemCommunicator] = None


def init_symm_mem_communicator(
    tp_group: ProcessGroup,
) -> Optional[TorchSymmMemCommunicator]:
    """AllReduce communicator initialization; permanently disabled.

    Every audited production deployment pinned the custom AllReduce off (stock
    NCCL), so the global communicator is never initialized for the AllReduce
    path and this stub keeps the historic contract: ``get_symm_mem_communicator``
    returns None, direct symmetric-memory consumers fall back to NCCL
    collectives, and the ``TorchSymmMemCommunicator`` class itself stays
    available for them to construct directly.
    """
    global _symm_mem_comm
    logging.info(
        "TorchSymmMemCommunicator not initialized: custom AllReduce is disabled"
    )
    _symm_mem_comm = None
    return None


def get_symm_mem_communicator() -> Optional[TorchSymmMemCommunicator]:
    """Get or initialize TorchSymmMemCommunicator (lazy initialization)."""
    global _symm_mem_comm
    return _symm_mem_comm
