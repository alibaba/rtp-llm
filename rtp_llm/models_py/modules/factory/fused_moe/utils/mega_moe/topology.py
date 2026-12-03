"""Validate the communicator against the expert weight partition."""


def _ep_scope_group(dist):
    """Process group spanning every expert shard of this model instance.

    Pipeline stages own disjoint layers, each a complete DP/TP lane, so the
    expert shards of one stage live in that stage's group. Single-stage
    layouts keep the historical WORLD identity.
    """
    from rtp_llm.models_py.distributed import collective_torch

    if collective_torch.distributed_environment_initialized():
        return collective_torch._get_group(collective_torch.Group.STAGE)
    return dist.group.WORLD


def validated_world_ep_group(config, dist):
    if not dist.is_initialized():
        raise RuntimeError("MegaMoE requires torch.distributed to be initialized")
    group = _ep_scope_group(dist)
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    if size != config.ep_size or rank != config.ep_rank:
        raise RuntimeError(
            "MegaMoE requires the EP group to cover exactly one pipeline "
            f"stage lane: runtime group is rank {rank}/{size}, but "
            f"configuration EP is rank {config.ep_rank}/{config.ep_size}"
        )
    return group
