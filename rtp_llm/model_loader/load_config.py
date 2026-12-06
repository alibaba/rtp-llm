import enum
import logging
from typing import Any, List, Optional, Union

import torch
from pydantic import BaseModel, ConfigDict, TypeAdapter, field_validator

from rtp_llm.ops import VitSeparation
from rtp_llm.utils.database import BaseDatabase
from rtp_llm.utils.util import check_with_info


class LoadMethod(str, enum.Enum):
    AUTO = "auto"
    FASTSAFETENSORS = "fastsafetensors"
    SCRATCH = "scratch"


class LoadConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    database: Any
    num_layers: int
    hidden_size: int  # Model hidden size
    head_num: int
    head_num_kv: int
    size_per_head: int
    moe_pure_tp_mode: bool
    moe_strategy: str = "auto"
    align_size: int  # Alignment size for FFN weights
    moe_align_size: int  # Alignment size for MoE weights
    moe_layer_index: List[int]
    moe_n_group: int
    expert_num: int
    enable_eplb: bool
    phy_exp_num: int

    tp_size: int
    tp_rank: int
    ep_size: int
    ep_rank: int
    dp_size: int
    dp_rank: int
    lm_head_tp_size: int
    lm_head_tp_rank: int
    ffn_tp_size: int
    ffn_tp_rank: int
    num_nodes: int
    bit: int = 16
    merge_lora: bool = False

    # Resolved global layer IDs for this model on the current rank.
    layer_range: range

    compute_dtype: Any = torch.float16

    quant_algo: Any = None

    is_ft_style_weight: bool = False

    exported_device: Optional[Any] = None

    phy2log: Optional[List[List[int]]] = None
    use_swizzleA: bool = False
    force_cpu_load_weights: bool = False
    moe_pure_tp_preshard: bool = False

    @field_validator("database", "compute_dtype", "quant_algo")
    @classmethod
    def validate_custom_types(cls, value: Any, info) -> Any:
        field_name = info.field_name

        expected_types = {
            "database": BaseDatabase,
            "compute_dtype": torch.dtype,
            "quant_algo": (type(None), object),
        }
        expected = expected_types[field_name]

        if not isinstance(value, expected):
            raise TypeError(
                f"Field '{field_name}' expects type {expected}, got {type(value)}"
            )
        return value

    def get_selected_experts(self, layer_id: int, expert_num):
        selected_experts = range(expert_num)
        if self.phy2log:
            selected_experts = self.phy2log[layer_id]
        expert_per_ep = len(selected_experts) // self.ep_size
        ep_rank = self.ep_rank
        selected_experts = selected_experts[
            expert_per_ep * ep_rank : expert_per_ep * (ep_rank + 1)
        ]
        return selected_experts

    def udpate_layer_experts(
        self,
        layer_id_tensor: Union[int, torch.Tensor],
        layer_phy2log: Union[List[int], torch.Tensor],
    ):
        layer_id: int = (
            int(layer_id_tensor.item())
            if isinstance(layer_id_tensor, torch.Tensor)
            else layer_id_tensor
        )
        experts: List[int] = (
            layer_phy2log.tolist()
            if isinstance(layer_phy2log, torch.Tensor)
            else layer_phy2log
        )
        check_with_info(
            layer_id < self.num_layers
            and self.phy2log
            and len(self.phy2log[layer_id]) == self.phy_exp_num,
            f"layer_id:{layer_id} muse less than num_layers:{self.num_layers} and phy2log len(self.phy2log[layer_id]) must equal to {self.phy_exp_num}",
        )
        self.phy2log[layer_id] = experts
        logging.debug("update layer %s phy2log %s", layer_id, layer_phy2log)

    @staticmethod
    def load_phy2log(
        phy2log_path: str, layer_num: int, expert_num: int, phy_exp_num: int
    ) -> List[List[int]]:
        with open(phy2log_path, "rb") as f:
            phy2log = TypeAdapter(list[list[int]]).validate_json(f.read(), strict=True)
        check_with_info(
            len(phy2log) == layer_num,
            f"phy2log must contain {layer_num} layers",
        )
        logical_ids = set(range(expert_num))
        for layer_id, mapping in enumerate(phy2log):
            check_with_info(
                len(mapping) == phy_exp_num,
                f"phy2log[{layer_id}] must contain {phy_exp_num} physical slots",
            )
            check_with_info(
                set(mapping) == logical_ids,
                f"phy2log[{layer_id}] must cover exactly the logical expert IDs in [0, {expert_num})",
            )
        return phy2log

    @staticmethod
    def create_redundant_expert(
        layer_num: int,
        expert_num: int,
        phy_exp_num: int,
        ep_world_ranks: range,
        local_world_size: int,
    ) -> List[List[int]]:
        """Place replicas across the loader's evenly sized EP shards."""
        ep_size = len(ep_world_ranks)
        redundant_expert = phy_exp_num - expert_num
        check_with_info(
            expert_num > 0 and redundant_expert > 0,
            "redundant placement requires positive expert counts, got "
            f"expert_num={expert_num}, redundant_expert={redundant_expert}",
        )

        check_with_info(
            phy_exp_num % ep_size == 0,
            f"phy_exp_num:{phy_exp_num} must be divisible by ep_size:{ep_size}",
        )
        if redundant_expert % ep_size == 0:
            expert_num_per_ep = expert_num // ep_size
            redundant_expert_per_ep = redundant_expert // ep_size
            placement = []
            for ep_rank, world_rank in enumerate(ep_world_ranks):
                first_expert = ep_rank * expert_num_per_ep
                placement.extend(range(first_expert, first_expert + expert_num_per_ep))
                local_rank = world_rank % local_world_size
                next_rank = ep_rank + 1
                if local_rank + 1 == local_world_size or next_rank == ep_size:
                    # The EP group can start partway through this host.
                    next_rank = max(0, ep_rank - local_rank)
                placement.extend(
                    next_rank * expert_num_per_ep + i % expert_num_per_ep
                    for i in range(redundant_expert_per_ep)
                )
        else:
            placement = [slot % expert_num for slot in range(phy_exp_num)]

        logging.debug("Initial expert placement: %s", placement)
        return [placement.copy() for _ in range(layer_num)]
