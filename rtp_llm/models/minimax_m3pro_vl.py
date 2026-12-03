"""MiniMax-M3 Pro vision-language configuration on the M3 Pro text backbone.

Ported from the validated MiniMax-M3.1 VL integration
(feature/minimax_m31_main, rtp_llm/models/minimax_m31_vl.py) for the
M3 Pro checkpoint, whose vision tower/projector/patch-merge weights share the
same `vision_tower.vision_model.*` / `multi_modal_projector.*` /
`patch_merge_mlp.*` layout and identical vision_config geometry.
"""

import json
import os

from rtp_llm.model_factory_register import register_model
from rtp_llm.models.minimax_m3pro import MiniMaxM3Pro


def configure_m3pro_vl(config, checkpoint: dict, ckpt_path: str) -> None:
    if not checkpoint.get("vision_config"):
        raise ValueError("MiniMax-M3 Pro VL requires vision_config")
    top_compression = checkpoint.get("img_token_compression_config")
    vision_compression = checkpoint["vision_config"].get("img_token_compression_config")
    if top_compression and top_compression != vision_compression:
        raise ValueError(
            "MiniMax-M3 Pro VL compression settings disagree with vision_config"
        )
    config.mm_model_config.is_multimodal = True
    image_token = int(checkpoint.get("image_token_index", 200025))
    video_token = int(checkpoint.get("video_token_index", 200026))
    config.mm_model_config.mm_sep_tokens = [[image_token], [video_token]]
    config.mm_model_config.mm_position_ids_style = 0
    mm = config.mm_related_params.config
    mm["ckpt_path"] = ckpt_path
    mm["vision_config"] = checkpoint["vision_config"]
    mm["image_token_index"] = image_token
    mm["video_token_index"] = video_token
    mm["projector_hidden_size"] = checkpoint.get("projector_hidden_size")
    mm["multimodal_projector_bias"] = checkpoint.get("multimodal_projector_bias", True)
    mm["img_token_compression_config"] = vision_compression or {}
    mm["projector_hidden_act"] = checkpoint.get("projector_hidden_act", "gelu")
    mm["vision_feature_layer"] = checkpoint.get("vision_feature_layer", -1)
    mm["vision_feature_select_strategy"] = checkpoint.get(
        "vision_feature_select_strategy", "full"
    )
    config.mm_related_params.special_tokens["default_mm_token"] = "]<]image[>["


class MiniMaxM3ProVL(MiniMaxM3Pro):
    def support_pp(self) -> bool:
        return False

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        with open(os.path.join(ckpt_path, "config.json")) as reader:
            checkpoint = json.load(reader)
        configure_m3pro_vl(config, checkpoint, ckpt_path)
        config.model_type = "minimax_m3pro_vl"
        return config


register_model("minimax_m3pro_vl", MiniMaxM3ProVL)
