"""Hy4-flash (hy_v4_flash) python module package.

Oracle-grade eager modules for the text backbone: iHC streams, gated MLA
(dual indexed/sliding shapes), compressed Lightning indexer, ℓ-MoE latent
experts, Engram memory. Production kernels (paged KV pools, fused MoE,
fused mHC) land per the adaptation plan's M2+ milestones.
"""

from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla, OracleKVCache
from rtp_llm.models_py.modules.hy4flash.block import Hy4DecoderBlock, Hy4DenseMlp
from rtp_llm.models_py.modules.hy4flash.engram import Hy4EngramLayer
from rtp_llm.models_py.modules.hy4flash.hc import Hy4HyperConnection, Hy4HyperHead
from rtp_llm.models_py.modules.hy4flash.indexer import (
    Hy4CompressedIndexer,
    Hy4TokenIndexer,
)
from rtp_llm.models_py.modules.hy4flash.moe import Hy4LatentMoe
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.models_py.modules.hy4flash.transformer import Hy4Transformer

__all__ = [
    "Hy4Args",
    "Hy4GatedMla",
    "OracleKVCache",
    "Hy4DecoderBlock",
    "Hy4DenseMlp",
    "Hy4EngramLayer",
    "Hy4HyperConnection",
    "Hy4HyperHead",
    "Hy4CompressedIndexer",
    "Hy4TokenIndexer",
    "Hy4LatentMoe",
    "Hy4Rope",
    "Hy4Transformer",
]
