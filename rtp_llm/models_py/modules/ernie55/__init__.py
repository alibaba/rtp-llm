"""ERNIE-5.5 Python modules (models_py/modules/ernie55).

Provides the full ERNIE-5.5 model math (H/D attention, mHC, split-feature
latent MoE, SiTU-GLU, multimax) in both eager reference PyTorch and fused
CUDA kernel paths, fed from framework ``ModelWeights``.
"""

from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.block import Ernie55Block
from rtp_llm.models_py.modules.ernie55.hc import ErnieHcHead, ErnieHyperConnection
from rtp_llm.models_py.modules.ernie55.moe import (
    ErnieLatentMoe,
    ErnieSplitFeatureRouter,
)
from rtp_llm.models_py.modules.ernie55.transformer import (
    Ernie55MtpTransformer,
    Ernie55Transformer,
)

__all__ = [
    "Ernie55Args",
    "Ernie55Block",
    "Ernie55Transformer",
    "Ernie55MtpTransformer",
    "ErnieHyperConnection",
    "ErnieHcHead",
    "ErnieLatentMoe",
    "ErnieSplitFeatureRouter",
]
