from .attn_weight import AttnAtomicWeight, AttnConfig, MlaAttnAtomicWeight, MlaConfig
from .compressed_w4a8_int4_per_channel_weight import (
    LoadCompressedW4A8Int4PerGroupQuantWeight,
)
from .compressed_w8a8_int8_per_channel_weight import CompressedW8A8Int8PerChannelWeight
from .dynamic_fp8_quant_weight import LoadQuantDynamicPerTensorFp8Weight
from .ernie55_nvfp4_quant_weight import (
    Ernie55MixedFp8Weight,
    Ernie55Nvfp4MoeWeight,
)
from .ffn_weight import (
    FfnAtomicWeight,
    FfnConfig,
    FfnWeight,
    MoeAtomicWeight,
    MoeConfig,
)
from .group_wise_quant_weight import GroupWiseWeight
from .load_quant_w8a8_int8_weight import LoadQuantW8A8Int8PerChannelWeight
from .mixed_fp4_quant_weight import MixedFp4Weight
from .omni_quant_weight import OmniQuantWeightInfo
from .online_modelopt_fp4_quant_weight import (
    OnlineMegaMoeFp4FromFp8Weight,
    OnlineMegaMoeFp4Weight,
    OnlineModelOptFp4HybridFp8AttnWeight,
    OnlineModelOptFp4MoeWeight,
)
from .per_block_fp8_quant_weight import PerBlockFp8Weight
from .per_channel_fp8_quant_weight import PerChannelFp8Weight
from .per_group_fp4_quant_weight import PerGroupFp4Weight
from .per_tensor_int8_quant_weight import PerTensorInt8QuantWeight
from .smooth_quant_weight import SmoothQuantWeightInfo
from .static_fp8_quant_weight import Fp8PerTensorCompressedWeight
from .w4a8_int4_per_channel_quant_weight import LoadW4a8Int4PerChannelQuantWeight
from .weight_only_quant_weight import WeightOnlyPerColWeight

# Back-compat aliases for the previously-split modules
OnlineMegaMoEFp4Weight = OnlineMegaMoeFp4Weight
OnlineMegaMoEFp8ToFp4Weight = OnlineMegaMoeFp4FromFp8Weight
