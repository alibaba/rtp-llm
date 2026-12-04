"""ERNIE-5.5 FP8 DeepGEMM linears, UE8M0 scale repacking, horizontal merge, and grouped einsum."""

from rtp_llm.models_py.modules.ernie55.fp8_linear.deepgemm_linear import (
    ErnieFp8Linear,
    ErnieGroupedFp8Einsum,
    ErnieMergedFp8Linear,
    prepare_ernie_grouped_fp8_weight,
    repack_ernie_fp8_scale_to_int32,
)

__all__ = [
    "ErnieFp8Linear",
    "ErnieGroupedFp8Einsum",
    "ErnieMergedFp8Linear",
    "prepare_ernie_grouped_fp8_weight",
    "repack_ernie_fp8_scale_to_int32",
]
