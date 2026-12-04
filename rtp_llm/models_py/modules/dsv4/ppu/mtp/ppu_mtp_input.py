"""Decode-only MTP entrance; keep both GEMMs and their BF16 add unchanged."""

from rtp_llm.models_py.kernels.ppu.mtp.ppu_mtp_input import (
    mtp_input_quant,
    supports_mtp_input,
)
from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import PpuFp8Linear


class PpuMtpInputFusion:
    def __init__(self, enorm, hnorm, e_proj, h_proj):
        self.enorm, self.hnorm, self.e_proj, self.h_proj = enorm, hnorm, e_proj, h_proj

    def __call__(self, embedding, hidden, positions):
        for layer in (self.e_proj, self.h_proj):
            if not (
                type(layer) is PpuFp8Linear
                and layer.quantization == "v2_column"
                and layer.k == layer.n == 4096
                and layer.weight.device == hidden.device
            ):
                return None
        en, hn = self.enorm, self.hnorm
        args = (
            embedding,
            hidden,
            positions,
            en.weight.data,
            hn.weight.data,
            en.variance_epsilon,
            hn.variance_epsilon,
        )
        if not supports_mtp_input(*args):
            return None
        ep, hp = mtp_input_quant(*args)
        return self.h_proj.forward_quantized(*hp).view_as(
            hidden
        ) + self.e_proj.forward_quantized(*ep).unsqueeze(1)
