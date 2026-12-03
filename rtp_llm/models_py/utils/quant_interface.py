class QuantizedProjector:
    K: int = 0
    scale_ue8m0: bool = False
    supports_quantized_forward: bool = False

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return False

    def supports_forward_quantized_fp32(self, m: int, k: int) -> bool:
        return False
