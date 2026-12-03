import torch


class PrefillWorkspace:
    """Scratch shared by sequential GDN and MoE kernels in one Qwen4 forward."""

    # Keep the local MoE scratch within the long-prefill GDN state budget.
    moe_tile_rows = 12288

    @staticmethod
    def supports_rows(rows: int) -> bool:
        return 32768 < rows <= 65536

    def __init__(self, device: torch.device, rows: int):
        self.stream = torch.cuda.current_stream(device)
        self.rows = rows
        self.buffer = None

    def matches(self, device: torch.device, rows: int) -> bool:
        return (
            rows == self.rows
            and device == self.stream.device
            and torch.cuda.current_stream(device) == self.stream
            and not torch.cuda.is_current_stream_capturing()
        )

    def bytes(self, size: int) -> torch.Tensor:
        if self.buffer is None or self.buffer.numel() < size:
            self.buffer = None
            self.buffer = torch.empty(
                size, dtype=torch.uint8, device=self.stream.device
            )
        return self.buffer[:size]
