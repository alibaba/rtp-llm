"""Instance-owned DeepSeek V4 PPU settings, populated by server arguments."""

from dataclasses import dataclass, fields
from typing import Optional


@dataclass
class Dsv4PpuConfig:
    # None preserves role-specific defaults and explicit/unset chunk semantics.
    dsv4_ppu_decode_attn_profile: Optional[str] = None
    dsv4_ppu_decode_moe_backend: Optional[str] = None
    dsv4_chunk_tokens: Optional[str] = None

    def execution_options(self):
        return {
            field.name.upper(): value
            for field in fields(self)
            if (value := getattr(self, field.name)) is not None
        }
