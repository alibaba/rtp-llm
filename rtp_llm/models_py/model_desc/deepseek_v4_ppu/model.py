"""PPU-owned runtime buffer sizes and operator binding."""

import torch

from rtp_llm.models_py.model_desc.deepseek_v4_ppu.base_model import (
    DeepSeekV4Model,
    Dsv4MtpHiddenBufferSpec,
    Dsv4SharedRuntimeBufferStore,
)
from rtp_llm.models_py.modules.dsv4.ppu.manifest import build_provider
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    resolve_moe_max_tokens_per_rank,
)


def tp_local_prefill_q_dim(n_heads: int, head_dim: int, tp_size: int) -> int:
    """Return the per-rank dense-Q width for a head-sharded attention layer."""
    nh, hd, tp = int(n_heads), int(head_dim), int(tp_size)
    assert tp > 0 and nh % tp == 0, f"n_heads={nh} not divisible by tp_size={tp}"
    return (nh // tp) * hd


class PpuDeepSeekV4Model(DeepSeekV4Model):
    def __init__(
        self,
        model_config,
        parallelism_config,
        weights,
        moe_config,
        max_generate_batch_size,
        **kwargs,
    ):
        pp = kwargs.pop("platform_provider", None) or build_provider(
            model_config, parallelism_config, moe_config, max_generate_batch_size
        )
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            moe_config,
            max_generate_batch_size,
            platform_provider=pp,
            **kwargs,
        )
        try:
            chunk_size = model_config._ppu_prefill_chunk_size
        except AttributeError:
            chunk_size = 0
        self._prefill_scheduler_chunked = (chunk_size or 0) > 0
        cap = model_config.moe_prefill_max_tokens_per_rank
        msl = int(model_config.max_seq_len or 0)
        self._prefill_scheduler_token_capacity = int(
            cap if cap is not None else (msl or 4096)
        )

    def _resolve_shared_token_capacity(self) -> int:
        if not self._is_decode_role:
            return super()._resolve_shared_token_capacity()
        va = self._v4_args
        return resolve_moe_max_tokens_per_rank(
            max_seq_len=int(va.max_seq_len),
            cp_size=1,
            is_decode_role=True,
            current_max_tokens_per_rank=int(va.max_tokens_per_rank),
            max_generate_batch_size=int(self._max_generate_batch_size),
            is_speculative=self._is_speculative,
            gen_num_per_cycle=self._gen_num_per_cycle,
            chunking_enabled=False,
        )

    def _resolve_mtp_hidden_token_capacity(self) -> int:
        mult = max(self._gen_num_per_cycle + 1, 1) if self._is_speculative else 1
        return max(
            self._resolve_prefill_q_token_capacity(),
            self._max_generate_batch_size * mult,
        )

    def _resolve_prefill_q_token_capacity(self) -> int:
        if self._is_decode_role:
            return self._resolve_shared_token_capacity()
        va, budget = self._v4_args, self._prefill_scheduler_token_capacity
        if not self._prefill_scheduler_chunked:
            budget = max(budget, int(va.max_seq_len))
        padded = resolve_moe_max_tokens_per_rank(
            max_seq_len=int(va.max_seq_len),
            current_max_tokens_per_rank=budget,
            cp_size=self._prefill_cp_size,
            max_generate_batch_size=self._max_generate_batch_size,
            max_context_batch_size=self._max_context_batch_size,
            chunking_enabled=False,
        )
        return min(int(self._resolve_shared_token_capacity()), padded)

    def _resolve_prefill_q_dim(self) -> int:
        va = self._v4_args
        return tp_local_prefill_q_dim(va.n_heads, va.head_dim, va.tp_size)

    def _bind_runtime_buffers(self, device: torch.device) -> None:
        assert self.v4 is not None
        va, mtp_h, mtp_l = self._v4_args, None, None
        mtp_en = self._is_speculative
        if mtp_en:
            cids = self._capture_aux_hidden_layer_ids
            hc_dim = (len(cids) if cids else int(va.hc_mult)) * int(va.dim)
            cap = self._resolve_mtp_hidden_token_capacity()
            mtp_h = Dsv4MtpHiddenBufferSpec(token_capacity=cap, hc_dim=hc_dim)
            mtp_l = self._resolve_mtp_last_hidden_token_capacity()
        cp, qr = int(self._prefill_cp_size), int(
            self._resolve_prefill_q_token_capacity()
        )
        fr, mw, iw = (
            (qr * cp, *self._resolve_prefill_ws_gather_widths())
            if cp > 1
            else (0, 0, 0)
        )
        self.v4._bind_prefill_workspace_dims(
            qr, self._resolve_prefill_q_dim(), fr, mw, iw
        )
        if self._shared_runtime_buffers is None:
            self._shared_runtime_buffers = Dsv4SharedRuntimeBufferStore(
                device=device,
                dtype=torch.bfloat16,
                mtp_hidden_enabled=mtp_en,
                mtp_hidden=mtp_h,
            )
        self._shared_runtime_buffers.bind(self.v4)
        if mtp_l is not None:
            self.v4._allocate_mtp_last_hidden_buffer(device, mtp_l)
