"""ERNIE-5.5 H-layer fused paged and standalone attention module."""

from __future__ import annotations

import weakref
from typing import Any, Dict, Optional, Tuple

import torch

from rtp_llm.models_py.modules.ernie55.args import is_sm103_device as _is_sm103
from rtp_llm.models_py.modules.ernie55.args import rope_table_len as _rope_table_len
from rtp_llm.models_py.modules.ernie55.fp8_linear.deepgemm_linear import (
    ErnieFp8Linear,
    ErnieGroupedFp8Einsum,
    ErnieMergedFp8Linear,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    fused_rmsnorm_fp8_quant_1x128,
)
from rtp_llm.models_py.modules.ernie55.paged_pools import (
    HCA_KV_TAG,
    HCA_STATE_TAG,
    SWA_KV_TAG,
    fused_typed_pool_2d,
    pool_geometry_for_tag,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn import (
    build_h_window_block_indices,
    ernie_h_sparse_attn,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.h_kv_kernels import (
    _ernie_h_attn_comp_pool_chunk_kernel,
    _ernie_h_attn_comp_pool_write_kernel,
    _ernie_h_attn_ring_persist_compact_kernel,
    _ernie_h_attn_ring_persist_kernel,
    _ernie_h_attn_standalone_comp_pool_kernel,
    _ernie_h_cp_post_trail_write_kernel,
    _ernie_h_cp_post_unpack_pool_kernel,
    _ernie_h_cp_pre_compress_kernel,
    _ernie_h_cp_pre_trail_kernel,
    _ernie_h_kv_gather,
    _ernie_h_kv_state_write,
    _quantize_weight_block_fp8_128x128,
    ernie_h_q_norm_rope,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.step_meta import (
    ErnieAttnStepMeta,
    _build_sm103_n_chunks,
    _forward_sm103_n_chunked,
    _get_cp_async_workspace,
    _get_or_build_rope_freqs_ri,
    _linear_scale_ue8m0,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.vha_gate_triton import (
    build_vha_matrix,
    ernie_sigmoid_gate_mul_fp8_quant,
    ernie_vha_inv_rope_fp8_quant,
    is_vha_identity,
)

try:
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_h_comp_pool_chunk as _CPP_H_COMP_POOL_CHUNK,
    )
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_h_comp_pool_write as _CPP_H_COMP_POOL_WRITE,
    )

    from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops  # noqa: F401
except Exception:
    _CPP_H_COMP_POOL_CHUNK = None
    _CPP_H_COMP_POOL_WRITE = None
from rtp_llm.models_py.utils.arch import is_sm12x
from rtp_llm.utils.model_weight import W


class ErnieFusedHAttention(torch.nn.Module):
    """Fused ERNIE-5.5 H-layer attention (compress ratio 128)."""

    def __init__(
        self,
        args,
        layer_weights: Dict[str, torch.Tensor],
        *,
        consume_weights: bool = False,
    ):
        super().__init__()
        self.args = args
        self.heads = int(args.h_heads)
        self.head_dim = int(args.h_head_dim)
        self.rope_dim = int(args.h_rope_head_dim)
        self.nope_dim = self.head_dim - self.rope_dim
        self.o_groups = int(args.o_groups)
        self.o_lora_rank = int(args.o_lora_rank)
        self.window = int(args.window_size)
        self.block = 128
        self.norm_eps = float(args.norm_eps)

        try:
            is_mutable_weights = callable(layer_weights.pop)
        except AttributeError:
            is_mutable_weights = False
        can_pop = bool(consume_weights and is_mutable_weights)

        def _pop(*keys: str) -> None:
            if can_pop:
                for key in keys:
                    layer_weights.pop(key, None)

        device = layer_weights[W.ernie_attn_q_down_w].device

        self.has_compressor: bool = bool(args.has_compressor)
        self.use_plain_rope: bool = bool(args.use_plain_rope)
        if not self.has_compressor:
            self.kv_proj_only: Optional[ErnieFp8Linear] = ErnieFp8Linear(
                layer_weights[W.ernie_attn_kv_w],
                (
                    layer_weights[W.ernie_attn_kv_s]
                    if W.ernie_attn_kv_s in layer_weights
                    else None
                ),
            )
            self._kv_proj_only_scale_dtype: Optional[torch.dtype] = (
                (
                    torch.int32
                    if _linear_scale_ue8m0(self.kv_proj_only)
                    else torch.float32
                )
                if self.kv_proj_only.is_deepgemm
                else None
            )
        else:
            self.kv_proj_only = None
            self._kv_proj_only_scale_dtype = None

        q_down_w = layer_weights[W.ernie_attn_q_down_w]
        q_down_s = (
            layer_weights[W.ernie_attn_q_down_s]
            if W.ernie_attn_q_down_s in layer_weights
            else None
        )
        kv_w = layer_weights[W.ernie_attn_kv_w]
        kv_s = (
            layer_weights[W.ernie_attn_kv_s]
            if W.ernie_attn_kv_s in layer_weights
            else None
        )

        self.q_down_kv_comp: Optional[ErnieMergedFp8Linear] = None
        self.q_down_kv: Optional[ErnieMergedFp8Linear] = ErnieMergedFp8Linear(
            [
                (q_down_w, q_down_s),
                (kv_w, kv_s),
            ]
        )

        if self.has_compressor:
            comp_wkv = layer_weights[W.ernie_compressor_wkv].to(
                device=device, dtype=torch.bfloat16
            )
            comp_wgate = layer_weights[W.ernie_compressor_wgate].to(
                device=device, dtype=torch.bfloat16
            )
            comp_cat = torch.cat([comp_wkv, comp_wgate], dim=0).contiguous()
            comp_n, comp_k = int(comp_cat.shape[0]), int(comp_cat.shape[1])
            if (
                self.q_down_kv.is_deepgemm
                and comp_k >= 128
                and comp_k % 128 == 0
                and comp_n >= 128
                and comp_n % 128 == 0
            ):
                comp_fp8, comp_s = _quantize_weight_block_fp8_128x128(
                    comp_cat, ue8m0=_linear_scale_ue8m0(self.q_down_kv)
                )
                self.q_down_kv_comp = ErnieMergedFp8Linear(
                    [
                        (q_down_w, q_down_s),
                        (kv_w, kv_s),
                        (comp_fp8, comp_s),
                    ]
                )
                self.q_down_kv = None
                self.comp_proj: Optional[ErnieFp8Linear] = None
                self._comp_proj_scale_dtype: Optional[torch.dtype] = None
                self.comp_wkv_wgate_t = None
                del comp_fp8, comp_s
            else:
                self.comp_proj = None
                self._comp_proj_scale_dtype = None
                self.register_buffer(
                    "comp_wkv_wgate_t",
                    comp_cat.t().contiguous(),
                    persistent=False,
                )
            del comp_wkv, comp_wgate, comp_cat
            _pop(W.ernie_compressor_wkv, W.ernie_compressor_wgate)
        else:
            self.comp_proj = None
            self._comp_proj_scale_dtype = None
            self.comp_wkv_wgate_t = None
        del q_down_w, q_down_s, kv_w, kv_s
        _pop(
            W.ernie_attn_q_down_w,
            W.ernie_attn_q_down_s,
            W.ernie_attn_kv_w,
            W.ernie_attn_kv_s,
        )

        self.register_buffer(
            "q_norm_w",
            layer_weights[W.ernie_attn_q_norm]
            .to(device=device, dtype=torch.bfloat16)
            .contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "kv_norm_w",
            layer_weights[W.ernie_attn_kv_norm]
            .to(device=device, dtype=torch.bfloat16)
            .contiguous(),
            persistent=False,
        )
        if self.has_compressor:
            self.register_buffer(
                "comp_norm_w",
                layer_weights[W.ernie_compressor_norm]
                .to(device=device, dtype=torch.bfloat16)
                .contiguous(),
                persistent=False,
            )
            self.register_buffer(
                "comp_ape_f32",
                layer_weights[W.ernie_compressor_ape]
                .to(device=device, dtype=torch.float32)
                .contiguous(),
                persistent=False,
            )
        else:
            self.comp_norm_w = None
            self.comp_ape_f32 = None
        self.register_buffer(
            "attn_sink_f32",
            layer_weights[W.ernie_attn_sink]
            .to(device=device, dtype=torch.float32)
            .contiguous(),
            persistent=False,
        )
        _pop(
            W.ernie_attn_q_norm,
            W.ernie_attn_kv_norm,
            W.ernie_compressor_norm,
            W.ernie_compressor_ape,
            W.ernie_attn_sink,
        )

        q_up_w = layer_weights[W.ernie_attn_q_up_w]
        q_up_s = (
            layer_weights[W.ernie_attn_q_up_s]
            if W.ernie_attn_q_up_s in layer_weights
            else None
        )
        h_gate_w = layer_weights[W.ernie_attn_gate_w]
        h_gate_s = (
            layer_weights[W.ernie_attn_gate_s]
            if W.ernie_attn_gate_s in layer_weights
            else None
        )
        self.q_up_gate = ErnieMergedFp8Linear([(q_up_w, q_up_s), (h_gate_w, h_gate_s)])
        _pop(
            W.ernie_attn_q_up_w,
            W.ernie_attn_q_up_s,
            W.ernie_attn_gate_w,
            W.ernie_attn_gate_s,
        )

        u_w = layer_weights[W.ernie_vha_u].to(device=device)
        v_w = layer_weights[W.ernie_vha_v].to(device=device)
        self.vha_is_identity = is_vha_identity(v_w)
        vha_mix = (
            None
            if self.vha_is_identity
            else build_vha_matrix(u_w.float(), v_w.float(), dtype=torch.bfloat16)
        )
        self.register_buffer("vha_mix", vha_mix, persistent=False)
        del u_w, v_w
        _pop(W.ernie_vha_u, W.ernie_vha_v)

        self.o_group = ErnieGroupedFp8Einsum(
            layer_weights[W.ernie_attn_ogroup_w],
            (
                layer_weights[W.ernie_attn_ogroup_s]
                if W.ernie_attn_ogroup_s in layer_weights
                else None
            ),
            num_groups=self.o_groups,
        )
        _pop(W.ernie_attn_ogroup_w, W.ernie_attn_ogroup_s)

        self.o_proj = ErnieFp8Linear(
            layer_weights[W.ernie_attn_o_w],
            (
                layer_weights[W.ernie_attn_o_s]
                if W.ernie_attn_o_s in layer_weights
                else None
            ),
        )
        _pop(W.ernie_attn_o_w, W.ernie_attn_o_s)

        init_rope_len = _rope_table_len(max(int(args.max_seq_len) + 256, 8192))
        if self.use_plain_rope:
            rope_orig_len = 0
            rope_theta = float(args.rope_theta)
            rope_factor = 1.0
            rope_beta_fast = 1
            rope_beta_slow = 32
        else:
            rope_orig_len = int(args.original_seq_len)
            rope_theta = float(args.compress_rope_theta)
            rope_factor = float(args.rope_factor)
            rope_beta_fast = int(args.beta_fast)
            rope_beta_slow = int(args.beta_slow)
        self.register_buffer(
            "freqs_ri",
            _get_or_build_rope_freqs_ri(
                self.rope_dim,
                init_rope_len,
                rope_orig_len,
                rope_theta,
                rope_factor,
                rope_beta_fast,
                rope_beta_slow,
                device=device,
            ),
            persistent=False,
        )
        self._freqs_len: int = int(self.freqs_ri.shape[0])
        self._q_down_kv_comp_scale_dtype: Optional[torch.dtype] = (
            (torch.int32 if _linear_scale_ue8m0(self.q_down_kv_comp) else torch.float32)
            if (self.q_down_kv_comp is not None and self.q_down_kv_comp.is_deepgemm)
            else None
        )
        self._q_down_kv_scale_dtype: Optional[torch.dtype] = (
            (torch.int32 if _linear_scale_ue8m0(self.q_down_kv) else torch.float32)
            if (self.q_down_kv is not None and self.q_down_kv.is_deepgemm)
            else None
        )
        self._q_up_gate_ue8m0: bool = _linear_scale_ue8m0(self.q_up_gate)
        self._q_up_gate_sm103_chunks = (
            _build_sm103_n_chunks(
                [
                    (int(q_up_w.shape[0]), q_up_s),
                    (int(h_gate_w.shape[0]), h_gate_s),
                ],
                int(q_up_w.shape[1]),
            )
            if (
                _is_sm103(device)
                and self.q_up_gate.is_deepgemm
                and self._q_up_gate_ue8m0
            )
            else None
        )
        del q_up_w, q_up_s, h_gate_w, h_gate_s
        self._o_group_is_sm120: bool = bool(self.o_group.is_sm120_grouped_gemm)
        self._o_group_ue8m0: bool = _linear_scale_ue8m0(self.o_group)
        self._o_proj_ue8m0: bool = _linear_scale_ue8m0(self.o_proj)
        self._paged_pool_cache: Optional[Any] = None

    def _maybe_grow_rope(self, max_pos_hint: int) -> None:
        if (
            max_pos_hint > self._freqs_len
            and not torch.cuda.is_current_stream_capturing()
        ):
            if self.use_plain_rope:
                rope_orig_len = 0
                rope_theta = float(self.args.rope_theta)
                rope_factor = 1.0
                rope_beta_fast = 1
                rope_beta_slow = 32
            else:
                rope_orig_len = int(self.args.original_seq_len)
                rope_theta = float(self.args.compress_rope_theta)
                rope_factor = float(self.args.rope_factor)
                rope_beta_fast = int(self.args.beta_fast)
                rope_beta_slow = int(self.args.beta_slow)
            self.freqs_ri = _get_or_build_rope_freqs_ri(
                self.rope_dim,
                max_pos_hint,
                rope_orig_len,
                rope_theta,
                rope_factor,
                rope_beta_fast,
                rope_beta_slow,
                device=self.freqs_ri.device,
            )
            self._freqs_len = int(self.freqs_ri.shape[0])

    def _get_paged_pools(self, kv_cache: Any, layer_id: int) -> Tuple[
        Tuple[torch.Tensor, int, int, int, int],
        Optional[Tuple[torch.Tensor, int, int, int, int]],
        Optional[Tuple[torch.Tensor, int, int, int, int]],
    ]:
        lid = int(layer_id)
        swa_base = kv_cache.get_layer_cache(lid, SWA_KV_TAG).kv_cache_base
        st_base = (
            kv_cache.get_layer_cache(lid, HCA_STATE_TAG).kv_cache_base
            if self.has_compressor
            else None
        )
        hca_base = (
            kv_cache.get_layer_cache(lid, HCA_KV_TAG).kv_cache_base
            if self.has_compressor
            else None
        )
        pc = self._paged_pool_cache
        if (
            pc is not None
            and pc[0]() is kv_cache
            and pc[1] == lid
            and pc[2]() is swa_base
            and (
                (pc[3] is None and st_base is None)
                or (pc[3] is not None and pc[3]() is st_base)
            )
            and (
                (pc[4] is None and hca_base is None)
                or (pc[4] is not None and pc[4]() is hca_base)
            )
        ):
            return pc[5], pc[6], pc[7]
        _, swa_eb = pool_geometry_for_tag(kv_cache, SWA_KV_TAG)
        swa_entry_bytes = (
            int(swa_base.shape[1]) * int(swa_base.element_size())
        ) // max(1, int(swa_eb))
        pool_dtype, entry_elems = (
            (torch.uint8, 288) if swa_entry_bytes == 288 else (torch.bfloat16, 512)
        )
        swa_views = fused_typed_pool_2d(
            kv_cache, lid, SWA_KV_TAG, pool_dtype, entry_elems
        )
        hca_views = (
            fused_typed_pool_2d(kv_cache, lid, HCA_KV_TAG, pool_dtype, entry_elems)
            if self.has_compressor
            else None
        )
        st_views = (
            fused_typed_pool_2d(kv_cache, lid, HCA_STATE_TAG, torch.float32, 1024)
            if self.has_compressor
            else None
        )
        try:
            kv_wr = weakref.ref(kv_cache)
        except TypeError:
            kv_wr = None
        if kv_wr is not None:
            self._paged_pool_cache = (
                kv_wr,
                lid,
                weakref.ref(swa_base),
                weakref.ref(st_base) if st_base is not None else None,
                weakref.ref(hca_base) if hca_base is not None else None,
                swa_views,
                st_views,
                hca_views,
            )
        return swa_views, st_views, hca_views

    def _project_q_down_kv_comp(
        self,
        x_2d: torch.Tensor,
        *,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if self.q_down_kv_comp is not None:
            if (
                x_prequant is not None
                and self._q_down_kv_comp_scale_dtype is not None
                and x_prequant[1].dtype == self._q_down_kv_comp_scale_dtype
            ):
                q_down_raw, kv_raw, comp_raw = self.q_down_kv_comp.forward_quantized(
                    x_prequant[0], x_prequant[1]
                )
            else:
                q_down_raw, kv_raw, comp_raw = self.q_down_kv_comp(x_2d)
            return q_down_raw, kv_raw, comp_raw

        assert self.q_down_kv is not None
        if (
            x_prequant is not None
            and self._q_down_kv_scale_dtype is not None
            and x_prequant[1].dtype == self._q_down_kv_scale_dtype
        ):
            q_down_raw, kv_raw = self.q_down_kv.forward_quantized(
                x_prequant[0], x_prequant[1]
            )
        else:
            q_down_raw, kv_raw = self.q_down_kv(x_2d)
        if not self.has_compressor:
            comp_raw = None
        elif self.comp_proj is not None:
            if (
                x_prequant is not None
                and self._comp_proj_scale_dtype is not None
                and x_prequant[1].dtype == self._comp_proj_scale_dtype
            ):
                comp_raw = self.comp_proj.forward_quantized(
                    x_prequant[0], x_prequant[1]
                )
            else:
                comp_raw = self.comp_proj(x_2d)
        else:
            comp_raw = torch.matmul(x_2d, self.comp_wkv_wgate_t)
        return q_down_raw, kv_raw, comp_raw

    def _project_q_up_norm_rope_gate(
        self,
        q_down_raw: torch.Tensor,
        T: int,
        pos_i32: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c_q_fp8, c_q_s = fused_rmsnorm_fp8_quant_1x128(
            q_down_raw,
            self.q_norm_w,
            norm_eps=self.norm_eps,
            scale_ue8m0=self._q_up_gate_ue8m0,
        )
        if T >= 4096 and self._q_up_gate_sm103_chunks is not None:
            q_raw, gate_raw = _forward_sm103_n_chunked(
                c_q_fp8,
                c_q_s,
                self.q_up_gate.weight,
                self._q_up_gate_sm103_chunks,
                T,
                device,
            )
        else:
            q_raw, gate_raw = self.q_up_gate.forward_quantized(c_q_fp8, c_q_s)
        del c_q_fp8, c_q_s
        q_rot = ernie_h_q_norm_rope(q_raw, pos_i32, self.freqs_ri, self.norm_eps)
        del q_raw
        return q_rot, gate_raw

    def _project_q_and_gate(
        self,
        x_2d: torch.Tensor,
        pos_i32: torch.Tensor,
        *,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        T = int(x_2d.shape[0])
        q_down_raw, kv_raw, comp_raw = self._project_q_down_kv_comp(
            x_2d, x_prequant=x_prequant
        )
        q_rot, gate_raw = self._project_q_up_norm_rope_gate(
            q_down_raw, T, pos_i32, x_2d.device
        )
        del q_down_raw
        return q_rot, gate_raw, kv_raw, comp_raw

    def _finish_output(
        self,
        attn_out: torch.Tensor,
        pos_i32: torch.Tensor,
        gate_raw: torch.Tensor,
        *,
        sm120_out_gmk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        sm120_z_gmr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        T = int(attn_out.shape[0])
        if self._o_group_is_sm120:
            m_buf = max(64, ((T + 63) // 64) * 64)
            if sm120_out_gmk is not None and int(sm120_out_gmk[0].shape[1]) == m_buf:
                out_gmk: Optional[Tuple[torch.Tensor, torch.Tensor]] = sm120_out_gmk
            elif T <= 256:
                out_gmk = self.o_group._get_sm120_gmk_workspace(attn_out.device, m_buf)
            else:
                out_gmk = None

            x_fp8_gmk, x_scale_gmk = ernie_vha_inv_rope_fp8_quant(
                attn_out,
                nope_dim=self.nope_dim,
                pos_i32=pos_i32,
                freqs_table_ri=self.freqs_ri,
                n_groups=self.o_groups,
                vha_mix=self.vha_mix,
                is_identity=self.vha_is_identity,
                scale_ue8m0=True,
                group_major_m_buf=m_buf,
                out_gmk=out_gmk,
            )
            if sm120_z_gmr is not None and int(sm120_z_gmr.shape[1]) == m_buf:
                z_gmr = self.o_group.forward_quantized_sm120_gmr(
                    x_fp8_gmk, x_scale_gmk, T, out_gmr=sm120_z_gmr
                )
            else:
                z_gmr = self.o_group.forward_quantized_sm120_gmr(
                    x_fp8_gmk, x_scale_gmk, T
                )
            y_fp8, y_scale = ernie_sigmoid_gate_mul_fp8_quant(
                z_gmr,
                gate_raw,
                scale_ue8m0=self._o_proj_ue8m0,
                z_is_gmr=True,
            )
            return self.o_proj.forward_quantized(y_fp8, y_scale)

        vha_fp8, vha_scale = ernie_vha_inv_rope_fp8_quant(
            attn_out,
            nope_dim=self.nope_dim,
            pos_i32=pos_i32,
            freqs_table_ri=self.freqs_ri,
            n_groups=self.o_groups,
            vha_mix=self.vha_mix,
            is_identity=self.vha_is_identity,
            scale_ue8m0=self._o_group_ue8m0,
        )
        z = torch.empty(
            (T, self.o_groups * self.o_lora_rank),
            dtype=torch.bfloat16,
            device=attn_out.device,
        )
        self.o_group.forward_quantized(
            vha_fp8, vha_scale, out=z.view(T, self.o_groups, self.o_lora_rank)
        )
        y_fp8, y_scale = ernie_sigmoid_gate_mul_fp8_quant(
            z,
            gate_raw,
            scale_ue8m0=self._o_proj_ue8m0,
        )
        return self.o_proj.forward_quantized(y_fp8, y_scale)

    def forward_paged(
        self,
        x: torch.Tensor,
        layer_id: int,
        kv_cache: Any,
        meta: ErnieAttnStepMeta,
        *,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Paged forward (prefill, decode, target verify, and CUDA graph)."""
        T = int(x.shape[0])
        if T == 0:
            return torch.empty_like(x)
        x_2d = x.reshape(T, -1)
        self._maybe_grow_rope(meta.max_pos_hint)

        kv_views, st_views, hca_views = self._get_paged_pools(kv_cache, layer_id)
        swa_2d, swa_stride_bf16, _, swa_tpb, swa_eb = kv_views
        swa_bt = meta.block_tables[SWA_KV_TAG]
        if self.has_compressor:
            assert st_views is not None and hca_views is not None
            st_2d, st_stride_f32, _, st_tpb, st_eb = st_views
            hca_2d, hca_stride_bf16, _, hca_tpb, hca_eb = hca_views
            st_bt = meta.block_tables[HCA_STATE_TAG]
            hca_bt = meta.block_tables[HCA_KV_TAG]
        else:
            st_2d, st_stride_f32, st_tpb, st_eb = swa_2d, 0, 1, 1
            hca_2d, hca_stride_bf16, hca_tpb, hca_eb = swa_2d, 0, 1, 1
            st_bt, hca_bt = swa_bt, swa_bt

        h_swa_nvfp4 = swa_2d.dtype == torch.uint8
        h_hca_nvfp4 = hca_2d.dtype == torch.uint8

        # Direct ring write eliminates state_new allocation + ring_persist
        # kernel across all H-layers for q_len == 1 AND collision-free
        # small verify steps (1 < q_len <= 4 where 126 + q_len < swa_eb, and
        # for compressor layers < st_eb with st_tpb multiple of 128).
        comp_direct_ok = (not self.has_compressor) or (
            (126 + meta.q_len_per_req) < st_eb and st_tpb >= 128 and (st_tpb % 128) == 0
        )
        is_direct_ring_decode = (
            (not meta.is_prefill)
            and (not meta.is_draft_prefill)
            and (
                meta.q_len_per_req == 1
                or (
                    1 < meta.q_len_per_req <= 4
                    and (126 + meta.q_len_per_req) < swa_eb
                    and comp_direct_ok
                )
            )
        )

        cp_pack_compressed = False
        packed_full_comp: Optional[torch.Tensor] = None
        if is_direct_ring_decode:
            q_rot, gate_raw, kv_raw, comp_raw = self._project_q_and_gate(
                x_2d, meta.positions_i32, x_prequant=x_prequant
            )
            kv_rot = torch.empty((T, 512), dtype=torch.bfloat16, device=x.device)
            _ernie_h_kv_state_write(
                kv_raw,
                self.kv_norm_w,
                comp_raw if self.has_compressor else kv_raw,
                self.comp_ape_f32 if self.has_compressor else self.kv_norm_w,
                meta.positions_i32,
                meta.doc_ids_i32,
                meta.req_seq_end_i32,
                self.freqs_ri,
                kv_rot,
                st_2d if self.has_compressor else kv_rot,
                swa_2d,
                swa_bt,
                st_2d if self.has_compressor else kv_rot,
                st_bt,
                T,
                int(self.freqs_ri.shape[0]),
                int(swa_bt.shape[1]),
                swa_tpb,
                swa_eb,
                swa_stride_bf16,
                int(st_bt.shape[1]) if self.has_compressor else 0,
                st_tpb,
                st_eb,
                st_stride_f32,
                self.norm_eps,
                write_pools_direct=True,
                emit_state_out=False,
                has_comp=self.has_compressor,
            )
            del kv_raw, comp_raw
            if self.has_compressor:
                if (
                    h_hca_nvfp4
                    or _CPP_H_COMP_POOL_WRITE is None
                    or not _CPP_H_COMP_POOL_WRITE(
                        meta.req_prefix_i32,
                        meta.req_seq_end_i32,
                        self.comp_norm_w,
                        self.freqs_ri,
                        st_2d,
                        st_bt,
                        hca_2d,
                        hca_bt,
                        meta.batch_size,
                        st_tpb,
                        st_eb,
                        st_stride_f32,
                        hca_tpb,
                        hca_eb,
                        hca_stride_bf16,
                        self.norm_eps,
                    )
                ):
                    _ernie_h_attn_comp_pool_write_kernel[(meta.batch_size,)](
                        meta.req_prefix_i32,
                        meta.req_seq_end_i32,
                        self.comp_norm_w,
                        self.freqs_ri,
                        st_2d,
                        st_bt,
                        hca_2d,
                        hca_bt,
                        meta.batch_size,
                        int(self.freqs_ri.shape[0]),
                        st_bt.stride(0),
                        int(st_bt.shape[1]),
                        st_tpb,
                        st_eb,
                        st_stride_f32,
                        hca_bt.stride(0),
                        int(hca_bt.shape[1]),
                        hca_tpb,
                        hca_eb,
                        hca_stride_bf16,
                        self.norm_eps,
                        KV_IS_NVFP4=h_hca_nvfp4,
                        num_warps=8,
                    )
        else:
            q_down_raw, kv_raw, comp_raw = self._project_q_down_kv_comp(
                x_2d, x_prequant=x_prequant
            )
            from rtp_llm.models_py.modules.dsv41.cp import (
                should_async_overlap_cp_varlen,
            )

            cp_overlap = (
                meta.cp_ctx is not None
                and (not torch.cuda.is_current_stream_capturing())
                and should_async_overlap_cp_varlen(
                    T,
                    meta.cp_ctx.padded_seq_len,
                    2560 if self.has_compressor else 512,
                    x.element_size(),
                )
            )
            if not cp_overlap:
                q_rot, gate_raw = self._project_q_up_norm_rope_gate(
                    q_down_raw, T, meta.positions_i32, x.device
                )
                del q_down_raw
            comp_plan = (
                meta.cp_h_comp_plan
                if (meta.cp_ctx is not None and self.has_compressor)
                else None
            )
            cp_pack_compressed = comp_plan is not None
            cp_pack_comp = (
                meta.cp_ctx is not None
                and self.has_compressor
                and not cp_pack_compressed
            )
            if cp_pack_compressed:
                assert comp_plan is not None
                packed_local = torch.empty(
                    (T, 512 + comp_plan.extra_cols),
                    dtype=torch.bfloat16,
                    device=x.device,
                )
                kv_rot = packed_local[:, :512]
                state_new: Optional[torch.Tensor] = None
            elif cp_pack_comp:
                packed_local = torch.empty(
                    (T, 2560), dtype=torch.bfloat16, device=x.device
                )
                kv_rot = packed_local[:, :512]
                state_new = packed_local.view(torch.float32)[:, 256:]
            else:
                packed_local = None
                kv_rot = torch.empty((T, 512), dtype=torch.bfloat16, device=x.device)
                state_new = (
                    torch.empty((T, 1024), dtype=torch.float32, device=x.device)
                    if self.has_compressor
                    else None
                )
            kv_write_has_comp = self.has_compressor and (not cp_pack_compressed)
            _ernie_h_kv_state_write(
                kv_raw,
                self.kv_norm_w,
                comp_raw if kv_write_has_comp else kv_raw,
                self.comp_ape_f32 if kv_write_has_comp else self.kv_norm_w,
                meta.positions_i32,
                meta.doc_ids_i32,
                meta.req_seq_end_i32,
                self.freqs_ri,
                kv_rot,
                state_new if state_new is not None else kv_rot,
                swa_2d,
                swa_bt,
                st_2d if kv_write_has_comp else kv_rot,
                st_bt,
                T,
                int(self.freqs_ri.shape[0]),
                int(swa_bt.shape[1]),
                swa_tpb,
                swa_eb,
                swa_stride_bf16,
                int(st_bt.shape[1]) if kv_write_has_comp else 0,
                st_tpb,
                st_eb,
                st_stride_f32,
                self.norm_eps,
                write_pools_direct=False,
                emit_state_out=kv_write_has_comp,
                has_comp=kv_write_has_comp,
            )
            if cp_pack_compressed:
                assert comp_plan is not None
                assert packed_local is not None and comp_raw is not None
                if comp_plan.n_local_pool > 0:
                    packed_local_f32 = packed_local.view(torch.float32)
                    _ernie_h_cp_pre_compress_kernel[(comp_plan.n_local_pool,)](
                        comp_plan.local_pool_items,
                        comp_raw,
                        self.comp_ape_f32,
                        self.comp_norm_w,
                        self.freqs_ri,
                        meta.positions_i32,
                        packed_local,
                        packed_local_f32,
                        comp_plan.local_seg_cum,
                        comp_plan.local_seg_local_start,
                        comp_raw.stride(0),
                        packed_local.stride(0),
                        packed_local_f32.stride(0),
                        int(self.freqs_ri.shape[0]),
                        comp_plan.n_local_segs,
                        comp_plan.payload_slots,
                        self.norm_eps,
                        BSEARCH_STEPS=comp_plan.bsearch_steps_local,
                        USE_2STAGE=False,
                        num_warps=4,
                    )
                    del packed_local_f32
                if comp_plan.n_local_trail > 0:
                    _ernie_h_cp_pre_trail_kernel[(comp_plan.n_local_trail,)](
                        comp_plan.local_trail_items,
                        comp_raw,
                        packed_local,
                        comp_plan.local_seg_cum,
                        comp_plan.local_seg_local_start,
                        comp_raw.stride(0),
                        packed_local.stride(0),
                        comp_plan.n_local_segs,
                        comp_plan.payload_slots,
                        BSEARCH_STEPS=comp_plan.bsearch_steps_local,
                        num_warps=4,
                    )
            del kv_raw, comp_raw
            packed_full_comp: Optional[torch.Tensor] = None
            if meta.cp_ctx is not None:
                from rtp_llm.models_py.modules.dsv41.cp import (
                    cp_all_gather_full_varlen,
                    cp_all_gather_full_varlen_async,
                    cp_wait_gather_full_varlen,
                )

                assert meta.cp_kv_write_meta is not None
                wmeta = meta.cp_kv_write_meta
                if cp_pack_compressed:
                    assert packed_local is not None
                    local_src = packed_local
                    prof_tag = "ernie55.cp.h_kv_comp"
                elif cp_pack_comp:
                    assert packed_local is not None
                    local_src = packed_local
                    prof_tag = "ernie55.cp.h_kv_state"
                else:
                    local_src = kv_rot
                    prof_tag = "ernie55.cp.h_kv"
                if cp_overlap:
                    ws = _get_cp_async_workspace(meta)
                    cp_handle = cp_all_gather_full_varlen_async(
                        local_src,
                        meta.cp_ctx,
                        workspace=ws,
                        profile_name=prof_tag,
                    )
                    # Run independent Q up-proj + Q norm + RoPE on compute_stream
                    # while AllGather + CP_RowGather run concurrently; starting
                    # AllGather before q_up_gate keeps NCCL hidden (~0.2ms exposed).
                    q_rot, gate_raw = self._project_q_up_norm_rope_gate(
                        q_down_raw, T, meta.positions_i32, x.device
                    )
                    del q_down_raw
                    packed_full = cp_wait_gather_full_varlen(cp_handle)
                    del cp_handle
                else:
                    packed_full = cp_all_gather_full_varlen(
                        local_src,
                        meta.cp_ctx,
                        profile_name=prof_tag,
                    )
                del local_src, packed_local, kv_rot, state_new
                if cp_pack_compressed:
                    kv_rot_write = packed_full[:, :512]
                    state_write: Optional[torch.Tensor] = None
                    packed_full_comp = packed_full
                elif cp_pack_comp:
                    kv_rot_write = packed_full[:, :512]
                    state_write = packed_full.view(torch.float32)[:, 256:]
                else:
                    kv_rot_write = packed_full
                    state_write = None
                del packed_full
            else:
                wmeta = meta
                kv_rot_write = kv_rot
                state_write = state_new

            if cp_pack_compressed:
                assert comp_plan is not None and packed_full_comp is not None
                if comp_plan.n_global_pool > 0:
                    packed_full_f32 = packed_full_comp.view(torch.float32)
                    _ernie_h_cp_post_unpack_pool_kernel[(comp_plan.n_global_pool,)](
                        comp_plan.global_pool_items,
                        comp_plan.partial_slots,
                        wmeta.req_prefix_i32,
                        packed_full_comp,
                        packed_full_f32,
                        comp_plan.all_seg_cum,
                        comp_plan.all_seg_global_start,
                        self.comp_norm_w,
                        self.freqs_ri,
                        st_2d,
                        st_bt,
                        hca_2d,
                        hca_bt,
                        packed_full_comp.stride(0),
                        packed_full_f32.stride(0),
                        int(self.freqs_ri.shape[0]),
                        comp_plan.n_all_segs,
                        comp_plan.payload_slots,
                        st_bt.stride(0),
                        int(st_bt.shape[1]),
                        st_tpb,
                        st_eb,
                        st_stride_f32,
                        hca_bt.stride(0),
                        int(hca_bt.shape[1]),
                        hca_tpb,
                        hca_eb,
                        hca_stride_bf16,
                        self.norm_eps,
                        BSEARCH_STEPS=comp_plan.bsearch_steps_all,
                        KV_IS_NVFP4=h_hca_nvfp4,
                        num_warps=4,
                    )
                    del packed_full_f32
            elif (
                self.has_compressor
                and wmeta.h_max_new_blocks_per_req > 0
                and wmeta.batch_size > 0
            ):
                assert state_write is not None
                used_cpp_comp_pool = (
                    (not h_hca_nvfp4)
                    and _CPP_H_COMP_POOL_CHUNK is not None
                    and _CPP_H_COMP_POOL_CHUNK(
                        wmeta.req_start_q_i32,
                        wmeta.req_prefix_i32,
                        wmeta.req_seq_end_i32,
                        state_write,
                        self.comp_norm_w,
                        self.freqs_ri,
                        st_2d,
                        st_bt,
                        hca_2d,
                        hca_bt,
                        wmeta.batch_size,
                        wmeta.h_max_new_blocks_per_req,
                        st_tpb,
                        st_eb,
                        st_stride_f32,
                        hca_tpb,
                        hca_eb,
                        hca_stride_bf16,
                        self.norm_eps,
                    )
                )
                if not used_cpp_comp_pool:
                    _ernie_h_attn_comp_pool_chunk_kernel[
                        (wmeta.h_max_new_blocks_per_req, wmeta.batch_size)
                    ](
                        wmeta.req_start_q_i32,
                        wmeta.req_prefix_i32,
                        wmeta.req_seq_end_i32,
                        state_write,
                        self.comp_norm_w,
                        self.freqs_ri,
                        st_2d,
                        st_bt,
                        hca_2d,
                        hca_bt,
                        wmeta.batch_size,
                        wmeta.h_max_new_blocks_per_req,
                        state_write.stride(0),
                        int(self.freqs_ri.shape[0]),
                        st_bt.stride(0),
                        int(st_bt.shape[1]),
                        st_tpb,
                        st_eb,
                        st_stride_f32,
                        hca_bt.stride(0),
                        int(hca_bt.shape[1]),
                        hca_tpb,
                        hca_eb,
                        hca_stride_bf16,
                        self.norm_eps,
                        KV_IS_NVFP4=h_hca_nvfp4,
                        num_warps=8,
                    )

        wmeta_gather = (
            meta.cp_kv_write_meta
            if (meta.cp_ctx is not None and meta.cp_kv_write_meta is not None)
            else meta
        )
        kv_write_src = kv_rot if meta.cp_ctx is None else kv_rot_write  # type: ignore[possibly-undefined]
        # Gather active [window | completed_blocks] BEFORE overwriting swa_kv/hca_state rings on multi-token steps
        kv_table = (
            wmeta_gather.h_kv_table_buf
            if wmeta_gather.h_kv_table_buf is not None
            else torch.empty(
                (max(wmeta_gather.h_total_kv_rows, 1), 1, 512),
                dtype=torch.bfloat16,
                device=x.device,
            )
        )
        is_fixed_stride = (not wmeta_gather.is_prefill) and (
            wmeta_gather.q_len_per_req > 0
        )
        dummy_base = wmeta_gather.req_start_q_i32
        if wmeta_gather.batch_size > 0 and wmeta_gather.h_max_gather_rows > 0:
            _ernie_h_kv_gather(
                wmeta_gather.req_start_q_i32,
                wmeta_gather.req_len_q_i32,
                wmeta_gather.req_prefix_i32,
                wmeta_gather.req_seq_end_i32,
                (
                    wmeta_gather.req_h_tok_kv_base_i32
                    if wmeta_gather.req_h_tok_kv_base_i32 is not None
                    else dummy_base
                ),
                (
                    wmeta_gather.req_h_blk_kv_base_i32
                    if wmeta_gather.req_h_blk_kv_base_i32 is not None
                    else dummy_base
                ),
                kv_write_src,
                swa_2d,
                swa_bt,
                hca_2d,
                hca_bt,
                kv_table,
                wmeta_gather.batch_size,
                wmeta_gather.h_max_gather_rows,
                wmeta_gather.h_win_cap,
                wmeta_gather.h_req_kv_stride,
                swa_tpb,
                swa_eb,
                swa_stride_bf16,
                hca_tpb,
                hca_eb,
                hca_stride_bf16,
                is_fixed_stride=is_fixed_stride,
                has_comp=self.has_compressor,
            )

        if not is_direct_ring_decode:
            persist_plan = wmeta_gather.h_persist_plan
            persist_comp_in_ring = bool(self.has_compressor and not cp_pack_compressed)
            use_compact_persist = (
                persist_plan is not None
                and (not wmeta_gather.is_target_verify)
                and persist_plan[3] == swa_tpb
                and persist_plan[4] == swa_eb
                and (
                    (not persist_comp_in_ring)
                    or (
                        persist_plan[2] is not None
                        and persist_plan[5] == st_tpb
                        and persist_plan[6] == st_eb
                    )
                )
            )
            if use_compact_persist:
                assert persist_plan is not None
                p_counts, p_swa_items, p_st_items, _, _, _, _ = persist_plan
                _ernie_h_attn_ring_persist_compact_kernel[
                    (min(max(wmeta_gather.num_tokens, 1), 1024),)
                ](
                    p_counts,
                    p_swa_items,
                    p_st_items if p_st_items is not None else p_swa_items,
                    kv_write_src,
                    state_write if state_write is not None else kv_write_src,  # type: ignore[possibly-undefined]
                    swa_2d,
                    st_2d if persist_comp_in_ring else kv_write_src,
                    kv_write_src.stride(0),
                    state_write.stride(0) if state_write is not None else 1024,  # type: ignore[possibly-undefined]
                    swa_stride_bf16,
                    st_stride_f32,
                    HAS_COMP=persist_comp_in_ring,
                    KV_IS_NVFP4=h_swa_nvfp4,
                    num_warps=4,
                )
            else:
                _ernie_h_attn_ring_persist_kernel[(wmeta_gather.num_tokens,)](
                    wmeta_gather.positions_i32,
                    wmeta_gather.doc_ids_i32,
                    wmeta_gather.req_seq_end_i32,
                    kv_write_src,
                    state_write if state_write is not None else kv_write_src,  # type: ignore[possibly-undefined]
                    swa_2d,
                    swa_bt,
                    st_2d if persist_comp_in_ring else kv_write_src,
                    st_bt,
                    wmeta_gather.num_tokens,
                    kv_write_src.stride(0),
                    state_write.stride(0) if state_write is not None else 1024,  # type: ignore[possibly-undefined]
                    swa_bt.stride(0),
                    int(swa_bt.shape[1]),
                    swa_tpb,
                    swa_eb,
                    swa_stride_bf16,
                    st_bt.stride(0) if persist_comp_in_ring else 0,
                    int(st_bt.shape[1]) if persist_comp_in_ring else 0,
                    st_tpb,
                    st_eb,
                    st_stride_f32,
                    PERSIST_STATE_RING_SURVIVORS=bool(wmeta_gather.is_target_verify),
                    HAS_COMP=persist_comp_in_ring,
                    KV_IS_NVFP4=h_swa_nvfp4,
                    num_warps=4,
                )
            if cp_pack_compressed:
                assert comp_plan is not None and packed_full_comp is not None
                if comp_plan.n_global_trail > 0:
                    _ernie_h_cp_post_trail_write_kernel[(comp_plan.n_global_trail,)](
                        comp_plan.global_trail_items,
                        packed_full_comp,
                        comp_plan.all_seg_cum,
                        comp_plan.all_seg_global_start,
                        self.comp_ape_f32,
                        st_2d,
                        st_bt,
                        packed_full_comp.stride(0),
                        comp_plan.n_all_segs,
                        comp_plan.payload_slots,
                        st_bt.stride(0),
                        int(st_bt.shape[1]),
                        st_tpb,
                        st_eb,
                        st_stride_f32,
                        BSEARCH_STEPS=comp_plan.bsearch_steps_all,
                        num_warps=4,
                    )
            del state_write, packed_full_comp
        del kv_write_src
        if meta.cp_ctx is None:
            del kv_rot

        assert meta.h_indices_i32 is not None and meta.h_topk_len_i32 is not None
        attn_out = ernie_h_sparse_attn(
            q_rot,
            kv_table,
            meta.h_indices_i32,
            self.attn_sink_f32,
            topk_length=meta.h_topk_len_i32,
        )
        del q_rot, kv_table
        return self._finish_output(
            attn_out,
            meta.positions_i32,
            gate_raw,
            sm120_out_gmk=meta.h_sm120_out_gmk,
            sm120_z_gmr=meta.h_sm120_z_gmr,
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        *,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Standalone non-paged forward ``(x [T, dim], positions [T], cu_seqlens [B+1])``."""
        T = int(x.shape[0])
        if T == 0:
            return torch.empty_like(x)
        x_2d = x.reshape(T, -1)
        pos_i32 = (
            positions
            if (positions.dtype == torch.int32 and positions.is_contiguous())
            else positions.to(torch.int32).contiguous()
        )
        cu_i32 = (
            cu_seqlens
            if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous())
            else cu_seqlens.to(torch.int32).contiguous()
        )
        num_docs = int(cu_i32.numel()) - 1
        self._maybe_grow_rope(max(T + 256, int(self.args.max_seq_len)))

        q_rot, gate_raw, kv_raw, comp_raw = self._project_q_and_gate(
            x_2d, pos_i32, x_prequant=x_prequant
        )

        if self.has_compressor:
            doc_lens = cu_i32[1:] - cu_i32[:-1]
            blks_per_doc = torch.clamp(doc_lens // 128, min=0)
            cu_blks: Optional[torch.Tensor] = torch.nn.functional.pad(
                torch.cumsum(blks_per_doc, dim=0, dtype=torch.int32), (1, 0)
            )
            max_blk_doc = max(T // 128, 1)
            kv_table = torch.empty(
                (T + max(T // 128, 0), 512), dtype=torch.bfloat16, device=x.device
            )
            state_tmp = torch.empty((T, 1024), dtype=torch.float32, device=x.device)
        else:
            cu_blks = torch.zeros((num_docs + 1,), dtype=torch.int32, device=x.device)
            max_blk_doc = 0
            kv_table = torch.empty((T, 512), dtype=torch.bfloat16, device=x.device)
            state_tmp = kv_table
        dummy_i32 = pos_i32
        _ernie_h_kv_state_write(
            kv_raw,
            self.kv_norm_w,
            comp_raw if self.has_compressor else kv_raw,
            self.comp_ape_f32 if self.has_compressor else self.kv_norm_w,
            pos_i32,
            dummy_i32,
            dummy_i32,
            self.freqs_ri,
            kv_table[:T],
            state_tmp,
            kv_table,
            dummy_i32,
            state_tmp,
            dummy_i32,
            T,
            int(self.freqs_ri.shape[0]),
            0,
            256,
            130,
            512,
            0,
            256,
            130,
            1024,
            self.norm_eps,
            write_pools_direct=False,
            emit_state_out=self.has_compressor,
            has_comp=self.has_compressor,
        )
        if self.has_compressor and T >= 128 and num_docs > 0:
            _ernie_h_attn_standalone_comp_pool_kernel[(max_blk_doc, num_docs)](
                cu_i32,
                cu_blks,
                state_tmp,
                self.comp_norm_w,
                self.freqs_ri,
                kv_table[T:],
                num_docs,
                max_blk_doc,
                int(self.freqs_ri.shape[0]),
                self.norm_eps,
                num_warps=8,
            )

        indices, topk_len = build_h_window_block_indices(
            pos_i32,
            cu_i32,
            num_kv_tokens=T,
            max_blocks_per_doc=(T // 128) if self.has_compressor else 0,
            window_size=self.window,
            block_size=128,
            cu_blocks=cu_blks,
        )
        if self.args.is_nvfp4_kv:
            from rtp_llm.models_py.modules.ernie55.sparse_attn.nvfp4_kv_kernels import (
                pack_nvfp4_512,
                unpack_nvfp4_512,
            )

            kv_table = unpack_nvfp4_512(pack_nvfp4_512(kv_table))
        attn_out = ernie_h_sparse_attn(
            q_rot, kv_table, indices, self.attn_sink_f32, topk_length=topk_len
        )
        return self._finish_output(attn_out, pos_i32, gate_raw)
