"""PPU overrides; unchanged behavior is inherited from the shared DSV4 implementation."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.cp import _CP_ROLE_MAIN
from rtp_llm.models_py.modules.dsv4.fp8.attention import (
    _DSV4_FP8_INDEXER_ENTRY_BYTES,
)
from rtp_llm.models_py.modules.dsv4.fp8.attention import (
    AttentionFP8 as _BaseAttentionFP8,
)
from rtp_llm.models_py.modules.dsv4.fp8.attention import (
    _build_pool_spec,
    _prepare_wo_a_stacked,
    _slice_fp8_scale,
)
from rtp_llm.models_py.modules.dsv4.fp8.decode.paged_topk_translator import (
    translate_local_to_global_slots,
)
from rtp_llm.models_py.modules.dsv4.fp8.decode.write_swa import decode_write_swa_fp8
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    CSA_KV,
    CSA_STATE,
    HCA_KV,
    HCA_STATE,
    INDEXER_KV,
    INDEXER_STATE,
    SWA_KV,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.compressor import CompressorFP8
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.decode.attention_kernels import (
    attn_fp8_dual_paged,
    attn_fp8_swa_paged,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.decode.compute_qkv import (
    decode_compute_qkv,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.decode.decode_attn_metadata import (
    DSv4DecodeAttnMetadataFP8,
    get_or_build_sched_meta,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.decode.output_proj import (
    decode_output_proj,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.indexer import IndexerFP8
from rtp_llm.models_py.modules.dsv4.ppu.utils import _v4_fp8_linear
from rtp_llm.models_py.modules.dsv4.rope import (
    apply_rotary_emb,
    apply_rotary_emb_batched,
    precompute_freqs_cis,
)
from rtp_llm.models_py.modules.dsv4.utils import _v4_fp8_linear as _base_v4_fp8_linear


class AttentionFP8(_BaseAttentionFP8):
    """PPU DSV4 FP8 attention delegating shared CUDA/workspace flow to DSV4."""

    prefill_fast_protocol = "dsv4.fp8-attention.v1"
    supports_ppu_prefill_fast: bool = True
    forward_decode_with_hc_pre = None
    _platform_provider: Any = None
    _indexer_factory: Any = None

    def __init__(
        self,
        layer_id: int,
        dim: int,
        n_heads: int,
        q_lora_rank: int,
        head_dim: int,
        rope_head_dim: int,
        o_lora_rank: int,
        o_groups: int,
        window_size: int,
        compress_ratio: int,
        compress_rope_theta: float,
        rope_theta: float,
        rope_factor: float,
        beta_fast: int,
        beta_slow: int,
        original_seq_len: int,
        max_batch_size: int,
        max_seq_len: int,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        norm_eps: float = 1e-6,
        layer_weights: Optional[Dict[str, torch.Tensor]] = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        platform_provider: Any = None,
        indexer_factory: Any = None,
        *,
        _commit_only: bool = False,
    ):
        if _commit_only and (
            layer_weights is None
            or int(compress_ratio) != 0
            or int(tp_size) <= 0
            or int(n_heads) % int(tp_size)
            or int(o_groups) % int(tp_size)
        ):
            raise ValueError(
                f"invalid commit-only args: weights={layer_weights is not None} "
                f"ratio={compress_ratio} tp={tp_size}"
            )
        super(_BaseAttentionFP8, self).__init__()
        tp_size, tp_rank = int(tp_size), int(tp_rank)
        assert (
            n_heads % tp_size == 0
        ), f"n_heads={n_heads} not divisible by tp_size={tp_size}"
        assert (
            o_groups % tp_size == 0
        ), f"o_groups={o_groups} not divisible by tp_size={tp_size}"
        assert (n_heads * head_dim) % o_groups == 0

        ratio = 0 if _commit_only else int(compress_ratio)
        self._platform_provider = platform_provider
        self._indexer_factory = indexer_factory
        self.layer_id = int(layer_id)
        self._profile_prefill_name = f"dsv4.fp8.attn.L{self.layer_id:02d}.prefill"
        self.dim = int(dim)
        self.q_lora_rank = int(q_lora_rank)
        self.o_lora_rank = int(o_lora_rank)
        self.head_dim = int(head_dim)
        self.rope_head_dim = int(rope_head_dim)
        self.window_size = int(window_size)
        self.compress_ratio = ratio
        self.eps = float(norm_eps)
        self.softmax_scale = self.head_dim**-0.5
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.n_heads = int(n_heads) // tp_size
        self.n_groups = int(o_groups) // tp_size

        self._rope_base = float(compress_rope_theta if ratio else rope_theta)
        self._rope_o_seq_len = int(original_seq_len) if ratio else 0
        self._rope_factor = float(rope_factor)
        self._rope_beta_fast = int(beta_fast)
        self._rope_beta_slow = int(beta_slow)
        self._rope_dim = self.rope_head_dim
        self._rope_max_seq_len = int(max_seq_len)
        self.freqs_cis = precompute_freqs_cis(
            self._rope_dim,
            self._rope_max_seq_len,
            self._rope_o_seq_len,
            self._rope_base,
            self._rope_factor,
            self._rope_beta_fast,
            self._rope_beta_slow,
        )
        self._fp8_decode_op = None
        self._cp_ctx = None
        self._prefill_meta_shared = None
        self._kv_cache = None
        self._block_tables_by_type = None
        self._pool_spec = _build_pool_spec(self.head_dim, int(index_head_dim))

        from rtp_llm.utils.model_weight import W

        def _build_linear(w: torch.Tensor, s: torch.Tensor) -> nn.Module:
            if platform_provider is not None:
                return _v4_fp8_linear(w, s, platform_provider=platform_provider)
            return _base_v4_fp8_linear(w, s)

        def _fp8_w_s(
            w_tag: str,
            s_tag: str,
            row_slice: Optional[slice] = None,
            col_slice: Optional[slice] = None,
        ) -> nn.Module:
            w, s = layer_weights[w_tag], layer_weights[s_tag]
            if row_slice is not None:
                w = w[row_slice].contiguous()
                s = _slice_fp8_scale(s, row_slice, False).contiguous()
            if col_slice is not None:
                w = w[:, col_slice].contiguous()
                s = _slice_fp8_scale(s, col_slice, True).contiguous()
            return _build_linear(w, s)

        self.wkv = _fp8_w_s(W.v4_attn_wkv_w, W.v4_attn_wkv_s)
        self.kv_norm = layer_weights[W.v4_attn_kv_norm]
        if _commit_only:
            self.attn_sink = self.wq_a = self.wq_b = self.wo_a = None
            self.wo_a_w = self.wo_a_s = self.wo_b = self.q_norm = None
            self.compressor = self.indexer = None
            return

        nh, ng = self.n_heads, self.n_groups
        wq_b_row_slice = (
            slice(tp_rank * nh * self.head_dim, (tp_rank + 1) * nh * self.head_dim)
            if tp_size > 1
            else None
        )
        wo_a_slice = (
            slice(
                tp_rank * ng * self.o_lora_rank, (tp_rank + 1) * ng * self.o_lora_rank
            )
            if tp_size > 1
            else None
        )
        self.wq_a = _fp8_w_s(W.v4_attn_wq_a_w, W.v4_attn_wq_a_s)
        self.wq_b = _fp8_w_s(
            W.v4_attn_wq_b_w, W.v4_attn_wq_b_s, row_slice=wq_b_row_slice
        )
        wo_a_w, wo_a_s = (
            layer_weights[W.v4_attn_wo_a_w],
            layer_weights[W.v4_attn_wo_a_s],
        )
        if wo_a_slice is not None:
            wo_a_w = wo_a_w[wo_a_slice].contiguous()
            wo_a_s = _slice_fp8_scale(wo_a_s, wo_a_slice, False).contiguous()
        self.wo_a_w, self.wo_a_s = wo_a_w, wo_a_s
        k_local = nh * self.head_dim // ng
        self.wo_a = (
            platform_provider.build_wo_a_fp8_linear(
                lambda *_args, **_kwargs: None,
                wo_a_w,
                wo_a_s,
                groups=ng,
                k_local=k_local,
            )
            if platform_provider is not None
            else None
        )
        if self.wo_a is None:
            stk_w, stk_s = _prepare_wo_a_stacked(
                wo_a_w, wo_a_s, ng, self.o_lora_rank, k_local
            )
        else:
            stk_w, stk_s = None, None
        self.register_buffer("_wo_a_stk_w", stk_w, persistent=False)
        self.register_buffer("_wo_a_stk_s", stk_s, persistent=False)

        self.wo_b = _fp8_w_s(W.v4_attn_wo_b_w, W.v4_attn_wo_b_s, col_slice=wo_a_slice)
        self.q_norm = layer_weights[W.v4_attn_q_norm]
        sink = layer_weights[W.v4_attn_sink]
        self.attn_sink = (
            sink[tp_rank * nh : (tp_rank + 1) * nh].contiguous()
            if tp_size > 1
            else sink
        )

        self.compressor = self.indexer = None
        if ratio:
            outer_cmp_weights = {
                "ape": layer_weights[W.v4_compressor_ape],
                "wkv": layer_weights[W.v4_compressor_wkv],
                "wgate": layer_weights[W.v4_compressor_wgate],
                "norm": layer_weights[W.v4_compressor_norm],
            }
            self.compressor = CompressorFP8(
                dim=self.dim,
                head_dim=self.head_dim,
                rope_head_dim=self.rope_head_dim,
                compress_ratio=ratio,
                max_batch_size=max_batch_size,
                cp_role=_CP_ROLE_MAIN,
                norm_eps=norm_eps,
                compressor_weights=outer_cmp_weights,
                platform_provider=platform_provider,
            )
            self.compressor._profile_label = (
                f"L{self.layer_id:02d}.{'csa_main' if ratio == 4 else 'hca_main'}"
            )
            self.compressor.configure_kv_cache_shape(max_seq_len // ratio)
            if ratio == 4:
                idx_cls = indexer_factory or IndexerFP8
                if idx_cls.CACHE_ENTRY_BYTES != _DSV4_FP8_INDEXER_ENTRY_BYTES:
                    self._pool_spec[INDEXER_KV] = (
                        torch.uint8,
                        idx_cls.CACHE_ENTRY_BYTES,
                    )
                self.indexer = idx_cls(
                    dim=self.dim,
                    q_lora_rank=self.q_lora_rank,
                    index_n_heads=index_n_heads,
                    index_head_dim=index_head_dim,
                    rope_head_dim=self.rope_head_dim,
                    index_topk=index_topk,
                    compress_ratio=ratio,
                    max_batch_size=max_batch_size,
                    max_seq_len=max_seq_len,
                    norm_eps=norm_eps,
                    layer_weights=layer_weights,
                    platform_provider=platform_provider,
                )
                if self.indexer.compressor is not None:
                    self.indexer.compressor._profile_label = (
                        f"L{self.layer_id:02d}.csa_nested_indexer"
                    )
                    self.indexer.compressor.configure_kv_cache_shape(
                        max_seq_len // ratio
                    )

    def _wo_a_from_bf16(
        self,
        o: torch.Tensor,
        freqs_cis: torch.Tensor,
        B: int,
        S: int,
    ) -> torch.Tensor:
        """Inverse-RoPE then invoke a provider-owned grouped FP8 projection."""
        assert self.wo_a is not None
        o_4d = o.view(B, S, self.n_heads, self.head_dim)
        rope = o_4d[..., -self.rope_head_dim :]
        if freqs_cis.dim() == 2 and int(freqs_cis.shape[0]) == B:
            apply_rotary_emb_batched(rope, freqs_cis, inverse=True)
        else:
            apply_rotary_emb(
                rope,
                freqs_cis.reshape(-1, freqs_cis.shape[-1]).contiguous(),
                inverse=True,
            )
        return self.wo_a(o_4d.reshape(B, S, self.n_groups, -1))

    def _forward_decode_body(
        self,
        x: torch.Tensor,
        attn_metadata: DSv4DecodeAttnMetadataFP8,
    ) -> torch.Tensor:
        bsz, q_len, _ = x.size()
        start_pos = attn_metadata.start_pos[:bsz]
        position_ids = attn_metadata.position_ids[: bsz * q_len]
        self._ensure_freqs_cis_bound()
        qkv = decode_compute_qkv(self, x, position_ids)
        self._decode_write_swa_fp8(qkv.kv, bsz, q_len, attn_metadata)
        if self.compress_ratio == 0:
            o = self._forward_decode_swa_only(qkv.q, bsz, q_len, attn_metadata)
        elif self.compress_ratio == 4:
            o = self._forward_decode_csa(
                x, qkv, bsz, q_len, start_pos, position_ids, attn_metadata
            )
        elif self.compress_ratio == 128:
            o = self._forward_decode_hca(
                x, qkv, bsz, q_len, start_pos, position_ids, attn_metadata
            )
        else:
            raise AssertionError(f"unknown compress_ratio={self.compress_ratio}")
        return decode_output_proj(self, o, qkv.freqs_cis, bsz, q_len)

    def _decode_write_swa_fp8(
        self,
        kv: torch.Tensor,
        bsz: int,
        q_len: int,
        attn_metadata: DSv4DecodeAttnMetadataFP8,
    ) -> None:
        """Write newly computed SWA KV into the FP8 SWA pool."""
        wsm = attn_metadata.pool_write_slot_mappings
        decode_write_swa_fp8(
            kv=kv,
            slot_mapping=wsm[SWA_KV] if SWA_KV in wsm else None,
            swa_pool_3d=self._pool_view_3d_fp8(SWA_KV),
            bsz=bsz,
            q_len=q_len,
            head_dim=self.head_dim,
        )

    def _decode_update_indexer(
        self, x, qr, bsz, q_len, start_pos, position_ids, attn_metadata
    ) -> None:
        """Update only the Indexer pools and raw compressed indices."""
        assert self.indexer is not None, "CSA layer must have an indexer"
        meta = self._decode_compressor_meta_from_metadata(
            attn_metadata,
            state_attn_type=INDEXER_STATE,
            kv_attn_type=INDEXER_KV,
            bsz=bsz,
            q_len=q_len,
        )
        self.indexer.forward_decode_vectorized(
            x,
            qr,
            start_pos,
            attn_metadata.topk_buffer_compressed[:bsz],
            position_ids=position_ids,
            compressor_meta=meta,
        )

    def _decode_update_compressor(
        self, x, bsz, q_len, start_pos, position_ids, attn_metadata
    ) -> None:
        """Update the main CSA/HCA pools independently of Q and the Indexer."""
        assert self.compress_ratio in (4, 128)
        kv_tag, state_tag = (
            (CSA_KV, CSA_STATE) if self.compress_ratio == 4 else (HCA_KV, HCA_STATE)
        )
        meta = self._decode_compressor_meta_from_metadata(
            attn_metadata,
            state_attn_type=state_tag,
            kv_attn_type=kv_tag,
            bsz=bsz,
            q_len=q_len,
        )
        self.compressor.forward_decode_vectorized(
            x, start_pos, meta=meta, position_ids=position_ids
        )

    def _prepare_ppu_decode_swa_ctx(
        self,
        meta: DSv4DecodeAttnMetadataFP8,
        bsz: int,
        q_len: int,
        extra_attn_type: Optional[str],
        extra_index_width: Optional[int],
    ):
        swa_pool_3d = self._pool_view_3d_fp8(SWA_KV)
        pbt = meta.pool_block_tables
        swa_pool_bt = pbt[SWA_KV] if (pbt and SWA_KV in pbt) else None
        assert (
            swa_pool_3d is not None
            and swa_pool_bt is not None
            and swa_pool_bt.numel() > 0
            and meta.swa_abs_idx is not None
            and meta.swa_global_slots is not None
        ), f"[DSV4 decode] SWA pool/metadata missing (layer={self.layer_id})"
        win = self.window_size
        sched_meta = get_or_build_sched_meta(
            meta,
            batch_size=bsz,
            q_len=q_len,
            num_heads=self.n_heads,
            topk=win,
            extra_attn_type=extra_attn_type,
            extra_index_width=extra_index_width,
            platform_provider=self._platform_provider,
        )
        swa_topk_length = (
            meta.swa_topk_length[:bsz] if meta.swa_topk_length is not None else None
        )
        swa_topk_3d = (
            meta.swa_global_slots[: bsz * q_len].view(bsz, q_len, win).contiguous()
        )
        return swa_pool_3d, swa_pool_bt[:bsz], swa_topk_3d, sched_meta, swa_topk_length

    def _forward_decode_swa_only(
        self,
        q: torch.Tensor,
        bsz: int,
        q_len: int,
        attn_metadata: DSv4DecodeAttnMetadataFP8,
    ) -> torch.Tensor:
        swa_pool_3d, swa_bt, swa_topk_3d, sched_meta, swa_topk_len = (
            self._prepare_ppu_decode_swa_ctx(attn_metadata, bsz, q_len, None, None)
        )
        return attn_fp8_swa_paged(
            q=q,
            swa_pool_3d=swa_pool_3d,
            attn_sink=self.attn_sink,
            swa_topk_3d=swa_topk_3d,
            swa_block_table=swa_bt,
            sched_meta=sched_meta,
            fp8_op=self._get_fp8_decode_op(),
            topk_length=swa_topk_len,
            platform_provider=self._platform_provider,
        )

    def _forward_decode_compressed(
        self,
        q: torch.Tensor,
        cmp_local_raw: torch.Tensor,
        bsz: int,
        q_len: int,
        attn_metadata: DSv4DecodeAttnMetadataFP8,
        cmp_attn_type: str,
    ) -> torch.Tensor:
        K_cmp = cmp_local_raw.shape[-1]
        swa_pool_3d, swa_bt, swa_topk_3d, sched_meta, swa_topk_len = (
            self._prepare_ppu_decode_swa_ctx(
                attn_metadata, bsz, q_len, cmp_attn_type, K_cmp
            )
        )
        cmp_pool_3d = self._pool_view_3d_fp8(cmp_attn_type)
        cmp_pool_bt = attn_metadata.pool_block_tables.get(cmp_attn_type)
        assert (
            cmp_pool_3d is not None
            and cmp_pool_bt is not None
            and cmp_pool_bt.numel() > 0
            and attn_metadata.req_id_per_token is not None
        ), (
            f"[DSV4 decode compressed] cmp pool/bt missing "
            f"(layer={self.layer_id}, cmp_attn_type={cmp_attn_type})"
        )
        T = bsz * q_len
        if self.indexer is None and attn_metadata.hca_cmp_global_slots is not None:
            cmp_global = attn_metadata.hca_cmp_global_slots[:T]
        else:
            cmp_tpb = int(
                attn_metadata.paged_pool_tokens_per_block[cmp_attn_type]
            ) // int(self.compress_ratio)
            cmp_global = translate_local_to_global_slots(
                attn_metadata.req_id_per_token[:T],
                cmp_pool_bt[:bsz],
                cmp_local_raw.reshape(T, K_cmp),
                entries_per_block=self._pool_entries_per_block(cmp_attn_type),
                tokens_per_block_for_block_table=cmp_tpb,
            )
        cmp_len_buf = attn_metadata.compressed_topk_length_by_ratio.get(
            int(self.compress_ratio)
        )
        return attn_fp8_dual_paged(
            q=q,
            swa_pool_3d=swa_pool_3d,
            cmp_pool_3d=cmp_pool_3d,
            compress_ratio=int(self.compress_ratio),
            cmp_tokens_per_block=int(
                self._kv_cache.get_kernel_seq_size_per_block(cmp_attn_type)
            ),
            attn_sink=self.attn_sink,
            swa_topk_3d=swa_topk_3d,
            cmp_topk_3d=cmp_global.view(bsz, q_len, K_cmp).contiguous(),
            swa_block_table=swa_bt,
            sched_meta=sched_meta,
            fp8_op=self._get_fp8_decode_op(),
            topk_length=swa_topk_len,
            extra_topk_length=(cmp_len_buf[:bsz] if cmp_len_buf is not None else None),
            platform_provider=self._platform_provider,
        )

    def _prefill_output_proj_into(
        self,
        o: torch.Tensor,
        freqs_cis: torch.Tensor,
        *,
        out: torch.Tensor,
        workspace: Any = None,
    ) -> None:
        if self.wo_a is None:
            super()._prefill_output_proj_into(
                o, freqs_cis, out=out, workspace=workspace
            )
            return
        o_3d = o.view(-1, self.n_heads, self.head_dim)
        seqlen = o_3d.shape[0]
        with record_function_range("dsv4.fp8.attn.out.provider_wo_a"):
            o_proj = self._wo_a_from_bf16(o_3d, freqs_cis, 1, seqlen)
        with record_function_range("dsv4.fp8.attn.out.wo_b"):
            self.wo_b(o_proj.flatten(2).reshape(seqlen, -1), out=out)


class CommitOnlyAttentionFP8(AttentionFP8):
    """Minimal SWA attention state required by DSpARK's commit path."""

    def __init__(self, *args: Any, **kwargs: Any):
        kwargs["_commit_only"] = True
        super().__init__(*args, **kwargs)
