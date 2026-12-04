"""DeepSeek-V4 DSpark draft model."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

import torch

from rtp_llm.config.cuda_graph import (
    CudaGraphSelectionMode,
    GenerationPrefillCudaGraphUnsupportedBackend,
)
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.deepseek_v4_model import DeepSeekV4Model
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4._fused_rmsnorm_rope_triton import fused_rmsnorm_rope
from rtp_llm.models_py.modules.dsv4.cp import build_cp_context_for_forward
from rtp_llm.models_py.modules.dsv4.fp8._dspark_meta_triton import (
    try_compute_dspark_decode_meta,
)
from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import (
    OptionalModuleDefault,
    require_pool_tokens_per_block,
)
from rtp_llm.models_py.modules.dsv4.fp8._swa_ops_triton import (
    compute_swa_slot_mapping_from_positions,
)
from rtp_llm.models_py.modules.dsv4.fp8.attention import BIND_KEEP, bind_attn_cache
from rtp_llm.models_py.modules.dsv4.fp8.decode.compute_qkv import decode_compute_qkv
from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_attn_metadata import (
    get_or_build_sched_meta,
)
from rtp_llm.models_py.modules.dsv4.fp8.decode.output_proj import decode_output_proj
from rtp_llm.models_py.modules.dsv4.fp8.decode.write_swa import decode_write_swa_fp8
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    SWA_KV,
    as_attention_inputs_by_tag,
    build_block_tables_for_tags,
    primary_attention_inputs,
)
from rtp_llm.models_py.modules.dsv4.utils import _v4_fp8_linear
from rtp_llm.models_py.modules.factory.attention.common import (
    create_write_cache_store_impl,
)
from rtp_llm.models_py.speculative.dspark_proposer_mixin import (
    DSparkProposerMixin,
    optional_tensor,
)
from rtp_llm.models_py.utils.expert_load_monitor import expert_load_for_layer
from rtp_llm.ops import RoleType
from rtp_llm.ops.compute_ops import PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W


def _tp_all_gather(t: torch.Tensor) -> torch.Tensor:
    from rtp_llm.models_py.distributed.collective_torch import Group, all_gather

    return all_gather(t.contiguous(), group=Group.TP)


@dataclass
class _DSparkDecodeMeta:
    """Minimal FMHA metadata holder for DSpark decode and CUDA-graph capture."""

    sched_meta_cache: dict[Any, Any] = field(default_factory=dict)
    _sched_meta_capturing: bool = False

    def prepare_cuda_graph(self, _ai: Any) -> None:
        return None

    def support_cuda_graph(self) -> bool:
        return True

    def requires_host_attention_inputs(self) -> bool:
        return False


class DeepSeekV4DSparkModel(DSparkProposerMixin, DeepSeekV4Model):
    """DeepSeek-V4 DSpark proposer."""

    _captures_aux_hidden = _commit_only_prefill = False
    _dspark_commit_cp_enabled = _dspark_kv_cache_sharded = False
    use_inplace_cuda_rmsnorm: bool = True
    v4: Any = OptionalModuleDefault("v4")
    main_proj: Any = OptionalModuleDefault("main_proj")

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config,
        weights: ModelWeights,
        moe_config,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
    ) -> None:
        skw = dict(
            max_generate_batch_size=max_generate_batch_size, fmha_config=fmha_config
        )
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            moe_config,
            **skw,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        mc, pc, va = model_config, parallelism_config, self._v4_args
        sh = bool(mc.dspark_share_target_lm_head)
        fh = bool(mc.enable_fp32_lm_head)
        va.skip_python_lm_head = not (sh or fh)
        rt = pc.role_type if pc is not None else None
        self._disable_capture_context()
        pre = rt == RoleType.PREFILL or str(rt).upper().rsplit(".", 1)[-1] == "PREFILL"
        self._commit_only_prefill = va.commit_only = pre
        nid = mc.dspark_noise_token_id
        tids = mc.dspark_target_layer_ids
        mr = mc.dspark_markov_rank
        if nid is None or int(nid) < 0 or not tids or not mr or int(mr) <= 0:
            raise ValueError(f"Invalid DSpark cfg: {nid} {tids} {mr}")
        self._dspark_target_layer_ids = tuple(int(v) for v in tids)
        self._dspark_markov_rank = int(mr)
        self.tp_size = int(pc.tp_size or 1) if pc is not None else 1
        self.tp_rank = int(pc.tp_rank or 0) if pc is not None else 0
        cp_cfg = pc.prefill_cp_config if pc is not None else None
        if cp_cfg is not None and bool(cp_cfg.is_enabled()) and self.tp_size > 1:
            self._dspark_commit_cp_enabled = True
            self._dspark_kv_cache_sharded = bool(cp_cfg.kv_cache_sharded)
        bad_cr = any(int(r) != 0 for r in va.compress_ratios)
        g, nl = self._gen_num_per_cycle, va.n_layers
        if g <= 0 or nl != 3 or bad_cr or int(va.window_size) <= 0:
            raise ValueError(f"Invalid DSpark params: g={g} L={nl}")
        adim, hd = len(self._dspark_target_layer_ids) * int(va.dim), int(va.dim)
        self.init_dspark_proposer(
            width=int(g), noise_token_id=int(nid), aux_feature_dim=adim, hidden_dim=hd
        )
        self.main_norm = self.main_proj = None

    def cuda_graph_input_hidden_size(self) -> int:
        return int(self._dspark_aux_feature_dim)

    def prepare_fmha_impl(
        self, inputs, is_cuda_graph=False, cuda_graph_selection_mode=None
    ):
        del inputs
        if cuda_graph_selection_mode == CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH:
            raise GenerationPrefillCudaGraphUnsupportedBackend(
                "DSpARK does not support generation prefill CUDA graphs"
            )
        if not is_cuda_graph:
            return None
        return _DSparkDecodeMeta()

    def _load_extra_weights(self, weights: ModelWeights) -> None:
        gw, eps = weights.global_weights, float(self._v4_args.norm_eps)
        self.main_norm = RMSNorm(gw[W.v4_dspark_main_norm], eps)
        w, s = gw[W.v4_dspark_main_proj_w], gw[W.v4_dspark_main_proj_s]
        self.main_proj = _v4_fp8_linear(w, s)

    def combine_hidden_states(self, features: torch.Tensor) -> torch.Tensor:
        assert self.main_norm is not None and self.main_proj is not None
        return self.main_norm(self.main_proj(features))

    def _swa_block_table(self, attention_inputs: Any, batch_size: int) -> torch.Tensor:
        bts = (
            build_block_tables_for_tags(self.kv_cache, attention_inputs, (SWA_KV,))
            or {}
        )
        table = bts[SWA_KV] if SWA_KV in bts else None
        if table is None or int(table.shape[0]) < batch_size:
            raise RuntimeError(f"DSpark SWA block table invalid for batch={batch_size}")
        return table[:batch_size]

    @staticmethod
    def _global_pool_slots(
        block_table: torch.Tensor,
        req_ids: torch.Tensor,
        absolute_positions: torch.Tensor,
        entries_per_block: int,
        tokens_per_block: int,
    ) -> torch.Tensor:
        if absolute_positions.numel() == 0:
            return torch.empty_like(absolute_positions, dtype=torch.long)
        epb, tpb = int(entries_per_block), int(tokens_per_block)
        if epb <= 0 or tpb <= 0:
            raise ValueError(
                f"DSpark paged-pool geometry must be positive: entries={epb}, tokens={tpb}"
            )
        pos = absolute_positions.to(torch.long)
        req = req_ids.to(device=pos.device, dtype=torch.long)
        while req.dim() < pos.dim():
            req = req.unsqueeze(-1)
        req = req.expand_as(pos)
        inv = (pos < 0) | (req < 0)
        safe_req = req.clamp(0, max(int(block_table.shape[0]) - 1, 0))
        safe_pos = pos.clamp_min(0)
        blk_in_req = safe_pos // tpb
        inv = inv | (blk_in_req >= int(block_table.shape[1]))
        safe_blk = blk_in_req.clamp(0, max(int(block_table.shape[1]) - 1, 0))
        bids = block_table.to(torch.long)[safe_req, safe_blk]
        inv = inv | (bids <= 0)
        slots = bids * epb + (safe_pos % epb)
        return torch.where(inv, torch.full_like(slots, -1), slots)

    def _build_noncausal_indices(
        self,
        prefix_lengths: torch.Tensor,
        active_requests: torch.Tensor,
        block_table: torch.Tensor,
        entries_per_block: int,
        tokens_per_block: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = int(prefix_lengths.numel())
        gamma, win = int(self._gen_num_per_cycle), int(self._v4_args.window_size)
        topk = ((win + gamma + 127) // 128) * 128
        dev = prefix_lengths.device
        p = prefix_lengths.to(torch.long)
        committed = torch.minimum(p, torch.full_like(p, win))
        c_start = p - committed
        cols = torch.arange(topk, device=dev, dtype=torch.long).view(1, topk)
        p_col, c_col = p.view(bsz, 1), committed.view(bsz, 1)
        in_ctx = cols < c_col
        in_q = cols < (c_col + gamma)
        neg = torch.full((bsz, topk), -1, dtype=torch.long, device=dev)
        lpos = torch.where(
            in_ctx,
            c_start.view(bsz, 1) + cols,
            torch.where(in_q, p_col + cols - c_col, neg),
        )
        act = active_requests.to(torch.bool)
        lpos = torch.where(act.view(bsz, 1), lpos, torch.full_like(lpos, -1))
        lpos = lpos.unsqueeze(1).expand(bsz, gamma, topk).reshape(bsz * gamma, topk)
        rids = torch.arange(bsz, device=dev, dtype=torch.long).repeat_interleave(gamma)
        slots = self._global_pool_slots(
            block_table, rids, lpos, entries_per_block, tokens_per_block
        )
        tlen = torch.where(
            act,
            (committed + gamma).to(torch.int32),
            torch.zeros_like(committed, dtype=torch.int32),
        )
        return slots.to(torch.int32), tlen

    @contextmanager
    def _swa_cache_bound(
        self, layer_idx: int, block_table: torch.Tensor, cp_ctx: Any = None
    ):
        attn = self.v4.layers[layer_idx].attn
        if int(attn.compress_ratio) != 0:
            raise RuntimeError(
                f"DSpark layer {layer_idx} compress_ratio={attn.compress_ratio} != 0"
            )
        cp_arg = cp_ctx if cp_ctx is not None else BIND_KEEP
        with bind_attn_cache(attn, self.kv_cache, {SWA_KV: block_table}, cp_ctx=cp_arg):
            attn._ensure_freqs_cis_bound()
            epb = int(attn._swa_entries_per_block())
            pool = attn._pool_view_3d_fp8(SWA_KV)
            if epb <= 0 or pool is None:
                raise RuntimeError(
                    f"DSpark layer {layer_idx} has no FP8 SWA paged pool"
                )
            yield attn, epb, pool

    @staticmethod
    def _swa_slot_map(
        block_table, batch_size, device, req_ids, positions, committed_ends, epb, tpb
    ):
        bt = block_table[:batch_size].to(device=device, dtype=torch.int32).contiguous()
        kw = {"block_table": bt, "req_id_per_token": req_ids, "positions": positions}
        kw |= {"seq_lens": committed_ends, "num_tokens": int(positions.numel())}
        kw |= {"pool_entries_per_block": epb, "tokens_per_block_for_block_table": tpb}
        return compute_swa_slot_mapping_from_positions(**kw, ring_entries=epb)

    def _dspark_meta(self, bt, qpos, pf, act, epb, tpb):
        w, g = int(self._v4_args.window_size), int(self._gen_num_per_cycle)
        kw = dict(gamma=g, window=w, entries_per_block=epb, tokens_per_block=tpb)
        return try_compute_dspark_decode_meta(bt, qpos, pf, act, **kw)

    def _commit_layer_features(
        self,
        layer_idx,
        main_x,
        context_req_ids,
        context_positions,
        committed_ends,
        block_table,
        tokens_per_block,
        batch_size,
        gathered_req_ids=None,
        gathered_positions=None,
        cp_ctx=None,
        precomputed_slots=None,
    ) -> None:
        with self._swa_cache_bound(layer_idx, block_table, cp_ctx) as (attn, epb, pool):
            cu, kv_p = main_x.is_cuda, attn._lin(attn.wkv, main_x)
            inp = cu and kv_p.is_cuda and kv_p.is_contiguous() and kv_p.numel() > 0
            fcis = attn.freqs_cis
            if not cu:
                pos_l = context_positions.to(torch.long).clamp_min(0)
                fcis = fcis.index_select(0, pos_l).contiguous()
            kv_in, rhd = (kv_p if inp else kv_p.contiguous()), int(attn.rope_head_dim)
            rkw = dict(eps=float(attn.eps), inplace=inp)
            rkw["position_ids"] = context_positions if cu else None
            ctx_kv = fused_rmsnorm_rope(kv_in, attn.kv_norm, fcis, rhd, **rkw)
            if gathered_positions is not None:
                ctx_kv = _tp_all_gather(ctx_kv)
                context_req_ids, context_positions = (
                    gathered_req_ids,
                    gathered_positions,
                )
            if precomputed_slots is not None and precomputed_slots[0] == epb:
                slots = precomputed_slots[1]
            else:
                cr, cp, dv = context_req_ids, context_positions, main_x.device
                sa = (block_table, batch_size, dv, cr, cp, committed_ends, epb)
                slots = self._swa_slot_map(*sa, tokens_per_block)
            if attn._swa_cp_byte_sliced():
                from rtp_llm.models_py.modules.dsv4.fp8 import (
                    _swa_kv_insert_triton as ins,
                )

                vs = f"dspark.commit.layer_{layer_idx}"
                comp = attn._build_swa_cp_byte_compaction(
                    slots, epb, vs, "skip_minus_one"
                )
                if comp is None:
                    raise RuntimeError(f"DSpark L{layer_idx}: compaction unavailable")
                kv_b = ctx_kv.reshape(-1, int(attn.head_dim)).to(torch.bfloat16)
                cpr, cps = int(attn._cp_ctx.cp_rank), int(attn._cp_ctx.cp_size)
                ikw = dict(full_entries_per_block=epb, cp_rank=cpr, cp_size=cps)
                raw = attn._pool_raw_u8(SWA_KV)
                ins.quantize_and_insert_k_cache_cp_byte_sliced(
                    kv_b, raw, slots, **ikw, compaction=comp
                )
            else:
                dkw = dict(kv=ctx_kv, slot_mapping=slots, swa_pool_3d=pool)
                bs, hd = int(context_positions.numel()), int(attn.head_dim)
                decode_write_swa_fp8(**dkw, bsz=bs, q_len=1, head_dim=hd)

    def map_commit_rows(self, starts, lengths, committed_ends, row_count: int, inputs):
        ai = primary_attention_inputs(inputs.attention_inputs, self.kv_cache)
        cp_info = ai.context_parallel_info if ai is not None else None
        pm = (
            optional_tensor(cp_info.prefill_qkv_padding_mask)
            if cp_info is not None
            else None
        )
        if (
            not self._dspark_commit_cp_enabled
            or cp_info is None
            or pm is None
            or not pm.numel()
        ):
            sa = (starts, lengths, committed_ends, row_count, inputs)
            return super().map_commit_rows(*sa)
        ckw = dict(
            prefix_lengths=optional_tensor(ai.prefix_lengths),
            prefix_lengths_host=cp_info.prefill_prefix_lengths_cpu,
            chunk_lengths_device=ai.input_lengths,
            kv_cache_sharded=self._dspark_kv_cache_sharded,
        )
        a = (cp_info, self.tp_size, self.tp_rank, row_count, committed_ends.device)
        cp_ctx = build_cp_context_for_forward(*a, **ckw)
        pos = cp_ctx.global_positions
        if int(pos.numel()) != int(row_count):
            raise RuntimeError(
                f"DSpark CP commit mismatch: {row_count} vs {int(pos.numel())}"
            )
        valid = cp_ctx.local_is_real.to(pos.device)
        z = torch.zeros_like(valid, dtype=torch.int32)
        req = cp_ctx.req_id_per_token if cp_ctx.req_id_per_token is not None else z
        req32 = torch.where(valid, req.to(device=pos.device, dtype=torch.int32), -1)
        pos32 = torch.where(valid, pos.to(torch.int32), -1)
        return req32.contiguous(), pos32.contiguous(), cp_ctx

    def commit_feature_rows(
        self,
        main_x,
        context_req_ids,
        context_positions,
        committed_ends,
        inputs,
        commit_ctx=None,
    ) -> None:
        bsz = int(committed_ends.numel())
        if bsz == 0 or int(main_x.shape[0]) == 0:
            return
        ai = inputs.attention_inputs
        bt = self._swa_block_table(ai, bsz)
        tpb = int(require_pool_tokens_per_block(self.kv_cache, tag=SWA_KV))
        ai_by_tag = as_attention_inputs_by_tag(ai, self.kv_cache)
        swa_ai = ai_by_tag[SWA_KV] if SWA_KV in ai_by_tag else None
        writer = create_write_cache_store_impl(swa_ai, self.kv_cache)
        g_req = _tp_all_gather(context_req_ids) if commit_ctx is not None else None
        g_pos = _tp_all_gather(context_positions) if commit_ctx is not None else None
        pslots, layers = None, self.v4.layers
        try:
            has_attn = bool(layers) and layers[0].attn is not None
        except AttributeError:
            has_attn = False
        if has_attn:
            sr = g_req if g_pos is not None else context_req_ids
            sp = g_pos if g_pos is not None else context_positions
            with self._swa_cache_bound(0, bt, cp_ctx=commit_ctx) as (_a0, epb0, _p0):
                sm = self._swa_slot_map(
                    bt, bsz, main_x.device, sr, sp, committed_ends, epb0, tpb
                )
                pslots = (epb0, sm)
        lr = _profiler.make_layer_forward_range()
        a0 = (main_x, context_req_ids, context_positions, committed_ends, bt, tpb, bsz)
        for lid in range(len(self.v4.layers)):
            with lr(lid):
                self._commit_layer_features(lid, *a0, g_req, g_pos, commit_ctx, pslots)
                if writer is not None:
                    writer(self.kv_cache.get_layer_cache(lid, SWA_KV))

    def _forward_dspark_attention(
        self,
        layer_idx,
        x,
        qpos,
        prefix_lengths,
        active_requests,
        block_table,
        tpb,
        graph_metadata,
        precomputed_meta=None,
    ) -> torch.Tensor:
        bsz, gamma, _ = x.shape
        if bsz == 0:
            return torch.empty_like(x)
        if block_table is None:
            raise RuntimeError("DSpark attention requires an SWA block table")
        with self._swa_cache_bound(layer_idx, block_table) as (attn, epb, pool):
            pf = qpos.reshape(-1)
            qkv = decode_compute_qkv(attn, x, pf, return_freqs_cis=False)
            ok_pm = precomputed_meta is not None and precomputed_meta[0] == epb
            fm = precomputed_meta[1] if ok_pm else None
            if fm is None and gamma == int(self._gen_num_per_cycle):
                fm = self._dspark_meta(
                    block_table, qpos, prefix_lengths, active_requests, epb, tpb
                )
            if fm is not None:
                qslots, gidx, tk_len = fm
            else:
                qids = torch.arange(bsz, device=x.device, dtype=torch.long)
                qslots = self._global_pool_slots(
                    block_table, qids.repeat_interleave(gamma), pf, epb, tpb
                )
                gidx, tk_len = self._build_noncausal_indices(
                    prefix_lengths, active_requests, block_table, epb, tpb
                )
            wkw = dict(kv=qkv.kv, slot_mapping=qslots, swa_pool_3d=pool, bsz=bsz)
            decode_write_swa_fp8(**wkw, q_len=gamma, head_dim=int(attn.head_dim))
            tk = int(gidx.shape[-1])
            skw = dict(batch_size=bsz, q_len=gamma, num_heads=int(attn.n_heads))
            smeta = get_or_build_sched_meta(
                graph_metadata, **skw, topk=tk, extra_attn_type=None
            )
            fkw = dict(q=qkv.q, kv_cache=pool, attn_sink=attn.attn_sink)
            tidx = gidx.view(bsz, gamma, tk).contiguous()
            out = attn._get_fp8_decode_op().forward(
                **fkw, sched_meta=smeta, topk_idxs=tidx, topk_length=tk_len
            )
            return decode_output_proj(
                attn, out, attn.freqs_cis, bsz, gamma, position_ids=pf
            )

    def _forward_layers(
        self,
        query_ids: torch.Tensor,
        query_positions: torch.Tensor,
        prefix_lengths: torch.Tensor,
        active_requests: torch.Tensor,
        block_table: Optional[torch.Tensor],
        tokens_per_block: int,
        graph_metadata: Any,
        expert_token_counts: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.v4.embed(query_ids).unsqueeze(2).repeat(1, 1, self.v4.hc_mult, 1)
        pmeta = None
        qa = (query_positions, prefix_lengths, active_requests)
        qb = (block_table, tokens_per_block, graph_metadata)
        bsz, gamma = int(query_positions.shape[0]), int(query_positions.shape[1])
        ok = (
            bsz > 0
            and block_table is not None
            and gamma == int(self._gen_num_per_cycle)
            and self.v4.layers
        )
        if ok:
            with self._swa_cache_bound(0, block_table) as (_a0, epb0, _p0):
                mm = self._dspark_meta(block_table, *qa, epb0, tokens_per_block)
                if mm is not None:
                    pmeta = (epb0, mm)
        lr = _profiler.make_layer_forward_range()
        for lid, layer in enumerate(self.v4.layers):
            with lr(lid):
                expert_load = expert_load_for_layer(expert_token_counts, lid)
                fn = lambda xp, lid=lid: self._forward_dspark_attention(
                    lid, xp, *qa, *qb, pmeta
                )
                h = layer.forward_decode(
                    h,
                    attn_metadata=None,
                    input_ids=query_ids,
                    attn_fn=fn,
                    expert_load=expert_load,
                )
        return h

    def forward_query_block(
        self,
        query_ids,
        query_positions,
        prefix_lengths,
        active_requests,
        inputs,
        fmha_impl,
    ) -> torch.Tensor:
        bsz = int(query_ids.shape[0])
        bt = self._swa_block_table(inputs.attention_inputs, bsz) if bsz > 0 else None
        tpb = int(require_pool_tokens_per_block(self.kv_cache, tag=SWA_KV))
        gm = (
            fmha_impl
            if fmha_impl is not None and fmha_impl.sched_meta_cache is not None
            else _DSparkDecodeMeta()
        )
        return self._forward_layers(
            query_ids,
            query_positions,
            prefix_lengths,
            active_requests,
            bt,
            tpb,
            gm,
            expert_token_counts=inputs.expert_token_counts,
        )

    def compute_draft_hidden_states(self, hidden: torch.Tensor) -> torch.Tensor:
        rows = int(hidden.shape[0]) * int(hidden.shape[1])
        hh = self.v4._hc_head_reduce(hidden).reshape(rows, int(self._v4_args.dim))
        norm = self.v4.norm
        is_cu = (
            self.use_inplace_cuda_rmsnorm
            and type(norm).__name__ == "RMSNorm"
            and type(norm).__module__.endswith(".cuda.norm")
        )
        if is_cu and hh.is_cuda and hh.is_contiguous() and hh.numel() > 0:
            return norm(hh, output=hh)
        return norm(hh)

    def _forward_device(self) -> torch.device:
        if self.v4 is None:
            raise RuntimeError("DeepSeekV4DSparkModel is not initialized")
        if self._commit_only_prefill:
            if self.main_proj is None:
                raise RuntimeError("DSpARK commit-only model has no main_proj")
            dev = self.main_proj.weight.device
        else:
            dev = self.v4.embed.weight.device
        if self.kv_cache is not None and not self.fp8_kv_cache:
            raise RuntimeError("DeepSeekV4DSparkModel currently requires FP8 KV cache")
        return dev

    @torch.inference_mode()
    def forward_propose(self, inputs: PyModelInputs, fmha_impl: Any = None):
        dev = self._forward_device()
        if self.kv_cache is None:
            g = self._gen_num_per_cycle
            n = max((int(inputs.input_ids.numel()) + g - 1) // g, 1)
            return self.dspark_empty_outputs(n, dev)
        if self._commit_only_prefill:
            raise RuntimeError("DSpARK PREFILL commit-only cannot forward_propose")
        return self.run_propose_step(inputs, fmha_impl, dev)

    @torch.inference_mode()
    def forward_commit(self, inputs: PyModelInputs, fmha_impl: Any = None):
        del fmha_impl
        if inputs.expert_token_counts is not None:
            raise RuntimeError(
                "DSpARK commit does not execute MoE expert load recording"
            )
        dev = self._forward_device()
        if self.kv_cache is None:
            z = torch.zeros(
                (0, int(self._v4_args.dim)), dtype=torch.bfloat16, device=dev
            )
            return PyModelOutputs(z)
        return self.run_commit_step(inputs, dev)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None):
        raise RuntimeError(
            "DeepSeekV4DSparkModel requires forward_propose/forward_commit"
        )


__all__ = ["DeepSeekV4DSparkModel"]
