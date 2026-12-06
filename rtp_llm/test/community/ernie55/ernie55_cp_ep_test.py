"""ERNIE-5.5 CP+EP prefill, DP+EP + CUDA Graph + ECHO MTP + idle-DP-rank unit & 2-GPU tests."""

from __future__ import annotations

import copy
from datetime import timedelta
import os
import tempfile
import time
import traceback
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

mp.set_sharing_strategy("file_system")

import rtp_llm.models_py.distributed.collective_torch as collective_torch
from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    destroy_distributed_environment,
    init_distributed_environment,
)
from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model, Ernie55MtpModel
from rtp_llm.models_py.modules.dsv41.cp import (
    CPVarlenAsyncHandle,
    CPVarlenAsyncWorkspace,
    _cp_restore_gathered_full_2d,
    build_cp_context_for_forward,
    cp_all_gather_full_varlen,
    cp_all_gather_full_varlen_async,
    cp_wait_gather_full_varlen,
)
from rtp_llm.models_py.modules.ernie55.decode.forward import _parse_decode_batch
from rtp_llm.models_py.modules.ernie55.paged_pools import parse_prefill_inputs
from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
    build_fused_decode_meta,
    build_fused_prefill_meta,
)
from rtp_llm.models_py.modules.ernie55.transformer import Ernie55Transformer
from rtp_llm.ops import CPRotateMethod, NcclCommConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import (
    PyAttentionInputs,
    PyContextParallelParams,
    PyModelInputs,
)
from rtp_llm.test.community.ernie55.fake_kv_cache import (
    D_TAGS,
    H_TAGS,
    FakeKVCache,
    FakeRequest,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    build_full_model_weights as _build_full_model_weights,
    cosine_sim as _cosine_sim,
    find_free_port as _find_free_port,
    model_config_from_args as _model_config_from_args,
)
from rtp_llm.utils.model_weight import W


def _clone_mw(mw: SimpleNamespace, device: torch.device) -> SimpleNamespace:
    def _mv(obj):
        match obj:
            case torch.Tensor():
                return obj.detach().clone().to(device)
            case dict():
                return {k: _mv(v) for k, v in obj.items()}
            case list():
                return [_mv(x) for x in obj]
            case _:
                return obj

    return SimpleNamespace(
        global_weights=_mv(mw.global_weights),
        weights=_mv(mw.weights),
    )


def _build_zigzag_plan(
    lengths: List[int], cp_size: int
) -> Tuple[List[List[int]], torch.Tensor, torch.Tensor, int]:
    """Construct C++ ZigzagProcessor-identical split + padding_mask + restore_indice."""
    per_rank_chunks: List[List[int]] = [[] for _ in range(cp_size)]
    full_mask_parts: List[torch.Tensor] = []
    per_rank_global_slots: List[List[int]] = [[] for _ in range(cp_size)]
    offset = 0
    for L in lengths:
        chunk = ((L + 2 * cp_size - 1) // (2 * cp_size)) * 2
        pair = chunk // 2
        padded = chunk * cp_size
        mask_b = torch.zeros(padded, dtype=torch.int32)
        mask_b[:L] = 1
        full_mask_parts.append(mask_b)
        for r in range(cp_size):
            front_start = r * pair
            back_start = padded - (r + 1) * pair
            tok_idxs = list(range(front_start, front_start + pair)) + list(
                range(back_start, back_start + pair)
            )
            per_rank_chunks[r].append(chunk)
            per_rank_global_slots[r].extend([offset + idx for idx in tok_idxs])
        offset += padded

    mask = torch.cat(full_mask_parts)
    # restore_indice maps gathered rank-major concat position -> global padded position,
    # Wait: dsv41.cp expects restore_indice[global_padded_pos] == gathered_flat_idx!
    gathered_to_global: List[int] = []
    for r in range(cp_size):
        gathered_to_global.extend(per_rank_global_slots[r])
    padded_total = int(mask.numel())
    restore = torch.zeros(padded_total, dtype=torch.int32)
    for g_idx, pad_pos in enumerate(gathered_to_global):
        restore[pad_pos] = g_idx
    return per_rank_chunks, mask, restore, padded_total


def _slice_rank_zigzag_tokens(
    global_ids_list: List[torch.Tensor], cp_size: int, cp_rank: int
) -> Tuple[torch.Tensor, List[int]]:
    chunks: List[torch.Tensor] = []
    chunk_lens: List[int] = []
    for ids_b in global_ids_list:
        L = int(ids_b.numel())
        chunk = ((L + 2 * cp_size - 1) // (2 * cp_size)) * 2
        pair = chunk // 2
        padded = chunk * cp_size
        pad_toks = torch.zeros(padded, dtype=ids_b.dtype)
        pad_toks[:L] = ids_b
        f0 = cp_rank * pair
        b0 = padded - (cp_rank + 1) * pair
        chunks.append(torch.cat([pad_toks[f0 : f0 + pair], pad_toks[b0 : b0 + pair]]))
        chunk_lens.append(chunk)
    return torch.cat(chunks), chunk_lens


def _make_cp_info(
    actual_lengths: List[int],
    cp_size: int,
    cp_rank: int,
    device: torch.device,
) -> Tuple[PyContextParallelParams, List[List[int]]]:
    per_rank_chunks, mask, restore, _ = _build_zigzag_plan(actual_lengths, cp_size)
    shuf_parts: List[torch.Tensor] = []
    for b, L in enumerate(actual_lengths):
        chunk = per_rank_chunks[cp_rank][b]
        pair = chunk // 2
        padded = chunk * cp_size
        f0 = cp_rank * pair
        b0 = padded - (cp_rank + 1) * pair
        shuf_parts.append(
            torch.cat(
                [
                    torch.arange(f0, f0 + pair, dtype=torch.int32),
                    torch.arange(b0, b0 + pair, dtype=torch.int32),
                ]
            )
        )
    shuf = torch.cat(shuf_parts)
    info = PyContextParallelParams()
    info.prefill_cp_chunk_lengths = torch.tensor(
        per_rank_chunks[cp_rank], dtype=torch.int32
    )
    info.prefill_qkv_padding_mask_cpu = mask
    info.prefill_qkv_restore_indice_cpu = restore
    info.prefill_qkv_padding_mask = mask.to(device)
    info.prefill_qkv_restore_indice = restore.to(device)
    info.prefill_shuffle_indices = shuf.to(device)
    info.prefill_actual_input_lengths_cpu = torch.tensor(
        actual_lengths, dtype=torch.int32
    )
    return info, per_rank_chunks


def _make_attn_inputs(
    cache: FakeKVCache,
    reqs: List[FakeRequest],
    *,
    is_prefill: bool,
    input_lengths: List[int],
    prefix_lengths: List[int],
    device: torch.device,
    cp_info: Optional[PyContextParallelParams] = None,
    combo_pos: Optional[torch.Tensor] = None,
    is_target_verify: bool = False,
) -> Dict[str, PyAttentionInputs]:
    by_tag: Dict[str, PyAttentionInputs] = {}
    B = len(reqs)
    cu = [0]
    for L in input_lengths:
        cu.append(cu[-1] + L)
    for tag in cache.group_tags:
        a = PyAttentionInputs()
        a.is_prefill = is_prefill
        a.is_target_verify = is_target_verify
        if B > 0:
            a.input_lengths = torch.tensor(input_lengths, dtype=torch.int32)
            a.prefix_lengths = torch.tensor(prefix_lengths, dtype=torch.int32)
            a.sequence_lengths = torch.tensor(prefix_lengths, dtype=torch.int32)
            a.cu_seqlens = torch.tensor(cu, dtype=torch.int32)
            max_cols = max((len(r.tables[tag]) for r in reqs), default=1)
            padded_rows = [
                r.tables[tag] + [0] * (max_cols - len(r.tables[tag])) for r in reqs
            ]
            a.kv_cache_kernel_block_id = torch.tensor(padded_rows, dtype=torch.int32)
            a.kv_cache_kernel_block_id_device = a.kv_cache_kernel_block_id.to(device)
            a.kv_cache_block_id = a.kv_cache_kernel_block_id
            a.kv_cache_block_id_device = a.kv_cache_kernel_block_id_device
        else:
            a.input_lengths = torch.zeros(0, dtype=torch.int32)
            a.prefix_lengths = torch.zeros(0, dtype=torch.int32)
            a.sequence_lengths = torch.zeros(0, dtype=torch.int32)
            a.cu_seqlens = torch.zeros(1, dtype=torch.int32)
        if cp_info is not None:
            a.context_parallel_info = cp_info
        if combo_pos is not None:
            a.combo_position_ids = combo_pos.clone()
        by_tag[tag] = a
    return by_tag


def _worker_cp2_ep2_oracle(
    local_rank: int,
    payload_path: str,
    out_dir: str,
    queue: mp.Queue,
) -> None:
    try:
        torch.cuda.set_device(local_rank)
        device0 = torch.device(f"cuda:{local_rank}")
        weights_cpu, prompt_batches = torch.load(payload_path, weights_only=False)
        t_args, t_mw, m_args, m_mw = weights_cpu
        t_cfg = _model_config_from_args(t_args)
        m_cfg = _model_config_from_args(m_args)
        t_mw0 = _clone_mw(t_mw, device0)
        m_mw0 = _clone_mw(m_mw, device0)
        oracle_t = Ernie55Model(t_cfg, None, t_mw0, None, max_generate_batch_size=8)
        oracle_m = Ernie55MtpModel(m_cfg, None, m_mw0, None, max_generate_batch_size=8)
        o_cache = FakeKVCache([H_TAGS, D_TAGS], 2, 24, device0, t_args)
        om_cache = FakeKVCache([D_TAGS], 2, 24, device0, m_args)
        oracle_t.initialize(SimpleNamespace(kv_cache=o_cache, is_speculative=True))
        oracle_m.initialize(SimpleNamespace(kv_cache=om_cache, is_speculative=True))

        o_reqs = [FakeRequest(o_cache) for _ in range(2)]
        om_reqs = [FakeRequest(om_cache) for _ in range(2)]
        oracle_outputs = []
        for ids_list, prefix_lens, _ in prompt_batches:
            B = len(ids_list)
            lens = [int(x.numel()) for x in ids_list]
            for b in range(B):
                o_reqs[b].ensure(prefix_lens[b] + lens[b])
                om_reqs[b].ensure(prefix_lens[b] + lens[b])
            flat_ids = torch.cat(ids_list).to(device0)
            attn_t = _make_attn_inputs(
                o_cache,
                o_reqs[:B],
                is_prefill=True,
                input_lengths=lens,
                prefix_lengths=prefix_lens,
                device=device0,
            )
            out_t = oracle_t.forward(
                PyModelInputs(input_ids=flat_ids, attention_inputs=attn_t)
            )
            shifted = torch.cat([torch.roll(x, shifts=-1) for x in ids_list]).to(device0)
            attn_m = _make_attn_inputs(
                om_cache,
                om_reqs[:B],
                is_prefill=True,
                input_lengths=lens,
                prefix_lengths=prefix_lens,
                device=device0,
            )
            out_m = oracle_m.forward(
                PyModelInputs(
                    input_ids=shifted,
                    input_hiddens=out_t.mtp_target_hidden_states,
                    attention_inputs=attn_m,
                )
            )
            ends = [sum(lens[: b + 1]) - 1 for b in range(B)]
            oracle_draft_last = out_m.mtp_target_hidden_states[ends].detach().cpu()
            d_valid_bytes = o_cache.eb["d_kv"] * o_cache.entry_bytes["d_kv"]
            h_valid_bytes = o_cache.eb["hca_kv"] * o_cache.entry_bytes["hca_kv"]
            o_blk0_d = o_cache.pools[(1, "d_kv")][o_reqs[0].tables["d_kv"][0]][:d_valid_bytes].detach().cpu()
            o_blk0_h = o_cache.pools[(0, "hca_kv")][o_reqs[0].tables["hca_kv"][0]][:h_valid_bytes].detach().cpu()
            oracle_outputs.append(
                (out_t.hidden_states.detach().cpu(), oracle_draft_last, o_blk0_d, o_blk0_h)
            )
        torch.cuda.synchronize(device0)
        torch.save(oracle_outputs, os.path.join(out_dir, "oracle_cp2_ep2.pt"))
    except Exception:
        queue.put(("error", local_rank, traceback.format_exc()))
        raise


def _worker_cp_ep_and_dp_ep(
    rank: int,
    world_size: int,
    base_port: int,
    payload_path: str,
    out_dir: str,
    queue: mp.Queue,
) -> None:
    try:
        weights_cpu, prompt_batches = torch.load(payload_path, weights_only=False)
        local_rank = rank
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        try:
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{base_port}",
                world_size=world_size,
                rank=rank,
                device_id=device,
                timeout=timedelta(seconds=120),
            )
        except TypeError:
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{base_port}",
                world_size=world_size,
                rank=rank,
                timeout=timedelta(seconds=120),
            )
        collective_torch._group_map[Group.WORLD] = dist.group.WORLD
        pc = ParallelismConfig()
        pc.world_rank = rank
        pc.world_size = world_size
        pc.local_rank = local_rank
        pc.local_world_size = world_size
        pc.tp_size = world_size
        pc.tp_rank = rank
        pc.dp_size = 1
        pc.dp_rank = 0
        pc.ep_size = world_size
        pc.ep_rank = rank
        pc.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        pc.prefill_cp_config.kv_cache_sharded = False

        nccl_cfg = NcclCommConfig(
            nccl_ip="127.0.0.1",
            tp_nccl_port=base_port + 1,
            dp_tp_nccl_port=base_port + 2,
            ffn_tp_nccl_port=base_port + 3,
        )
        init_distributed_environment(
            pc,
            nccl_comm_config=nccl_cfg,
            nccl_init_port=base_port,
            backend="nccl",
            timeout=60,
        )
        worker_results: Dict[str, object] = {"cp_steps": {}}

        t_args_cpu, t_mw_cpu, m_args_cpu, m_mw_cpu = weights_cpu
        t_cfg = _model_config_from_args(t_args_cpu)
        m_cfg = _model_config_from_args(m_args_cpu)
        t_mw = _clone_mw(t_mw_cpu, device)
        m_mw = _clone_mw(m_mw_cpu, device)

        model = Ernie55Model(t_cfg, pc, t_mw, None, max_generate_batch_size=8)
        mtp = Ernie55MtpModel(m_cfg, pc, m_mw, None, max_generate_batch_size=8)

        num_blocks = 24
        t_cache = FakeKVCache(
            [H_TAGS, D_TAGS],
            2,
            num_blocks,
            device,
            t_args_cpu,
        )
        m_cache = FakeKVCache(
            [D_TAGS], 2, num_blocks, device, m_args_cpu
        )
        model.initialize(SimpleNamespace(kv_cache=t_cache, is_speculative=True))
        mtp.initialize(SimpleNamespace(kv_cache=m_cache, is_speculative=True))
        assert model.has_mtp_hidden_buffer()

        reqs = [FakeRequest(t_cache) for _ in range(2)]
        m_reqs = [FakeRequest(m_cache) for _ in range(2)]

        # 1) CP+EP prefill parity checks across prefix + ragged B=2
        for step_idx, (ids_list, prefix_lens, ref_ids_packed) in enumerate(prompt_batches):
            B = len(ids_list)
            actual_lens = [int(x.numel()) for x in ids_list]
            for b in range(B):
                reqs[b].ensure(prefix_lens[b] + actual_lens[b])
                m_reqs[b].ensure(prefix_lens[b] + actual_lens[b])

            cp_info, per_rank_chunks = _make_cp_info(actual_lens, world_size, rank, device)
            local_ids, _ = _slice_rank_zigzag_tokens(ids_list, world_size, rank)
            local_ids_dev = local_ids.to(device=device, dtype=torch.int32)

            attn_t = _make_attn_inputs(
                t_cache,
                reqs[:B],
                is_prefill=True,
                input_lengths=per_rank_chunks[rank],
                prefix_lengths=prefix_lens,
                device=device,
                cp_info=cp_info,
            )
            out_t = model.forward(PyModelInputs(input_ids=local_ids_dev, attention_inputs=attn_t))
            assert out_t.mtp_target_hidden_states is not None

            # Verify MTP draft prefill + get_mtp_last_hidden_states + non-corruption of zigzag combo_pos
            shifted_ids = [
                torch.roll(x, shifts=-1) for x in ids_list
            ]
            draft_local_ids, _ = _slice_rank_zigzag_tokens(shifted_ids, world_size, rank)
            draft_combo = torch.cat(
                [torch.arange(P + 1, P + L + 1, dtype=torch.int32) for L, P in zip(actual_lens, prefix_lens)]
            )
            zigzag_combo, _ = _slice_rank_zigzag_tokens(
                [draft_combo[sum(actual_lens[:b]) : sum(actual_lens[: b + 1])] for b in range(B)],
                world_size,
                rank,
            )
            zigzag_combo_orig = zigzag_combo.clone().to(device)
            attn_m = _make_attn_inputs(
                m_cache,
                m_reqs[:B],
                is_prefill=True,
                input_lengths=per_rank_chunks[rank],
                prefix_lengths=prefix_lens,
                device=device,
                cp_info=cp_info,
                combo_pos=zigzag_combo_orig,
            )
            mtp.forward(
                PyModelInputs(
                    input_ids=draft_local_ids.to(device=device, dtype=torch.int32),
                    input_hiddens=out_t.mtp_target_hidden_states,
                    attention_inputs=attn_m,
                )
            )
            # Zigzag combo_position_ids must not be corrupted by non-CP normalization
            anchor_m = next(iter(attn_m.values()))
            assert torch.equal(anchor_m.combo_position_ids, zigzag_combo_orig)

            # Gather full unpadded hidden & mtp last hidden for comparison
            cp_ctx = build_cp_context_for_forward(
                cp_info,
                cp_size=world_size,
                cp_rank=rank,
                num_tokens=int(local_ids_dev.numel()),
                device=device,
                prefix_lengths=torch.tensor(prefix_lens, dtype=torch.long, device=device),
                prefix_lengths_host=torch.tensor(prefix_lens, dtype=torch.long),
            )
            full_hidden = cp_all_gather_full_varlen(out_t.hidden_states, cp_ctx).cpu()
            draft_last_t = mtp.get_mtp_last_hidden_states(B)
            assert draft_last_t is not None, "get_mtp_last_hidden_states returned None on CP prefill"
            draft_last = draft_last_t.cpu()
            assert tuple(draft_last.shape) == (B, m_args_cpu.hc_mult * m_args_cpu.dim)

            d_valid_bytes = t_cache.eb["d_kv"] * t_cache.entry_bytes["d_kv"]
            h_valid_bytes = t_cache.eb["hca_kv"] * t_cache.entry_bytes["hca_kv"]
            blk0_d = t_cache.pools[(1, "d_kv")][reqs[0].tables["d_kv"][0]][:d_valid_bytes].detach().cpu().clone()
            blk0_h = t_cache.pools[(0, "hca_kv")][reqs[0].tables["hca_kv"][0]][:h_valid_bytes].detach().cpu().clone()
            worker_results["cp_steps"][step_idx] = (
                full_hidden.clone(),
                draft_last.clone(),
                blk0_d,
                blk0_h,
            )

        # 2) Idle DP rank (T == 0) collective test using Stage (world) EP=2 dispatcher on fused transformer
        # Simulate rank 0 having T=2 decode tokens while rank 1 has T=0 tokens!
        dp_t_args = copy.deepcopy(t_args_cpu)
        dp_t_args.cp_size = 1
        dp_t_args.cp_rank = 0
        dp_t_args.dp_size = world_size
        dp_t_args.dp_rank = rank
        dp_t_args.ep_size = world_size
        dp_t_args.ep_rank = rank
        dp_t_tr = Ernie55Transformer(
            dp_t_args,
            _clone_mw(t_mw_cpu, device),
            use_fused=True,
            max_generate_batch_size=4,
            max_q_len=4,
        )
        dp_model = SimpleNamespace(
            kv_cache=t_cache,
            transformer=dp_t_tr,
            args=dp_t_args,
            _capture_mtp_target_hidden=False,
            _cp_enabled=False,
            _mtp_target_hidden_states=None,
            _last_cp_prefill_ctx=None,
            _build_prepare_streams_fn=lambda _inputs: None,
        )
        if rank == 0:
            dec_reqs = [reqs[0]]
            dec_reqs[0].ensure(387)
            dec_attn = _make_attn_inputs(
                t_cache,
                dec_reqs,
                is_prefill=False,
                input_lengths=[1],
                prefix_lengths=[386],
                device=device,
            )
            dec_ids = torch.tensor([11], dtype=torch.int32, device=device)
        else:
            dec_attn = _make_attn_inputs(
                t_cache,
                [],
                is_prefill=False,
                input_lengths=[],
                prefix_lengths=[],
                device=device,
            )
            dec_ids = torch.zeros(0, dtype=torch.int32, device=device)

        dec_out = Ernie55Model.forward(
            dp_model, PyModelInputs(input_ids=dec_ids, attention_inputs=dec_attn)
        )
        if rank == 0:
            assert dec_out.hidden_states.shape == (1, dp_t_args.dim)
            worker_results["idle_dp_decode"] = dec_out.hidden_states.detach().cpu().clone()
        else:
            assert dec_out.hidden_states.shape == (0, dp_t_args.dim)

        # Also test T == 0 in non-graph prefill on rank 1 while rank 0 runs prefill
        if rank == 0:
            pre_req = FakeRequest(t_cache)
            pre_req.ensure(6)
            pre_attn = _make_attn_inputs(
                t_cache,
                [pre_req],
                is_prefill=True,
                input_lengths=[6],
                prefix_lengths=[0],
                device=device,
            )
            pre_ids = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32, device=device)
        else:
            pre_attn = _make_attn_inputs(
                t_cache,
                [],
                is_prefill=True,
                input_lengths=[],
                prefix_lengths=[],
                device=device,
            )
            pre_ids = torch.zeros(0, dtype=torch.int32, device=device)

        pre_out = Ernie55Model.forward(
            dp_model, PyModelInputs(input_ids=pre_ids, attention_inputs=pre_attn)
        )
        if rank == 0:
            assert pre_out.hidden_states.shape == (6, dp_t_args.dim)
            worker_results["idle_dp_prefill"] = pre_out.hidden_states.detach().cpu().clone()
        else:
            assert pre_out.hidden_states.shape == (0, dp_t_args.dim)

        out_file = os.path.join(out_dir, f"rank_{rank}.pt")
        tmp_file = out_file + ".tmp"
        torch.save(worker_results, tmp_file)
        os.replace(tmp_file, out_file)

        dist.barrier(device_ids=[local_rank])
        destroy_distributed_environment()
    except Exception:
        queue.put(("error", rank, traceback.format_exc()))
        raise


def _preview_run_case_sequence(
    model, cache, t_args_cpu, seqs_cpu: dict, device: torch.device, *, cp_size: int, cp_rank: int
) -> dict:
    dim = int(t_args_cpu.dim)

    def _slice_zigzag(ids_1d: torch.Tensor):
        if cp_size <= 1:
            return ids_1d.to(device), None, [int(ids_1d.numel())]
        L = int(ids_1d.numel())
        m = 2 * cp_size
        L_pad = ((L + m - 1) // m) * m
        chunk = L_pad // cp_size
        half = chunk // 2
        idx_list = list(range(cp_rank * half, (cp_rank + 1) * half)) + list(
            range(L_pad - (cp_rank + 1) * half, L_pad - cp_rank * half)
        )
        vals = [int(ids_1d[i].item()) if i < L else 0 for i in idx_list]
        cp_info, per_rank_chunks = _make_cp_info([L], cp_size, cp_rank, device)
        return torch.tensor(vals, dtype=torch.int32, device=device), cp_info, per_rank_chunks[cp_rank]

    def _restore_hidden(h_local: torch.Tensor, L: int, cp_info):
        if cp_size <= 1:
            return h_local
        ctx = build_cp_context_for_forward(cp_info, cp_size, cp_rank, int(h_local.shape[0]), device)
        full = cp_all_gather_full_varlen(h_local.contiguous(), ctx)
        return full[:L].contiguous()

    out_map = {}
    cases = [
        ("s0_2056", seqs_cpu["ids_2056"], 0, None),
        ("s1_6", seqs_cpu["ids_6"], 0, None),
        ("s2_528", seqs_cpu["ids_528"], 0, None),
        ("s3_p512_c16", seqs_cpu["ids_p512_c16"], 512, "s2_528"),
        ("s4_p2048_c8", seqs_cpu["ids_p2048_c8"], 2048, "s0_2056"),
    ]
    reqs = {}
    for name, seq_ids, P, share_from in cases:
        L = int(seq_ids.numel())
        req = FakeRequest(cache)
        if share_from is not None:
            req.share_prefix_from(reqs[share_from], P // 256)
        req.ensure(P + L)
        reqs[name] = req
        local_ids, cp_info, chunk_lens = _slice_zigzag(seq_ids)
        if cp_info is not None:
            cp_info.prefill_prefix_lengths_cpu = torch.tensor([P], dtype=torch.int32)
        attn_in = _make_attn_inputs(
            cache,
            [req],
            is_prefill=True,
            input_lengths=chunk_lens,
            prefix_lengths=[P],
            device=device,
            cp_info=cp_info,
        )
        with torch.inference_mode():
            out = model.forward(PyModelInputs(input_ids=local_ids, attention_inputs=attn_in))
            aux_local = model.get_mtp_target_hidden_states(int(local_ids.numel()))
        h_full = _restore_hidden(out.hidden_states, L, cp_info)
        layer_outs = {
            lid: _restore_hidden(
                aux_local[:, lid * dim : (lid + 1) * dim].contiguous(),
                L,
                cp_info,
            ).cpu()
            for lid in (0, 1, 2)
        }
        logits_last = model.forward_post_layers(h_full[-1:].contiguous()).detach().cpu()
        out_map[name] = {
            "hidden": h_full.detach().cpu(),
            "logits_last": logits_last,
            "layers": layer_outs,
            "d_kv_blk": cache.pools[(2, "d_kv")][req.tables["d_kv"][0]].clone().cpu(),
        }
    return out_map


def _worker_preview_oracle(rank: int, payload_path: str, tmp_dir: str, queue) -> None:
    # _CPP_H_COMP_POOL_CHUNK vs Triton 1-BF16-ULP parity (atol=4e-3) is covered
    # in ernie55_sparse_attn_test.py; align to Triton here to isolate CP2+EP2
    # distributed parity across synthetic MXFP4 MoE layers under tight gates.
    from rtp_llm.models_py.modules.ernie55.sparse_attn import fused_h_attn

    prev_cpp_comp_pool = fused_h_attn._CPP_H_COMP_POOL_CHUNK
    fused_h_attn._CPP_H_COMP_POOL_CHUNK = None
    try:
        t_args_cpu, mw_cpu, seqs_cpu = torch.load(payload_path, weights_only=False)
        from rtp_llm.test.community.ernie55.synth_fixtures import (
            preview_model_config_from_args as _preview_model_config_from_args,
        )

        torch.cuda.set_device(0)
        dev0 = torch.device("cuda", 0)
        t_cfg = _preview_model_config_from_args(t_args_cpu)
        t_cfg.capture_aux_hidden_layer_ids = [0, 1, 2]
        res0 = {}
        with torch.cuda.device(dev0):
            for fp8_kv in (False, True):
                t_mw0 = _clone_mw(mw_cpu, dev0)
                tags = [H_TAGS if t_args_cpu.is_h_layer(i) else D_TAGS for i in range(3)]
                cache0 = FakeKVCache(
                    tags,
                    2,
                    96,
                    dev0,
                    t_args_cpu,
                    d_kv_entry_bytes=(656 if fp8_kv else None),
                    stride_pad=(0 if fp8_kv else 96),
                )
                m0 = Ernie55Model(t_cfg, None, t_mw0, None, max_generate_batch_size=8)
                m0.initialize(SimpleNamespace(kv_cache=cache0, is_speculative=False))
                res0[fp8_kv] = _preview_run_case_sequence(
                    m0, cache0, t_args_cpu, seqs_cpu, dev0, cp_size=1, cp_rank=0
                )
                del m0, cache0, t_mw0
            torch.cuda.synchronize(dev0)
        torch.save(res0, os.path.join(tmp_dir, "oracle_res.pt"))
    except Exception:
        queue.put(("error", rank, traceback.format_exc()))
        raise
    finally:
        fused_h_attn._CPP_H_COMP_POOL_CHUNK = prev_cpp_comp_pool


def _worker_preview_cp_ep(
    rank: int, port: int, payload_path: str, tmp_dir: str, queue
) -> None:
    # See _worker_preview_oracle: align H comp-pool to Triton inside this parity test.
    from rtp_llm.models_py.modules.ernie55.sparse_attn import fused_h_attn

    prev_cpp_comp_pool = fused_h_attn._CPP_H_COMP_POOL_CHUNK
    fused_h_attn._CPP_H_COMP_POOL_CHUNK = None
    try:
        t_args_cpu, mw_cpu, seqs_cpu = torch.load(payload_path, weights_only=False)
        from rtp_llm.test.community.ernie55.synth_fixtures import (
            preview_model_config_from_args as _preview_model_config_from_args,
        )

        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        t_cfg = _preview_model_config_from_args(t_args_cpu)
        t_cfg.capture_aux_hidden_layer_ids = [0, 1, 2]
        with torch.cuda.device(dev):
            pc = ParallelismConfig()
            pc.tp_size = 2
            pc.tp_rank = rank
            pc.ep_size = 2
            pc.ep_rank = rank
            pc.dp_size = 1
            pc.dp_rank = 0
            pc.ffn_tp_size = 2
            pc.ffn_tp_rank = rank
            pc.world_size = 2
            pc.world_rank = rank
            pc.local_rank = rank
            pc.local_world_size = 2
            pc.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
            pc.prefill_cp_config.kv_cache_sharded = False
            nccl_cfg = NcclCommConfig(
                nccl_ip="127.0.0.1",
                tp_nccl_port=port + 1,
                dp_tp_nccl_port=port + 2,
                ffn_tp_nccl_port=port + 3,
            )
            init_distributed_environment(
                pc, nccl_comm_config=nccl_cfg, nccl_init_port=port, backend="nccl", timeout=60
            )
            res_rank = {}
            for fp8_kv in (False, True):
                t_mw_r = _clone_mw(mw_cpu, dev)
                half_v = int(t_mw_r.global_weights[W.lm_head].shape[0]) // 2
                t_mw_r.global_weights[W.lm_head] = (
                    t_mw_r.global_weights[W.lm_head][rank * half_v : (rank + 1) * half_v]
                    .contiguous()
                )
                tags = [H_TAGS if t_args_cpu.is_h_layer(i) else D_TAGS for i in range(3)]
                cache_r = FakeKVCache(
                    tags,
                    2,
                    96,
                    dev,
                    t_args_cpu,
                    d_kv_entry_bytes=(656 if fp8_kv else None),
                    stride_pad=(0 if fp8_kv else 96),
                )
                mr = Ernie55Model(t_cfg, pc, t_mw_r, None, max_generate_batch_size=8)
                mr.initialize(SimpleNamespace(kv_cache=cache_r, is_speculative=False))
                res_rank[fp8_kv] = _preview_run_case_sequence(
                    mr, cache_r, t_args_cpu, seqs_cpu, dev, cp_size=2, cp_rank=rank
                )
                del mr, cache_r, t_mw_r
            if rank == 0:
                torch.save(res_rank, os.path.join(tmp_dir, "cp_res.pt"))
            dist.barrier(device_ids=[rank])
            destroy_distributed_environment()
    except Exception:
        queue.put(("error", rank, traceback.format_exc()))
        raise
    finally:
        fused_h_attn._CPP_H_COMP_POOL_CHUNK = prev_cpp_comp_pool


def _run_mp_spawn(
    test_case: unittest.TestCase,
    fn,
    args,
    *,
    nprocs: int,
    timeout_s: float,
    timeout_msg: str,
    queue,
    kill_on_exit: bool = True,
) -> None:
    spawn_ctx = mp.spawn(fn, args=args, nprocs=nprocs, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not spawn_ctx.join(timeout=1.0):
            if time.monotonic() >= deadline:
                while not queue.empty():
                    item = queue.get_nowait()
                    if item[0] == "error":
                        test_case.fail(f"Worker rank {item[1]} failed:\n{item[2]}")
                raise TimeoutError(timeout_msg)
    finally:
        for p in spawn_ctx.processes:
            if p.is_alive():
                p.terminate()
        if kill_on_exit:
            for p in spawn_ctx.processes:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=2.0)

    while not queue.empty():
        item = queue.get_nowait()
        if item[0] == "error":
            test_case.fail(f"Worker rank {item[1]} failed:\n{item[2]}")


class Ernie55CpEpUnitTest(unittest.TestCase):
    def test_cp_tp_guardrails(self):
        t_args, t_mw, _, _ = _build_full_model_weights(torch.device("cpu"), max_seq_len=512)
        t_cfg = _model_config_from_args(t_args)

        # 1) tp_size > 1 WITHOUT CP -> fail loud ERNIE55_TP_SHARDING_UNSUPPORTED
        pc_bad = ParallelismConfig()
        pc_bad.tp_size = 2
        pc_bad.ep_size = 2
        with self.assertRaisesRegex(ValueError, "ERNIE55_TP_SHARDING_UNSUPPORTED"):
            Ernie55Model(t_cfg, pc_bad, t_mw, None, max_generate_batch_size=4)

        # 2) attn_tp_size > 1 -> fail loud ERNIE55_TP_SHARDING_UNSUPPORTED
        pc_bad_attn = SimpleNamespace(
            tp_size=2,
            tp_rank=0,
            dp_size=1,
            dp_rank=0,
            ep_size=2,
            ep_rank=0,
            local_rank=0,
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: True, kv_cache_sharded=False),
            get_attn_tp_size=lambda: 2,
        )
        with self.assertRaisesRegex(ValueError, "ERNIE55_TP_SHARDING_UNSUPPORTED"):
            Ernie55Model(t_cfg, pc_bad_attn, t_mw, None, max_generate_batch_size=4)

        # 3) cp_enabled + kv_cache_sharded=True -> fail loud ERNIE55_CP_SHARDED_KV_UNSUPPORTED
        pc_sharded = ParallelismConfig()
        pc_sharded.tp_size = 2
        pc_sharded.ep_size = 2
        pc_sharded.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        pc_sharded.prefill_cp_config.kv_cache_sharded = True
        with self.assertRaisesRegex(ValueError, "ERNIE55_CP_SHARDED_KV_UNSUPPORTED"):
            Ernie55Model(t_cfg, pc_sharded, t_mw, None, max_generate_batch_size=4)

        # 4) cp_enabled + kv_cache_sharded=False + attn_tp_size=1 -> accepted
        pc_ok = SimpleNamespace(
            tp_size=4,
            tp_rank=2,
            dp_size=1,
            dp_rank=0,
            ep_size=4,
            ep_rank=2,
            local_rank=2,
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: True, kv_cache_sharded=False),
            get_attn_tp_size=lambda: 1,
        )
        m = Ernie55Model(t_cfg, pc_ok, t_mw, None, max_generate_batch_size=4)
        self.assertEqual(m.args.tp_size, 1)
        self.assertEqual(m.args.cp_size, 4)
        self.assertEqual(m.args.cp_rank, 2)
        self.assertEqual(m.args.ep_size, 4)
        self.assertFalse(m.args.cp_kv_cache_sharded)

    def test_zero_token_idle_dp_meta_and_mtp_inputs(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda:0")
        t_args, t_mw, m_args, m_mw = _build_full_model_weights(device, max_seq_len=512)
        m_cfg = _model_config_from_args(m_args)
        t_cache = FakeKVCache(
            [H_TAGS, D_TAGS],
            2,
            4,
            device,
            t_args,
        )
        empty_pre = _make_attn_inputs(
            t_cache, [], is_prefill=True, input_lengths=[], prefix_lengths=[], device=device
        )
        empty_dec = _make_attn_inputs(
            t_cache, [], is_prefill=False, input_lengths=[], prefix_lengths=[], device=device
        )
        m_pre = build_fused_prefill_meta(t_args, t_cache, empty_pre, 0, device)
        self.assertEqual(m_pre.num_tokens, 0)
        self.assertEqual(m_pre.batch_size, 0)
        m_dec = build_fused_decode_meta(t_args, t_cache, empty_dec, 0, device)
        self.assertEqual(m_dec.num_tokens, 0)
        self.assertEqual(m_dec.batch_size, 0)

        reqs_p, pos_p = parse_prefill_inputs(empty_pre, t_cache, 0)
        self.assertEqual(reqs_p, [])
        self.assertEqual(pos_p.numel(), 0)
        reqs_d, pos_d = _parse_decode_batch(empty_dec, t_cache, 0)
        self.assertEqual(reqs_d, [])
        self.assertEqual(pos_d.numel(), 0)

        mtp = Ernie55MtpModel(m_cfg, None, m_mw, None, max_generate_batch_size=4)
        m_cache = FakeKVCache([D_TAGS], 2, 4, device, m_args)
        mtp.initialize(SimpleNamespace(kv_cache=m_cache, is_speculative=True))
        pre_hc_empty = mtp._pre_hc_from_inputs(PyModelInputs(input_ids=torch.zeros(0, dtype=torch.int32, device=device)), 0)
        self.assertEqual(tuple(pre_hc_empty.shape), (0, m_args.hc_mult * m_args.dim))

    @torch.inference_mode()
    def test_cp_restore_gathered_full_2d_aot_parity_and_no_aten_gather(self):
        # 1. CPU fallback parity (both int64 and int32 indices)
        cpu_src = torch.randn((32, 64), dtype=torch.bfloat16)
        cpu_perm = torch.randperm(32, dtype=torch.int64)[:24]
        for idx in (cpu_perm, cpu_perm.to(torch.int32)):
            ctx_cpu = SimpleNamespace(
                unpad_restore=idx,
                unpad_restore_is_prefix=False,
                gather_restore_positions=None,
                seq_len_full=int(idx.numel()),
            )
            out_cpu = _cp_restore_gathered_full_2d(cpu_src, ctx_cpu)
            self.assertTrue(torch.equal(out_cpu, cpu_src.index_select(0, idx)))

        if not torch.cuda.is_available():
            return
        device = torch.device("cuda:0")
        gen = torch.Generator(device=device)
        gen.manual_seed(801)

        # 2. CUDA aligned shapes exercising all 3 AOT branches:
        #    small_u4 (<32 u4 = <256 bf16), warp4_unroll4 (32..128 u4 = 256..1024 bf16),
        #    cta128_u3 (>128 u4 = >1024 bf16), plus non-pow2 tails & 0-row edge case.
        for rows, cols, out_rows in (
            (512, 2560, 512),
            (256, 512, 256),
            (128, 256, 128),
            (64, 64, 64),
            (64, 24, 48),
            (64, 264, 52),
            (64, 8, 64),
            (64, 2560, 0),
        ):
            src = torch.randn(
                (rows, cols), generator=gen, device=device, dtype=torch.bfloat16
            )
            perm = torch.randperm(rows, generator=gen, device=device)[:out_rows]
            strided_base = torch.arange(
                rows, device=device, dtype=torch.int64
            ).flip(0)
            strided_idx = strided_base[::2][:out_rows]
            for idx in (
                perm.to(torch.int64),
                perm.to(torch.int32),
                strided_idx,
                strided_idx.to(torch.int32),
            ):
                ctx = SimpleNamespace(
                    unpad_restore=idx,
                    unpad_restore_is_prefix=False,
                    gather_restore_positions=None,
                    seq_len_full=int(idx.numel()),
                )
                ref = src.index_select(0, idx)
                actual = _cp_restore_gathered_full_2d(src, ctx)
                self.assertTrue(
                    torch.equal(actual, ref),
                    f"Mismatch at ({rows}, {cols}), out_rows={out_rows}, dtype={idx.dtype}, stride={idx.stride()}",
                )
                prealloc = torch.empty_like(ref)
                actual_out = _cp_restore_gathered_full_2d(src, ctx, out=prealloc)
                self.assertIs(actual_out, prealloc)
                self.assertTrue(torch.equal(actual_out, ref))

        # 3. Prefix fast path & non-16B-aligned fallback
        prefix_src = torch.randn((64, 2560), generator=gen, device=device, dtype=torch.bfloat16)
        prefix_idx = torch.arange(48, device=device, dtype=torch.int64)
        prefix_ctx = SimpleNamespace(
            unpad_restore=prefix_idx,
            unpad_restore_is_prefix=True,
            gather_restore_positions=None,
            seq_len_full=48,
        )
        self.assertTrue(
            torch.equal(_cp_restore_gathered_full_2d(prefix_src, prefix_ctx), prefix_src[:48])
        )
        for unaligned_src in (
            torch.randn((64, 3), generator=gen, device=device, dtype=torch.float32),
            torch.randn((64, 12), generator=gen, device=device, dtype=torch.bfloat16),
        ):
            u_idx = torch.randperm(64, generator=gen, device=device)[:40]
            u_ctx = SimpleNamespace(
                unpad_restore=u_idx,
                unpad_restore_is_prefix=False,
                gather_restore_positions=None,
                seq_len_full=40,
            )
            self.assertTrue(
                torch.equal(
                    _cp_restore_gathered_full_2d(unaligned_src, u_ctx),
                    unaligned_src.index_select(0, u_idx),
                )
            )

        # 4. Profiler verification: ZERO at::native::vectorized_gather_kernel on aligned CUDA path
        import rtp_llm.models_py.modules.dsv41.cp as _dsv41_cp

        if _dsv41_cp._CPP_CP_ROW_GATHER is not None:
            prof_src = torch.randn((512, 2560), generator=gen, device=device, dtype=torch.bfloat16)
            prof_idx = torch.randperm(512, generator=gen, device=device, dtype=torch.int64)
            prof_ctx = SimpleNamespace(
                unpad_restore=prof_idx,
                unpad_restore_is_prefix=False,
                gather_restore_positions=None,
                seq_len_full=512,
            )
            _ = _cp_restore_gathered_full_2d(prof_src, prof_ctx)
            torch.cuda.synchronize(device)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                _ = _cp_restore_gathered_full_2d(prof_src, prof_ctx)
                torch.cuda.synchronize(device)
            cuda_names = [
                e.name
                for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
            ]
            bad_gather = [n for n in cuda_names if "vectorized_gather" in n]
            self.assertEqual(bad_gather, [], f"Unexpected ATen gather kernels: {bad_gather}")
            self.assertTrue(
                any("row_gather_" in n for n in cuda_names),
                f"Expected AOT row_gather kernel in CUDA events, got: {cuda_names}",
            )

    def test_cp2_ep2_prefill_parity_and_idle_dp_rank_multi_gpu(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 CUDA GPUs for CP2+EP2 / DP2+EP2 tests")

        t_args, t_mw, m_args, m_mw = _build_full_model_weights(
            torch.device("cpu"), max_seq_len=1024
        )
        # Step 0: B=1, L=256 (completes 2 H-layer 128-compressor blocks + 1 full 256-token page)
        # Step 1: B=2 ragged with prefix P0=256 on req 0 (L0=130, L0%4=2) + cold req 1 of length L1=271 (odd, >256 page boundary)
        g_ids = torch.Generator().manual_seed(77)
        s0_ids = torch.randint(1, 200, (256,), generator=g_ids, dtype=torch.int32)
        s1_r0 = torch.randint(1, 200, (130,), generator=g_ids, dtype=torch.int32)
        s1_r1 = torch.randint(1, 200, (271,), generator=g_ids, dtype=torch.int32)
        prompt_batches = [
            ([s0_ids], [0], None),
            ([s1_r0, s1_r1], [256, 0], None),
        ]

        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        q_oracle = ctx.Queue()
        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmp_dir:
            payload_path = os.path.join(tmp_dir, "cp_ep_payload.pt")
            torch.save(((t_args, t_mw, m_args, m_mw), prompt_batches), payload_path)
            _run_mp_spawn(
                self,
                _worker_cp2_ep2_oracle,
                (payload_path, tmp_dir, q_oracle),
                nprocs=1,
                timeout_s=180.0,
                timeout_msg="Timed out waiting for CP2+EP2 oracle worker",
                queue=q_oracle,
                kill_on_exit=False,
            )
            oracle_outputs = torch.load(
                os.path.join(tmp_dir, "oracle_cp2_ep2.pt"), weights_only=True
            )
            _run_mp_spawn(
                self,
                _worker_cp_ep_and_dp_ep,
                (2, port, payload_path, tmp_dir, queue),
                nprocs=2,
                timeout_s=180.0,
                timeout_msg="Timed out after 180s waiting for CP2+EP2 / DP2+EP2 workers",
                queue=queue,
            )

            results = {}
            for r_i in range(2):
                rank_data = torch.load(
                    os.path.join(tmp_dir, f"rank_{r_i}.pt"), weights_only=True
                )
                for step_i, tup in rank_data["cp_steps"].items():
                    results.setdefault(step_i, {})[r_i] = tup
                for k in ("idle_dp_decode", "idle_dp_prefill"):
                    if k in rank_data:
                        results[k] = rank_data[k]

        for step_idx in (0, 1):
            self.assertIn(step_idx, results)
            self.assertIn(0, results[step_idx])
            self.assertIn(1, results[step_idx])
            cp_hidden, cp_draft_last, blk_d0, blk_h0 = results[step_idx][0]
            cp_hidden1, cp_draft_last1, blk_d1, blk_h1 = results[step_idx][1]
            # Replicated KV pools must match identically across CP ranks
            self.assertTrue(torch.equal(blk_d0, blk_d1))
            self.assertTrue(torch.equal(blk_h0, blk_h1))
            self.assertTrue(torch.equal(cp_hidden, cp_hidden1))
            self.assertTrue(torch.equal(cp_draft_last, cp_draft_last1))

            ref_hidden, ref_draft_last, ref_d, ref_h = oracle_outputs[step_idx]
            cos_h = _cosine_sim(cp_hidden, ref_hidden)
            cos_d = _cosine_sim(cp_draft_last, ref_draft_last)
            cos_pool_d = _cosine_sim(blk_d0.view(torch.bfloat16).float(), ref_d.view(torch.bfloat16).float())
            cos_pool_h = _cosine_sim(blk_h0.view(torch.bfloat16).float(), ref_h.view(torch.bfloat16).float())
            max_abs_h = float((cp_hidden.float() - ref_hidden.float()).abs().max().item())
            max_abs_d = float((cp_draft_last.float() - ref_draft_last.float()).abs().max().item())
            print(
                f"[CP2+EP2 step {step_idx}] hidden cos={cos_h:.6f} max_abs={max_abs_h:.4e}; "
                f"draft_last_pre_hc cos={cos_d:.6f} max_abs={max_abs_d:.4e}; "
                f"d_kv_cos={cos_pool_d:.6f} hca_kv_cos={cos_pool_h:.6f}",
                flush=True,
            )
            self.assertGreater(cos_h, 0.999)
            self.assertGreater(cos_d, 0.999)
            self.assertGreater(cos_pool_d, 0.999)
            self.assertGreater(cos_pool_h, 0.999)
            self.assertLess(max_abs_h, 0.15)
            self.assertLess(max_abs_d, 0.15)

        self.assertIn("idle_dp_decode", results)
        self.assertIn("idle_dp_prefill", results)
        self.assertTrue(torch.isfinite(results["idle_dp_decode"]).all())
        self.assertTrue(torch.isfinite(results["idle_dp_prefill"]).all())

    def test_cp2_ep2_preview_mxfp4_fp8kv_prefill_parity(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 GPUs for Preview CP2+EP2 test")

        from rtp_llm.test.community.ernie55.synth_fixtures import (
            build_preview_layer_weights as _build_preview_layer_weights,
            preview_args as _preview_full_args,
        )

        # Build deterministic Preview-topology weights on CPU:
        # L0 = H + Dense MLP, L1 = H + MXFP4 MoE, L2 = D + MXFP4 MoE + FlashIndexer.
        t_args_cpu = _preview_full_args(
            n_layers=3,
            compress_ratios=[128, 128, -2],
            has_compressor=True,
            has_flashindexer=True,
            expert_weight_dtype="mxfp4",
            n_routed_experts=8,
            n_activated_experts=4,
        )
        g_cpu = torch.Generator(device="cpu").manual_seed(8100)
        dim = t_args_cpu.dim
        n_hc = t_args_cpu.hc_mult
        gw_cpu = {
            W.embedding: (torch.randn(t_args_cpu.vocab_size, dim, generator=g_cpu) * 0.2).to(torch.bfloat16),
            W.lm_head: (torch.randn(t_args_cpu.vocab_size, dim, generator=g_cpu) * 0.25).to(torch.bfloat16),
            W.final_ln_gamma: torch.ones(dim, dtype=torch.bfloat16),
            W.ernie_hc_head_fn: (torch.randn(n_hc * dim, n_hc, generator=g_cpu) * 0.02),
            W.ernie_hc_head_base: torch.zeros(n_hc, dtype=torch.float32),
            W.ernie_hc_head_scale: torch.tensor([0.5], dtype=torch.float32),
            W.ernie_multimax_ranges: torch.tensor([14.875, 15.8125, 8.75, 0.3046875], dtype=torch.bfloat16),
            W.ernie_multimax_ts: torch.tensor([-0.095703125, 0.470703125, -0.15625, -0.01531982421875], dtype=torch.bfloat16),
        }
        layers_cpu = [
            _build_preview_layer_weights(
                t_args_cpu, is_h=t_args_cpu.is_h_layer(lid), is_dense=(lid == 0), seed=8200 + lid * 50, device=torch.device("cpu")
            )
            for lid in range(3)
        ]
        # Give top-4 vs non-top-4 synthetic experts a wide router margin so 1-ULP
        # pre-MoE differences do not cause discontinuous discrete expert flips.
        for lid in (1, 2):
            layers_cpu[lid][W.ernie_router_w] = (
                layers_cpu[lid][W.ernie_router_w].float() * 0.1
            ).to(torch.bfloat16)
            layers_cpu[lid][W.ernie_router_bias] = torch.tensor(
                [-3.0, -2.2, -1.4, -0.6, 0.6, 1.4, 2.2, 3.0], dtype=torch.float32
            )
        mw_cpu = SimpleNamespace(global_weights=gw_cpu, weights=layers_cpu)

        tok_gen = torch.Generator(device="cpu").manual_seed(9100)
        seqs_cpu = {
            "ids_2056": torch.randint(1, t_args_cpu.vocab_size, (2056,), generator=tok_gen, dtype=torch.int32),
            "ids_6": torch.randint(1, t_args_cpu.vocab_size, (6,), generator=tok_gen, dtype=torch.int32),
            "ids_528": torch.randint(1, t_args_cpu.vocab_size, (528,), generator=tok_gen, dtype=torch.int32),
            "ids_p512_c16": torch.randint(1, t_args_cpu.vocab_size, (16,), generator=tok_gen, dtype=torch.int32),
            "ids_p2048_c8": torch.randint(1, t_args_cpu.vocab_size, (8,), generator=tok_gen, dtype=torch.int32),
        }

        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmp_dir:
            payload_path = os.path.join(tmp_dir, "preview_payload.pt")
            torch.save((t_args_cpu, mw_cpu, seqs_cpu), payload_path)
            ctx = mp.get_context("spawn")
            q_oracle = ctx.Queue()
            _run_mp_spawn(
                self,
                _worker_preview_oracle,
                (payload_path, tmp_dir, q_oracle),
                nprocs=1,
                timeout_s=420.0,
                timeout_msg="Timed out in Preview oracle worker",
                queue=q_oracle,
                kill_on_exit=False,
            )
            oracle = torch.load(os.path.join(tmp_dir, "oracle_res.pt"), weights_only=True)

            q = ctx.Queue()
            _run_mp_spawn(
                self,
                _worker_preview_cp_ep,
                (port, payload_path, tmp_dir, q),
                nprocs=2,
                timeout_s=420.0,
                timeout_msg="Timed out in Preview CP2+EP2 parity test",
                queue=q,
                kill_on_exit=False,
            )

            cp_res = torch.load(os.path.join(tmp_dir, "cp_res.pt"), weights_only=True)

        # Note: EP=2 uses DeepGEMM fp8_fp4_mega_moe(activation="situ") with 1x32 activation
        # quantization, while EP=1 oracle uses 1x128 m_grouped_fp8_fp4_nt_masked. Across two
        # SiTU-GLU MoE layers (L1, L2) with linear_beta=25.0, 1x32 vs 1x128 introduces small
        # per-layer numerical drift (L1 cos~0.99998, L2 cos~0.9992; up to ~0.073 rel_logits on
        # SM103), and BF16 d_kv must be decoded as bfloat16 (excluding trailing stride padding)
        # rather than raw uint8 bytes.
        strict_cases = {"s0_2056", "s1_6", "s4_p2048_c8"}
        failures = []
        for fp8_kv in (False, True):
            for name in ("s0_2056", "s1_6", "s2_528", "s3_p512_c16", "s4_p2048_c8"):
                ref = oracle[fp8_kv][name]
                got = cp_res[fp8_kv][name]
                is_strict = name in strict_cases
                min_layer_cos = (0.9995, 0.9995, 0.9985) if is_strict else (0.998, 0.998, 0.998)
                min_final_cos = 0.9985 if is_strict else 0.998
                min_logits_cos = 0.9985 if is_strict else 0.9978
                for lid in (0, 1, 2):
                    diff_l = (got["layers"][lid].float() - ref["layers"][lid].float()).abs()
                    c_l = _cosine_sim(got["layers"][lid], ref["layers"][lid])
                    d_l = float(diff_l.max().item())
                    print(
                        f"[Preview CP2+EP2 fp8_kv={fp8_kv} {name}] L{lid}: cos={c_l:.6f} max_abs={d_l:.4e}",
                        flush=True,
                    )
                    if c_l <= min_layer_cos[lid]:
                        failures.append(f"fp8_kv={fp8_kv} {name} L{lid} cos={c_l:.6f} max={d_l:.4e}")
                c_h = _cosine_sim(got["hidden"], ref["hidden"])
                d_h = float((got["hidden"].float() - ref["hidden"].float()).abs().max().item())
                c_lg = _cosine_sim(got["logits_last"], ref["logits_last"])
                d_lg = float((got["logits_last"].float() - ref["logits_last"].float()).abs().max().item())
                ref_lg_max = max(float(ref["logits_last"].float().abs().max().item()), 1e-6)
                rel_lg = d_lg / ref_lg_max
                if fp8_kv:
                    c_dkv = _cosine_sim(
                        got["d_kv_blk"].view(torch.uint8).float(),
                        ref["d_kv_blk"].view(torch.uint8).float(),
                    )
                else:
                    valid_tokens = 6 if name == "s1_6" else 256
                    valid_bytes = valid_tokens * 1152
                    c_dkv = _cosine_sim(
                        got["d_kv_blk"][:valid_bytes].view(torch.bfloat16).float(),
                        ref["d_kv_blk"][:valid_bytes].view(torch.bfloat16).float(),
                    )
                print(
                    f"[Preview CP2+EP2 fp8_kv={fp8_kv} {name}] FINAL: cos_h={c_h:.6f} max_h={d_h:.4e} "
                    f"cos_logits={c_lg:.6f} max_logits={d_lg:.4e} rel_logits={rel_lg:.4f} cos_dkv={c_dkv:.6f}",
                    flush=True,
                )
                if c_h <= min_final_cos or c_lg <= min_logits_cos:
                    failures.append(
                        f"fp8_kv={fp8_kv} {name} FINAL cos_h={c_h:.6f} cos_logits={c_lg:.6f} max_logits={d_lg:.4e}"
                    )
                if is_strict and (
                    d_h >= 0.30
                    or c_dkv <= (0.99 if fp8_kv else 0.9995)
                    or ((not fp8_kv) and rel_lg >= 0.08)
                ):
                    failures.append(
                        f"fp8_kv={fp8_kv} {name} FINAL_STRICT max_h={d_h:.4e} cos_dkv={c_dkv:.6f} rel_logits={rel_lg:.4f}"
                    )
                if (not is_strict) and c_dkv <= (0.95 if fp8_kv else 0.999):
                    failures.append(f"fp8_kv={fp8_kv} {name} FINAL cos_dkv={c_dkv:.6f}")
        self.assertEqual(failures, [])


def _sync_cp_varlen_as_handle(
    local_flat: torch.Tensor,
    cp_ctx,
    *,
    workspace=None,
    profile_name=None,
    replay_only: bool = False,
) -> CPVarlenAsyncHandle:
    del workspace
    full = cp_all_gather_full_varlen(
        local_flat, cp_ctx, profile_name=profile_name, replay_only=replay_only
    )
    return CPVarlenAsyncHandle(full_tensor=full, done_event=None)


def _worker_async_cp_parity_and_42layer(
    rank: int, world_size: int, base_port: int, queue: mp.Queue
) -> None:
    try:
        from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
            ErnieFusedDAttention,
            ErnieFusedHAttention,
            build_fused_cp_prefill_meta,
        )
        from rtp_llm.test.community.ernie55.synth_fixtures import (
            build_d_attn_weights as _build_d_attn_weights,
            build_h_attn_weights as _build_h_attn_weights,
            preview_args as _preview_full_args,
        )

        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        try:
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{base_port}",
                world_size=world_size,
                rank=rank,
                device_id=device,
                timeout=timedelta(seconds=120),
            )
        except TypeError:
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{base_port}",
                world_size=world_size,
                rank=rank,
                timeout=timedelta(seconds=120),
            )
        collective_torch._group_map[Group.WORLD] = dist.group.WORLD
        pc = ParallelismConfig()
        pc.world_rank = rank
        pc.world_size = world_size
        pc.local_rank = rank
        pc.local_world_size = world_size
        pc.tp_size = world_size
        pc.tp_rank = rank
        pc.dp_size = 1
        pc.dp_rank = 0
        pc.ep_size = world_size
        pc.ep_rank = rank
        pc.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        pc.prefill_cp_config.kv_cache_sharded = False
        nccl_cfg = NcclCommConfig(
            nccl_ip="127.0.0.1",
            tp_nccl_port=base_port + 1,
            dp_tp_nccl_port=base_port + 2,
            ffn_tp_nccl_port=base_port + 3,
        )
        init_distributed_environment(
            pc,
            nccl_comm_config=nccl_cfg,
            nccl_init_port=base_port,
            backend="nccl",
            timeout=60,
        )

        # 1) Standalone cp_all_gather_full_varlen_async parity vs sync across
        # B=1, ragged B>1, non-multiple lengths, prefixes, H(2560/512) & D(648).
        ws = CPVarlenAsyncWorkspace()
        cases = [
            ([2055], 2560, False),
            ([512], 512, False),
            ([2051], 648, False),
            ([17], 648, False),
            ([1031, 257, 515], 2560, False),
            ([643, 19, 1281, 33], 648, False),
            ([2055], 512, True),
        ]
        for idx_c, (lens, width, replay_only) in enumerate(cases):
            cp_info, chunk_lens = _make_cp_info(lens, world_size, rank, device)
            t_local = sum(chunk_lens[rank])
            cp_ctx = build_cp_context_for_forward(
                cp_info, world_size, rank, t_local, device
            )
            g = torch.Generator(device="cpu").manual_seed(9000 + idx_c * 17 + rank)
            x_local = torch.randn(
                (t_local, width), generator=g, dtype=torch.bfloat16
            ).to(device)
            sync_ref = cp_all_gather_full_varlen(
                x_local, cp_ctx, replay_only=replay_only
            )
            handle = cp_all_gather_full_varlen_async(
                x_local, cp_ctx, workspace=ws, replay_only=replay_only
            )
            # Launch independent work between start and wait to exercise overlap.
            dummy = torch.matmul(x_local, x_local.transpose(0, 1)) if t_local <= 2048 else x_local + 1.0
            _ = dummy.shape
            async_out = cp_wait_gather_full_varlen(handle)
            assert torch.equal(
                async_out.view(torch.uint8), sync_ref.view(torch.uint8)
            ), f"Standalone async varlen mismatch on case={cases[idx_c]}"

            # CUDA Graph capture fallback must drop back to single-stream sync.
            with mock.patch(
                "torch.cuda.is_current_stream_capturing", return_value=True
            ):
                cap_h = cp_all_gather_full_varlen_async(
                    x_local, cp_ctx, workspace=ws, replay_only=replay_only
                )
                assert cap_h.done_event is None
                cap_out = cp_wait_gather_full_varlen(cap_h)
                assert torch.equal(
                    cap_out.view(torch.uint8), sync_ref.view(torch.uint8)
                )
        del ws, x_local, sync_ref, async_out, cap_out, dummy

        # 2) Module-level H-layer (has_compressor=True/False) and D-layer
        # (has_flashindexer=True/False) forward_paged bit-exact parity:
        # real async overlap vs sync cp_all_gather_full_varlen, on both outputs
        # AND every KV pool byte.
        h_comp_args = _preview_full_args(
            n_layers=1, compress_ratios=[128], has_compressor=True, has_flashindexer=False
        )
        h_nocomp_args = _preview_full_args(
            n_layers=1, compress_ratios=[128], has_compressor=False, has_flashindexer=False
        )
        d_fi_args = _preview_full_args(
            n_layers=1, compress_ratios=[-2], has_compressor=False, has_flashindexer=True
        )
        h_comp_args.max_seq_len = 8192
        h_nocomp_args.max_seq_len = 8192
        d_fi_args.max_seq_len = 8192

        mod_configs = [
            ("H_comp", h_comp_args, ErnieFusedHAttention(h_comp_args, _build_h_attn_weights(h_comp_args, 5001, device, with_compressor=True)), [H_TAGS], [1029, 259], [0, 0], False),
            ("H_comp_ragged_ov", h_comp_args, ErnieFusedHAttention(h_comp_args, _build_h_attn_weights(h_comp_args, 5006, device, with_compressor=True)), [H_TAGS], [4099, 4097], [0, 0], True),
            ("H_comp_pref", h_comp_args, ErnieFusedHAttention(h_comp_args, _build_h_attn_weights(h_comp_args, 5005, device, with_compressor=True)), [H_TAGS], [193, 131], [512, 256], False),
            ("H_nocomp", h_nocomp_args, ErnieFusedHAttention(h_nocomp_args, _build_h_attn_weights(h_nocomp_args, 5002, device, with_compressor=False)), [H_TAGS], [2055], [0], False),
            ("D_fi_long", d_fi_args, ErnieFusedDAttention(d_fi_args, _build_d_attn_weights(d_fi_args, 5003, device, with_flashindexer=True)), [D_TAGS], [2305, 513], [0, 256], False),
            ("D_fi_short", d_fi_args, ErnieFusedDAttention(d_fi_args, _build_d_attn_weights(d_fi_args, 5004, device, with_flashindexer=True)), [D_TAGS], [300], [0], False),
        ]
        for tag_name, m_args, mod, pool_tags, actual_lens, prefixes, expect_async in mod_configs:
            num_blks = max(
                32,
                sum((L + P + 255) // 256 for L, P in zip(actual_lens, prefixes)) + 8,
            )
            c_async = FakeKVCache(pool_tags, 2, num_blks, device, m_args)
            c_sync = c_async.clone_deep()
            reqs_a = [FakeRequest(c_async) for _ in actual_lens]
            reqs_s = [FakeRequest(c_sync) for _ in actual_lens]
            for b, (L, P) in enumerate(zip(actual_lens, prefixes)):
                reqs_a[b].ensure(P + L)
                reqs_s[b].ensure(P + L)
                # Keep free allocator state identical after deterministic block tables
                reqs_s[b].tables = {k: list(v) for k, v in reqs_a[b].tables.items()}

            cp_info, chunk_lens = _make_cp_info(actual_lens, world_size, rank, device)
            pref_host = torch.tensor(prefixes, dtype=torch.int32)
            pref_dev = pref_host.to(device=device, dtype=torch.int64)
            t_local = sum(chunk_lens[rank])
            cp_ctx = build_cp_context_for_forward(
                cp_info,
                world_size,
                rank,
                t_local,
                device,
                prefix_lengths=pref_dev,
                prefix_lengths_host=pref_host,
            )
            attn_a = _make_attn_inputs(
                c_async, reqs_a, is_prefill=True, input_lengths=chunk_lens[rank],
                prefix_lengths=prefixes, device=device, cp_info=cp_info,
            )
            attn_s = _make_attn_inputs(
                c_sync, reqs_s, is_prefill=True, input_lengths=chunk_lens[rank],
                prefix_lengths=prefixes, device=device, cp_info=cp_info,
            )
            meta_a = build_fused_cp_prefill_meta(m_args, c_async, attn_a, cp_ctx, t_local, device)
            meta_s = build_fused_cp_prefill_meta(m_args, c_sync, attn_s, cp_ctx, t_local, device)

            gm = torch.Generator(device="cpu").manual_seed(7777 + rank + len(actual_lens))
            x_in = (torch.randn((t_local, m_args.dim), generator=gm) * 0.2).to(
                device=device, dtype=torch.bfloat16
            )
            with torch.inference_mode():
                out_a = mod.forward_paged(x_in, 0, c_async, meta_a)
                with mock.patch(
                    "rtp_llm.models_py.modules.dsv41.cp.cp_all_gather_full_varlen_async",
                    side_effect=_sync_cp_varlen_as_handle,
                ) as mock_async:
                    out_s = mod.forward_paged(x_in, 0, c_sync, meta_s)
                if expect_async:
                    assert mock_async.call_count == 1, (
                        f"{tag_name} expected async overlap above break-even threshold, got call_count={mock_async.call_count}"
                    )
                elif pool_tags == [H_TAGS]:
                    assert mock_async.call_count == 0, (
                        f"{tag_name} expected sync fast path below threshold, got call_count={mock_async.call_count}"
                    )
            assert torch.equal(
                out_a.view(torch.uint8), out_s.view(torch.uint8)
            ), f"{tag_name} rank={rank} async vs sync forward_paged output mismatch"
            for pk in c_async.pools:
                assert torch.equal(
                    c_async.pools[pk], c_sync.pools[pk]
                ), f"{tag_name} rank={rank} async vs sync pool {pk} mismatch"
            del c_async, c_sync, meta_a, meta_s, mod, out_a, out_s, x_in

        # 4) 42-layer sequential simulation (6 D + 37 H = 43 layers) across
        # mixed B=1 and B>1 varlen + prefix iterations with profiler zero-sync
        # and zero memory leak verification.
        sim_args = _preview_full_args(
            n_layers=43,
            compress_ratios=[-2] * 6 + [128] * 37,
            has_compressor=True,
            has_flashindexer=True,
        )
        sim_args.max_seq_len = 8192
        h_layer_comp = ErnieFusedHAttention(
            sim_args, _build_h_attn_weights(sim_args, 6100, device, with_compressor=True)
        )
        h_layer_nocomp_args = _preview_full_args(
            n_layers=43,
            compress_ratios=[-2] * 6 + [128] * 37,
            has_compressor=False,
            has_flashindexer=False,
        )
        h_layer_nocomp_args.max_seq_len = 8192
        h_layer_nocomp = ErnieFusedHAttention(
            h_layer_nocomp_args,
            _build_h_attn_weights(h_layer_nocomp_args, 6101, device, with_compressor=False),
        )
        d_layer_mod = ErnieFusedDAttention(
            sim_args, _build_d_attn_weights(sim_args, 6102, device, with_flashindexer=True)
        )
        sim_cache = FakeKVCache(
            [D_TAGS, H_TAGS], 2, 128, device, sim_args
        )

        # Cover mixed B=1/B>1 below-threshold sync + above-threshold async overlap + prefix
        step_batches = [
            ([2101], [0]),
            ([4099, 4097], [0, 0]),
            ([4099, 4097], [0, 0]),
            ([193], [512]),
        ]
        torch.cuda.synchronize(device)
        gc_baseline_mem = None
        for round_idx, (lens, prefixes) in enumerate(step_batches):
            reqs_sim = [FakeRequest(sim_cache) for _ in lens]
            for b, (L, P) in enumerate(zip(lens, prefixes)):
                reqs_sim[b].ensure(P + L)
            cp_info, chunk_lens = _make_cp_info(lens, world_size, rank, device)
            pref_host = torch.tensor(prefixes, dtype=torch.int32)
            pref_dev = pref_host.to(device=device, dtype=torch.int64)
            t_local = sum(chunk_lens[rank])
            cp_ctx = build_cp_context_for_forward(
                cp_info,
                world_size,
                rank,
                t_local,
                device,
                prefix_lengths=pref_dev,
                prefix_lengths_host=pref_host,
            )
            attn_sim = _make_attn_inputs(
                sim_cache, reqs_sim, is_prefill=True, input_lengths=chunk_lens[rank],
                prefix_lengths=prefixes, device=device, cp_info=cp_info,
            )
            meta_sim = build_fused_cp_prefill_meta(
                sim_args, sim_cache, attn_sim, cp_ctx, t_local, device
            )
            g_s = torch.Generator(device="cpu").manual_seed(8100 + round_idx * 10 + rank)
            x_cur = (torch.randn((t_local, sim_args.dim), generator=g_s) * 0.1).to(
                device=device, dtype=torch.bfloat16
            )

            def _run_43_layers(m_sim):
                nonlocal x_cur
                with torch.inference_mode():
                    for layer_i in range(43):
                        if layer_i < 6:
                            x_next = d_layer_mod.forward_paged(x_cur, 0, sim_cache, m_sim)
                        elif layer_i < 41:
                            x_next = h_layer_comp.forward_paged(x_cur, 1, sim_cache, m_sim)
                        else:
                            x_next = h_layer_nocomp.forward_paged(x_cur, 1, sim_cache, m_sim)
                        x_cur = F.rms_norm(x_next, (sim_args.dim,), eps=1e-6)

            if round_idx == 2:
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                ) as prof:
                    with torch.profiler.record_function("ernie55.overlap_43l"):
                        _run_43_layers(meta_sim)
                all_evs = prof.events()
                scopes = [
                    e
                    for e in all_evs
                    if e.name == "ernie55.overlap_43l"
                    and e.device_type == torch.autograd.DeviceType.CPU
                ]
                assert len(scopes) == 1, f"Expected 1 CPU scope event, got {len(scopes)}"
                sc_start = scopes[0].time_range.start
                sc_end = scopes[0].time_range.end
                sync_names = {
                    "cudaStreamSynchronize",
                    "cudaDeviceSynchronize",
                    "cudaEventSynchronize",
                    "Memcpy DtoH",
                    "aten::_local_scalar_dense",
                }
                bad = [
                    (ev.name, ev.time_range.elapsed_us())
                    for ev in all_evs
                    if ev.name in sync_names
                    and ev.time_range.start >= sc_start
                    and ev.time_range.end <= sc_end
                ]
                assert not bad, f"Unexpected host sync during 43-layer CP overlap: {bad}"
            else:
                _run_43_layers(meta_sim)

            del meta_sim, attn_sim, cp_ctx, cp_info, x_cur, reqs_sim
            import gc

            gc.collect()
            torch.cuda.synchronize(device)
            if round_idx == 0:
                gc_baseline_mem = torch.cuda.memory_allocated(device)
            elif round_idx == 3:
                final_mem = torch.cuda.memory_allocated(device)
                assert final_mem <= gc_baseline_mem, (
                    f"HBM leak across 43-layer rounds: baseline={gc_baseline_mem} final={final_mem}"
                )

        dist.barrier(device_ids=[rank])
        destroy_distributed_environment()
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        queue.put(("error", rank, traceback.format_exc()))
        raise


class Ernie55AsyncCpOverlapTests(unittest.TestCase):
    def test_cp2_async_varlen_bit_exact_and_42layer_zero_sync_multi_gpu(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 CUDA GPUs for async CP2 parity & zero-sync test")

        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        port = _find_free_port()
        _run_mp_spawn(
            self,
            _worker_async_cp_parity_and_42layer,
            (2, port, queue),
            nprocs=2,
            timeout_s=240.0,
            timeout_msg="Timed out waiting for CP2 async overlap parity & 42-layer test",
            queue=queue,
        )


class Ernie55CompressedCpAndPersistTests(unittest.TestCase):
    def test_resolve_mega_moe_max_tokens_per_rank_bs20_and_headroom_fallback(self):
        from types import SimpleNamespace
        from unittest import mock
        from rtp_llm.models_py.model_desc.ernie55.model import (
            _resolve_mega_moe_max_tokens_per_rank,
        )
        from rtp_llm.ops import RoleType

        m_cfg = SimpleNamespace(
            max_seq_len=65792,
            gen_num_per_cycle=0,
            expert_num=128,
            moe_k=8,
            hidden_size=4096,
            moe_inter_padding_size=2048,
        )
        p_cfg = SimpleNamespace(role_type=RoleType.PREFILL, ep_size=8)
        moe_cfg = SimpleNamespace(ll_num_max_token=0)

        cap_bs20 = _resolve_mega_moe_max_tokens_per_rank(
            m_cfg, p_cfg, moe_cfg, 1, 1, 8, max_context_batch_size=20
        )
        self.assertEqual(cap_bs20, 17280)

        cap_bs1 = _resolve_mega_moe_max_tokens_per_rank(
            m_cfg, p_cfg, moe_cfg, 1, 1, 8, max_context_batch_size=1
        )
        self.assertEqual(cap_bs1, 8224)

        fake_cuda = torch.device("cuda", 0)
        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
            "torch.distributed.is_initialized", return_value=False
        ), mock.patch(
            "torch.cuda.mem_get_info", return_value=(10 * 1024**3, 48 * 1024**3)
        ):
            cap_low_hbm = _resolve_mega_moe_max_tokens_per_rank(
                m_cfg, p_cfg, moe_cfg, 1, 1, 8, max_context_batch_size=20, device=fake_cuda
            )
        self.assertEqual(cap_low_hbm, 8192)

        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
            "torch.distributed.is_initialized", return_value=False
        ), mock.patch(
            "torch.cuda.mem_get_info", return_value=(220 * 1024**3, 275 * 1024**3)
        ):
            cap_hi_hbm = _resolve_mega_moe_max_tokens_per_rank(
                m_cfg, p_cfg, moe_cfg, 1, 1, 8, max_context_batch_size=20, device=fake_cuda
            )
        self.assertEqual(cap_hi_hbm, 17280)

    def test_cp_prefill_ctx_retention_policy(self):
        from types import SimpleNamespace
        from unittest import mock
        from rtp_llm.models_py.model_desc.ernie55.model import Ernie55Model
        from rtp_llm.models_py.model_desc.ernie55.mtp_model import Ernie55MtpModel

        self.assertFalse(Ernie55Model._retains_cp_prefill_ctx(Ernie55Model.__new__(Ernie55Model)))
        self.assertTrue(Ernie55Model._retains_cp_prefill_ctx(Ernie55MtpModel.__new__(Ernie55MtpModel)))
        self.assertFalse(Ernie55Model._retains_cp_prefill_ctx(SimpleNamespace()))

        fake_cp_ctx = SimpleNamespace(cp_info=object(), cp_size=8)
        fake_attn = SimpleNamespace(is_prefill=True, is_target_verify=False)
        fake_inputs = SimpleNamespace(
            input_ids=torch.zeros((4,), dtype=torch.long),
            attention_inputs=fake_attn,
        )
        fake_self = SimpleNamespace(
            args=SimpleNamespace(is_mtp=False, aux_hidden_layer_ids=()),
            transformer=SimpleNamespace(embed=SimpleNamespace(device=torch.device("cpu"))),
            kv_cache=object(),
            _capture_aux_hidden_layer_ids=(),
            _capture_mtp_target_hidden=False,
            _mtp_target_hidden_states=None,
            _last_cp_prefill_ctx="stale",
            _build_prepare_streams_fn=lambda _inputs: None,
        )
        with mock.patch(
            "rtp_llm.models_py.modules.dsv4.kv_cache_utils.primary_attention_inputs",
            return_value=fake_attn,
        ), mock.patch(
            "rtp_llm.models_py.modules.ernie55.prefill.forward.build_ernie55_prefill_cp_ctx",
            return_value=fake_cp_ctx,
        ), mock.patch(
            "rtp_llm.models_py.modules.ernie55.prefill.forward.forward_prefill",
            return_value=torch.zeros((4, 8)),
        ):
            Ernie55Model.forward(fake_self, fake_inputs)
        self.assertIsNone(fake_self._last_cp_prefill_ctx)
        self.assertIsNone(fake_cp_ctx.cp_info)

        fake_mtp_cp_ctx = SimpleNamespace(cp_info=object(), cp_size=8)
        fake_mtp_self = SimpleNamespace(
            args=SimpleNamespace(is_mtp=True, aux_hidden_layer_ids=()),
            transformer=SimpleNamespace(embed=SimpleNamespace(device=torch.device("cpu"))),
            kv_cache=object(),
            _capture_aux_hidden_layer_ids=(),
            _capture_mtp_target_hidden=False,
            _mtp_target_hidden_states=None,
            _last_cp_prefill_ctx=None,
            _build_prepare_streams_fn=lambda _inputs: None,
            get_mtp_last_hidden_states=lambda: None,
        )
        with mock.patch(
            "rtp_llm.models_py.modules.dsv4.kv_cache_utils.primary_attention_inputs",
            return_value=fake_attn,
        ), mock.patch(
            "rtp_llm.models_py.modules.ernie55.prefill.forward.build_ernie55_prefill_cp_ctx",
            return_value=fake_mtp_cp_ctx,
        ), mock.patch(
            "rtp_llm.models_py.modules.ernie55.prefill.forward.forward_prefill",
            return_value=(torch.zeros((4, 8)), torch.zeros((4, 8))),
        ):
            Ernie55Model.forward(fake_mtp_self, fake_inputs)
        self.assertIs(fake_mtp_self._last_cp_prefill_ctx, fake_mtp_cp_ctx)
        self.assertIsNotNone(fake_mtp_cp_ctx.cp_info)

    def test_cp8_compressed_pool_straddling_prefix_trail_and_compact_persist_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA for Triton compressed CP & persist parity")

        from rtp_llm.models_py.modules.ernie55.sparse_attn import fused_attn_ops as fao
        from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
            ErnieFusedHAttention,
            build_fused_cp_prefill_meta,
        )
        from rtp_llm.test.community.ernie55.synth_fixtures import (
            build_h_attn_weights as _build_h_attn_weights,
            preview_args as _preview_full_args,
        )

        device = torch.device("cuda", 0)
        args = _preview_full_args(
            n_layers=1, compress_ratios=[128], has_compressor=True, has_flashindexer=False
        )
        args.max_seq_len = 8192
        mod = ErnieFusedHAttention(
            args, _build_h_attn_weights(args, 7101, device, with_compressor=True)
        )

        # Fallback to uncompressed on tiny batches where extra_cols would exceed 2560
        tiny_lens = [12]
        tiny_pref = [120]
        cp_info_tiny, _ = _make_cp_info(tiny_lens, 8, 0, device)
        tiny_kv = FakeKVCache([H_TAGS], 2, 16, device, args)
        tiny_req = FakeRequest(tiny_kv)
        tiny_req.ensure(132)
        tiny_ctx = build_cp_context_for_forward(
            cp_info_tiny,
            8,
            0,
            2,
            device,
            prefix_lengths=torch.tensor(tiny_pref, dtype=torch.int64, device=device),
            prefix_lengths_host=torch.tensor(tiny_pref, dtype=torch.int32),
        )
        tiny_attn = _make_attn_inputs(
            tiny_kv,
            [tiny_req],
            is_prefill=True,
            input_lengths=[2],
            prefix_lengths=tiny_pref,
            device=device,
            cp_info=cp_info_tiny,
        )
        tiny_meta = build_fused_cp_prefill_meta(args, tiny_kv, tiny_attn, tiny_ctx, 2, device)
        self.assertIsNone(tiny_meta.cp_h_comp_plan)

        # Test both CP=8 ragged straddling+prefix+trail AND CP=2 2056/p2048 shapes
        for cp_size, actual_lens, prefixes in (
            (8, [416, 130, 193], [0, 320, 0]),
            (2, [2056], [0]),
        ):
            num_blks = 48
            base_kv = FakeKVCache([H_TAGS], 2, num_blks, device, args)
            reqs_ref = [FakeRequest(base_kv) for _ in actual_lens]
            for req, L_b, P_b in zip(reqs_ref, actual_lens, prefixes):
                req.ensure(P_b + L_b)
            g_seed = torch.Generator(device="cpu").manual_seed(9191 + cp_size)
            for ptensor in base_kv.pools.values():
                ptensor.zero_()
            st_base_view = mod._get_paged_pools(base_kv, 0)[1][0]
            st_base_view.copy_(
                torch.randn(st_base_view.shape, generator=g_seed, dtype=torch.float32).to(device) * 0.1
            )

            kv_comp = base_kv.clone_deep()
            kv_uncomp = base_kv.clone_deep()
            reqs_comp = [FakeRequest(kv_comp) for _ in actual_lens]
            reqs_uncomp = [FakeRequest(kv_uncomp) for _ in actual_lens]
            for b in range(len(actual_lens)):
                reqs_comp[b].tables = {k: list(v) for k, v in reqs_ref[b].tables.items()}
                reqs_uncomp[b].tables = {k: list(v) for k, v in reqs_ref[b].tables.items()}

            T_full = sum(actual_lens)
            x_full = (torch.randn((T_full, args.dim), generator=g_seed) * 0.2).to(
                device=device, dtype=torch.bfloat16
            )

            local_slices_comp = []
            local_slices_uncomp = []
            metas_comp = []

            for r in range(cp_size):
                cp_info_r, chunk_lens_r = _make_cp_info(actual_lens, cp_size, r, device)
                pref_host = torch.tensor(prefixes, dtype=torch.int32)
                pref_dev = pref_host.to(device=device, dtype=torch.int64)
                t_local = sum(chunk_lens_r[r])
                cp_ctx_r = build_cp_context_for_forward(
                    cp_info_r,
                    cp_size,
                    r,
                    t_local,
                    device,
                    prefix_lengths=pref_dev,
                    prefix_lengths_host=pref_host,
                )
                attn_r = _make_attn_inputs(
                    kv_comp,
                    reqs_comp,
                    is_prefill=True,
                    input_lengths=chunk_lens_r[r],
                    prefix_lengths=prefixes,
                    device=device,
                    cp_info=cp_info_r,
                )
                meta_c = build_fused_cp_prefill_meta(args, kv_comp, attn_r, cp_ctx_r, t_local, device)
                self.assertIsNotNone(meta_c.cp_h_comp_plan)
                self.assertIsNotNone(meta_c.cp_kv_write_meta.h_persist_plan)
                metas_comp.append(meta_c)

                g_offs = []
                off = 0
                for L_b in actual_lens:
                    g_offs.append(off)
                    off += L_b
                x_loc = torch.zeros((t_local, args.dim), dtype=torch.bfloat16, device=device)
                rel_idx = 0
                for b, (L_b, P_b, ch_b) in enumerate(zip(actual_lens, prefixes, cp_ctx_r.chunk_lengths_per_req)):
                    pair_b = ch_b // 2
                    padded_b = ch_b * cp_size
                    for li in range(pair_b):
                        gp = r * pair_b + li
                        if gp < L_b:
                            x_loc[rel_idx + li] = x_full[g_offs[b] + gp]
                    for li in range(pair_b):
                        gp = padded_b - (r + 1) * pair_b + li
                        if gp < L_b:
                            x_loc[rel_idx + pair_b + li] = x_full[g_offs[b] + gp]
                    rel_idx += ch_b

                with torch.inference_mode():
                    _q_down_raw, kv_raw, comp_raw = mod._project_q_down_kv_comp(x_loc)
                    kv_views, st_views, hca_views = mod._get_paged_pools(kv_comp, 0)
                    swa_2d, swa_stride_bf16, _, swa_tpb, swa_eb = kv_views
                    st_2d, st_stride_f32, _, st_tpb, st_eb = st_views
                    swa_bt = meta_c.block_tables[fao.SWA_KV_TAG]
                    st_bt = meta_c.block_tables[fao.HCA_STATE_TAG]

                    plan = meta_c.cp_h_comp_plan
                    packed_c = torch.empty((t_local, 512 + plan.extra_cols), dtype=torch.bfloat16, device=device)
                    fao._ernie_h_kv_state_write(
                        kv_raw, mod.kv_norm_w, kv_raw, mod.kv_norm_w,
                        meta_c.positions_i32, meta_c.doc_ids_i32, meta_c.req_seq_end_i32,
                        mod.freqs_ri, packed_c[:, :512], packed_c[:, :512],
                        swa_2d, swa_bt, packed_c[:, :512], st_bt,
                        t_local, int(mod.freqs_ri.shape[0]),
                        int(swa_bt.shape[1]), swa_tpb, swa_eb, swa_stride_bf16,
                        0, st_tpb, st_eb, st_stride_f32, mod.norm_eps,
                        write_pools_direct=False, emit_state_out=False, has_comp=False,
                    )
                    if plan.n_local_pool > 0:
                        pf32 = packed_c.view(torch.float32)
                        fao._ernie_h_cp_pre_compress_kernel[(plan.n_local_pool,)](
                            plan.local_pool_items, comp_raw, mod.comp_ape_f32, mod.comp_norm_w,
                            mod.freqs_ri, meta_c.positions_i32, packed_c, pf32,
                            plan.local_seg_cum, plan.local_seg_local_start,
                            comp_raw.stride(0), packed_c.stride(0), pf32.stride(0),
                            int(mod.freqs_ri.shape[0]), plan.n_local_segs, plan.payload_slots,
                            mod.norm_eps, BSEARCH_STEPS=plan.bsearch_steps_local,
                            USE_2STAGE=(plan.n_global_pool <= 64), num_warps=4,
                        )
                    if plan.n_local_trail > 0:
                        fao._ernie_h_cp_pre_trail_kernel[(plan.n_local_trail,)](
                            plan.local_trail_items, comp_raw, packed_c,
                            plan.local_seg_cum, plan.local_seg_local_start,
                            comp_raw.stride(0), packed_c.stride(0),
                            plan.n_local_segs, plan.payload_slots,
                            BSEARCH_STEPS=plan.bsearch_steps_local, num_warps=4,
                        )
                    local_slices_comp.append(packed_c)

                    packed_u = torch.empty((t_local, 2560), dtype=torch.bfloat16, device=device)
                    fao._ernie_h_kv_state_write(
                        kv_raw, mod.kv_norm_w, comp_raw, mod.comp_ape_f32,
                        meta_c.positions_i32, meta_c.doc_ids_i32, meta_c.req_seq_end_i32,
                        mod.freqs_ri, packed_u[:, :512], packed_u.view(torch.float32)[:, 256:],
                        swa_2d, swa_bt, st_2d, st_bt,
                        t_local, int(mod.freqs_ri.shape[0]),
                        int(swa_bt.shape[1]), swa_tpb, swa_eb, swa_stride_bf16,
                        int(st_bt.shape[1]), st_tpb, st_eb, st_stride_f32, mod.norm_eps,
                        write_pools_direct=False, emit_state_out=True, has_comp=True,
                    )
                    local_slices_uncomp.append(packed_u)

            all_c = torch.cat(local_slices_comp, dim=0)
            all_u = torch.cat(local_slices_uncomp, dim=0)
            restored_c = all_c.index_select(0, metas_comp[0].cp_ctx.unpad_restore)
            restored_u = all_u.index_select(0, metas_comp[0].cp_ctx.unpad_restore)

            self.assertTrue(torch.equal(restored_c[:, :512], restored_u[:, :512]))

            meta_r0 = metas_comp[0]
            wmeta = meta_r0.cp_kv_write_meta
            plan0 = meta_r0.cp_h_comp_plan
            with torch.inference_mode():
                kv_vc, st_vc, hca_vc = mod._get_paged_pools(kv_comp, 0)
                swa_2d_c, swa_str_c, _, swa_tpb, swa_eb = kv_vc
                st_2d_c, st_str_c, _, st_tpb, st_eb = st_vc
                hca_2d_c, hca_str_c, _, hca_tpb, hca_eb = hca_vc
                swa_bt = wmeta.block_tables[fao.SWA_KV_TAG]
                st_bt = wmeta.block_tables[fao.HCA_STATE_TAG]
                hca_bt = wmeta.block_tables[fao.HCA_KV_TAG]

                if plan0.n_global_pool > 0:
                    rf32 = restored_c.view(torch.float32)
                    fao._ernie_h_cp_post_unpack_pool_kernel[(plan0.n_global_pool,)](
                        plan0.global_pool_items, plan0.partial_slots, wmeta.req_prefix_i32,
                        restored_c, rf32, plan0.all_seg_cum, plan0.all_seg_global_start,
                        mod.comp_norm_w, mod.freqs_ri, st_2d_c, st_bt, hca_2d_c, hca_bt,
                        restored_c.stride(0), rf32.stride(0), int(mod.freqs_ri.shape[0]),
                        plan0.n_all_segs, plan0.payload_slots,
                        st_bt.stride(0), int(st_bt.shape[1]), st_tpb, st_eb, st_str_c,
                        hca_bt.stride(0), int(hca_bt.shape[1]), hca_tpb, hca_eb, hca_str_c,
                        mod.norm_eps, BSEARCH_STEPS=plan0.bsearch_steps_all, num_warps=4,
                    )
                p_counts, p_swa_items, _, _, _, _, _ = wmeta.h_persist_plan
                fao._ernie_h_attn_ring_persist_compact_kernel[
                    (min(max(wmeta.num_tokens, 1), 1024),)
                ](
                    p_counts, p_swa_items, p_swa_items, restored_c[:, :512], restored_c[:, :512],
                    swa_2d_c, swa_2d_c, restored_c.stride(0), 1024, swa_str_c, st_str_c,
                    HAS_COMP=False, num_warps=4,
                )
                if plan0.n_global_trail > 0:
                    fao._ernie_h_cp_post_trail_write_kernel[(plan0.n_global_trail,)](
                        plan0.global_trail_items, restored_c, plan0.all_seg_cum,
                        plan0.all_seg_global_start, mod.comp_ape_f32, st_2d_c, st_bt,
                        restored_c.stride(0), plan0.n_all_segs, plan0.payload_slots,
                        st_bt.stride(0), int(st_bt.shape[1]), st_tpb, st_eb, st_str_c,
                        BSEARCH_STEPS=plan0.bsearch_steps_all, num_warps=4,
                    )

                kv_vu, st_vu, hca_vu = mod._get_paged_pools(kv_uncomp, 0)
                swa_2d_u, swa_str_u, _, _, _ = kv_vu
                st_2d_u, st_str_u, _, _, _ = st_vu
                hca_2d_u, hca_str_u, _, _, _ = hca_vu
                su_f32 = restored_u.view(torch.float32)[:, 256:]
                fao._ernie_h_attn_comp_pool_chunk_kernel[(wmeta.h_max_new_blocks_per_req, wmeta.batch_size)](
                    wmeta.req_start_q_i32, wmeta.req_prefix_i32, wmeta.req_seq_end_i32,
                    su_f32, mod.comp_norm_w, mod.freqs_ri, st_2d_u, st_bt, hca_2d_u, hca_bt,
                    wmeta.batch_size, wmeta.h_max_new_blocks_per_req, su_f32.stride(0),
                    int(mod.freqs_ri.shape[0]), st_bt.stride(0), int(st_bt.shape[1]),
                    st_tpb, st_eb, st_str_u, hca_bt.stride(0), int(hca_bt.shape[1]),
                    hca_tpb, hca_eb, hca_str_u, mod.norm_eps, num_warps=8,
                )
                fao._ernie_h_attn_ring_persist_kernel[(wmeta.num_tokens,)](
                    wmeta.positions_i32, wmeta.doc_ids_i32, wmeta.req_seq_end_i32,
                    restored_u[:, :512], su_f32, swa_2d_u, swa_bt, st_2d_u, st_bt,
                    wmeta.num_tokens, restored_u.stride(0), su_f32.stride(0),
                    swa_bt.stride(0), int(swa_bt.shape[1]), swa_tpb, swa_eb, swa_str_u,
                    st_bt.stride(0), int(st_bt.shape[1]), st_tpb, st_eb, st_str_u,
                    PERSIST_STATE_RING_SURVIVORS=False, HAS_COMP=True, num_warps=4,
                )

            self.assertTrue(
                torch.equal(swa_2d_c.view(torch.uint8), swa_2d_u.view(torch.uint8)),
                f"swa_2d mismatch for cp={cp_size} lens={actual_lens}",
            )
            self.assertTrue(
                torch.equal(st_2d_c.view(torch.uint8), st_2d_u.view(torch.uint8)),
                f"st_2d mismatch for cp={cp_size} lens={actual_lens}",
            )
            hca_diff = float((hca_2d_c.float() - hca_2d_u.float()).abs().max().item())
            torch.testing.assert_close(hca_2d_c.float(), hca_2d_u.float(), rtol=8e-3, atol=4e-3)
            self.assertLessEqual(hca_diff, 4e-3)

            if cp_size == 2 and actual_lens == [2056]:
                # Also verify oracle CP=1 HAS_COMP=True compact persist vs full persist
                kv_c1 = base_kv.clone_deep()
                kv_u1 = base_kv.clone_deep()
                req_c1 = FakeRequest(kv_c1)
                req_u1 = FakeRequest(kv_u1)
                req_c1.tables = {k: list(v) for k, v in reqs_ref[0].tables.items()}
                req_u1.tables = {k: list(v) for k, v in reqs_ref[0].tables.items()}
                with torch.inference_mode():
                    kv_v1, st_v1, _ = mod._get_paged_pools(kv_c1, 0)
                    kv_v2, st_v2, _ = mod._get_paged_pools(kv_u1, 0)
                    p_cnt, p_swa, p_st, _, _, _, _ = wmeta.h_persist_plan
                    fao._ernie_h_attn_ring_persist_compact_kernel[
                        (min(max(wmeta.num_tokens, 1), 1024),)
                    ](
                        p_cnt, p_swa, p_st, restored_u[:, :512], su_f32,
                        kv_v1[0], st_v1[0], restored_u.stride(0), su_f32.stride(0),
                        kv_v1[1], st_v1[1], HAS_COMP=True, num_warps=4,
                    )
                    fao._ernie_h_attn_ring_persist_kernel[(wmeta.num_tokens,)](
                        wmeta.positions_i32, wmeta.doc_ids_i32, wmeta.req_seq_end_i32,
                        restored_u[:, :512], su_f32, kv_v2[0], swa_bt, st_v2[0], st_bt,
                        wmeta.num_tokens, restored_u.stride(0), su_f32.stride(0),
                        swa_bt.stride(0), int(swa_bt.shape[1]), swa_tpb, swa_eb, kv_v2[1],
                        st_bt.stride(0), int(st_bt.shape[1]), st_tpb, st_eb, st_v2[1],
                        PERSIST_STATE_RING_SURVIVORS=False, HAS_COMP=True, num_warps=4,
                    )
                self.assertTrue(torch.equal(kv_v1[0].view(torch.uint8), kv_v2[0].view(torch.uint8)))
                self.assertTrue(torch.equal(st_v1[0].view(torch.uint8), st_v2[0].view(torch.uint8)))

    def test_dp_ep_dispatcher_fail_closed_and_pdfusion_prepare_moe_forward(self):
        from unittest import mock

        from rtp_llm.models_py.model_desc.ernie55.model import Ernie55Model
        from rtp_llm.models_py.modules.ernie55.fused_moe.latent_moe_fp8 import (
            ErnieFusedLatentMoe,
        )

        # 1) Non-MegaMoE DP+EP (ep_size>1, dp_size>1) without dp_ep_dispatcher or
        #    routed_reduce_fn must fail closed instead of running mismatched ep_group all_reduce.
        fake_moe = ErnieFusedLatentMoe.__new__(ErnieFusedLatentMoe)
        torch.nn.Module.__init__(fake_moe)
        fake_moe.ep_size = 2
        fake_moe.dp_size = 2
        fake_moe.ep_group = object()
        fake_moe._mega_moe_enabled = False
        fake_moe.dp_ep_dispatcher = None
        fake_moe.is_nvfp4_routed = False
        fake_moe.scale_ue8m0 = False
        fake_moe.hidden_size = 64
        fake_moe.latent_dim = 64
        fake_moe.latent_dim_padded = 64
        fake_moe.has_shared = False
        fake_moe.decode_threshold = 256
        fake_moe._should_use_decode = lambda _n, is_decode: bool(is_decode)
        fake_moe._resolve_routing = lambda x, n, _ov: (
            torch.ones((n, 2), device=x.device, dtype=torch.float32),
            torch.zeros((n, 2), device=x.device, dtype=torch.int32),
        )
        fake_moe._launch_prefill_histogram = lambda _ids: None
        fake_moe._project_fc1_shared = lambda x, _n, _pq: torch.zeros(
            (x.shape[0], 64), device=x.device, dtype=torch.bfloat16
        )
        fake_moe._prequant_shared_view = lambda _sv: None
        fake_moe._execute_routed_decode_masked = lambda z, _s, _p, _i: torch.zeros(
            (z.shape[0], 64), device=z.device, dtype=torch.bfloat16
        )

        x = torch.zeros((4, 64), dtype=torch.bfloat16)
        with (
            mock.patch(
                "rtp_llm.models_py.modules.ernie55.fused_moe.latent_moe_fp8.fp8_group_quant_1x128",
                return_value=(x.to(torch.float8_e4m3fn), torch.ones((4, 1), dtype=torch.float32)),
            ),
            self.assertRaisesRegex(RuntimeError, "ERNIE55_DP_EP_DISPATCHER_REQUIRED"),
        ):
            ErnieFusedLatentMoe.forward(fake_moe, x, is_decode=True)

        # 2) Ernie55Model.prepare_moe_forward synchronizes peer prefill so decode rank
        #    exits graph mode and receives (max_tokens, any_prefill, rank_counts).
        fake_model = Ernie55Model.__new__(Ernie55Model)
        fake_model.args = SimpleNamespace(dp_size=2, ep_size=2)
        fake_model.transformer = None
        fake_model._moe_forward_plan = None

        with mock.patch(
            "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer._all_reduce_stage_plan_int64",
            return_value=(16, [1, 0, 1, -1], (16, 2)),
        ):
            allow = Ernie55Model.prepare_moe_forward(
                fake_model, tokens=2, is_prefill=False, local_can_run_graph=True, q_len=1
            )
        self.assertFalse(allow)
        self.assertEqual(fake_model._moe_forward_plan, (16, True, (16, 2)))

        with mock.patch(
            "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer._all_reduce_stage_plan_int64",
            return_value=(4, [0, 0, 1, -1], (4, 2)),
        ):
            allow_ok = Ernie55Model.prepare_moe_forward(
                fake_model, tokens=2, is_prefill=False, local_can_run_graph=True, q_len=1
            )
        self.assertTrue(allow_ok)
        self.assertIsNone(fake_model._moe_forward_plan)

    def test_mtp_model_cp_enabled_cp1_gathers_last_hidden_by_request(self):
        from unittest import mock

        from rtp_llm.models_py.model_desc.ernie55.model import Ernie55Model
        from rtp_llm.models_py.model_desc.ernie55.mtp_model import Ernie55MtpModel
        from rtp_llm.ops.compute_ops import PyModelOutputs

        fake_mtp = Ernie55MtpModel.__new__(Ernie55MtpModel)
        fake_mtp._cp_enabled = True
        fake_mtp._last_cp_prefill_ctx = None
        fake_mtp._mtp_last_hidden_states = None
        fake_mtp.kv_cache = object()

        hidden = torch.arange(5 * 4, dtype=torch.bfloat16).reshape(5, 4)
        attn = SimpleNamespace(
            is_prefill=True,
            is_target_verify=False,
            input_lengths=torch.tensor([2, 3], dtype=torch.int32),
            input_lengths_device=None,
            cu_seqlens=None,
        )
        inputs = SimpleNamespace(attention_inputs=attn)
        with (
            mock.patch.object(
                Ernie55Model,
                "forward",
                return_value=PyModelOutputs(hidden, hidden),
            ),
            mock.patch(
                "rtp_llm.models_py.modules.dsv4.kv_cache_utils.primary_attention_inputs",
                return_value=attn,
            ),
        ):
            Ernie55MtpModel.forward(fake_mtp, inputs, fmha_impl=object())
        got = Ernie55MtpModel.get_mtp_last_hidden_states(fake_mtp, 2)
        assert got is not None
        self.assertEqual(tuple(got.shape), (2, 4))
        self.assertTrue(torch.equal(got[0], hidden[1]))
        self.assertTrue(torch.equal(got[1], hidden[4]))

        # Non-prefill / target-verify stays None when cp_ctx is None.
        attn_verify = SimpleNamespace(
            is_prefill=True,
            is_target_verify=True,
            input_lengths=torch.tensor([2, 3], dtype=torch.int32),
            input_lengths_device=None,
            cu_seqlens=None,
        )
        with (
            mock.patch.object(
                Ernie55Model,
                "forward",
                return_value=PyModelOutputs(hidden, hidden),
            ),
            mock.patch(
                "rtp_llm.models_py.modules.dsv4.kv_cache_utils.primary_attention_inputs",
                return_value=attn_verify,
            ),
        ):
            Ernie55MtpModel.forward(
                fake_mtp,
                SimpleNamespace(attention_inputs=attn_verify),
                fmha_impl=object(),
            )
        self.assertIsNone(fake_mtp._mtp_last_hidden_states)


if __name__ == "__main__":
    unittest.main()
