"""2xSM103 exactness, edge-case, CUDA-Graph, and latency benchmark for MegaTopk."""

import statistics
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import torch.multiprocessing as mp

from rtp_llm.ops.compute_ops import rtp_llm_ops

WORLD = 2


def _reference_rank_topk(
    all_logits: torch.Tensor,  # [world, rows, local_len]
    local_lens: torch.Tensor,  # [world, rows]
    positions: torch.Tensor,   # [rows]
    k: int,
    page_tokens: int,
    rank: int,
):
    """Exact reference matching MegaTopk tie-breaking: (value desc, rank asc, local_pos asc)."""
    world, rows, _ = all_logits.shape
    out = torch.full((rows, k), -1, dtype=torch.int32)
    counts = torch.zeros((rows,), dtype=torch.int32)
    for r in range(rows):
        if int(positions[r]) < 0:
            continue
        cands = []
        for rk in range(world):
            ll = int(local_lens[rk, r])
            vals = all_logits[rk, r, :ll].tolist()
            for lp, v in enumerate(vals):
                cands.append((v, -rk, -lp, rk, lp))
        cands.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
        picked = sorted(lp for _, _, _, rk, lp in cands[:k] if rk == rank)
        counts[r] = len(picked)
        for idx, lp in enumerate(picked):
            page = lp // page_tokens
            off = lp % page_tokens
            out[r, idx] = (page * world + rank) * page_tokens + off
    return out, counts


def _worker(rank: int, init_file: str):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        world_size=WORLD,
        rank=rank,
        timeout=timedelta(seconds=120),
    )
    try:
        props = torch.cuda.get_device_properties(device)
        if rank == 0:
            print(
                f"GPU_INFO name={props.name} cc=({props.major}, {props.minor}) sms={props.multi_processor_count}",
                flush=True,
            )
        pg = dist.group.WORLD
        resident_t = torch.tensor(
            rtp_llm_ops.mega_topk_resident_clusters(), dtype=torch.int64, device=device
        )
        dist.all_reduce(resident_t, op=dist.ReduceOp.MIN, group=pg)
        resident = resident_t.tolist()
        slots = max(resident)
        ws_bytes = rtp_llm_ops.mega_topk_workspace_bytes(WORLD, slots)
        ws = symm.empty((ws_bytes,), dtype=torch.uint8, device=device)
        handle = symm.rendezvous(ws, group=pg)
        peers = torch.tensor(handle.buffer_ptrs, dtype=torch.int64, device=device)
        mcast_ptr = int(handle.multicast_ptr)
        epochs = torch.zeros(slots, dtype=torch.int32, device=device)
        ws.zero_()
        torch.cuda.synchronize(device)
        dist.barrier()
        if rank == 0:
            print(f"MEGA_TOPK_INIT resident={resident} slots={slots} mcast={mcast_ptr != 0}", flush=True)

        kv_page = 64
        page_tokens = 64

        def run_once(logits, local_lens, positions, block_table, k, max_local_kvlen):
            rows = logits.size(0)
            out = torch.empty((rows, k), dtype=torch.int32, device=device)
            cnt = torch.empty((rows,), dtype=torch.int32, device=device)
            rtp_llm_ops.mega_topk(
                logits, local_lens, positions, block_table, 4, kv_page,
                out, cnt, peers, mcast_ptr, epochs, rank, WORLD, k,
                max_local_kvlen, resident, page_tokens,
            )
            return out, cnt

        # 1. Exactness checks: normal K3.1 shape, padding rows, short rows (<k), heavy ties (radix fallback)
        for case_idx, (tag, rows, local_len, k, mode) in enumerate((
            ("normal_128x6250_k1024", 128, 6250, 1024, "normal"),
            ("normal_128x6250_k2048", 128, 6250, 2048, "normal"),
            ("heavy_ties_16x4096_k1024", 16, 4096, 1024, "ties"),
            ("mixed_pad_short_16x2048_k1024", 16, 2048, 1024, "mixed"),
            ("large_bstar_gt256_16x4096_k1024", 16, 4096, 1024, "large_bstar"),
            ("large_bstar_multipass_16x4096_k1024", 16, 4096, 1024, "large_bstar_multipass"),
            ("unstaged_k2052_16x4096_k2052", 16, 4096, 2052, "unstaged_short"),
            ("clustered_16x20000_k1024", 16, 20000, 1024, "normal"),
        )):
            g = torch.Generator(device="cpu")
            g.manual_seed(100 + case_idx)
            width = ((local_len + 63) // 64) * 64
            all_logits = torch.randn((WORLD, rows, width), dtype=torch.float32, generator=g)
            if mode == "ties":
                all_logits = torch.round(all_logits * 2.0) / 2.0  # heavy ties -> radix fallback
            elif mode == "large_bstar":
                # Narrow spread puts >256 distinct float32 values in b* -> exercises find_theta_large_fallback
                all_logits = 1.0 + all_logits * 1e-4
            elif mode == "large_bstar_multipass":
                # Deterministic multi-pass find_theta_large_fallback: 200/rank above b* (400 total),
                # 500/rank (1000 total, 256 < 1000 <= 4096) in b* sharing top-12 bits (0x3f8) with
                # dense collisions in bits [19:12] so pass 1 cannot early-exit and >=2 radix passes run.
                all_logits = torch.full((WORLD, rows, width), -1.0, dtype=torch.float32)
                all_logits[:, :, :200] = 2.0
                hi8 = torch.randint(0, 64, (WORLD, rows, 500), dtype=torch.int32, generator=g) << 12
                lo12 = torch.randint(0, 4096, (WORLD, rows, 500), dtype=torch.int32, generator=g)
                bstar_bits = (0x3F800000 | hi8 | lo12).to(torch.int32)
                all_logits[:, :, 200:700] = bstar_bits.view(torch.float32)
            all_lens = torch.full((WORLD, rows), local_len, dtype=torch.int32)
            positions = torch.full((rows,), WORLD * local_len - 1, dtype=torch.int32)
            if mode == "mixed":
                positions[0] = -1
                positions[1] = 200
                all_lens[:, 1] = 100
                all_lens[0, 2] = 500
                all_lens[1, 2] = 1500
                positions[2] = 1999
            elif mode == "unstaged_short":
                # Row 1 has total valid len < k=2052 to verify -1 tail padding on non-staged flush path.
                all_lens[:, 1] = 500
                positions[1] = 999

            logits_d = all_logits[rank].to(device).contiguous()
            lens_d = all_lens[rank].to(device).contiguous()
            pos_d = positions.to(device).contiguous()
            bt_d = torch.arange(width // kv_page, dtype=torch.int32, device=device).unsqueeze(0).expand((rows + 3) // 4, -1).contiguous()

            out_d, cnt_d = run_once(logits_d, lens_d, pos_d, bt_d, k, width)
            torch.cuda.synchronize(device)
            # Check exact reference on subset of rows (all rows if <=16, else first 8 + last 4)
            check_rows = list(range(rows)) if rows <= 16 else (list(range(8)) + list(range(rows - 4, rows)))
            ref_out, ref_cnt = _reference_rank_topk(
                all_logits[:, check_rows, :], all_lens[:, check_rows], positions[check_rows], k, page_tokens, rank
            )
            got_out = out_d[check_rows].cpu()
            got_cnt = cnt_d[check_rows].cpu()
            assert torch.equal(got_cnt, ref_cnt), f"{tag} rank={rank} count mismatch: {got_cnt} vs {ref_cnt}"
            for ri in range(len(check_rows)):
                c = int(got_cnt[ri])
                assert torch.equal(
                    got_out[ri, :c].sort().values, ref_out[ri, :c]
                ), f"{tag} rank={rank} row={ri} set mismatch"
                assert (
                    got_out[ri, c:] == -1
                ).all().item(), f"{tag} rank={rank} row={ri} tail pad mismatch"
            if rank == 0:
                print(f"PARITY {tag}: BIT-EXACT OK", flush=True)

        # 1b. Bit-exact parity: mega_topk(direct_slots=True / global_page_tokens=0) vs
        #     mega_topk(global_page_tokens=64) + map_dsa_chunk_slots (normal, padding, short, heavy_ties)
        from types import SimpleNamespace
        from rtp_llm.models_py.triton_kernels.mla.dsa_kv_chunk import map_dsa_chunk_slots

        for tag, rows, local_len, k, mode in (
            ("direct_normal_128x6250", 128, 6250, 1024, "normal"),
            ("direct_padding_rows", 32, 6250, 1024, "padding"),
            ("direct_short_rows", 32, 200, 1024, "short"),
            ("direct_heavy_ties", 32, 6250, 1024, "heavy_ties"),
        ):
            width = ((local_len + 63) // 64) * 64
            g = torch.Generator(device=device)
            g.manual_seed(777 + rank + rows)
            if mode == "heavy_ties":
                logits_d = torch.full((rows, width), 0.5, dtype=torch.float32, device=device)
                logits_d[:, ::257] = 1.0
            else:
                logits_d = torch.randn((rows, width), dtype=torch.float32, device=device, generator=g)
            lens_d = torch.full((rows,), local_len, dtype=torch.int32, device=device)
            if mode == "short":
                pos_d = torch.full((rows,), WORLD * local_len - 1, dtype=torch.int32, device=device)
            elif mode == "padding":
                pos_d = torch.full((rows,), WORLD * local_len - 1, dtype=torch.int32, device=device)
                pos_d[::3] = -1
            else:
                pos_d = torch.full((rows,), WORLD * local_len - 1, dtype=torch.int32, device=device)
            # Non-zero physical block IDs (>= 1, matching RTP-LLM KV cache allocator)
            n_req = (rows + 3) // 4
            n_pages = width // kv_page
            bt_d = (
                torch.arange(1, 1 + n_pages, dtype=torch.int32, device=device)
                .unsqueeze(0)
                .expand(n_req, -1)
                .contiguous()
            )
            out_glob = torch.empty((rows, k), dtype=torch.int32, device=device)
            cnt_glob = torch.empty((rows,), dtype=torch.int32, device=device)
            out_dir = torch.empty((rows, k), dtype=torch.int32, device=device)
            cnt_dir = torch.empty((rows,), dtype=torch.int32, device=device)
            rtp_llm_ops.mega_topk(
                logits_d, lens_d, pos_d, bt_d, 4, kv_page,
                out_glob, cnt_glob, peers, mcast_ptr, epochs, rank, WORLD, k,
                width, resident, page_tokens,
            )
            rtp_llm_ops.mega_topk(
                logits_d, lens_d, pos_d, bt_d, 4, kv_page,
                out_dir, cnt_dir, peers, mcast_ptr, epochs, rank, WORLD, k,
                width, resident, 0,
            )
            mapped_slots = torch.empty((rows, k), dtype=torch.int32, device=device)
            mapped_lens = torch.empty((rows,), dtype=torch.int32, device=device)
            mapped_cnts = torch.empty((rows,), dtype=torch.int32, device=device)
            fake_params = SimpleNamespace(
                is_prefill=False,
                batch_indice_d=torch.arange(n_req, dtype=torch.int32, device=device).repeat_interleave(4)[:rows],
                page_size=page_tokens,
                shard_size=WORLD,
                shard_rank=rank,
                kernel_page_size=kv_page,
            )
            fake_block = SimpleNamespace(slices=None, start=0, width=width)
            map_dsa_chunk_slots(
                out_glob,
                fake_params,
                fake_block,
                mapped_slots,
                block_table=bt_d.to(torch.int64),
                lengths=mapped_lens,
                counts=mapped_cnts,
            )
            torch.cuda.synchronize(device)
            assert torch.equal(out_dir, mapped_slots), f"{tag}: direct slots != mapped_slots"
            assert torch.equal(cnt_dir, mapped_cnts), f"{tag}: direct count != mapped_cnts"
            assert torch.equal(cnt_dir, mapped_lens), f"{tag}: direct count != mapped_lens"
            if rank == 0:
                print(f"PARITY {tag}: BIT-EXACT (direct mega_topk == global + map_dsa_chunk_slots)", flush=True)


        # 1c. Dual-group distinct-block_table regression test ("indexer_kv" vs "full" SFA):
        #     Verifies IndexerKVOp._mega_topk_decode uses sfa_params.block_table (NOT
        #     indexer_params.block_table), PageRRSparseMlaOp.forward skips map_dsa_chunk_slots,
        #     and standalone sfa_params=None still returns global positions even when
        #     indexer_params.sfa_execution is populated!
        from unittest import mock
        from rtp_llm.models_py.modules.base.cuda.indexer_kv_op import IndexerKVOp
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_page_rr_impl import (
            PageRRSparseMlaOp,
        )

        dg_rows, dg_local_len, dg_k = 32, 6250, 1024
        dg_width = ((dg_local_len + 63) // 64) * 64
        dg_n_req = dg_rows // 4
        dg_n_pages = dg_width // kv_page
        g_dg = torch.Generator(device=device)
        g_dg.manual_seed(20261205 + rank)
        dg_logits = torch.randn((dg_rows, dg_width), dtype=torch.float32, device=device, generator=g_dg)
        dg_lens = torch.full((dg_n_req, 4), dg_local_len, dtype=torch.int32, device=device)
        dg_pos = torch.full((dg_rows,), WORLD * dg_local_len - 1, dtype=torch.int32, device=device)
        # Distinct physical block_tables for "indexer_kv" vs "full" KV groups!
        bt_indexer = (
            torch.arange(1, 1 + dg_n_pages, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(dg_n_req, -1)
            .contiguous()
        )
        bt_full = (
            (1000 + torch.arange(dg_n_pages, 0, -1, dtype=torch.int32, device=device))
            .unsqueeze(0)
            .expand(dg_n_req, -1)
            .contiguous()
        )
        dg_batch_idx = torch.arange(dg_n_req, dtype=torch.int32, device=device).repeat_interleave(4)
        dg_block = SimpleNamespace(slices=None, start=0, width=dg_width)

        def _make_ws():
            bufs = {}
            def _ws(name, shape, dtype):
                if name not in bufs:
                    bufs[name] = torch.empty(shape, dtype=dtype, device=device)
                return bufs[name]
            return _ws

        idx_exec = SimpleNamespace(
            rows=dg_rows,
            queries=4,
            blocks=[dg_block],
            finish=lambda: None,
        )
        # Populate indexer_params.sfa_execution intentionally to mimic real Decode capture
        # (B1 bug would erroneously read this instead of sfa_params.sfa_execution!).
        decoy_sfa_exec = SimpleNamespace(
            accepts_direct_mega_topk_slots=True,
            _direct_mega_topk=None,
            block_ids=bt_indexer.to(torch.int64),
            rows=dg_rows,
            blocks=[dg_block],
        )
        real_sfa_exec = SimpleNamespace(
            accepts_direct_mega_topk_slots=True,
            _direct_mega_topk=None,
            block_ids=bt_full.to(torch.int64),
            rows=dg_rows,
            blocks=[dg_block],
            begin=lambda: _make_ws(),
            finish=lambda: None,
        )
        indexer_params = SimpleNamespace(
            is_prefill=False,
            is_warmup=False,
            kernel_page_size=kv_page,
            page_size=page_tokens,
            shard_size=WORLD,
            shard_rank=rank,
            max_owner_columns=dg_n_pages,
            block_table=bt_indexer,
            positions_d=dg_pos,
            batch_indice_d=dg_batch_idx,
            decode=SimpleNamespace(local_causal_lens=dg_lens),
            sfa_execution=decoy_sfa_exec,
        )
        sfa_params = SimpleNamespace(
            is_prefill=False,
            is_warmup=False,
            kernel_page_size=kv_page,
            page_size=page_tokens,
            shard_size=WORLD,
            shard_rank=rank,
            max_owner_columns=dg_n_pages,
            block_table=bt_full,
            positions_d=dg_pos,
            batch_indice_d=dg_batch_idx,
            sfa_execution=real_sfa_exec,
        )

        class _StubSelector:
            max_local_kvlen = dg_width
            def __call__(self, logits, local_lens, positions, block_table, rpr, out, count, *, direct_slots=False):
                rtp_llm_ops.mega_topk(
                    logits, local_lens, positions, block_table, rpr, kv_page,
                    out, count, peers, mcast_ptr, epochs, rank, WORLD, dg_k,
                    dg_width, resident, 0 if direct_slots else page_tokens,
                )
                return out, count

        class _StubIndexerKVOp(IndexerKVOp):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.topk = dg_k
            def _score_decode(self, *args, **kwargs):
                return dg_logits

        stub_op = _StubIndexerKVOp()
        stub_sel = _StubSelector()
        dummy_q = torch.empty((dg_n_req, 4, 32, 128), dtype=torch.bfloat16, device=device)

        with mock.patch(
            "rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.page_rr_mega_topk.get_page_rr_mega_topk",
            return_value=stub_sel,
        ):
            # Case A: Standalone caller (sfa_params=None) MUST return global positions, NOT touch decoy_sfa_exec!
            out_standalone = stub_op._mega_topk_decode(
                dummy_q, None, None, None, indexer_params, idx_exec, _make_ws(), sfa_params=None
            )
            assert decoy_sfa_exec._direct_mega_topk is None, "decoy_sfa_exec was mutated when sfa_params=None"

            # Reference: map standalone global positions through bt_full (SFA "full" group) and bt_indexer
            ref_full_slots = torch.empty((dg_rows, dg_k), dtype=torch.int32, device=device)
            ref_full_lens = torch.empty((dg_rows,), dtype=torch.int32, device=device)
            ref_full_cnts = torch.empty((dg_rows,), dtype=torch.int32, device=device)
            map_dsa_chunk_slots(
                out_standalone, sfa_params, dg_block, ref_full_slots,
                block_table=bt_full.to(torch.int64), lengths=ref_full_lens, counts=ref_full_cnts,
            )
            ref_idx_slots = torch.empty((dg_rows, dg_k), dtype=torch.int32, device=device)
            map_dsa_chunk_slots(
                out_standalone, indexer_params, dg_block, ref_idx_slots,
                block_table=bt_indexer.to(torch.int64),
            )
            assert not torch.equal(ref_full_slots, ref_idx_slots), "test setup requires distinct block tables"

            # Case B: Explicit sfa_params passed -> MUST map through bt_full and hand off to real_sfa_exec!
            out_direct = stub_op._mega_topk_decode(
                dummy_q, None, None, None, indexer_params, idx_exec, _make_ws(), sfa_params=sfa_params
            )
            torch.cuda.synchronize(device)
            assert real_sfa_exec._direct_mega_topk is not None, "real_sfa_exec did not receive _direct_mega_topk"
            assert real_sfa_exec._direct_mega_topk[0] is out_direct
            assert decoy_sfa_exec._direct_mega_topk is None, "decoy_sfa_exec must remain untouched"
            assert torch.equal(out_direct, ref_full_slots), "direct slots did not use sfa_params.block_table!"
            assert torch.equal(real_sfa_exec._direct_mega_topk[1], ref_full_cnts)
            assert torch.equal(real_sfa_exec._direct_mega_topk[1], ref_full_lens)

            # Case C: PageRRSparseMlaOp.forward MUST skip map_dsa_chunk_slots and consume direct slots + counts!
            captured_attn = {}
            sfa_op = object.__new__(PageRRSparseMlaOp)
            sfa_op.params = sfa_params
            sfa_op.top_k = dg_k
            sfa_op.num_heads = 24
            sfa_op.kernel_heads = 24
            sfa_op.mega_a2a = None
            def _fake_combine(out_t, lse_t, lens_t, output_dim):
                captured_attn["lengths"] = lens_t
                return out_t.transpose(0, 1)
            sfa_op.communicator = SimpleNamespace(
                heads=24,
                is_query_cp_layout=False,
                combine=_fake_combine,
            )
            sfa_op.workspace_owner = SimpleNamespace(
                value_dim=128,
                value_weights={0: torch.zeros((24, 512, 128), dtype=torch.bfloat16, device=device)},
            )
            sfa_op._decode_fp8_backend = lambda: "metadata_free"
            def _fake_attention(q_in, kv_in, slots_in, counts_in):
                captured_attn["slots"] = slots_in
                captured_attn["counts"] = counts_in
                return (
                    torch.zeros((dg_rows, 24, 512), dtype=torch.bfloat16, device=device),
                    torch.zeros((dg_rows, 24), dtype=torch.float32, device=device),
                )
            sfa_op._attention = _fake_attention
            q_prep = torch.zeros((dg_rows, 24, 576), dtype=torch.bfloat16, device=device)
            kv_dummy = torch.zeros((16, 576), dtype=torch.uint8, device=device)

            with mock.patch(
                "rtp_llm.models_py.triton_kernels.mla.dsa_kv_chunk.map_dsa_chunk_slots",
                side_effect=AssertionError("map_dsa_chunk_slots MUST be skipped in direct_slots mode!"),
            ):
                sfa_op.forward(q_prep, kv_dummy, out_direct, 0, prepared_query=True)

            assert captured_attn["slots"] is out_direct
            assert torch.equal(captured_attn["slots"], ref_full_slots)
            assert torch.equal(captured_attn["counts"], ref_full_cnts)
            assert torch.equal(captured_attn["lengths"], ref_full_lens)
            assert real_sfa_exec._direct_mega_topk is None, "_direct_mega_topk must be cleared after consume"
        if rank == 0:
            print("PARITY dual_group_distinct_block_table (standalone+direct+skip_map_slots): BIT-EXACT OK", flush=True)

        # 2. CUDA Graph latency benchmark on K3.1 Decode shapes (and 256-row 512T path)
        for tag, rows, local_len, k in (
            ("K31_decode_128x6250_k1024", 128, 6250, 1024),
            ("K31_decode_128x6250_k2048", 128, 6250, 2048),
            ("K31_decode_128x12500_k1024", 128, 12500, 1024),
            ("K31_decode_256x6250_k1024", 256, 6250, 1024),
        ):
            width = ((local_len + 63) // 64) * 64
            g = torch.Generator(device=device)
            g.manual_seed(42 + rank)
            logits_d = torch.randn((rows, width), dtype=torch.float32, device=device, generator=g)
            lens_d = torch.full((rows,), local_len, dtype=torch.int32, device=device)
            pos_d = torch.full((rows,), WORLD * local_len - 1, dtype=torch.int32, device=device)
            bt_d = torch.arange(width // kv_page, dtype=torch.int32, device=device).unsqueeze(0).expand((rows + 3) // 4, -1).contiguous()
            out_d = torch.empty((rows, k), dtype=torch.int32, device=device)
            cnt_d = torch.empty((rows,), dtype=torch.int32, device=device)

            bt_d = (
                torch.arange(1, 1 + width // kv_page, dtype=torch.int32, device=device)
                .unsqueeze(0)
                .expand((rows + 3) // 4, -1)
                .contiguous()
            )
            bt64 = bt_d.to(torch.int64)
            slots_d = torch.empty((rows, k), dtype=torch.int32, device=device)
            lens_out = torch.empty((rows,), dtype=torch.int32, device=device)
            cnts_out = torch.empty((rows,), dtype=torch.int32, device=device)
            b_params = SimpleNamespace(
                is_prefill=False,
                batch_indice_d=torch.arange((rows + 3) // 4, dtype=torch.int32, device=device).repeat_interleave(4)[:rows],
                page_size=page_tokens,
                shard_size=WORLD,
                shard_rank=rank,
                kernel_page_size=kv_page,
            )
            b_block = SimpleNamespace(slices=None, start=0, width=width)

            def call_old():
                rtp_llm_ops.mega_topk(
                    logits_d, lens_d, pos_d, bt_d, 4, kv_page,
                    out_d, cnt_d, peers, mcast_ptr, epochs, rank, WORLD, k,
                    width, resident, page_tokens,
                )
                map_dsa_chunk_slots(
                    out_d, b_params, b_block, slots_d,
                    block_table=bt64, lengths=lens_out, counts=cnts_out,
                )

            def call_direct():
                rtp_llm_ops.mega_topk(
                    logits_d, lens_d, pos_d, bt_d, 4, kv_page,
                    out_d, cnt_d, peers, mcast_ptr, epochs, rank, WORLD, k,
                    width, resident, 0,
                )

            def bench_fn(fn):
                for _ in range(4):
                    fn()
                torch.cuda.synchronize(device)
                dist.barrier()
                reps = 24
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(reps):
                        fn()
                for _ in range(5):
                    graph.replay()
                torch.cuda.synchronize(device)
                dist.barrier()
                ts = []
                for _ in range(30):
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    graph.replay()
                    e.record()
                    e.synchronize()
                    ts.append(s.elapsed_time(e) * 1000.0 / reps)
                return statistics.median(ts)

            med_old = bench_fn(call_old)
            med_dir = bench_fn(call_direct)
            if rank == 0:
                print(
                    f"BENCH {tag} (world={WORLD}, mcast={mcast_ptr != 0}): "
                    f"global+map_slots={med_old:.2f}us | direct_slots={med_dir:.2f}us "
                    f"(saved {med_old - med_dir:.2f}us/call, 24L={24 * (med_old - med_dir) / 1000.0:.3f}ms)",
                    flush=True,
                )
    finally:
        dist.destroy_process_group()


def main():
    assert torch.cuda.device_count() >= WORLD, f"Need >= {WORLD} GPUs"
    with tempfile.TemporaryDirectory() as tmpdir:
        init_file = str(Path(tmpdir) / "init")
        mp.spawn(_worker, args=(init_file,), nprocs=WORLD, join=True)


if __name__ == "__main__":
    main()
