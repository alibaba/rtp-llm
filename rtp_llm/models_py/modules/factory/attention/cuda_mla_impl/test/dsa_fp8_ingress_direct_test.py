"""1xSM103 0-ULP bit-exact parity & microbenchmark for Single-Pass FP8 DSA KV Ingress + Direct Reuse."""

from __future__ import annotations

import math
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
    dsa_kv_ingress as ingress_mod,
    mla_page_rr_cache_gather as gather_mod,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.dsa_kv_ingress import (
    DsaKVIngress,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.dsa_kv_workspace import (
    DsaWorkspaceOwner,
    ExternalActivationBudget,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_page_rr_cache_gather import (
    MlaPageRRCacheGather,
)
from rtp_llm.models_py.modules.hybrid.natural_outer_layout import NaturalOuterLayout
from rtp_llm.models_py.modules.hybrid.query_layout import QueryLayout
from rtp_llm.ops import compute_ops
from rtp_llm.ops.compute_ops import rtp_llm_ops


def _make_layouts(
    lengths: list[int],
    prefixes: list[int],
    tp_size: int,
    tp_rank: int,
    device: torch.device,
    *,
    natural: bool = True,
):
    """Build real QueryLayout / NaturalOuterLayout matching CP8 Zigzag & Natural contracts."""
    # Each request is padded to 2 * tp_size for Zigzag symmetry.
    chunks = 2 * tp_size
    padded_per_req = [((n + chunks - 1) // chunks) * chunks for n in lengths]
    physical_rows = sum(padded_per_req)
    local_rows = physical_rows // tp_size

    # Build rank-major Zigzag -> natural permutation matching CP8 ALL_GATHER.
    # Chunk c of request r (size padded_per_req[r] // (2*tp)) goes to rank c (first half)
    # and rank (tp-1 - (c-tp)) (second half).
    rank_buckets = [[] for _ in range(tp_size)]
    nat_offset = 0
    padding_mask = torch.ones(physical_rows, dtype=torch.int32, device=device)
    for n, p in zip(lengths, padded_per_req):
        half = p // chunks
        for r in range(tp_size):
            # front chunk
            c0 = nat_offset + r * half
            # back chunk
            c1 = nat_offset + (2 * tp_size - 1 - r) * half
            rank_buckets[r].extend(range(c0, c0 + half))
            rank_buckets[r].extend(range(c1, c1 + half))
        if p > n:
            padding_mask[nat_offset + n : nat_offset + p] = 0
        nat_offset += p

    # rankmajor_to_natural[rm_idx] = nat_idx
    rm_to_nat = []
    for r in range(tp_size):
        rm_to_nat.extend(rank_buckets[r])
    rm_to_nat_t = torch.tensor(rm_to_nat, dtype=torch.int64, device=device)
    restore = torch.empty_like(rm_to_nat_t)
    restore[rm_to_nat_t] = torch.arange(physical_rows, dtype=torch.int64, device=device)

    info = SimpleNamespace(
        prefill_actual_input_lengths_cpu=torch.tensor(lengths, dtype=torch.int32),
        prefill_prefix_lengths_cpu=torch.tensor(prefixes, dtype=torch.int32),
        prefill_qkv_restore_indice=restore,
        prefill_qkv_padding_mask=padding_mask,
    )
    zigzag = QueryLayout(info, tp_size, tp_rank, device)
    if natural:
        return NaturalOuterLayout(zigzag)
    return zigzag


def _make_block_table(
    kv_lens: list[int],
    page_size: int,
    kernel_page_size: int,
    shards: int,
    device: torch.device,
):
    subpages_per_page = page_size // kernel_page_size
    max_owner_pages = max(
        ((n + page_size - 1) // page_size + shards - 1) // shards for n in kv_lens
    )
    cols = max_owner_pages * subpages_per_page
    table = torch.zeros((len(kv_lens), cols), dtype=torch.int32, device=device)
    next_block = 1  # block 0 is reserved
    for req, n in enumerate(kv_lens):
        pages = (n + page_size - 1) // page_size
        owner_pages = (pages + shards - 1) // shards
        subpages = owner_pages * subpages_per_page
        table[req, :subpages] = torch.arange(
            next_block, next_block + subpages, dtype=torch.int32, device=device
        )
        next_block += subpages
    return table, next_block


class _SimAllGather:
    """Simulate TP-rank AllGather on 1 GPU using full global per-rank tensors."""

    def __init__(self, per_rank_tensors: list[torch.Tensor], rank: int):
        self.per_rank = per_rank_tensors
        self.rank = rank
        self.calls = 0
        self.bytes_moved = 0

    def __call__(self, output: torch.Tensor, tensor: torch.Tensor, group=None):
        self.calls += 1
        self.bytes_moved += output.numel() * output.element_size()
        shards = len(self.per_rank)
        chunk = output.shape[0] // shards
        # Place the live caller tensor at its own rank and peer tensors at peer ranks.
        for r in range(shards):
            src = tensor if r == self.rank else self.per_rank[r]
            output[r * chunk : (r + 1) * chunk].copy_(src)
        return output


class DsaFp8IngressDirectTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(torch.cuda.is_available(), "CUDA required")
        self.device = torch.device("cuda", 0)
        props = torch.cuda.get_device_properties(0)
        print(
            f"[HARDWARE] device={props.name} sm={props.major}.{props.minor} "
            f"sms={props.multi_processor_count}"
        )

    def _run_parity_case(
        self,
        *,
        lengths: list[int],
        prefixes: list[int],
        tp_size: int = 8,
        page_size: int = 128,
        kernel_page_size: int = 128,
        natural: bool = True,
        budget_bytes: int = 512 * 1024 * 1024,
        chunk_blocks: bool = False,
    ):
        torch.manual_seed(42)
        kv_lens = [n + p for n, p in zip(lengths, prefixes)]
        table, num_blocks = _make_block_table(
            kv_lens, page_size, kernel_page_size, tp_size, self.device
        )
        # Build all TP ranks' layouts so we can simulate exact multi-rank Page-RR cache + AllGather.
        layouts = [
            _make_layouts(lengths, prefixes, tp_size, r, self.device, natural=natural)
            for r in range(tp_size)
        ]
        local_rows = layouts[0].local_rows

        # Random BF16 producer inputs per rank
        idx_keys_per_rank = [
            torch.randn((local_rows, 128), dtype=torch.bfloat16, device=self.device)
            for _ in range(tp_size)
        ]
        sfa_kv_per_rank = [
            torch.randn((local_rows, 576), dtype=torch.bfloat16, device=self.device)
            for _ in range(tp_size)
        ]

        # Pre-populate prefix cache identically for baseline & optimized caches (if prefixes > 0)
        idx_caches_base = [
            torch.zeros(
                (num_blocks, kernel_page_size, 132),
                dtype=torch.uint8,
                device=self.device,
            )
            for _ in range(tp_size)
        ]
        sfa_caches_base = [
            torch.zeros(
                (num_blocks, kernel_page_size, 656),
                dtype=torch.uint8,
                device=self.device,
            )
            for _ in range(tp_size)
        ]
        scale_one = torch.ones((), dtype=torch.float32, device=self.device)
        if any(p > 0 for p in prefixes):
            for req, p in enumerate(prefixes):
                if p == 0:
                    continue
                pre_k = torch.randn((p, 128), dtype=torch.bfloat16, device=self.device)
                pre_sfa = torch.randn((p, 576), dtype=torch.bfloat16, device=self.device)
                pos = torch.arange(p, dtype=torch.int32, device=self.device)
                reqs = torch.full((p,), req, dtype=torch.int32, device=self.device)
                for r in range(tp_size):
                    ad = MlaPageRRCacheGather(page_size, tp_size, r, kernel_page_size)
                    sl = ad.slot_mapping(pos, reqs, table)
                    rtp_llm_ops.indexer_k_quant_and_cache(
                        pre_k, idx_caches_base[r], sl, 128, "ue8m0"
                    )
                    compute_ops.concat_and_cache_mla(
                        pre_sfa[:, :512],
                        pre_sfa[:, 512:],
                        sfa_caches_base[r],
                        sl,
                        "fp8_ds_mla",
                        scale_one,
                    )

        idx_caches_opt = [c.clone() for c in idx_caches_base]
        sfa_caches_opt = [c.clone() for c in sfa_caches_base]

        # Build workspace owners + ingress plans for all ranks
        owners_base, owners_opt = [], []
        ing_idx_base, ing_idx_opt = [], []
        ing_sfa_base, ing_sfa_opt = [], []
        adapters = []
        for r in range(tp_size):
            ad = MlaPageRRCacheGather(page_size, tp_size, r, kernel_page_size)
            adapters.append(ad)
            ob = DsaWorkspaceOwner(
                external_activation_budget=ExternalActivationBudget(bytes_per_token=1),
                prefill_kv_workspace_budget_bytes=budget_bytes,
                indexer_use_fp8=False,
                sfa_use_fp8=False,
                tp_size=tp_size,
                device=self.device,
            )
            oo = DsaWorkspaceOwner(
                external_activation_budget=ExternalActivationBudget(bytes_per_token=1),
                prefill_kv_workspace_budget_bytes=budget_bytes,
                indexer_use_fp8=True,
                sfa_use_fp8=True,
                tp_size=tp_size,
                device=self.device,
            )
            pb = SimpleNamespace(
                workspace_owner=ob,
                producer_layout=layouts[r],
                shard_size=tp_size,
                shard_rank=r,
                kernel_page_size=kernel_page_size,
                cache_adapter=ad,
                block_table=table,
                is_warmup=False,
            )
            po = SimpleNamespace(
                workspace_owner=oo,
                producer_layout=layouts[r],
                shard_size=tp_size,
                shard_rank=r,
                kernel_page_size=kernel_page_size,
                cache_adapter=ad,
                block_table=table,
                is_warmup=False,
            )
            owners_base.append(ob)
            owners_opt.append(oo)
            ing_idx_base.append(DsaKVIngress(pb, "indexer", 128))
            ing_idx_opt.append(DsaKVIngress(po, "indexer", 128))
            ing_sfa_base.append(DsaKVIngress(pb, "sfa", 576))
            ing_sfa_opt.append(DsaKVIngress(po, "sfa", 576))

        # --- BASELINE INGRESS (BF16 AllGather -> quantize & write) ---
        for r in range(tp_size):
            cap_i = ing_idx_base[r].capacity
            # Prepare per-rank padded BF16 slices for each ingress block
            block_idx = 0
            def _make_bf16_ag(per_rank, cap):
                def _ag(output, tensor, group=None):
                    nonlocal block_idx
                    start = block_idx * cap
                    count = min(local_rows - start, cap)
                    for peer in range(tp_size):
                        dst = output[peer * cap : (peer + 1) * cap]
                        dst[:count].copy_(per_rank[peer][start : start + count])
                        if count < cap:
                            dst[count:].zero_()
                    block_idx += 1
                    return output
                return _ag

            with mock.patch.object(
                ingress_mod, "all_gather_into", side_effect=_make_bf16_ag(idx_keys_per_rank, cap_i)
            ):
                ing_idx_base[r].run(
                    idx_keys_per_rank[r],
                    lambda v, sl: rtp_llm_ops.indexer_k_quant_and_cache(
                        v, idx_caches_base[r], sl, 128, "ue8m0"
                    ),
                )
            block_idx = 0
            cap_s = ing_sfa_base[r].capacity
            with mock.patch.object(
                ingress_mod, "all_gather_into", side_effect=_make_bf16_ag(sfa_kv_per_rank, cap_s)
            ):
                ing_sfa_base[r].run(
                    sfa_kv_per_rank[r],
                    lambda v, sl: compute_ops.concat_and_cache_mla(
                        v[:, :512], v[:, 512:], sfa_caches_base[r], sl, "fp8_ds_mla", scale_one
                    ),
                )

        # --- OPTIMIZED INGRESS (Local FP8 quant -> FP8 AllGather -> scatter + direct buf) ---
        # Pre-quantize peer FP8 wires for simulation
        cap_i_opt = ing_idx_opt[0].capacity
        cap_s_opt = ing_sfa_opt[0].capacity
        local_slots_i = torch.arange(cap_i_opt, dtype=torch.int64, device=self.device)
        local_slots_s = torch.arange(cap_s_opt, dtype=torch.int64, device=self.device)
        peer_idx_fp8 = []
        for start in range(0, local_rows, cap_i_opt):
            count = min(local_rows - start, cap_i_opt)
            blk = []
            for peer in range(tp_size):
                buf = torch.zeros((cap_i_opt, 132), dtype=torch.uint8, device=self.device)
                rtp_llm_ops.indexer_k_quant_and_cache(
                    idx_keys_per_rank[peer][start : start + count].contiguous(),
                    buf.view(cap_i_opt, 1, 132),
                    local_slots_i[:count],
                    128,
                    "ue8m0",
                )
                blk.append(buf)
            peer_idx_fp8.append(blk)

        peer_sfa_fp8 = []
        for start in range(0, local_rows, cap_s_opt):
            count = min(local_rows - start, cap_s_opt)
            blk = []
            for peer in range(tp_size):
                buf = torch.zeros((cap_s_opt, 656), dtype=torch.uint8, device=self.device)
                compute_ops.concat_and_cache_mla(
                    sfa_kv_per_rank[peer][start : start + count, :512],
                    sfa_kv_per_rank[peer][start : start + count, 512:],
                    buf.view(cap_s_opt, 1, 656),
                    local_slots_s[:count],
                    "fp8_ds_mla",
                    scale_one,
                )
                blk.append(buf)
            peer_sfa_fp8.append(blk)

        for r in range(tp_size):
            b_i = 0
            def _ag_idx(output, tensor, group=None):
                nonlocal b_i
                for peer in range(tp_size):
                    src = tensor if peer == r else peer_idx_fp8[b_i][peer]
                    output[peer * cap_i_opt : (peer + 1) * cap_i_opt].copy_(src)
                b_i += 1
                return output
            with mock.patch.object(ingress_mod, "all_gather_into", side_effect=_ag_idx):
                ing_idx_opt[r].run_fp8_indexer(
                    idx_keys_per_rank[r], idx_caches_opt[r], kernel_page_size
                )

            b_s = 0
            def _ag_sfa(output, tensor, group=None):
                nonlocal b_s
                for peer in range(tp_size):
                    src = tensor if peer == r else peer_sfa_fp8[b_s][peer]
                    output[peer * cap_s_opt : (peer + 1) * cap_s_opt].copy_(src)
                b_s += 1
                return output
            with mock.patch.object(ingress_mod, "all_gather_into", side_effect=_ag_sfa):
                ing_sfa_opt[r].run_fp8_sfa(
                    sfa_kv_per_rank[r][:, :512],
                    sfa_kv_per_rank[r][:, 512:],
                    sfa_caches_opt[r],
                    kernel_page_size,
                    scale_one,
                )

        # 1. VERIFY 0-ULP BIT-EXACT PARITY ON WRITTEN FP8 CACHES ACROSS ALL 8 RANKS!
        for r in range(tp_size):
            self.assertTrue(
                torch.equal(idx_caches_base[r], idx_caches_opt[r]),
                f"Rank {r} FP8 Indexer cache mismatch!",
            )
            self.assertTrue(
                torch.equal(sfa_caches_base[r], sfa_caches_opt[r]),
                f"Rank {r} FP8 SFA cache mismatch!",
            )

        # 2. VERIFY 0-ULP BIT-EXACT PARITY ON MATERIALIZED BLOCKS (BOTH FULL & CHUNKED, PREFIX=0 & PREFIX>0)!
        if chunk_blocks:
            # Split into 2 blocks along page boundaries
            half_pages = max(1, (kv_lens[0] // page_size) // 2)
            split_pos = half_pages * page_size
            block_specs = [
                ((0,), (0,), (split_pos,)),
                ((0,), (split_pos,), (kv_lens[0] - split_pos,)),
            ]
        else:
            block_specs = [
                (
                    tuple(range(len(kv_lens))),
                    tuple(0 for _ in kv_lens),
                    tuple(kv_lens),
                )
            ]

        read_calls_opt_idx = 0
        read_calls_opt_sfa = 0

        for reqs, starts, blens in block_specs:
            # Simulate multi-rank cache read_prefix_chunk on rank 0
            desc_idx = adapters[0].build_prefix_chunk_descriptor(
                reqs, starts, blens, feature_width=132
            )
            desc_sfa = adapters[0].build_prefix_chunk_descriptor(
                reqs, starts, blens, feature_width=656
            )

            def _sim_read(caches, desc, *, indexer_fp8):
                # Pack on every rank, gather, restore on rank 0
                packed = [
                    adapters[peer]._pack_prefix_chunk(
                        caches[peer], table, desc, indexer_fp8=indexer_fp8
                    )
                    for peer in range(tp_size)
                ]
                gathered = torch.stack(packed, dim=0)
                return gather_mod._restore_mla_page_rr_prefix(
                    gathered, desc, indexer_fp8=indexer_fp8
                )

            ref_idx_raw = _sim_read(idx_caches_base, desc_idx, indexer_fp8=True)
            ref_k, ref_s = ingress_mod.canonical_indexer_views(ref_idx_raw)
            ref_sfa_raw = _sim_read(sfa_caches_base, desc_sfa, indexer_fp8=False)

            def _mock_read_idx(raw_cache, bt, desc, **kw):
                nonlocal read_calls_opt_idx
                read_calls_opt_idx += 1
                return _sim_read(idx_caches_opt, desc, indexer_fp8=True)

            def _mock_read_sfa(raw_cache, bt, desc, **kw):
                nonlocal read_calls_opt_sfa
                read_calls_opt_sfa += 1
                return _sim_read(sfa_caches_opt, desc, indexer_fp8=False)

            with mock.patch.object(
                MlaPageRRCacheGather, "read_prefix_chunk", side_effect=_mock_read_idx
            ):
                opt_k, opt_s = ing_idx_opt[0].materialize_indexer_block(
                    SimpleNamespace(descriptor=desc_idx),
                    idx_caches_opt[0],
                    table,
                    adapters[0],
                )
            with mock.patch.object(
                MlaPageRRCacheGather, "read_prefix_chunk", side_effect=_mock_read_sfa
            ):
                opt_sfa_raw = ing_sfa_opt[0].materialize_sfa_block(
                    SimpleNamespace(descriptor=desc_sfa),
                    sfa_caches_opt[0],
                    table,
                    adapters[0],
                )

            self.assertTrue(
                torch.equal(ref_k.view(torch.uint8), opt_k.view(torch.uint8)),
                "Materialized Indexer K mismatch!",
            )
            self.assertTrue(
                torch.equal(ref_s.view(torch.int32), opt_s.view(torch.int32)),
                "Materialized Indexer scales mismatch!",
            )
            self.assertTrue(
                torch.equal(ref_sfa_raw, opt_sfa_raw),
                "Materialized FP8 SFA KV mismatch!",
            )

            # Also verify upconverted BF16 KV via cp_gather_and_upconvert_fp8_kv_cache is 0-ULP bit-identical!
            total_t = ref_sfa_raw.shape[0]
            ref_bf16 = torch.empty((total_t, 576), dtype=torch.bfloat16, device=self.device)
            opt_bf16 = torch.empty((total_t, 576), dtype=torch.bfloat16, device=self.device)
            t_meta = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
            l_meta = torch.full((1,), total_t, dtype=torch.int32, device=self.device)
            s_meta = torch.zeros((1,), dtype=torch.int32, device=self.device)
            rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache(
                ref_sfa_raw.view(1, total_t, 656),
                ref_bf16[:, :512],
                ref_bf16[:, 512:],
                t_meta,
                l_meta,
                s_meta,
                1,
            )
            rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache_v2(
                opt_sfa_raw.view(1, total_t, 656),
                opt_bf16,
                t_meta,
                l_meta,
                s_meta,
                1,
                total_t,
            )
            self.assertTrue(
                torch.equal(ref_bf16.view(torch.uint16), opt_bf16.view(torch.uint16)),
                "Upconverted BF16 SFA KV mismatch!",
            )

        if all(p == 0 for p in prefixes):
            self.assertEqual(read_calls_opt_idx, 0, "prefix=0 must make 0 Indexer cache reads!")
            self.assertEqual(read_calls_opt_sfa, 0, "prefix=0 must make 0 SFA cache reads!")

    def test_bs1_prefix0_natural_zero_copy(self):
        self._run_parity_case(lengths=[2048], prefixes=[0], tp_size=8, page_size=128, natural=True)

    def test_bs1_prefix_reuse_natural(self):
        self._run_parity_case(
            lengths=[2048], prefixes=[1024], tp_size=8, page_size=128, natural=True
        )

    def test_bs1_prefix0_chunked_blocks(self):
        self._run_parity_case(
            lengths=[2048],
            prefixes=[0],
            tp_size=8,
            page_size=128,
            natural=True,
            chunk_blocks=True,
        )

    def test_bs1_prefix_reuse_chunked_blocks(self):
        self._run_parity_case(
            lengths=[1536],
            prefixes=[1536],
            tp_size=8,
            page_size=128,
            natural=True,
            chunk_blocks=True,
        )

    def test_ragged_multi_request_mixed_prefix_and_padding_natural(self):
        self._run_parity_case(
            lengths=[300, 513, 199],
            prefixes=[0, 256, 512],
            tp_size=8,
            page_size=128,
            natural=True,
        )

    def test_ragged_multi_request_zigzag(self):
        self._run_parity_case(
            lengths=[300, 513, 199],
            prefixes=[0, 256, 0],
            tp_size=8,
            page_size=128,
            natural=False,
        )

    def test_tp1_unsharded_fallback(self):
        self._run_parity_case(
            lengths=[512], prefixes=[256], tp_size=1, page_size=128, natural=True
        )

    def test_1xsm103_realistic_71680_microbenchmark(self):
        """Measure 1xSM103 kernel-side latency at exact K3.1 Prefill shape (L=71680, local=8960, TP8)."""
        total_len = 71680
        tp_size = 8
        local_rows = total_len // tp_size  # 8960
        page_size = 4096
        kernel_page_size = 128

        layout = _make_layouts([total_len], [0], tp_size, 0, self.device, natural=True)
        table, num_blocks = _make_block_table(
            [total_len], page_size, kernel_page_size, tp_size, self.device
        )
        adapter = MlaPageRRCacheGather(page_size, tp_size, 0, kernel_page_size)
        idx_cache = torch.zeros(
            (num_blocks, kernel_page_size, 132), dtype=torch.uint8, device=self.device
        )
        sfa_cache = torch.zeros(
            (num_blocks, kernel_page_size, 656), dtype=torch.uint8, device=self.device
        )
        idx_key_full = torch.randn((total_len, 128), dtype=torch.bfloat16, device=self.device)
        sfa_kv_full = torch.randn((total_len, 576), dtype=torch.bfloat16, device=self.device)
        idx_key_local = idx_key_full[:local_rows].contiguous()
        sfa_kv_local = sfa_kv_full[:local_rows].contiguous()
        scale_one = torch.ones((), dtype=torch.float32, device=self.device)

        pos = torch.arange(total_len, dtype=torch.int32, device=self.device)
        reqs = torch.zeros((total_len,), dtype=torch.int32, device=self.device)
        slots = adapter.slot_mapping(pos, reqs, table)
        local_slots = torch.arange(local_rows, dtype=torch.int64, device=self.device)
        canonical_dst = torch.arange(total_len, dtype=torch.int64, device=self.device)

        desc_idx = adapter.build_prefix_chunk_descriptor((0,), (0,), (total_len,), feature_width=132)
        desc_sfa = adapter.build_prefix_chunk_descriptor((0,), (0,), (total_len,), feature_width=656)

        # Pre-allocate scratch for baseline vs opt kernel benches (excluding NCCL wire time,
        # which independently drops from 157.4 MB -> 56.5 MB/layer = -64.1% comm!)
        idx_send = torch.empty((local_rows, 132), dtype=torch.uint8, device=self.device)
        idx_gathered = torch.empty((total_len, 132), dtype=torch.uint8, device=self.device)
        idx_direct = torch.empty((total_len, 132), dtype=torch.uint8, device=self.device)
        idx_pack = torch.empty((desc_idx.total_local_pages, page_size, 132), dtype=torch.uint8, device=self.device)
        idx_g_read = torch.empty((tp_size, desc_idx.total_local_pages, page_size, 132), dtype=torch.uint8, device=self.device)
        idx_restore = torch.empty((total_len, 132), dtype=torch.uint8, device=self.device)

        sfa_send = torch.empty((local_rows, 656), dtype=torch.uint8, device=self.device)
        sfa_gathered = torch.empty((total_len, 656), dtype=torch.uint8, device=self.device)
        sfa_pack = torch.empty((desc_sfa.total_local_pages, page_size, 656), dtype=torch.uint8, device=self.device)
        sfa_g_read = torch.empty((tp_size, desc_sfa.total_local_pages, page_size, 656), dtype=torch.uint8, device=self.device)
        sfa_restore = torch.empty((total_len, 656), dtype=torch.uint8, device=self.device)
        sfa_bf16 = torch.empty((total_len, 576), dtype=torch.bfloat16, device=self.device)
        t_meta = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
        l_meta = torch.full((1,), total_len, dtype=torch.int32, device=self.device)
        s_meta = torch.zeros((1,), dtype=torch.int32, device=self.device)

        from rtp_llm.models_py.triton_kernels.mla.page_rr import (
            pack_prefix_cuda,
            restore_prefix_cuda,
            scatter_fp8_indexer_kv_to_cache,
            scatter_fp8_sfa_kv_to_cache,
        )

        def _bench(fn, warmup=10, iters=50):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / iters  # ms

        def base_idx_kernels():
            rtp_llm_ops.indexer_k_quant_and_cache(idx_key_full, idx_cache, slots, 128, "ue8m0")
            pack_prefix_cuda(idx_cache, table, desc_idx, 0, idx_pack, indexer_fp8=True)
            restore_prefix_cuda(idx_g_read, desc_idx, idx_restore, indexer_fp8=True)

        def opt_idx_kernels():
            rtp_llm_ops.indexer_k_quant_and_cache(
                idx_key_local, idx_send.view(local_rows, 1, 132), local_slots, 128, "ue8m0"
            )
            scatter_fp8_indexer_kv_to_cache(
                idx_gathered,
                slots,
                idx_cache,
                kernel_page_size,
                direct_out=idx_direct,
                canonical_dst=canonical_dst,
                total_direct_tokens=total_len,
            )

        def base_sfa_kernels():
            compute_ops.concat_and_cache_mla(
                sfa_kv_full[:, :512], sfa_kv_full[:, 512:], sfa_cache, slots, "fp8_ds_mla", scale_one
            )
            pack_prefix_cuda(sfa_cache, table, desc_sfa, 0, sfa_pack, indexer_fp8=False)
            restore_prefix_cuda(sfa_g_read, desc_sfa, sfa_restore, indexer_fp8=False)
            rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache(
                sfa_restore.view(1, total_len, 656),
                sfa_bf16[:, :512],
                sfa_bf16[:, 512:],
                t_meta,
                l_meta,
                s_meta,
                1,
            )

        def opt_sfa_kernels():
            compute_ops.concat_and_cache_mla(
                sfa_kv_local[:, :512],
                sfa_kv_local[:, 512:],
                sfa_send.view(local_rows, 1, 656),
                local_slots,
                "fp8_ds_mla",
                scale_one,
            )
            scatter_fp8_sfa_kv_to_cache(
                sfa_gathered, slots, sfa_cache, direct_out=None, canonical_dst=None
            )
            rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache_v2(
                sfa_gathered.view(1, total_len, 656),
                sfa_bf16,
                t_meta,
                l_meta,
                s_meta,
                1,
                total_len,
            )

        t_base_idx = _bench(base_idx_kernels)
        t_opt_idx = _bench(opt_idx_kernels)
        t_base_sfa = _bench(base_sfa_kernels)
        t_opt_sfa = _bench(opt_sfa_kernels)
        t_up_v1 = _bench(
            lambda: rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache(
                sfa_restore.view(1, total_len, 656),
                sfa_bf16[:, :512],
                sfa_bf16[:, 512:],
                t_meta,
                l_meta,
                s_meta,
                1,
            )
        )
        t_up_v2 = _bench(
            lambda: rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache_v2(
                sfa_gathered.view(1, total_len, 656),
                sfa_bf16,
                t_meta,
                l_meta,
                s_meta,
                1,
                total_len,
            )
        )
        t_scatter_sfa = _bench(
            lambda: scatter_fp8_sfa_kv_to_cache(
                sfa_gathered, slots, sfa_cache, direct_out=None, canonical_dst=None
            )
        )
        print(
            f"[BENCH L=71680 TP8] Indexer kernels: base={t_base_idx:.4f} ms -> opt={t_opt_idx:.4f} ms "
            f"({t_base_idx / t_opt_idx:.2f}x) | "
            f"SFA kernels: base={t_base_sfa:.4f} ms -> opt={t_opt_sfa:.4f} ms "
            f"({t_base_sfa / t_opt_sfa:.2f}x) | "
            f"upconvert_v1={t_up_v1:.4f} ms -> v2={t_up_v2:.4f} ms ({t_up_v1 / t_up_v2:.2f}x) | "
            f"sfa_scatter={t_scatter_sfa:.4f} ms | "
            f"AllGather wire: 157.41 MB -> 56.48 MB/layer (-64.1%, 4 -> 2 collectives)"
        )
        self.assertLess(t_opt_idx, t_base_idx)
        self.assertLess(t_opt_sfa, t_base_sfa)


if __name__ == "__main__":
    unittest.main()
