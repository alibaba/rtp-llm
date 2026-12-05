"""UT: AttentionFP8 CP-prefill paths, async gather, raw-Q merge, and output all-reduce."""

from __future__ import annotations

import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

import rtp_llm.models_py.modules.dsv4.fp8.attention as attn_m
from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.modules.dsv4 import cp as cp_mod
from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu


class AttentionRawQMergeWorkspaceTest(unittest.TestCase):
    def test_raw_q_merge_cold_prefill_skips_swa_cache_read(self) -> None:
        dev = torch.device("cpu")
        lay = fu.make_bare_attn(2, 4, window_size=3, head_dim=2)
        ctx = SimpleNamespace(
            cp_size=1,
            cp_rank=0,
            seq_len_full=3,
            prefix_length=0,
            prefix_lengths=torch.zeros(1, dtype=torch.long),
            input_lengths_global=fu.t32([3], dev),
            req_id_per_token=torch.zeros(3, dtype=torch.long),
            cu_seqlens_global=fu.t64([0, 3], dev),
            global_positions=torch.arange(3, dtype=torch.long),
            kv_cache_sharded=True,
            chunk_lengths_per_req=None,
            input_lengths_global_host=None,
            prefix_lengths_host=None,
        )
        cmn = fu.make_prefill_meta(
            3,
            3,
            dev,
            cp_ctx=ctx,
            freqs_cis=torch.zeros(1),
            topk_idxs=fu.t32([0], dev),
            row_seqlens_full=fu.t64([3], dev),
            batch_size=1,
            input_lengths=fu.t32([3], dev),
            prefix_lengths=torch.zeros(1, dtype=torch.long),
        )
        qkv = fu.make_prefill_qkv(
            3, 2, kv_full=torch.arange(6, dtype=torch.float32).view(3, 2)
        )
        z1, c3, c0 = (
            torch.zeros(1, 1, dtype=torch.int32),
            fu.t32([3], dev),
            fu.t32([0], dev),
        )
        wm = attn_m.WorkspaceMeta(
            M=3,
            N=0,
            swa_eb=1,
            cmp_eb=1,
            swa_bt_int32=z1,
            cmp_bt_int32=z1,
            swa_seq_lens=c3,
            cmp_seq_lens=c0,
            swa_gather_lens=c3,
            swa_cache_seq_lens=c0,
            swa_cache_gather_lens=c0,
            qsl=fu.t32([0, 3], dev),
            dense_cmp_topk=torch.empty(3, 0, dtype=torch.int32),
            new_k_slot_in_flat=torch.arange(3, dtype=torch.long),
            cmp_reader=None,
            use_cp_raw_q_merge=True,
        )
        calls = []
        fake_fwd = lambda q, kv, indices, sm_scale, attn_sink, topk_length: (
            q.to(torch.bfloat16),
            None,
            torch.zeros(q.shape[:2], dtype=torch.float32),
        )
        with ExitStack() as st:
            st.enter_context(
                patch.dict(
                    sys.modules,
                    {"flash_mla": SimpleNamespace(flash_mla_sparse_fwd=fake_fwd)},
                )
            )
            st.enter_context(
                patch.object(
                    _swa_dequant_triton,
                    "dequantize_and_gather_k_cache",
                    lambda **kw: calls.append(kw),
                )
            )
            st.enter_context(
                patch.object(attn_m, "cp_all_gather_full_varlen", lambda t, c: t)
            )
            st.enter_context(cp_mod.override_direct_collective(False))
            st.enter_context(
                patch.object(collective_torch, "all_gather", lambda t, group=None: t)
            )
            out = lay._attn_via_workspace_cp_raw_q_merge(
                qkv=qkv,
                common=cmn,
                workspace_meta=wm,
                cmp_topk_runtime=None,
                cmp_pool_3d=torch.empty(1, 1, 1, dtype=torch.uint8),
                swa_pool_3d=torch.empty(1, 1, 1, dtype=torch.uint8),
            )
        self.assertEqual((tuple(out.shape), calls), ((1, 3, 1, 2), []))


if __name__ == "__main__":
    unittest.main()
