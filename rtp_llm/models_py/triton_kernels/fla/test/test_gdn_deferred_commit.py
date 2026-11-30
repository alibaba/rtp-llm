# -*- coding: utf-8 -*-
import math
import sys
import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.model_desc.qwen3_next import (
    Qwen3NextGatedDeltaNetDecode,
    Qwen3NextMetadata,
)
from rtp_llm.models_py.triton_kernels.causal_conv1d import causal_conv1d_update
from rtp_llm.models_py.triton_kernels.fla import fused_recurrent_gated_delta_rule
from rtp_llm.models_py.utils.typed_storage_view import LinearCacheConverter
from rtp_llm.ops import DataType, LinearAttentionConfig, ParallelismConfig
from rtp_llm.utils.model_weight import W


def _clear_device_deferred_layers(device: torch.device) -> None:
    torch.ops.rtp_gdn_deferred.clear_device(device.index or 0)


class TestGdnDeferredCommit(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(torch.cuda.is_available(), "CUDA is required")
        self.device = torch.device("cuda", torch.cuda.current_device())
        _clear_device_deferred_layers(self.device)

    def tearDown(self) -> None:
        _clear_device_deferred_layers(self.device)

    def _run_kernel_level_deferred_vs_eager(
        self,
        *,
        batch: int,
        seq_len_t: int,
        seq_lengths_list: list[int],
        accept_list: list[int],
        ssm_dtype: torch.dtype = torch.float32,
        val_dtype: torch.dtype = torch.bfloat16,
        seq_size_per_block: int = 64,
        H: int = 4,
        HV: int = 12,
        K: int = 128,
        V: int = 128,
        conv_width: int = 4,
        write_to_spec_slot: bool = False,
        seed: int = 42,
    ) -> float:
        torch.manual_seed(seed)
        device = self.device
        conv_dim = K * H * 2 + HV * V
        state_len = conv_width - 1

        max_seq_p1 = max([s for s in seq_lengths_list if s > 0], default=1)
        spec_cols = (
            (max_seq_p1 + seq_len_t + seq_size_per_block - 1) // seq_size_per_block
            + seq_len_t
            + 1
        )
        total_blocks = 1 + batch * spec_cols + 4

        block_map_spec = torch.zeros(batch, spec_cols, dtype=torch.int32, device=device)
        next_blk = 1
        for row, sl_p1 in enumerate(seq_lengths_list):
            if sl_p1 <= 0:
                continue
            need = (sl_p1 - 1) // seq_size_per_block + seq_len_t + 1
            block_map_spec[row, :need] = torch.arange(
                next_blk, next_blk + need, dtype=torch.int32, device=device
            )
            next_blk += need

        if write_to_spec_slot:
            deferred_bmap = block_map_spec
        else:
            canon_cols = (
                max_seq_p1 + seq_len_t + seq_size_per_block - 1
            ) // seq_size_per_block
            deferred_bmap = torch.zeros(
                batch, canon_cols, dtype=torch.int32, device=device
            )
            for row, sl_p1 in enumerate(seq_lengths_list):
                if sl_p1 <= 0:
                    continue
                need = (sl_p1 + seq_len_t - 1) // seq_size_per_block + 1
                need = min(need, canon_cols)
                deferred_bmap[row, :need] = block_map_spec[row, :need]

        x_in = (
            torch.randn(batch, seq_len_t, conv_dim, dtype=val_dtype, device=device)
            * 0.25
        )
        conv_weight = (
            torch.randn(conv_dim, conv_width, dtype=val_dtype, device=device) * 0.2
        )
        A_log = torch.randn(HV, dtype=torch.float32, device=device) * 0.5
        a_in = torch.randn(batch, seq_len_t, HV, dtype=val_dtype, device=device) * 0.2
        b_in = torch.randn(batch, seq_len_t, HV, dtype=val_dtype, device=device) * 0.2
        dt_bias = torch.randn(HV, dtype=val_dtype, device=device) * 0.2
        seq_t = torch.tensor(seq_lengths_list, dtype=torch.int32, device=device)
        accept_t = torch.tensor(accept_list, dtype=torch.int32, device=device)

        conv_seed = (
            torch.randn(
                total_blocks, state_len, conv_dim, dtype=val_dtype, device=device
            )
            * 0.1
        )
        ssm_seed = (
            torch.randn(total_blocks, HV, V, K, dtype=ssm_dtype, device=device) * 0.1
        )
        conv_seed[0].zero_()
        ssm_seed[0].zero_()

        # 1) Eager baseline on ALL seq_len_t verify tokens (to check output o_t bit-exactness)
        conv_eager_full = conv_seed.clone()
        ssm_eager_full = ssm_seed.clone()
        with torch.inference_mode():
            conv_out_eager = causal_conv1d_update(
                x_in,
                conv_eager_full,
                conv_weight,
                bias=None,
                activation="silu",
                cache_seqlens=None,
                block_map=block_map_spec,
                seq_size_per_block=seq_size_per_block,
                sequence_lengths=seq_t,
                channel_last=True,
            )
            q_e, k_e, v_e = torch.split(conv_out_eager, [H * K, H * K, HV * V], dim=-1)
            o_eager, _ = fused_recurrent_gated_delta_rule(
                q=q_e.view(batch, seq_len_t, H, K),
                k=k_e.view(batch, seq_len_t, H, K),
                v=v_e.view(batch, seq_len_t, HV, V),
                A_log=A_log,
                a=a_in,
                b=b_in,
                dt_bias=dt_bias,
                initial_state=ssm_eager_full,
                inplace_final_state=True,
                block_map=block_map_spec,
                seq_size_per_block=seq_size_per_block,
                sequence_lengths=seq_t,
                use_qk_l2norm_in_kernel=True,
            )

        # 2) Deferred verify forward + commit_active
        conv_def = conv_seed.clone()
        ssm_def = ssm_seed.clone()
        _clear_device_deferred_layers(device)
        handle, sx, sk, sv, sg, sb = torch.ops.rtp_gdn_deferred.ensure_layer_slot(
            -1,
            ssm_def,
            conv_def,
            val_dtype,
            H,
            HV,
            K,
            V,
            conv_dim,
            state_len,
            batch,
            seq_len_t,
        )
        try:
            with torch.inference_mode():
                conv_out_def = causal_conv1d_update(
                    x_in,
                    conv_def,
                    conv_weight,
                    bias=None,
                    activation="silu",
                    cache_seqlens=None,
                    block_map=deferred_bmap,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=seq_t,
                    channel_last=True,
                    defer_state_commit=True,
                    stash_x=sx,
                )
                q_d, k_d, v_d = torch.split(
                    conv_out_def, [H * K, H * K, HV * V], dim=-1
                )
                o_def, _ = fused_recurrent_gated_delta_rule(
                    q=q_d.view(batch, seq_len_t, H, K),
                    k=k_d.view(batch, seq_len_t, H, K),
                    v=v_d.view(batch, seq_len_t, HV, V),
                    A_log=A_log,
                    a=a_in,
                    b=b_in,
                    dt_bias=dt_bias,
                    initial_state=ssm_def,
                    inplace_final_state=True,
                    block_map=deferred_bmap,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=seq_t,
                    use_qk_l2norm_in_kernel=True,
                    defer_state_commit=True,
                    stash_k=sk,
                    stash_v=sv,
                    stash_exp_g=sg,
                    stash_beta=sb,
                )

                # Before commit: active rows must NOT have modified conv_def or ssm_def at all!
                self.assertTrue(torch.equal(conv_def, conv_seed))
                self.assertTrue(torch.equal(ssm_def, ssm_seed))

                # Output o_t must be 100% bit-exact for active rows!
                for row, sl_p1 in enumerate(seq_lengths_list):
                    if sl_p1 > 0:
                        self.assertTrue(
                            torch.equal(conv_out_def[row], conv_out_eager[row]),
                            f"conv_out mismatch at row={row}",
                        )
                        o_diff = (
                            (o_def[row].float() - o_eager[row].float())
                            .abs()
                            .max()
                            .item()
                        )
                        if ssm_dtype == torch.float32:
                            self.assertTrue(
                                torch.equal(o_def[row], o_eager[row]),
                                f"o_t mismatch at row={row} sl={sl_p1} ssm_dtype={ssm_dtype} max_diff={o_diff:.6e}",
                            )
                        else:
                            self.assertLessEqual(
                                o_diff,
                                1e-4,
                                f"o_t mismatch at row={row} sl={sl_p1} ssm_dtype={ssm_dtype} max_diff={o_diff:.6e}",
                            )

                committed = torch.ops.rtp_gdn_deferred.commit_active(
                    accept_t,
                    seq_t,
                    deferred_bmap,
                    seq_size_per_block,
                    1,
                    write_to_spec_slot,
                )
                self.assertEqual(committed, 1)
        finally:
            torch.ops.rtp_gdn_deferred.unregister_layer(handle)
        torch.cuda.synchronize()

        # 3) Per-row state verification against ground-truth per-sequence accept_len
        max_ssm_diff = 0.0
        for row, (sl_p1, acc) in enumerate(zip(seq_lengths_list, accept_list)):
            if sl_p1 <= 0 or acc <= 0:
                # Zero-length padding or zero-accepted row: ALL its blocks remain untouched
                if sl_p1 > 0:
                    row_blks = deferred_bmap[row][deferred_bmap[row] > 0].tolist()
                    if row_blks:
                        self.assertTrue(
                            torch.equal(conv_def[row_blks], conv_seed[row_blks])
                        )
                        self.assertTrue(
                            torch.equal(ssm_def[row_blks], ssm_seed[row_blks])
                        )
                continue

            # Run clean sequential eager reference for this row with length = acc tokens
            conv_row_ref = conv_seed.clone()
            ssm_row_ref = ssm_seed.clone()
            # Keep track of written blocks per step t in 0..acc-1
            base_off = (sl_p1 - 1) // seq_size_per_block
            written_blocks: dict[int, int] = {}
            with torch.inference_mode():
                x_row = x_in[row : row + 1, :acc].contiguous()
                seq_row = torch.tensor([sl_p1], dtype=torch.int32, device=device)
                bm_row = block_map_spec[row : row + 1].contiguous()
                co_row = causal_conv1d_update(
                    x_row,
                    conv_row_ref,
                    conv_weight,
                    bias=None,
                    activation="silu",
                    cache_seqlens=None,
                    block_map=bm_row,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=seq_row,
                    channel_last=True,
                )
                q_r, k_r, v_r = torch.split(co_row, [H * K, H * K, HV * V], dim=-1)
                fused_recurrent_gated_delta_rule(
                    q=q_r.view(1, acc, H, K),
                    k=k_r.view(1, acc, H, K),
                    v=v_r.view(1, acc, HV, V),
                    A_log=A_log,
                    a=a_in[row : row + 1, :acc].contiguous(),
                    b=b_in[row : row + 1, :acc].contiguous(),
                    dt_bias=dt_bias,
                    initial_state=ssm_row_ref,
                    inplace_final_state=True,
                    block_map=bm_row,
                    seq_size_per_block=seq_size_per_block,
                    sequence_lengths=seq_row,
                    use_qk_l2norm_in_kernel=True,
                )

            # Check every step that should be persisted (checkpoint boundaries & final accepted step)
            for t in range(acc):
                is_last = t == acc - 1
                is_cp = ((sl_p1 + t) % seq_size_per_block) == 0
                eager_blk = int(block_map_spec[row, base_off + t].item())
                if write_to_spec_slot:
                    def_slot = base_off + t
                else:
                    def_slot = (sl_p1 + t - 1) // seq_size_per_block
                def_blk = int(deferred_bmap[row, def_slot].item())
                if is_last or is_cp:
                    written_blocks[def_blk] = eager_blk

            for def_blk, eager_blk in written_blocks.items():
                self.assertTrue(
                    torch.equal(conv_def[def_blk], conv_row_ref[eager_blk]),
                    f"conv_state bit mismatch at row={row} sl_p1={sl_p1} acc={acc} blk={def_blk}",
                )
                diff = (
                    (ssm_def[def_blk].float() - ssm_row_ref[eager_blk].float())
                    .abs()
                    .max()
                    .item()
                )
                max_ssm_diff = max(max_ssm_diff, diff)
                tol = 2e-5 if ssm_dtype == torch.float32 else 2e-2
                self.assertLessEqual(
                    diff,
                    tol,
                    f"ssm_state diff={diff} > {tol} at row={row} sl_p1={sl_p1} acc={acc}",
                )

            # Verify non-committed speculative scratch blocks stayed completely untouched!
            used_blks = set(written_blocks.keys())
            all_row_blks = [int(b) for b in deferred_bmap[row].tolist() if b > 0]
            for blk in all_row_blks:
                if blk not in used_blks:
                    self.assertTrue(torch.equal(conv_def[blk], conv_seed[blk]))
                    self.assertTrue(torch.equal(ssm_def[blk], ssm_seed[blk]))

        # Block 0 padding slot must NEVER be written
        self.assertTrue(torch.all(conv_def[0] == 0))
        self.assertTrue(torch.all(ssm_def[0] == 0))
        return max_ssm_diff

    def test_deferred_verify_parity_matrix(self) -> None:
        worst_fp32_diff = 0.0
        for K_spec in (4, 8):
            T = K_spec + 1
            for BS in (1, 4, 8, 16):
                # Exhaustive every accept_len in 0..T for canonical AND spec-slot modes
                for write_to_spec in (False, True):
                    for acc_val in range(0, T + 1):
                        if BS == 1:
                            seq_list = [128]
                        elif BS == 4:
                            seq_list = [1, 63, 64, 129]
                        elif BS == 8:
                            seq_list = [1, 61, 62, 63, 64, 65, 127, 0]
                        else:
                            seq_list = [1 + (i * 19) % 131 for i in range(BS - 1)] + [0]
                        diff = self._run_kernel_level_deferred_vs_eager(
                            batch=BS,
                            seq_len_t=T,
                            seq_lengths_list=seq_list,
                            accept_list=[acc_val] * BS,
                            ssm_dtype=torch.float32,
                            val_dtype=torch.bfloat16,
                            write_to_spec_slot=write_to_spec,
                            seed=100 + K_spec * 31 + BS * 7 + acc_val,
                        )
                        worst_fp32_diff = max(worst_fp32_diff, diff)

                # Heterogeneous per-sequence accept_len mix across batch + BF16 ssm_state check
                mixed_acc = [i % (T + 1) for i in range(BS)]
                seq_list = [
                    1 if i == 0 else (62 if i % 3 == 0 else 128 + i) for i in range(BS)
                ]
                self._run_kernel_level_deferred_vs_eager(
                    batch=BS,
                    seq_len_t=T,
                    seq_lengths_list=seq_list,
                    accept_list=mixed_acc,
                    ssm_dtype=torch.float32,
                    val_dtype=torch.bfloat16,
                    write_to_spec_slot=False,
                    seed=777 + BS + K_spec,
                )
                self._run_kernel_level_deferred_vs_eager(
                    batch=BS,
                    seq_len_t=T,
                    seq_lengths_list=seq_list,
                    accept_list=mixed_acc,
                    ssm_dtype=torch.bfloat16,
                    val_dtype=torch.bfloat16,
                    write_to_spec_slot=True,
                    seed=999 + BS + K_spec,
                )
        print(
            f"[E1 parity] worst FP32 ssm_state max_abs_diff across full BS*K*accept matrix: {worst_fp32_diff:.3e}"
        )

    def test_cudagraph_capture_and_multistep_replay_parity(self) -> None:
        torch.manual_seed(2026)
        device = self.device
        max_B = 8
        T = 9  # K = 8 drafts + 1 target token
        H, HV, K, V = 4, 12, 128, 128
        conv_width = 4
        state_len = conv_width - 1
        conv_dim = H * K * 2 + HV * V
        sbp = 64
        num_layers = 3
        total_blocks = 128

        conv_weights = [
            torch.randn(conv_dim, conv_width, dtype=torch.bfloat16, device=device) * 0.2
            for _ in range(num_layers)
        ]
        A_logs = [
            torch.randn(HV, dtype=torch.float32, device=device) * 0.5
            for _ in range(num_layers)
        ]
        dt_biases = [
            torch.randn(HV, dtype=torch.bfloat16, device=device) * 0.2
            for _ in range(num_layers)
        ]

        conv_def = [
            torch.randn(
                total_blocks, state_len, conv_dim, dtype=torch.bfloat16, device=device
            )
            * 0.1
            for _ in range(num_layers)
        ]
        conv_def[0][0].zero_()
        for l in range(num_layers):
            conv_def[l][0].zero_()
        conv_eager = [c.clone() for c in conv_def]

        ssm_def = [
            torch.randn(total_blocks, HV, V, K, dtype=torch.float32, device=device)
            * 0.1
            for _ in range(num_layers)
        ]
        for l in range(num_layers):
            ssm_def[l][0].zero_()
        ssm_eager = [s.clone() for s in ssm_def]

        handles = []
        stashes = []
        for l in range(num_layers):
            h, sx, sk, sv, sg, sb = torch.ops.rtp_gdn_deferred.ensure_layer_slot(
                -1,
                ssm_def[l],
                conv_def[l],
                torch.bfloat16,
                H,
                HV,
                K,
                V,
                conv_dim,
                state_len,
                max_B,
                T,
            )
            handles.append(h)
            stashes.append((sx, sk, sv, sg, sb))
        self.assertEqual(
            torch.ops.rtp_gdn_deferred.num_active_layers(device.index or 0), num_layers
        )

        try:
            # Verify dynamic allocation inside CUDA graph capture is rejected loudly.
            bad_graph = torch.cuda.CUDAGraph()
            with self.assertRaises(RuntimeError):
                with torch.cuda.graph(bad_graph):
                    torch.ops.rtp_gdn_deferred.ensure_layer_slot(
                        handles[0],
                        ssm_def[0],
                        conv_def[0],
                        torch.bfloat16,
                        H,
                        HV,
                        K,
                        V,
                        conv_dim,
                        state_len,
                        max_B + 1,
                        T,
                    )

            # Capture graphs for multiple batch buckets [1, 4, 8] using fixed stashes.
            buckets = {}
            for bs in (1, 4, 8):
                static_x = torch.zeros(
                    bs, T, conv_dim, dtype=torch.bfloat16, device=device
                )
                static_a = torch.zeros(bs, T, HV, dtype=torch.bfloat16, device=device)
                static_b = torch.zeros(bs, T, HV, dtype=torch.bfloat16, device=device)
                static_seq = torch.full((bs,), 1, dtype=torch.int32, device=device)
                static_bm = torch.zeros(bs, 6, dtype=torch.int32, device=device)
                static_outs = [None] * num_layers

                # Warmup before capture
                with torch.inference_mode():
                    for l in range(num_layers):
                        sx, sk, sv, sg, sb = stashes[l]
                        co = causal_conv1d_update(
                            static_x,
                            conv_def[l],
                            conv_weights[l],
                            bias=None,
                            activation="silu",
                            block_map=static_bm,
                            seq_size_per_block=sbp,
                            sequence_lengths=static_seq,
                            channel_last=True,
                            defer_state_commit=True,
                            stash_x=sx,
                        )
                        q, k, v = torch.split(co, [H * K, H * K, HV * V], dim=-1)
                        static_outs[l], _ = fused_recurrent_gated_delta_rule(
                            q=q.view(bs, T, H, K),
                            k=k.view(bs, T, H, K),
                            v=v.view(bs, T, HV, V),
                            A_log=A_logs[l],
                            a=static_a,
                            b=static_b,
                            dt_bias=dt_biases[l],
                            initial_state=ssm_def[l],
                            inplace_final_state=True,
                            block_map=static_bm,
                            seq_size_per_block=sbp,
                            sequence_lengths=static_seq,
                            use_qk_l2norm_in_kernel=True,
                            defer_state_commit=True,
                            stash_k=sk,
                            stash_v=sv,
                            stash_exp_g=sg,
                            stash_beta=sb,
                        )
                torch.cuda.synchronize()

                g = torch.cuda.CUDAGraph()
                with torch.inference_mode():
                    with torch.cuda.graph(g):
                        for l in range(num_layers):
                            sx, sk, sv, sg, sb = stashes[l]
                            co = causal_conv1d_update(
                                static_x,
                                conv_def[l],
                                conv_weights[l],
                                bias=None,
                                activation="silu",
                                block_map=static_bm,
                                seq_size_per_block=sbp,
                                sequence_lengths=static_seq,
                                channel_last=True,
                                defer_state_commit=True,
                                stash_x=sx,
                            )
                            q, k, v = torch.split(co, [H * K, H * K, HV * V], dim=-1)
                            static_outs[l], _ = fused_recurrent_gated_delta_rule(
                                q=q.view(bs, T, H, K),
                                k=k.view(bs, T, H, K),
                                v=v.view(bs, T, HV, V),
                                A_log=A_logs[l],
                                a=static_a,
                                b=static_b,
                                dt_bias=dt_biases[l],
                                initial_state=ssm_def[l],
                                inplace_final_state=True,
                                block_map=static_bm,
                                seq_size_per_block=sbp,
                                sequence_lengths=static_seq,
                                use_qk_l2norm_in_kernel=True,
                                defer_state_commit=True,
                                stash_k=sk,
                                stash_v=sv,
                                stash_exp_g=sg,
                                stash_beta=sb,
                            )
                buckets[bs] = (
                    g,
                    static_x,
                    static_a,
                    static_b,
                    static_seq,
                    static_bm,
                    static_outs,
                )

            # Multi-step sequential replay across mixed batch buckets with advancing seq lengths & boundary crossings!
            step_configs = [
                (4, [59, 64, 126, 0], [5, 3, 9, 0]),
                (8, [64, 67, 135, 1, 60, 120, 0, 0], [4, 7, 2, 6, 8, 9, 0, 0]),
                (1, [68], [9]),
                (4, [77, 74, 137, 7], [3, 4, 8, 5]),
                (8, [80, 78, 145, 12, 68, 129, 63, 191], [9, 1, 6, 4, 2, 7, 3, 5]),
            ]
            for step_idx, (bs, seq_list, acc_list) in enumerate(step_configs):
                g, sx_in, sa_in, sb_in, s_seq, s_bm, s_outs = buckets[bs]
                step_x = (
                    torch.randn(bs, T, conv_dim, dtype=torch.bfloat16, device=device)
                    * 0.2
                )
                step_a = (
                    torch.randn(bs, T, HV, dtype=torch.bfloat16, device=device) * 0.2
                )
                step_b = (
                    torch.randn(bs, T, HV, dtype=torch.bfloat16, device=device) * 0.2
                )
                bm_live = torch.zeros(bs, 6, dtype=torch.int32, device=device)
                for row, sl_p1 in enumerate(seq_list):
                    if sl_p1 <= 0:
                        continue
                    # Map logical blocks cleanly per sequence using disjoint block ids
                    base_blk = 1 + row * 12
                    for col in range(6):
                        bm_live[row, col] = base_blk + col

                sx_in.copy_(step_x)
                sa_in.copy_(step_a)
                sb_in.copy_(step_b)
                s_seq.copy_(torch.tensor(seq_list, dtype=torch.int32, device=device))
                s_bm.copy_(bm_live)
                acc_t = torch.tensor(acc_list, dtype=torch.int32, device=device)

                # Replay captured target verify graph + batched multi-layer commit
                g.replay()
                committed = torch.ops.rtp_gdn_deferred.commit_active(
                    acc_t, s_seq, s_bm, sbp, 1, False
                )
                self.assertEqual(committed, num_layers)

                # Compare against step-by-step eager accepted reference
                for row, (sl_p1, acc) in enumerate(zip(seq_list, acc_list)):
                    if sl_p1 <= 0 or acc <= 0:
                        continue
                    seq_row = torch.tensor([sl_p1], dtype=torch.int32, device=device)
                    base_off = (sl_p1 - 1) // sbp
                    prev_off = (sl_p1 - 2) // sbp if sl_p1 >= 2 else 0

                    # Check output o_t against full T eager using clean clones without clobbering prev_off
                    eager_conv_tmp = [c.clone() for c in conv_eager]
                    eager_ssm_tmp = [s.clone() for s in ssm_eager]
                    bm_tmp = torch.zeros(
                        1, base_off + T + 1, dtype=torch.int32, device=device
                    )
                    bm_tmp[0, prev_off] = bm_live[row, prev_off]
                    for t in range(T):
                        if t > 0 or base_off != prev_off:
                            bm_tmp[0, base_off + t] = 90 + t
                    with torch.inference_mode():
                        for l in range(num_layers):
                            co_e = causal_conv1d_update(
                                step_x[row : row + 1],
                                eager_conv_tmp[l],
                                conv_weights[l],
                                bias=None,
                                activation="silu",
                                block_map=bm_tmp,
                                seq_size_per_block=sbp,
                                sequence_lengths=seq_row,
                                channel_last=True,
                            )
                            q_e, k_e, v_e = torch.split(
                                co_e, [H * K, H * K, HV * V], dim=-1
                            )
                            o_e, _ = fused_recurrent_gated_delta_rule(
                                q=q_e.view(1, T, H, K),
                                k=k_e.view(1, T, H, K),
                                v=v_e.view(1, T, HV, V),
                                A_log=A_logs[l],
                                a=step_a[row : row + 1],
                                b=step_b[row : row + 1],
                                dt_bias=dt_biases[l],
                                initial_state=eager_ssm_tmp[l],
                                inplace_final_state=True,
                                block_map=bm_tmp,
                                seq_size_per_block=sbp,
                                sequence_lengths=seq_row,
                                use_qk_l2norm_in_kernel=True,
                            )
                            o_diff = (
                                (s_outs[l][row].float() - o_e[0].float())
                                .abs()
                                .max()
                                .item()
                            )
                            if step_idx == 0:
                                self.assertTrue(
                                    torch.equal(s_outs[l][row], o_e[0]),
                                    f"CG replay o_t bit mismatch step={step_idx} bs={bs} row={row} layer={l} sl={sl_p1} max_diff={o_diff:.6e}",
                                )
                            else:
                                self.assertLessEqual(
                                    o_diff,
                                    1e-4,
                                    f"CG replay o_t mismatch step={step_idx} bs={bs} row={row} layer={l} sl={sl_p1} max_diff={o_diff:.6e}",
                                )

                    # Now advance persistent eager_conv/ssm one accepted token at a time directly into canonical bm_live slots!
                    with torch.inference_mode():
                        for l in range(num_layers):
                            for t in range(acc):
                                step_seq = torch.tensor(
                                    [sl_p1 + t], dtype=torch.int32, device=device
                                )
                                co_a = causal_conv1d_update(
                                    step_x[row : row + 1, t : t + 1].contiguous(),
                                    conv_eager[l],
                                    conv_weights[l],
                                    bias=None,
                                    activation="silu",
                                    block_map=bm_live[row : row + 1].contiguous(),
                                    seq_size_per_block=sbp,
                                    sequence_lengths=step_seq,
                                    channel_last=True,
                                )
                                q_a, k_a, v_a = torch.split(
                                    co_a, [H * K, H * K, HV * V], dim=-1
                                )
                                fused_recurrent_gated_delta_rule(
                                    q=q_a.view(1, 1, H, K),
                                    k=k_a.view(1, 1, H, K),
                                    v=v_a.view(1, 1, HV, V),
                                    A_log=A_logs[l],
                                    a=step_a[row : row + 1, t : t + 1].contiguous(),
                                    b=step_b[row : row + 1, t : t + 1].contiguous(),
                                    dt_bias=dt_biases[l],
                                    initial_state=ssm_eager[l],
                                    inplace_final_state=True,
                                    block_map=bm_live[row : row + 1].contiguous(),
                                    seq_size_per_block=sbp,
                                    sequence_lengths=step_seq,
                                    use_qk_l2norm_in_kernel=True,
                                )
                            for t in range(acc):
                                is_last = t == acc - 1
                                is_cp = ((sl_p1 + t) % sbp) == 0
                                if is_last or is_cp:
                                    cslot = (sl_p1 + t - 1) // sbp
                                    dst_b = int(bm_live[row, cslot].item())
                                    self.assertTrue(
                                        torch.equal(
                                            conv_def[l][dst_b], conv_eager[l][dst_b]
                                        ),
                                        f"CG replay conv_state mismatch step={step_idx} row={row} layer={l} blk={dst_b}",
                                    )
                                    diff = (
                                        (ssm_def[l][dst_b] - ssm_eager[l][dst_b])
                                        .abs()
                                        .max()
                                        .item()
                                    )
                                    self.assertLessEqual(diff, 2e-5)
        finally:
            for h in handles:
                torch.ops.rtp_gdn_deferred.unregister_layer(h)
        self.assertEqual(
            torch.ops.rtp_gdn_deferred.num_active_layers(device.index or 0), 0
        )

    def test_qwen3_next_decode_end_to_end_deferred_vs_eager(self) -> None:
        torch.manual_seed(31415)
        device = self.device
        H, HV, K, V = 4, 12, 128, 128
        conv_width = 4
        qkv_size = H * K * 2 + HV * V
        dtype = torch.bfloat16
        sbp = 64

        cfg = LinearAttentionConfig()
        cfg.linear_num_key_heads = H
        cfg.linear_num_value_heads = HV
        cfg.linear_key_head_dim = K
        cfg.linear_value_head_dim = V
        cfg.linear_conv_kernel_dim = conv_width
        cfg.ssm_state_dtype = DataType.TYPE_FP32
        cfg.conv_state_dtype = DataType.TYPE_BF16

        par = ParallelismConfig()
        par.tp_size = 1
        par.tp_rank = 0

        batch = 4
        T = 5
        accept_list = [1, 2, 5, 3]
        seq_list = [62, 64, 127, 129]

        converter = LinearCacheConverter(
            local_num_v_heads=HV,
            head_v_dim=V,
            head_k_dim=K,
            ssm_state_dtype=torch.float32,
            linear_conv_kernel_dim=conv_width,
            qkv_size=qkv_size,
            conv_state_dtype=dtype,
        )
        block_elems = converter.block_size_bytes // dtype.itemsize
        num_blocks = 1 + batch * (4 + T)

        weights = {
            W.linear_attn_conv1d_w: torch.randn(
                qkv_size, 1, conv_width, dtype=dtype, device=device
            )
            * 0.2,
            W.linear_attn_dt_b: torch.randn(HV, dtype=dtype, device=device) * 0.2,
            W.linear_attn_alog: torch.randn(HV, dtype=torch.float32, device=device)
            * 0.5,
        }
        mod_deferred = Qwen3NextGatedDeltaNetDecode(
            cfg, par, weights, max_verify_batch_size=8, max_verify_tokens=9
        ).to(device)
        mod_eager = Qwen3NextGatedDeltaNetDecode(cfg, par, weights).to(device)
        mod_eager._deferred_gdn_enabled = False

        kv_seed = torch.zeros(num_blocks, block_elems, dtype=dtype, device=device)
        ssm_view_seed = mod_eager._get_ssm_states(kv_seed.reshape(num_blocks, -1))
        conv_view_seed = mod_eager._get_conv_states(kv_seed.reshape(num_blocks, -1))
        ssm_view_seed[1:].copy_(torch.randn_like(ssm_view_seed[1:]) * 0.1)
        conv_view_seed[1:].copy_(torch.randn_like(conv_view_seed[1:]) * 0.1)

        kv_def = kv_seed.clone()
        kv_cache_def = SimpleNamespace(
            kv_cache_base=kv_def, seq_size_per_block=sbp, linear_replay=None
        )

        mixed_qkv = torch.randn(batch * T, qkv_size, dtype=dtype, device=device) * 0.2
        b_t = torch.randn(batch * T, HV, dtype=dtype, device=device) * 0.2
        a_t = torch.randn(batch * T, HV, dtype=dtype, device=device) * 0.2

        block_map_spec = torch.zeros(batch, 3 + T, dtype=torch.int32, device=device)
        next_blk = 1
        for row, sl in enumerate(seq_list):
            cols = (sl - 1) // sbp + T + 1
            block_map_spec[row, :cols] = torch.arange(
                next_blk, next_blk + cols, dtype=torch.int32, device=device
            )
            next_blk += cols

        seq_t = torch.tensor(seq_list, dtype=torch.int32, device=device)
        accept_t = torch.tensor(accept_list, dtype=torch.int32, device=device)
        attn_inputs = SimpleNamespace(
            is_cuda_graph=False,
            is_target_verify=True,
            kv_cache_kernel_block_id_device=block_map_spec,
            sequence_lengths_plus_1_device=seq_t,
            prefix_lengths=seq_t.cpu() - 1,
        )
        attn_meta = Qwen3NextMetadata(is_target_verify=True)

        with torch.inference_mode():
            out_def = mod_deferred(
                mixed_qkv, b_t, a_t, attn_inputs, kv_cache_def, attn_meta
            )
            # Check output vs eager full verify
            kv_eager_full = kv_seed.clone()
            kv_cache_full = SimpleNamespace(
                kv_cache_base=kv_eager_full, seq_size_per_block=sbp, linear_replay=None
            )
            out_eager = mod_eager(
                mixed_qkv, b_t, a_t, attn_inputs, kv_cache_full, attn_meta
            )
            self.assertTrue(torch.equal(out_def, out_eager))

            # Commit with write_to_spec_slot=True (speculative slot mode matching GenerateStream::specUpdate)
            committed = torch.ops.rtp_gdn_deferred.commit_active(
                accept_t, seq_t, block_map_spec, sbp, 1, True
            )
            self.assertEqual(committed, 1)

            def_ssm = mod_deferred._get_ssm_states(kv_def.reshape(num_blocks, -1))
            def_conv = mod_deferred._get_conv_states(kv_def.reshape(num_blocks, -1))
            for row, (sl, acc) in enumerate(zip(seq_list, accept_list)):
                kv_row = kv_seed.clone()
                kv_cache_row = SimpleNamespace(
                    kv_cache_base=kv_row, seq_size_per_block=sbp, linear_replay=None
                )
                row_qkv = (
                    mixed_qkv.view(batch, T, qkv_size)[row, :acc]
                    .reshape(acc, qkv_size)
                    .contiguous()
                )
                row_b = b_t.view(batch, T, HV)[row, :acc].reshape(acc, HV).contiguous()
                row_a = a_t.view(batch, T, HV)[row, :acc].reshape(acc, HV).contiguous()
                row_inputs = SimpleNamespace(
                    is_cuda_graph=False,
                    is_target_verify=True,
                    kv_cache_kernel_block_id_device=block_map_spec[
                        row : row + 1
                    ].contiguous(),
                    sequence_lengths_plus_1_device=seq_t[row : row + 1].contiguous(),
                    prefix_lengths=seq_t[row : row + 1].cpu() - 1,
                )
                mod_eager(row_qkv, row_b, row_a, row_inputs, kv_cache_row, attn_meta)
                eager_ssm = mod_eager._get_ssm_states(kv_row.reshape(num_blocks, -1))
                eager_conv = mod_eager._get_conv_states(kv_row.reshape(num_blocks, -1))
                base_off = (sl - 1) // sbp
                for t in range(acc):
                    if (t == acc - 1) or (((sl + t) % sbp) == 0):
                        blk = int(block_map_spec[row, base_off + t].item())
                        self.assertTrue(torch.equal(def_conv[blk], eager_conv[blk]))
                        self.assertLessEqual(
                            (def_ssm[blk] - eager_ssm[blk]).abs().max().item(), 2e-5
                        )

        active_before_del = torch.ops.rtp_gdn_deferred.num_active_layers(
            device.index or 0
        )
        self.assertEqual(active_before_del, 1)
        del mod_deferred
        import gc

        gc.collect()
        self.assertEqual(
            torch.ops.rtp_gdn_deferred.num_active_layers(device.index or 0), 0
        )

    def test_fp16_bf16_uint2_vectorization_and_tail_parity(self) -> None:
        # K=128 exercises 64-bit uint2 path (K_CHUNKS=4); K=256 exercises uint4 (K_CHUNKS=8);
        # K=64 (K_CHUNKS=2) and K=100 (tail lanes) verify scalar fallback parity.
        for ssm_dtype in (torch.float16, torch.bfloat16):
            for K in (64, 100, 128, 256):
                for write_to_spec in (False, True):
                    seq_list = [1, 63, 64, 129]
                    acc_list = [1, 3, 5, 2]
                    diff = self._run_kernel_level_deferred_vs_eager(
                        batch=4,
                        seq_len_t=5,
                        seq_lengths_list=seq_list,
                        accept_list=acc_list,
                        ssm_dtype=ssm_dtype,
                        val_dtype=torch.bfloat16,
                        H=2,
                        HV=4,
                        K=K,
                        V=64,
                        write_to_spec_slot=write_to_spec,
                        seed=1234 + K + (0 if ssm_dtype == torch.float16 else 1000),
                    )
                    tol = 5e-3 if ssm_dtype == torch.float16 else 2e-2
                    self.assertLessEqual(
                        diff,
                        tol,
                        f"uint2/vectorized parity failed for ssm_dtype={ssm_dtype} K={K} spec={write_to_spec}: diff={diff}",
                    )

    def test_stochastic_rounding_10k_tiny_steps_unbiased(self) -> None:
        torch.manual_seed(777)
        device = self.device
        H, HV, K, V = 2, 8, 128, 64
        conv_dim = H * K * 2 + HV * V
        state_len = 3
        sbp = 16384  # > num_steps so all 10K steps remain on block 0 (bm_row[0] == 1) while step_pos advances
        num_steps = 10000
        k_val = 0.01  # dv * k ~ 9.9e-5 << 0.5 * ULP at 1.0, so deterministic RTNE stalls completely

        for ssm_dtype in (torch.float16, torch.bfloat16):
            init_val = 1.0
            total_blocks = 4
            ssm_det = torch.full(
                (total_blocks, HV, V, K), init_val, dtype=ssm_dtype, device=device
            )
            ssm_det[0].zero_()
            ssm_sr = ssm_det.clone()
            conv_det = torch.zeros(
                (total_blocks, state_len, conv_dim), dtype=torch.bfloat16, device=device
            )
            conv_sr = conv_det.clone()

            _clear_device_deferred_layers(device)
            h_det, sx_d, sk_d, sv_d, sg_d, sb_d = (
                torch.ops.rtp_gdn_deferred.ensure_layer_slot(
                    -1,
                    ssm_det,
                    conv_det,
                    torch.bfloat16,
                    H,
                    HV,
                    K,
                    V,
                    conv_dim,
                    state_len,
                    1,
                    1,
                )
            )
            h_sr = None
            try:
                sx_d.zero_()
                sk_d.zero_()
                sk_d[:, :, :, 0] = k_val
                sv_d.fill_(1.0)
                sg_d.fill_(1.0)
                sb_d.fill_(0.01)
                v_actual = float(sv_d[0, 0, 0, 0].float().item())
                accept_t = torch.tensor([1], dtype=torch.int32, device=device)
                bm_t = torch.tensor([[1, 1]], dtype=torch.int32, device=device)
                seq_t = torch.empty((1,), dtype=torch.int32, device=device)

                h_ref = init_val
                for step in range(num_steps):
                    seq_t.fill_(2 + step)  # has_prior=True reading blk 1, writing blk 1
                    partial_ref = h_ref * k_val
                    h_ref = h_ref + ((v_actual - partial_ref) * 0.01) * k_val
                    torch.ops.rtp_gdn_deferred.commit_active_sr(
                        accept_t, seq_t, bm_t, sbp, 1, False, False
                    )
                torch.cuda.synchronize()
                det_mean = ssm_det[1, :, :, 0].float().mean().item()
                det_err = abs(det_mean - h_ref)

                torch.ops.rtp_gdn_deferred.unregister_layer(h_det)
                h_det = -1
                h_sr, sx_s, sk_s, sv_s, sg_s, sb_s = (
                    torch.ops.rtp_gdn_deferred.ensure_layer_slot(
                        -1,
                        ssm_sr,
                        conv_sr,
                        torch.bfloat16,
                        H,
                        HV,
                        K,
                        V,
                        conv_dim,
                        state_len,
                        1,
                        1,
                    )
                )
                sx_s.zero_()
                sk_s.zero_()
                sk_s[:, :, :, 0] = k_val
                sv_s.fill_(1.0)
                sg_s.fill_(1.0)
                sb_s.fill_(0.01)
                for step in range(num_steps):
                    seq_t.fill_(2 + step)
                    torch.ops.rtp_gdn_deferred.commit_active_sr(
                        accept_t, seq_t, bm_t, sbp, 1, False, True
                    )
                torch.cuda.synchronize()
                sr_vals = ssm_sr[1, :, :, 0].float()
                sr_mean = sr_vals.mean().item()
                sr_err = abs(sr_mean - h_ref)

                print(
                    f"[Q4 SR 10k steps dtype={ssm_dtype}] ref={h_ref:.5f} det={det_mean:.5f} (err={det_err:.5f}) "
                    f"sr_mean={sr_mean:.5f} (err={sr_err:.5f})"
                )
                self.assertGreater(det_err, 0.5)
                ulp = 2.0**-10 if ssm_dtype == torch.float16 else 2.0**-7
                self.assertLess(sr_err, max(0.05, 8.0 * ulp))
                self.assertLess(sr_err, det_err * 0.1)
            finally:
                if h_det >= 0:
                    torch.ops.rtp_gdn_deferred.unregister_layer(h_det)
                if h_sr is not None and h_sr >= 0:
                    torch.ops.rtp_gdn_deferred.unregister_layer(h_sr)

    def test_sidestream_overlap_concurrency_parity(self) -> None:
        torch.manual_seed(9876)
        device = self.device
        B, T = 4, 5
        H, HV, K, V = 4, 12, 128, 128
        conv_width = 4
        state_len = conv_width - 1
        conv_dim = H * K * 2 + HV * V
        sbp = 64
        num_layers = 4
        total_blocks = 64
        num_iters = 24

        conv_weights = [
            torch.randn(conv_dim, conv_width, dtype=torch.bfloat16, device=device) * 0.2
            for _ in range(num_layers)
        ]
        A_logs = [
            torch.randn(HV, dtype=torch.float32, device=device) * 0.5
            for _ in range(num_layers)
        ]
        dt_biases = [
            torch.randn(HV, dtype=torch.bfloat16, device=device) * 0.2
            for _ in range(num_layers)
        ]

        conv_serial = [
            torch.randn(
                total_blocks, state_len, conv_dim, dtype=torch.bfloat16, device=device
            )
            * 0.1
            for _ in range(num_layers)
        ]
        ssm_serial = [
            torch.randn(total_blocks, HV, V, K, dtype=torch.float16, device=device)
            * 0.1
            for _ in range(num_layers)
        ]
        for l in range(num_layers):
            conv_serial[l][0].zero_()
            ssm_serial[l][0].zero_()
        conv_async = [c.clone() for c in conv_serial]
        ssm_async = [s.clone() for s in ssm_serial]

        bm = torch.zeros(B, 8, dtype=torch.int32, device=device)
        for row in range(B):
            for col in range(8):
                bm[row, col] = 1 + row * 8 + col

        steps_data = []
        seq_curs = [10, 62, 125, 190]
        for it in range(num_iters):
            x = torch.randn(B, T, conv_dim, dtype=torch.bfloat16, device=device) * 0.2
            a = torch.randn(B, T, HV, dtype=torch.bfloat16, device=device) * 0.2
            b = torch.randn(B, T, HV, dtype=torch.bfloat16, device=device) * 0.2
            acc = [(it + row) % T + 1 for row in range(B)]
            steps_data.append((x, a, b, list(seq_curs), acc))
            seq_curs = [s + ac for s, ac in zip(seq_curs, acc)]

        def run_steps(conv_bufs, ssm_bufs, use_side_stream: bool):
            _clear_device_deferred_layers(device)
            handles = []
            stashes = []
            for l in range(num_layers):
                h, sx, sk, sv, sg, sb = torch.ops.rtp_gdn_deferred.ensure_layer_slot(
                    -1,
                    ssm_bufs[l],
                    conv_bufs[l],
                    torch.bfloat16,
                    H,
                    HV,
                    K,
                    V,
                    conv_dim,
                    state_len,
                    B,
                    T,
                )
                handles.append(h)
                stashes.append((sx, sk, sv, sg, sb))
            outs = []
            main_stream = torch.cuda.current_stream(device)
            side_stream = (
                torch.cuda.Stream(device=device, priority=0)
                if use_side_stream
                else None
            )
            sampler_evt = torch.cuda.Event()
            commit_evt = torch.cuda.Event()
            commit_pending = False
            held_tensors = []
            competing_work = torch.randn(
                1024, 1024, dtype=torch.bfloat16, device=device
            )
            try:
                with torch.inference_mode():
                    for x, a, b, seq_l, acc_l in steps_data:
                        if use_side_stream and commit_pending:
                            main_stream.wait_event(commit_evt)
                            held_tensors.clear()
                            commit_pending = False

                        seq_t = torch.tensor(seq_l, dtype=torch.int32, device=device)
                        acc_t = torch.tensor(acc_l, dtype=torch.int32, device=device)
                        bm_step = bm.clone()

                        step_outs = []
                        for l in range(num_layers):
                            sx, sk, sv, sg, sb = stashes[l]
                            co = causal_conv1d_update(
                                x,
                                conv_bufs[l],
                                conv_weights[l],
                                bias=None,
                                activation="silu",
                                block_map=bm_step,
                                seq_size_per_block=sbp,
                                sequence_lengths=seq_t,
                                channel_last=True,
                                defer_state_commit=True,
                                stash_x=sx,
                            )
                            q, k, v = torch.split(co, [H * K, H * K, HV * V], dim=-1)
                            o, _ = fused_recurrent_gated_delta_rule(
                                q=q.view(B, T, H, K),
                                k=k.view(B, T, H, K),
                                v=v.view(B, T, HV, V),
                                A_log=A_logs[l],
                                a=a,
                                b=b,
                                dt_bias=dt_biases[l],
                                initial_state=ssm_bufs[l],
                                inplace_final_state=True,
                                block_map=bm_step,
                                seq_size_per_block=sbp,
                                sequence_lengths=seq_t,
                                use_qk_l2norm_in_kernel=True,
                                defer_state_commit=True,
                                stash_k=sk,
                                stash_v=sv,
                                stash_exp_g=sg,
                                stash_beta=sb,
                            )
                            step_outs.append(o)
                        outs.append(step_outs)

                        if use_side_stream:
                            sampler_evt.record(main_stream)
                            with torch.cuda.stream(side_stream):
                                side_stream.wait_event(sampler_evt)
                                acc_t.record_stream(side_stream)
                                seq_t.record_stream(side_stream)
                                bm_step.record_stream(side_stream)
                                torch.ops.rtp_gdn_deferred.commit_active(
                                    acc_t, seq_t, bm_step, sbp, 1, False
                                )
                                commit_evt.record(side_stream)
                            held_tensors = [acc_t, seq_t, bm_step]
                            commit_pending = True
                            # Concurrent heavy work + allocator churn on main_stream simulating draft_prefill/draft_decode
                            del acc_t, seq_t, bm_step
                            _ = competing_work @ competing_work
                            _churn = torch.empty(
                                (4096,), dtype=torch.int32, device=device
                            ).fill_(999)
                            del _churn
                        else:
                            torch.ops.rtp_gdn_deferred.commit_active(
                                acc_t, seq_t, bm_step, sbp, 1, False
                            )
                if use_side_stream and commit_pending:
                    main_stream.wait_event(commit_evt)
                    held_tensors.clear()
                torch.cuda.synchronize()
            finally:
                for h in handles:
                    torch.ops.rtp_gdn_deferred.unregister_layer(h)
            return outs

        serial_outs = run_steps(conv_serial, ssm_serial, use_side_stream=False)
        async_outs = run_steps(conv_async, ssm_async, use_side_stream=True)

        for it, (s_list, a_list) in enumerate(zip(serial_outs, async_outs)):
            for l, (so, ao) in enumerate(zip(s_list, a_list)):
                self.assertTrue(
                    torch.equal(so, ao),
                    f"side-stream overlap output mismatch iter={it} layer={l}",
                )
        for l in range(num_layers):
            self.assertTrue(
                torch.equal(conv_serial[l], conv_async[l]),
                f"conv_cache mismatch layer={l}",
            )
            self.assertTrue(
                torch.equal(ssm_serial[l], ssm_async[l]),
                f"ssm_cache mismatch layer={l}",
            )

    @unittest.skipUnless(
        "--bench-only" in sys.argv,
        "manual bandwidth benchmark (pass --bench-only)",
    )
    def test_fp16_bf16_vs_fp32_commit_bandwidth_bench(self) -> None:
        device = self.device
        num_layers = 48
        H, HV, K, V = 4, 12, 128, 128
        conv_dim = H * K * 2 + HV * V
        state_len = 3
        sbp = 64
        T = 5
        results = {}
        for BS in (1, 8):
            for dtype_name, ssm_dtype in (
                ("fp32", torch.float32),
                ("fp16", torch.float16),
                ("bf16", torch.bfloat16),
            ):
                _clear_device_deferred_layers(device)
                total_blocks = 1 + BS * 4
                ssm_buf = (
                    torch.randn(
                        num_layers,
                        total_blocks,
                        HV,
                        V,
                        K,
                        dtype=ssm_dtype,
                        device=device,
                    )
                    * 0.1
                )
                conv_buf = (
                    torch.randn(
                        num_layers,
                        total_blocks,
                        state_len,
                        conv_dim,
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    * 0.1
                )
                handles = []
                for l in range(num_layers):
                    h, sx, sk, sv, sg, sb = (
                        torch.ops.rtp_gdn_deferred.ensure_layer_slot(
                            -1,
                            ssm_buf[l],
                            conv_buf[l],
                            torch.bfloat16,
                            H,
                            HV,
                            K,
                            V,
                            conv_dim,
                            state_len,
                            BS,
                            T,
                        )
                    )
                    sx.zero_()
                    sk.fill_(0.01)
                    sv.fill_(0.1)
                    sg.fill_(0.95)
                    sb.fill_(0.5)
                    handles.append(h)
                accept_t = torch.full((BS,), 3, dtype=torch.int32, device=device)
                seq_t = torch.full((BS,), 100, dtype=torch.int32, device=device)
                bm_t = torch.zeros((BS, 4), dtype=torch.int32, device=device)
                for row in range(BS):
                    bm_t[row] = torch.arange(
                        1 + row * 4, 1 + (row + 1) * 4, dtype=torch.int32, device=device
                    )
                try:
                    for _ in range(5):
                        torch.ops.rtp_gdn_deferred.commit_active(
                            accept_t, seq_t, bm_t, sbp, 1, False
                        )
                    torch.cuda.synchronize()
                    start_e = torch.cuda.Event(enable_timing=True)
                    end_e = torch.cuda.Event(enable_timing=True)
                    iters = 40
                    start_e.record()
                    for _ in range(iters):
                        torch.ops.rtp_gdn_deferred.commit_active(
                            accept_t, seq_t, bm_t, sbp, 1, False
                        )
                    end_e.record()
                    torch.cuda.synchronize()
                    us = start_e.elapsed_time(end_e) * 1000.0 / iters
                    # 1 read block + 1 write block per layer*batch for SSM (2 * num_layers * BS * HV * V * K * sizeof)
                    ssm_rw_bytes = (
                        2.0 * num_layers * BS * HV * V * K * ssm_buf.element_size()
                    )
                    gbps = ssm_rw_bytes / (us * 1e-6) / 1e9
                    results[(BS, dtype_name)] = (us, gbps)
                    print(
                        f"[Q4 bench] BS={BS} dtype={dtype_name}: {us:.1f} us/step, eff_ssm_bw={gbps:.1f} GB/s"
                    )
                finally:
                    for h in handles:
                        torch.ops.rtp_gdn_deferred.unregister_layer(h)
        # Ensure FP16 runs faster than FP32 at BS=8 (or at least non-regressed).
        fp32_us = results[(8, "fp32")][0]
        fp16_us = results[(8, "fp16")][0]
        self.assertLessEqual(
            fp16_us,
            fp32_us * 1.05,
            f"Expected fp16 ({fp16_us:.1f}us) non-regressed vs fp32 ({fp32_us:.1f}us)",
        )


if __name__ == "__main__":
    if "--bench-only" in sys.argv:
        sys.argv = [a for a in sys.argv if a != "--bench-only"]
    unittest.main()
