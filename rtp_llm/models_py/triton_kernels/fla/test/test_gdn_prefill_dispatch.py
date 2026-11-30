import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton

import rtp_llm.models_py.model_desc.qwen3_next as qwen3_next_mod
from rtp_llm.models_py.model_desc.qwen3_next import (
    Qwen3NextGatedDeltaNetDecode,
    Qwen3NextGatedDeltaNetPrefill,
    Qwen3NextMetadata,
)
from rtp_llm.models_py.triton_kernels.common.scatter_qkv import scatter_qkv
from rtp_llm.models_py.triton_kernels.fla.block import load_initial_state_from_block_map
from rtp_llm.models_py.triton_kernels.fla.chunk import (
    chunk_gated_delta_rule_cuda_with_cache_store,
)
from rtp_llm.models_py.triton_kernels.fla.cumsum import chunk_local_cumsum
from rtp_llm.models_py.triton_kernels.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule,
)
from rtp_llm.models_py.triton_kernels.fla.gdn_gating import (
    fused_gdn_gating,
    fused_gdn_gating_chunk_cumsum,
)
from rtp_llm.models_py.triton_kernels.fla.index import (
    prepare_chunk_indices,
    prepare_chunk_indices_from_host,
    prepare_chunk_offsets,
    prepare_chunk_offsets_from_host,
)
from rtp_llm.models_py.triton_kernels.fla.l2norm import (
    fused_l2norm_qk,
    fused_scatter_qkv_l2norm,
)
from rtp_llm.ops import DataType, LinearAttentionConfig, ParallelismConfig
from rtp_llm.utils.model_weight import W


def _build_prefill_gdn(
    num_k_heads: int = 4,
    num_v_heads: int = 12,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> Qwen3NextGatedDeltaNetPrefill:
    cfg = LinearAttentionConfig()
    cfg.linear_num_key_heads = num_k_heads
    cfg.linear_num_value_heads = num_v_heads
    cfg.linear_key_head_dim = head_k_dim
    cfg.linear_value_head_dim = head_v_dim
    cfg.linear_conv_kernel_dim = 4
    cfg.ssm_state_dtype = DataType.TYPE_BF16
    cfg.conv_state_dtype = DataType.TYPE_BF16

    par = ParallelismConfig()
    par.tp_size = 1
    par.tp_rank = 0

    qkv_size = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads
    weights = {
        W.linear_attn_conv1d_w: torch.randn(qkv_size, 1, 4, dtype=dtype, device=device),
        W.linear_attn_dt_b: torch.randn(num_v_heads, dtype=dtype, device=device) * 0.2,
        W.linear_attn_alog: torch.randn(num_v_heads, dtype=torch.float32, device=device)
        * 0.5,
    }
    return Qwen3NextGatedDeltaNetPrefill(cfg, par, weights).to(device)


def _baseline_prefill_fla(
    module: Qwen3NextGatedDeltaNetPrefill,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    ssm_states: torch.Tensor | None,
    seq_size_per_block: int,
    prefix_lengths_dev: torch.Tensor | None,
    block_map_dev: torch.Tensor | None,
    cu_seqlens_dev: torch.Tensor,
    context_batch_size: int,
) -> torch.Tensor:
    g, beta = fused_gdn_gating(module.alog, a, b, module.dt_bias)
    initial_states = None
    if ssm_states is not None:
        initial_states = torch.empty(
            context_batch_size,
            module.local_num_v_heads,
            module.head_v_dim,
            module.head_k_dim,
            device=mixed_qkv.device,
            dtype=module.ssm_state_dtype,
        )
        load_initial_state_from_block_map(
            prefix_lengths_dev,
            block_map_dev,
            ssm_states,
            initial_states,
            seq_size_per_block,
        )
    if mixed_qkv.shape[0] >= 2048 and module.head_k_dim == module.head_v_dim:
        query, key, value = scatter_qkv(
            mixed_qkv,
            module.local_num_k_heads,
            module.local_num_v_heads,
            module.head_k_dim,
            module.head_v_dim,
        )
    else:
        query, key, value = torch.split(
            mixed_qkv,
            [
                module.local_num_k_heads * module.head_k_dim,
                module.local_num_k_heads * module.head_k_dim,
                module.local_num_v_heads * module.head_v_dim,
            ],
            dim=-1,
        )
        query = query.view(
            1, query.shape[0], module.local_num_k_heads, module.head_k_dim
        )
        key = key.view(1, key.shape[0], module.local_num_k_heads, module.head_k_dim)
        value = value.view(
            1, value.shape[0], module.local_num_v_heads, module.head_v_dim
        )
    attn_out, _ = chunk_gated_delta_rule_cuda_with_cache_store(
        query,
        key,
        value,
        g,
        beta,
        prefix_lengths=prefix_lengths_dev if ssm_states is not None else None,
        block_map=block_map_dev if ssm_states is not None else None,
        ssm_states=ssm_states,
        seq_size_per_block=seq_size_per_block if ssm_states is not None else None,
        initial_state=initial_states,
        output_final_state=(ssm_states is None),
        cu_seqlens=cu_seqlens_dev,
        use_qk_l2norm_in_kernel=True,
    )
    return attn_out.squeeze_(0)


class TestGdnPrefillDispatch(unittest.TestCase):
    def test_host_chunk_indices_and_offsets_zero_sync(self):
        # Warm static B=1 table and staging pool before enabling strict sync checks.
        cu_warm = torch.tensor([0, 64, 192], dtype=torch.int32)
        _ = prepare_chunk_indices_from_host(
            cu_warm, 64, device=torch.device("cuda"), dtype=torch.int32
        )
        _ = prepare_chunk_indices_from_host(
            torch.tensor([0, 64], dtype=torch.int32),
            64,
            device=torch.device("cuda"),
            dtype=torch.int32,
        )
        _ = prepare_chunk_offsets_from_host(
            cu_warm, 64, device=torch.device("cuda"), dtype=torch.int32
        )
        torch.cuda.synchronize()

        cases = [
            [0],
            [0, 0],
            [0, 1],
            [0, 64],
            [0, 65],
            [0, 851],
            [0, 17, 0, 129, 256],
            [0, 257, 513, 1025],
        ]
        for cu_list in cases:
            host_cu = torch.tensor(cu_list, dtype=torch.int32, pin_memory=True)
            dev_cu = host_cu.to(device="cuda")
            expected_idx = prepare_chunk_indices(dev_cu, 64)
            expected_off = prepare_chunk_offsets(dev_cu, 64)
            torch.cuda.synchronize()

            prev_mode = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                got_idx = prepare_chunk_indices_from_host(
                    host_cu,
                    64,
                    device=dev_cu.device,
                    dtype=dev_cu.dtype,
                    device_cu_seqlens=dev_cu,
                )
                got_off = prepare_chunk_offsets_from_host(
                    host_cu,
                    64,
                    device=dev_cu.device,
                    dtype=dev_cu.dtype,
                    device_cu_seqlens=dev_cu,
                )
                # Cache hit under error sync mode must also avoid any sync.
                got_idx_cached = prepare_chunk_indices_from_host(
                    host_cu,
                    64,
                    device=dev_cu.device,
                    dtype=dev_cu.dtype,
                    device_cu_seqlens=dev_cu,
                )
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)

            self.assertTrue(
                torch.equal(got_idx, expected_idx), f"idx mismatch {cu_list}"
            )
            self.assertTrue(torch.equal(got_idx_cached, expected_idx))
            self.assertTrue(
                torch.equal(got_off, expected_off), f"off mismatch {cu_list}"
            )

    def test_fused_scatter_qkv_l2norm_parity(self):
        torch.manual_seed(42)
        configs = [
            (16, 48, 128, 128),
            (4, 12, 128, 128),
            (1, 4, 128, 128),
            (2, 8, 64, 128),
            (2, 4, 128, 64),
        ]
        ms = [0, 1, 17, 64, 256, 851, 1600, 2048]
        for Hg, H, K, V in configs:
            dim = 2 * Hg * K + H * V
            for M in ms:
                if Hg == 16 and M > 2048:
                    continue
                for dtype in (torch.bfloat16, torch.float16):
                    x = torch.randn(M, dim, dtype=dtype, device="cuda") * 0.5
                    q_split, k_split, v_split = torch.split(
                        x, [Hg * K, Hg * K, H * V], dim=-1
                    )
                    q_ref = q_split.view(1, M, Hg, K)
                    k_ref = k_split.view(1, M, Hg, K)
                    v_ref = v_split.view(1, M, H, V).contiguous()
                    if M > 0:
                        q_ref, k_ref = fused_l2norm_qk(q_ref, k_ref)

                    q_out, k_out, v_out = fused_scatter_qkv_l2norm(x, Hg, H, K, V)
                    self.assertTrue(torch.equal(v_out, v_ref))
                    if M == 0:
                        self.assertEqual(q_out.shape, (1, 0, Hg, K))
                        self.assertEqual(k_out.shape, (1, 0, Hg, K))
                    else:
                        tol = 4e-3 if dtype == torch.bfloat16 else 1e-3
                        q_diff = (q_out.float() - q_ref.float()).abs().max().item()
                        k_diff = (k_out.float() - k_ref.float()).abs().max().item()
                        self.assertLessEqual(
                            q_diff,
                            tol,
                            f"q mismatch {(Hg, H, K, V)} M={M} {dtype}: {q_diff}",
                        )
                        self.assertLessEqual(
                            k_diff,
                            tol,
                            f"k mismatch {(Hg, H, K, V)} M={M} {dtype}: {k_diff}",
                        )

        # Unaligned storage test (aligned=False launcher specialization)
        raw = torch.randn(
            130, 4 * 128 * 2 + 12 * 128 + 1, dtype=torch.bfloat16, device="cuda"
        )
        unaligned = raw[1:, :-1].contiguous()[1:]
        q_s, k_s, v_s = torch.split(unaligned, [4 * 128, 4 * 128, 12 * 128], dim=-1)
        q_r, k_r = fused_l2norm_qk(q_s.view(1, -1, 4, 128), k_s.view(1, -1, 4, 128))
        q_u, k_u, v_u = fused_scatter_qkv_l2norm(unaligned, 4, 12, 128, 128)
        self.assertLessEqual((q_u.float() - q_r.float()).abs().max().item(), 4e-3)
        self.assertLessEqual((k_u.float() - k_r.float()).abs().max().item(), 4e-3)
        self.assertTrue(torch.equal(v_u, v_s.view(1, -1, 12, 128)))

    def test_fused_gdn_gating_chunk_cumsum_parity(self):
        torch.manual_seed(7)
        for H in (4, 12, 48):
            A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.5
            dt_bias = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.2
            for seq_lens in ([0], [1], [63], [64], [17, 128, 255], [1, 64, 65, 500]):
                T = sum(seq_lens)
                ba = torch.randn(T, 2 * H, dtype=torch.bfloat16, device="cuda") * 0.4
                b, a = torch.split(ba, [H, H], dim=1)
                cu = torch.tensor(
                    [0] + [sum(seq_lens[: i + 1]) for i in range(len(seq_lens))],
                    dtype=torch.int32,
                    device="cuda",
                )
                for scale in (None, 0.5, 1.0):
                    for use_varlen in (False, True):
                        cu_arg = cu if use_varlen else None
                        if T == 0:
                            g_f, b_f = fused_gdn_gating_chunk_cumsum(
                                A_log, a, b, dt_bias, cu_seqlens=cu_arg, scale=scale
                            )
                            self.assertEqual(g_f.shape, (1, 0, H))
                            self.assertEqual(b_f.shape, (1, 0, H))
                            continue
                        g_raw, b_ref = fused_gdn_gating(A_log, a, b, dt_bias)
                        g_ref = chunk_local_cumsum(
                            g_raw, chunk_size=64, scale=scale, cu_seqlens=cu_arg
                        )
                        ci = (
                            prepare_chunk_indices(cu_arg, 64)
                            if cu_arg is not None
                            else None
                        )
                        g_f, b_f = fused_gdn_gating_chunk_cumsum(
                            A_log,
                            a,
                            b,
                            dt_bias,
                            cu_seqlens=cu_arg,
                            chunk_indices=ci,
                            scale=scale,
                        )
                        self.assertTrue(torch.equal(b_f, b_ref))
                        g_diff = (g_f - g_ref).abs().max().item()
                        self.assertLessEqual(
                            g_diff,
                            5e-5,
                            f"cumsum mismatch H={H} seqs={seq_lens} varlen={use_varlen} scale={scale}: {g_diff}",
                        )

        # Mismatched row strides and unaligned offset check
        H = 12
        A_log = torch.randn(H, dtype=torch.float32, device="cuda")
        dt_bias = torch.randn(H, dtype=torch.bfloat16, device="cuda")
        a_sep = torch.randn(130, H, dtype=torch.bfloat16, device="cuda")[1:]
        b_sep = torch.randn(130, 2 * H, dtype=torch.bfloat16, device="cuda")[1:, :H]
        cu = torch.tensor([0, 64, 129], dtype=torch.int32, device="cuda")
        g_raw, b_ref = fused_gdn_gating(
            A_log, a_sep.contiguous(), b_sep.contiguous(), dt_bias
        )
        g_ref = chunk_local_cumsum(g_raw, chunk_size=64, cu_seqlens=cu)
        g_f, b_f = fused_gdn_gating_chunk_cumsum(
            A_log, a_sep, b_sep, dt_bias, cu_seqlens=cu
        )
        self.assertLessEqual((g_f - g_ref).abs().max().item(), 5e-5)
        self.assertTrue(torch.equal(b_f, b_ref))

    def test_fast_launch_triton_profiler_hooks(self):
        H = 12
        M = 128
        A_log = torch.randn(H, dtype=torch.float32, device="cuda")
        dt_bias = torch.randn(H, dtype=torch.bfloat16, device="cuda")
        ba = torch.randn(M, 2 * H, dtype=torch.bfloat16, device="cuda")
        b, a = torch.split(ba, [H, H], dim=1)
        x = torch.randn(M, 2 * 4 * 128 + H * 128, dtype=torch.bfloat16, device="cuda")

        # Populate fast launcher cache first.
        _ = fused_gdn_gating(A_log, a, b, dt_bias)
        _ = fused_gdn_gating_chunk_cumsum(A_log, a, b, dt_bias)
        _ = fused_scatter_qkv_l2norm(x, 4, H, 128, 128)
        torch.cuda.synchronize()

        enters = []
        exits = []

        def on_enter(*args, **kwargs):
            enters.append(len(args))

        def on_exit(*args, **kwargs):
            exits.append(len(args))

        triton.knobs.runtime.launch_enter_hook.add(on_enter)
        triton.knobs.runtime.launch_exit_hook.add(on_exit)
        try:
            _ = fused_gdn_gating(A_log, a, b, dt_bias)
            _ = fused_gdn_gating_chunk_cumsum(A_log, a, b, dt_bias)
            _ = fused_scatter_qkv_l2norm(x, 4, H, 128, 128)
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(on_enter)
            triton.knobs.runtime.launch_exit_hook.remove(on_exit)

        self.assertEqual(len(enters), 3, f"expected 3 enter hooks, got {len(enters)}")
        self.assertEqual(len(exits), 3, f"expected 3 exit hooks, got {len(exits)}")

    def test_qwen3_next_prefill_dispatch_parity_and_zero_sync(self):
        torch.manual_seed(123)
        module = _build_prefill_gdn(
            num_k_heads=4, num_v_heads=12, head_k_dim=128, head_v_dim=128
        )
        seq_size_per_block = 16

        # 1) Parity vs baseline path across ssm_states=None, has_prefix=False, has_prefix=True
        for seqlens, prefixes in (
            ([256], [0]),
            ([851], [16]),
            ([77, 131, 95], [0, 0, 0]),
            ([128, 257, 129], [0, 32, 17]),
            ([2048], [0]),
        ):
            B = len(seqlens)
            M = sum(seqlens)
            cu_cpu = torch.tensor(
                [0] + [sum(seqlens[: i + 1]) for i in range(B)],
                dtype=torch.int32,
                pin_memory=True,
            )
            cu_dev = cu_cpu.to(device="cuda")
            in_cpu = torch.tensor(seqlens, dtype=torch.int32)
            pref_cpu = torch.tensor(prefixes, dtype=torch.int32)
            pref_dev = pref_cpu.to(device="cuda")
            blocks_per_seq = max(
                (p + s + seq_size_per_block - 1) // seq_size_per_block + 2
                for p, s in zip(prefixes, seqlens)
            )
            block_map = torch.arange(
                1, 1 + B * blocks_per_seq, dtype=torch.int32, device="cuda"
            ).view(B, blocks_per_seq)

            qkv = (
                torch.randn(M, module.qkv_size, dtype=torch.bfloat16, device="cuda")
                * 0.25
            )
            ba = (
                torch.randn(
                    M, 2 * module.local_num_v_heads, dtype=torch.bfloat16, device="cuda"
                )
                * 0.2
            )
            b, a = torch.split(
                ba, [module.local_num_v_heads, module.local_num_v_heads], dim=1
            )

            for with_cache in (False, True):
                if with_cache:
                    ssm_ref = (
                        torch.randn(
                            B * blocks_per_seq + 4,
                            module.local_num_v_heads,
                            module.head_v_dim,
                            module.head_k_dim,
                            dtype=torch.bfloat16,
                            device="cuda",
                        )
                        * 0.1
                    )
                    ssm_new = ssm_ref.clone()
                else:
                    ssm_ref = None
                    ssm_new = None

                # Build dummy flat kv_cache tensor via same layout stride or call _fla with patched _get_ssm_states
                kv_dummy = torch.zeros(1, device="cuda") if with_cache else None
                orig_get = module._get_ssm_states
                try:
                    if with_cache:
                        module._get_ssm_states = lambda _t, s=ssm_new: s
                    attn_inputs = SimpleNamespace(
                        input_lengths=in_cpu,
                        cu_seqlens=cu_cpu,
                        cu_seqlens_device=cu_dev,
                        prefix_lengths=pref_cpu,
                        prefix_lengths_device=pref_dev,
                        kv_cache_kernel_block_id_device=block_map,
                        is_cuda_graph=False,
                    )
                    attn_meta = Qwen3NextMetadata()
                    out_new = module._fla(
                        qkv, b, a, kv_dummy, seq_size_per_block, attn_inputs, attn_meta
                    )
                finally:
                    module._get_ssm_states = orig_get

                out_ref = _baseline_prefill_fla(
                    module,
                    qkv,
                    b,
                    a,
                    ssm_ref,
                    seq_size_per_block,
                    pref_dev if with_cache else None,
                    block_map if with_cache else None,
                    cu_dev,
                    B,
                )
                out_diff = (out_new.float() - out_ref.float()).abs().max().item()
                self.assertLessEqual(
                    out_diff,
                    1e-2,
                    f"out mismatch seqlens={seqlens} prefixes={prefixes} cache={with_cache}: {out_diff}",
                )
                if with_cache:
                    ssm_diff = (ssm_new.float() - ssm_ref.float()).abs().max().item()
                    self.assertLessEqual(
                        ssm_diff,
                        1e-2,
                        f"ssm mismatch seqlens={seqlens} prefixes={prefixes}: {ssm_diff}",
                    )

        # 2) Zero CUDA stream sync over a 48-layer forward pass with fresh unseen shapes.
        # Warm 1 step first so Triton compilation / allocator cache are ready.
        torch.cuda.synchronize()
        for seqlens, prefixes in (
            ([333], [0]),
            ([97, 151, 88], [0, 0, 0]),
            ([111, 222], [0, 16]),
        ):
            B = len(seqlens)
            M = sum(seqlens)
            cu_cpu = torch.tensor(
                [0] + [sum(seqlens[: i + 1]) for i in range(B)],
                dtype=torch.int32,
                pin_memory=True,
            )
            cu_dev = cu_cpu.to(device="cuda")
            in_cpu = torch.tensor(seqlens, dtype=torch.int32)
            pref_cpu = torch.tensor(prefixes, dtype=torch.int32)
            pref_dev = pref_cpu.to(device="cuda")
            blocks_per_seq = max(
                (p + s + seq_size_per_block - 1) // seq_size_per_block + 2
                for p, s in zip(prefixes, seqlens)
            )
            block_map = torch.arange(
                1, 1 + B * blocks_per_seq, dtype=torch.int32, device="cuda"
            ).view(B, blocks_per_seq)
            ssm = torch.zeros(
                B * blocks_per_seq + 4,
                module.local_num_v_heads,
                module.head_v_dim,
                module.head_k_dim,
                dtype=torch.bfloat16,
                device="cuda",
            )
            qkv = (
                torch.randn(M, module.qkv_size, dtype=torch.bfloat16, device="cuda")
                * 0.2
            )
            ba = (
                torch.randn(
                    M, 2 * module.local_num_v_heads, dtype=torch.bfloat16, device="cuda"
                )
                * 0.2
            )
            b, a = torch.split(
                ba, [module.local_num_v_heads, module.local_num_v_heads], dim=1
            )
            attn_inputs = SimpleNamespace(
                input_lengths=in_cpu,
                cu_seqlens=cu_cpu,
                cu_seqlens_device=cu_dev,
                prefix_lengths=pref_cpu,
                prefix_lengths_device=pref_dev,
                kv_cache_kernel_block_id_device=block_map,
                is_cuda_graph=False,
            )
            attn_meta = Qwen3NextMetadata()
            orig_get = module._get_ssm_states
            kv_dummy = torch.zeros(1, device="cuda")
            module._get_ssm_states = lambda _t, s=ssm: s
            torch.cuda.synchronize()
            prev_mode = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                for _layer in range(48):
                    _ = module._fla(
                        qkv, b, a, kv_dummy, seq_size_per_block, attn_inputs, attn_meta
                    )
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)
                module._get_ssm_states = orig_get
            torch.cuda.synchronize()

    def test_decode_fused_gating_batch_4_5_parity(self):
        torch.manual_seed(99)
        seq_size_per_block = 16
        for Hg, H in ((16, 48), (4, 12)):
            A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.5
            dt_bias = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.2
            for batch in (1, 2, 3, 4, 5, 6, 8, 16, 26):
                for seq in (1, 5):
                    q = (
                        torch.randn(
                            batch, seq, Hg, 128, dtype=torch.bfloat16, device="cuda"
                        )
                        * 0.25
                    )
                    k = (
                        torch.randn(
                            batch, seq, Hg, 128, dtype=torch.bfloat16, device="cuda"
                        )
                        * 0.25
                    )
                    v = (
                        torch.randn(
                            batch, seq, H, 128, dtype=torch.bfloat16, device="cuda"
                        )
                        * 0.25
                    )
                    ba = (
                        torch.randn(
                            batch * seq, 2 * H, dtype=torch.bfloat16, device="cuda"
                        )
                        * 0.2
                    )
                    b, a = torch.split(ba, [H, H], dim=1)

                    cols_needed = (32 - 1) // seq_size_per_block + seq + 2
                    ssm_fused = (
                        torch.randn(
                            batch * cols_needed + 4,
                            H,
                            128,
                            128,
                            dtype=torch.bfloat16,
                            device="cuda",
                        )
                        * 0.1
                    )
                    ssm_unfused = ssm_fused.clone()
                    block_map = torch.arange(
                        1, 1 + batch * cols_needed, dtype=torch.int32, device="cuda"
                    ).view(batch, cols_needed)
                    seq_lens = torch.full(
                        (batch,), 32, dtype=torch.int32, device="cuda"
                    )

                    g, beta = fused_gdn_gating(A_log, a, b, dt_bias)
                    out_unfused, _ = fused_recurrent_gated_delta_rule(
                        q=q,
                        k=k,
                        v=v,
                        g=g.view(batch, seq, H),
                        beta=beta.view(batch, seq, H),
                        scale=None,
                        initial_state=ssm_unfused,
                        inplace_final_state=True,
                        block_map=block_map,
                        seq_size_per_block=seq_size_per_block,
                        sequence_lengths=seq_lens,
                        use_qk_l2norm_in_kernel=True,
                    )
                    out_fused, _ = fused_recurrent_gated_delta_rule(
                        q=q,
                        k=k,
                        v=v,
                        g=None,
                        beta=None,
                        scale=None,
                        initial_state=ssm_fused,
                        inplace_final_state=True,
                        block_map=block_map,
                        seq_size_per_block=seq_size_per_block,
                        sequence_lengths=seq_lens,
                        use_qk_l2norm_in_kernel=True,
                        A_log=A_log,
                        a=a,
                        b=b,
                        dt_bias=dt_bias,
                    )
                    out_diff = (
                        (out_fused.float() - out_unfused.float()).abs().max().item()
                    )
                    ssm_diff = (
                        (ssm_fused.float() - ssm_unfused.float()).abs().max().item()
                    )
                    self.assertLessEqual(
                        out_diff,
                        1e-2,
                        f"decode fused gating out diff Hg={Hg} H={H} B={batch} T={seq}: {out_diff}",
                    )
                    self.assertLessEqual(
                        ssm_diff,
                        1e-2,
                        f"decode fused gating ssm diff Hg={Hg} H={H} B={batch} T={seq}: {ssm_diff}",
                    )

        # Verify Qwen3NextGatedDeltaNetDecode._fla routes batch=4,5 target-verify to fused gating
        cfg = LinearAttentionConfig()
        cfg.linear_num_key_heads = 4
        cfg.linear_num_value_heads = 12
        cfg.linear_key_head_dim = 128
        cfg.linear_value_head_dim = 128
        cfg.linear_conv_kernel_dim = 4
        cfg.ssm_state_dtype = DataType.TYPE_BF16
        cfg.conv_state_dtype = DataType.TYPE_BF16
        par = ParallelismConfig()
        par.tp_size = 1
        par.tp_rank = 0
        qkv_size = 128 * 4 * 2 + 128 * 12
        weights = {
            W.linear_attn_conv1d_w: torch.randn(
                qkv_size, 1, 4, dtype=torch.bfloat16, device="cuda"
            ),
            W.linear_attn_dt_b: torch.randn(12, dtype=torch.bfloat16, device="cuda")
            * 0.2,
            W.linear_attn_alog: torch.randn(12, dtype=torch.float32, device="cuda")
            * 0.5,
        }
        decode_mod = Qwen3NextGatedDeltaNetDecode(cfg, par, weights).to("cuda")
        for batch in (4, 5):
            seq = 5
            cols = (24 - 1) // 16 + seq + 2
            ssm = torch.zeros(
                batch * cols + 4, 12, 128, 128, dtype=torch.bfloat16, device="cuda"
            )
            decode_mod._get_ssm_states = lambda _t, s=ssm: s
            qkv = (
                torch.randn(batch * seq, qkv_size, dtype=torch.bfloat16, device="cuda")
                * 0.2
            )
            ba = torch.randn(batch * seq, 24, dtype=torch.bfloat16, device="cuda") * 0.2
            b_t, a_t = torch.split(ba, [12, 12], dim=1)
            block_map = torch.arange(
                1, 1 + batch * cols, dtype=torch.int32, device="cuda"
            ).view(batch, cols)
            seq_plus_1 = torch.full((batch,), 24, dtype=torch.int32, device="cuda")
            attn_inputs = SimpleNamespace(
                is_cuda_graph=False,
                kv_cache_kernel_block_id_device=block_map,
                sequence_lengths_plus_1_device=seq_plus_1,
                sequence_lengths_plus_1=seq_plus_1.cpu(),
                decode_cu_seqlens_d=torch.arange(
                    batch + 1, dtype=torch.int32, device="cuda"
                )
                * seq,
                prefix_lengths=torch.zeros(batch, dtype=torch.int32),
            )
            attn_meta = Qwen3NextMetadata(is_target_verify=True)
            with patch.object(
                qwen3_next_mod,
                "fused_gdn_gating",
                side_effect=AssertionError(
                    "fused_gdn_gating must not be called on CUDA decode"
                ),
            ):
                out = decode_mod._fla(
                    qkv,
                    b_t,
                    a_t,
                    torch.zeros(1, device="cuda"),
                    16,
                    attn_inputs,
                    attn_meta,
                )
                self.assertEqual(out.shape, (batch * seq, 12, 128))
            torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
