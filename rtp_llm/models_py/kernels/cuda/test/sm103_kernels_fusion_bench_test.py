import unittest

import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    fp8_gemm_nt,
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    quant_weight_ue8m0_packed,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.modules.base.cuda.norm import FusedQKRMSNorm, RMSResNorm
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import (
    dual_rms_norm_cat_bf16,
)
from rtp_llm.ops import AttentionConfigs, KvCacheDataType, RopeConfig, RopeStyle
from rtp_llm.ops.compute_ops import PyAttentionInputs, get_typemeta, rtp_llm_ops


def _bench_cuda_us(
    fn,
    warmup: int = 10,
    iters: int = 40,
    use_graph: bool = True,
    unroll_in_graph: int = 16,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if use_graph:
        # Warmup on side stream before default capture stream, matching PyTorch CUDA Graph rules.
        warmup_stream = torch.cuda.Stream()
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(warmup_stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(unroll_in_graph):
                fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            g.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1000.0 / (iters * unroll_in_graph)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float32).reshape(-1)
    bf = b.to(torch.float32).reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


_SHIFTS_CACHE = {}


def _get_shifts(device: torch.device) -> torch.Tensor:
    key = device.index
    t = _SHIFTS_CACHE.get(key)
    if t is None:
        t = torch.tensor([0, 8, 16, 24], device=device, dtype=torch.int64)
        _SHIFTS_CACHE[key] = t
    return t


def _unpack_ue8m0_i32_to_u8(packed: torch.Tensor, ngroups: int) -> torch.Tensor:
    shifts = _get_shifts(packed.device)
    return (
        ((packed.to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF).reshape(
            packed.shape[0], -1
        )[:, :ngroups]
    ).to(torch.uint8)


def _pack_u8_to_tma_ue8m0_grouped(u8: torch.Tensor) -> torch.Tensor:
    # u8: [S, rows, g_slice] uint8 -> [S, rows, ceil(g_slice/4)] col-major int32
    s_cnt, rows, g_slice = u8.shape
    k_packed = (g_slice + 3) // 4
    pad_g = k_packed * 4 - g_slice
    if pad_g > 0:
        u8 = torch.cat(
            [
                u8,
                torch.zeros((s_cnt, rows, pad_g), dtype=torch.uint8, device=u8.device),
            ],
            dim=-1,
        )
    u32 = u8.reshape(s_cnt, rows, k_packed, 4).to(torch.int64)
    shifts = _get_shifts(u8.device)
    packed_rm = (u32 << shifts).sum(dim=-1).to(torch.int32)  # [S, rows, k_packed]
    aligned_rows = (rows + 3) // 4 * 4
    storage = torch.empty(
        (s_cnt, k_packed, aligned_rows), dtype=torch.int32, device=u8.device
    )
    out = storage.transpose(1, 2)[:, :rows, :]
    out.copy_(packed_rm)
    return out


class Sm103KernelsFusionBenchTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.fail("CUDA required")
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)
        self.device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(
            f"[SM103_ENV] device={props.name}, cc={props.major}.{props.minor}, "
            f"multi_processor_count={props.multi_processor_count}"
        )

    def _make_rope_cfg(
        self, head_num=16, kv_head_num=4, head_dim=256
    ) -> AttentionConfigs:
        cfg = AttentionConfigs()
        cfg.head_num = head_num
        cfg.kv_head_num = kv_head_num
        cfg.size_per_head = head_dim
        cfg.tokens_per_block = 64
        cfg.kernel_tokens_per_block = 64
        cfg.kv_cache_dtype = KvCacheDataType.FP8
        cfg.need_rope_kv_cache = True
        cfg.max_seq_len = 32768
        rc = RopeConfig()
        rc.style = RopeStyle.Mrope
        rc.dim = 64
        rc.base = 10000000.0
        rc.scale = 1.0
        rc.offset = 0
        rc.index_factor = 3
        rc.mrope_dim1 = 11
        rc.mrope_dim2 = 11
        rc.mrope_dim3 = 10
        rc.mrope_interleaved = True
        cfg.rope_config = rc
        return cfg

    def test_o11_k1_fused_qk_norm_rope_fp8_parity_and_bench(self) -> None:
        head_dim = 256
        for cfg_name, q_h, kv_h, gate_w in [
            ("qwen38_tp1_strided_14336", 24, 4, 6144),
            ("qwen38_tp_strided", 16, 4, 4096),
        ]:
            cfg = self._make_rope_cfg(q_h, kv_h, head_dim)
            qkv_cols = (q_h + 2 * kv_h) * head_dim
            q_gamma = (
                torch.randn(head_dim, device=self.device, dtype=torch.bfloat16) * 0.5
                + 1.0
            )
            k_gamma = (
                torch.randn(head_dim, device=self.device, dtype=torch.bfloat16) * 0.5
                + 1.0
            )
            qk_norm = FusedQKRMSNorm(q_gamma, k_gamma, q_h, kv_h, head_dim, eps=1e-6)

            for m, is_prefill, bs, uniform_q in [
                (8, False, 8, 1),
                (64, False, 64, 1),
                (16, True, 4, 4),
                (512, True, 4, 0),
            ]:
                with self.subTest(cfg=cfg_name, m=m, is_prefill=is_prefill):
                    qkv_gate = torch.randn(
                        (m, qkv_cols + gate_w), device=self.device, dtype=torch.bfloat16
                    )
                    blocks_per_req = 16
                    num_pages = max(64, bs * blocks_per_req + 8)
                    kv_ref = torch.zeros(
                        (num_pages, 2, kv_h, 64, head_dim),
                        device=self.device,
                        dtype=torch.float8_e4m3fn,
                    )
                    kv_fused = torch.zeros_like(kv_ref)
                    bt = torch.arange(
                        bs * blocks_per_req, device=self.device, dtype=torch.int32
                    ).reshape(bs, blocks_per_req)

                    attn_inputs = PyAttentionInputs()
                    attn_inputs.is_prefill = is_prefill
                    attn_inputs.kv_cache_kernel_block_id = bt.cpu()
                    attn_inputs.kv_cache_kernel_block_id_device = bt
                    attn_inputs.dtype = get_typemeta(qkv_gate)
                    if is_prefill:
                        if uniform_q > 0:
                            in_lens = [uniform_q] * bs
                        else:
                            in_lens = [m // bs] * bs
                        pfx_lens = [32] * bs
                        cu_q = [0]
                        cu_kv = [0]
                        for ql, pl in zip(in_lens, pfx_lens):
                            cu_q.append(cu_q[-1] + ql)
                            cu_kv.append(cu_kv[-1] + ql + pl)
                        attn_inputs.input_lengths = torch.tensor(
                            in_lens, dtype=torch.int32
                        )
                        attn_inputs.prefix_lengths = torch.tensor(
                            pfx_lens, dtype=torch.int32, device=self.device
                        )
                        attn_inputs.cu_seqlens = torch.tensor(cu_q, dtype=torch.int32)
                        attn_inputs.cu_seqlens_device = attn_inputs.cu_seqlens.cuda()
                        attn_inputs.cu_kv_seqlens_device = torch.tensor(
                            cu_kv, dtype=torch.int32, device=self.device
                        )
                        attn_inputs.padding_offset = torch.zeros(
                            m, dtype=torch.int32, device=self.device
                        )
                        attn_inputs.combo_position_ids = torch.randint(
                            0, 1024, (m * 3,), dtype=torch.int32, device=self.device
                        )
                        seq_tensor = attn_inputs.prefix_lengths
                        cu_tensor = (
                            attn_inputs.cu_seqlens_device if uniform_q == 0 else None
                        )
                    else:
                        seq_lens = [100 + i for i in range(bs)]
                        attn_inputs.input_lengths = torch.ones(bs, dtype=torch.int32)
                        attn_inputs.sequence_lengths = torch.tensor(
                            seq_lens, dtype=torch.int32
                        )
                        attn_inputs.sequence_lengths_plus_1_device = (
                            attn_inputs.sequence_lengths.cuda() + 1
                        )
                        attn_inputs.decode_cu_seqlens_device = torch.arange(
                            bs + 1, dtype=torch.int32, device=self.device
                        )
                        attn_inputs.prefix_lengths = torch.empty(0, dtype=torch.int32)
                        attn_inputs.combo_position_ids = torch.randint(
                            0, 1024, (m,), dtype=torch.int32, device=self.device
                        ).repeat_interleave(3)
                        seq_tensor = attn_inputs.sequence_lengths.cuda()
                        cu_tensor = None

                    def _run_ref():
                        qkv_split = qk_norm.forward_split_qkv(qkv_gate, qkv_cols)
                        return rtp_llm_ops.fused_rope_fp8_kvcache(
                            qkv_split,
                            kv_ref,
                            bt,
                            seq_tensor,
                            cu_tensor,
                            attn_inputs.combo_position_ids,
                            None,
                            q_h,
                            kv_h,
                            head_dim,
                            64,
                            is_prefill,
                            uniform_q,
                            int(cfg.rope_config.style),
                            64,
                            float(cfg.rope_config.base),
                            1.0,
                            0,
                            3,
                            11,
                            11,
                            10,
                            True,
                        )

                    def _run_fused():
                        return rtp_llm_ops.fused_rope_qk_rmsnorm_fp8_kvcache(
                            qkv_gate,
                            kv_fused,
                            bt,
                            seq_tensor,
                            cu_tensor,
                            attn_inputs.combo_position_ids,
                            None,
                            q_gamma,
                            k_gamma,
                            1e-6,
                            False,
                            q_h,
                            kv_h,
                            head_dim,
                            64,
                            is_prefill,
                            uniform_q,
                            int(cfg.rope_config.style),
                            64,
                            float(cfg.rope_config.base),
                            1.0,
                            0,
                            3,
                            11,
                            11,
                            10,
                            True,
                        )

                    q_ref = _run_ref()
                    q_fused = _run_fused()
                    torch.cuda.synchronize()
                    q_cos = _cos_sim(q_fused, q_ref)
                    kv_cos = _cos_sim(kv_fused, kv_ref)
                    q_exact = float(
                        (q_fused.view(torch.uint8) == q_ref.view(torch.uint8))
                        .float()
                        .mean()
                        .item()
                    )
                    kv_exact = float(
                        (kv_fused.view(torch.uint8) == kv_ref.view(torch.uint8))
                        .float()
                        .mean()
                        .item()
                    )
                    self.assertGreater(q_cos, 0.998)
                    self.assertGreater(kv_cos, 0.998)
                    self.assertGreater(q_exact, 0.93)
                    self.assertGreater(kv_exact, 0.96)

                    ref_us = _bench_cuda_us(_run_ref, use_graph=(m <= 64))
                    fused_us = _bench_cuda_us(_run_fused, use_graph=(m <= 64))
                    print(
                        f"[O11-K1] {cfg_name} m={m} prefill={is_prefill}: "
                        f"ref={ref_us:.2f}us fused={fused_us:.2f}us speedup={ref_us/fused_us:.2f}x "
                        f"q_cos={q_cos:.6f} kv_cos={kv_cos:.6f} q_exact={q_exact:.4f}"
                    )

    def test_o11_k2_draft_embed_dual_norm_and_final_norm_parity_and_bench(self) -> None:
        vocab_size, K = 32768, 5120
        embed_w = (
            torch.randn((vocab_size, K), device=self.device, dtype=torch.bfloat16) * 0.2
        )
        e_norm_w = torch.randn(K, device=self.device, dtype=torch.bfloat16) * 0.5 + 1.0
        h_norm_w = torch.randn(K, device=self.device, dtype=torch.bfloat16) * 0.5 + 1.0

        for m in [1, 8, 16, 32, 64]:
            for use_mask, idx_dtype in [
                (False, torch.int32),
                (True, torch.int32),
                (False, torch.int64),
            ]:
                with self.subTest(m=m, use_mask=use_mask, idx_dtype=idx_dtype):
                    ids = torch.randint(
                        0, vocab_size, (m,), device=self.device, dtype=idx_dtype
                    )
                    hid = torch.randn((m, K), device=self.device, dtype=torch.bfloat16)
                    mask = (
                        torch.randint(0, 2, (m,), device=self.device, dtype=torch.int32)
                        if use_mask
                        else None
                    )
                    if mask is not None and (mask == 0).any():
                        # Put out-of-range hash at masked-out slots like multimodal inputs do
                        ids = torch.where(
                            mask == 0, torch.full_like(ids, vocab_size + 123456), ids
                        )

                    def _run_ref():
                        if mask is None:
                            emb = torch.nn.functional.embedding(ids.long(), embed_w)
                        else:
                            safe_ids = torch.where(
                                mask != 0, ids.long(), torch.zeros_like(ids.long())
                            )
                            emb = torch.nn.functional.embedding(safe_ids, embed_w)
                            emb = torch.where(
                                (mask != 0).unsqueeze(-1), emb, torch.zeros_like(emb)
                            )
                        cat = dual_rms_norm_cat_bf16(emb, hid, e_norm_w, h_norm_w, 1e-6)
                        return sgl_per_token_group_quant_fp8(
                            cat,
                            group_size=128,
                            eps=1e-4,
                            column_major_scales=True,
                            scale_tma_aligned=True,
                            scale_ue8m0=True,
                        )

                    def _run_fused():
                        return rtp_llm_ops.draft_embed_dual_norm_ue8m0_quant(
                            ids, embed_w, hid, e_norm_w, h_norm_w, mask, 1e-6, False
                        )

                    q_ref, s_ref = _run_ref()
                    q_fused, s_fused = _run_fused()
                    torch.cuda.synchronize()

                    s_ref_u8 = _unpack_ue8m0_i32_to_u8(s_ref, (2 * K) // 128)
                    s_fused_u8 = _unpack_ue8m0_i32_to_u8(s_fused, (2 * K) // 128)
                    self.assertTrue(torch.equal(s_fused_u8, s_ref_u8))
                    cos = _cos_sim(q_fused, q_ref)
                    exact = float(
                        (q_fused.view(torch.uint8) == q_ref.view(torch.uint8))
                        .float()
                        .mean()
                        .item()
                    )
                    self.assertGreater(cos, 0.999)
                    self.assertGreater(exact, 0.98)

                    if not use_mask and idx_dtype == torch.int32:
                        ref_us = _bench_cuda_us(_run_ref, use_graph=True)
                        fused_us = _bench_cuda_us(_run_fused, use_graph=True)
                        print(
                            f"[O11-K2-draft] m={m} K={K}: ref={ref_us:.2f}us fused={fused_us:.2f}us "
                            f"speedup={ref_us/fused_us:.2f}x cos={cos:.6f} exact={exact:.4f}"
                        )

        # Final-norm 2w return_bf16 parity & bench
        w_fin = torch.randn(K, device=self.device, dtype=torch.bfloat16) * 0.5 + 1.0
        fin_norm = RMSResNorm(w_fin, eps=1e-6)
        for m in [1, 8, 16, 32, 64]:
            h = torch.randn((m, K), device=self.device, dtype=torch.bfloat16)
            r = torch.randn((m, K), device=self.device, dtype=torch.bfloat16)
            y_q, y_s, y_bf16, r_out = fin_norm.forward_quantized_ue8m0(
                h.clone(), r.clone(), return_bf16=True
            )
            h_ref, r_ref = fin_norm(h.clone(), r.clone())
            self.assertGreater(_cos_sim(y_bf16, h_ref), 0.9999)
            self.assertGreater(_cos_sim(r_out, r_ref), 0.9999)
            r_g = r.clone()
            us_bf16 = _bench_cuda_us(lambda: fin_norm(h, r_g), use_graph=True)
            us_q = _bench_cuda_us(
                lambda: fin_norm.forward_quantized_ue8m0(h, r_g, return_bf16=True),
                use_graph=True,
            )
            print(
                f"[O11-K2-final] m={m} K={K}: bf16_only={us_bf16:.2f}us 2w_quant_bf16={us_q:.2f}us"
            )

    def test_o8_sm103_split_k_candidates_bench_and_parity(self) -> None:
        if not has_deep_gemm() or not is_deep_gemm_e8m0_used():
            self.skipTest("DeepGEMM E8M0 required")

        import deep_gemm

        N = 5120
        configs = [
            (6144, [2, 3, 4]),
            (17408, [2, 4]),
        ]
        batch_sizes = [1, 2, 4, 8, 16, 32, 64, 72]
        _ = _get_shifts(self.device)
        bias_vec = torch.randn((N,), device=self.device, dtype=torch.bfloat16) * 0.1

        for K, split_choices in configs:
            w_bf16 = (
                torch.randn((N, K), device=self.device, dtype=torch.bfloat16) * 0.05
            )
            w_fp8, w_s = quant_weight_ue8m0_packed(w_bf16)
            w_s_u8 = _unpack_ue8m0_i32_to_u8(w_s, K // 128)  # [N, K//128]

            for M in batch_sizes:
                x_bf16 = (
                    torch.randn((M, K), device=self.device, dtype=torch.bfloat16) * 0.2
                )
                x_fp8, x_s = sgl_per_token_group_quant_fp8(
                    x_bf16,
                    group_size=128,
                    eps=1e-4,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )
                out_base = torch.empty((M, N), device=self.device, dtype=torch.bfloat16)

                def _run_base():
                    fp8_gemm_nt(
                        (x_fp8, x_s),
                        (w_fp8, w_s),
                        out_base,
                        c=None,
                        disable_ue8m0_cast=False,
                    )
                    return out_base

                ref_out = _run_base().clone()
                ref_out_bias = ref_out + bias_vec.unsqueeze(0)
                base_us = _bench_cuda_us(_run_base, use_graph=True)

                for S in split_choices:
                    k_slice = K // S
                    g_slice = k_slice // 128
                    # Zero-copy weight view [S, N, k_slice] with inner stride 1 and row stride K
                    w_grp_zc = w_fp8.view(N, S, k_slice).permute(1, 0, 2)
                    w_s_grp = rtp_llm_ops.splitk_repack_ue8m0_scales(
                        w_s, S, K // 128
                    ).permute(1, 0, 2)
                    w_s_grp_ref = _pack_u8_to_tma_ue8m0_grouped(
                        w_s_u8.reshape(N, S, g_slice).permute(1, 0, 2).contiguous()
                    )
                    # Verify C++ repack matches _pack_u8_to_tma_ue8m0_grouped on valid rows
                    self.assertTrue(
                        torch.equal(
                            w_s_grp[:, :N, :].contiguous(),
                            w_s_grp_ref[:, :N, :].contiguous(),
                        ),
                        f"weight scale repack mismatch K={K} S={S}",
                    )

                    a_ein = x_fp8.view(M, S, k_slice)  # zero-copy view!
                    d_ein = torch.empty(
                        (M, S, N), device=self.device, dtype=torch.bfloat16
                    )

                    def _run_einsum_e2e():
                        as_ein = rtp_llm_ops.splitk_repack_ue8m0_scales(
                            x_s, S, K // 128
                        )
                        deep_gemm.fp8_einsum(
                            "bhr,hdr->bhd",
                            (a_ein, as_ein),
                            (w_grp_zc, w_s_grp),
                            d_ein,
                            recipe=(1, 1, 128),
                        )
                        return rtp_llm_ops.splitk_bf16_reduce(d_ein, None)

                    out_e2e = _run_einsum_e2e()
                    out_e2e_bias = rtp_llm_ops.splitk_bf16_reduce(d_ein, bias_vec)
                    torch.cuda.synchronize()
                    e2e_cos = _cos_sim(out_e2e, ref_out)
                    e2e_maxdiff = float(
                        (out_e2e.float() - ref_out.float()).abs().max().item()
                    )
                    bias_cos = _cos_sim(out_e2e_bias, ref_out_bias)
                    bias_maxdiff = float(
                        (out_e2e_bias.float() - ref_out_bias.float()).abs().max().item()
                    )
                    self.assertGreater(e2e_cos, 0.9999)
                    self.assertGreater(bias_cos, 0.9999)

                    e2e_us = _bench_cuda_us(_run_einsum_e2e, use_graph=True)

                    # Also measure individual repack & reduce overheads for attribution
                    repack_us = _bench_cuda_us(
                        lambda: rtp_llm_ops.splitk_repack_ue8m0_scales(
                            x_s, S, K // 128
                        ),
                        use_graph=True,
                    )
                    reduce_us = _bench_cuda_us(
                        lambda: rtp_llm_ops.splitk_bf16_reduce(d_ein, None),
                        use_graph=True,
                    )

                    print(
                        f"[O8-E2E] K={K} N={N} M={M} S={S}: "
                        f"base={base_us:.2f}us vs splitk_e2e={e2e_us:.2f}us "
                        f"({base_us / e2e_us:.2f}x, cos={e2e_cos:.6f}, maxdiff={e2e_maxdiff:.4f}, "
                        f"bias_cos={bias_cos:.6f}, bias_maxdiff={bias_maxdiff:.4f}, "
                        f"repack={repack_us:.2f}us, reduce={reduce_us:.2f}us)"
                    )

    def _ref_conv1d_fp32_weights(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_states_ref: torch.Tensor,
        prefix_lengths: torch.Tensor | None,
        block_map: torch.Tensor,
        seqlens: list[int],
        cu: list[int],
        seq_size_per_block: int,
    ) -> torch.Tensor:
        D, W = weight.shape
        conv_out_list = []
        w_f32 = weight.float()
        b_f32 = bias.float() if bias is not None else None
        for b_idx, slen in enumerate(seqlens):
            s0, s1 = cu[b_idx], cu[b_idx + 1]
            seq_x = x[s0:s1].float()
            pfx = int(prefix_lengths[b_idx].item()) if prefix_lengths is not None else 0
            if pfx > 0:
                init_blk = int(block_map[b_idx, (pfx - 1) // seq_size_per_block].item())
                hist = conv_states_ref[init_blk, : W - 1].float()
            else:
                hist = torch.zeros((W - 1, D), device=self.device, dtype=torch.float32)
            padded = torch.cat([hist, seq_x], dim=0)
            num_b = (pfx + slen + seq_size_per_block - 1) // seq_size_per_block
            for lb in range(num_b):
                g_end = min((lb + 1) * seq_size_per_block, pfx + slen)
                if g_end <= pfx:
                    continue
                loc_end = g_end - pfx
                blk_id = int(block_map[b_idx, lb].item())
                if blk_id >= 0:
                    end_p = (W - 1) + loc_end
                    conv_states_ref[blk_id, : W - 1] = padded[
                        end_p - (W - 1) : end_p
                    ].to(torch.bfloat16)
            acc = torch.zeros((slen, D), device=self.device, dtype=torch.float32)
            for k_tap in range(W):
                acc += padded[k_tap : k_tap + slen] * w_f32[:, k_tap].unsqueeze(0)
            if b_f32 is not None:
                acc += b_f32.unsqueeze(0)
            conv_out_list.append(torch.nn.functional.silu(acc).to(torch.bfloat16))
        return torch.cat(conv_out_list, dim=0)

    def test_o12_conv_prefill_parity_and_bench(self) -> None:
        from rtp_llm.models_py.triton_kernels.causal_conv1d import causal_conv1d_fn
        from rtp_llm.models_py.triton_kernels.fla.l2norm import fused_scatter_qkv_l2norm

        for seqlens, use_cache, use_bias, w_dtype, Hk, Hv in [
            ([5, 17, 64, 129], True, False, torch.bfloat16, 16, 32),
            ([1, 3, 257, 513], True, True, torch.bfloat16, 16, 64),
            ([32, 96, 128], False, False, torch.bfloat16, 16, 32),
            ([19], True, True, torch.bfloat16, 8, 16),
            ([7, 65, 130], True, True, torch.float32, 16, 32),
        ]:
            Dk = 128
            Dv = 128
            W = 4
            seq_size_per_block = 64
            D = 2 * Hk * Dk + Hv * Dv
            M = sum(seqlens)
            batch = len(seqlens)

            cu = [0]
            for s in seqlens:
                cu.append(cu[-1] + s)
            query_start_loc = torch.tensor(cu, device=self.device, dtype=torch.int32)

            x = torch.randn((M, D), device=self.device, dtype=torch.bfloat16) * 0.5
            weight = torch.randn((D, W), device=self.device, dtype=w_dtype) * 0.25
            bias = (
                torch.randn((D,), device=self.device, dtype=w_dtype) * 0.1
                if use_bias
                else None
            )

            if use_cache:
                prefix_lengths = torch.tensor(
                    [0 if (i % 2 == 0) else 7 + i * 19 for i in range(batch)],
                    device=self.device,
                    dtype=torch.int32,
                )
                max_blocks = max(
                    (
                        int(prefix_lengths[i].item())
                        + seqlens[i]
                        + seq_size_per_block
                        - 1
                    )
                    // seq_size_per_block
                    for i in range(batch)
                )
                num_blocks = batch * max_blocks + 3
                block_map = (
                    torch.arange(
                        batch * max_blocks, device=self.device, dtype=torch.int32
                    ).reshape(batch, max_blocks)
                    + 1
                )
                conv_states_base = (
                    torch.randn(
                        (num_blocks, W - 1, D), device=self.device, dtype=torch.bfloat16
                    )
                    * 0.3
                )
                conv_states_ref = conv_states_base.clone()
                conv_states_fused = conv_states_base.clone()
            else:
                prefix_lengths = None
                block_map = None
                conv_states_ref = None
                conv_states_fused = None

            # Baseline: causal_conv1d_fn (when weights/conv_states match bf16) + fused_scatter_qkv_l2norm,
            # or exact PyTorch conv1d+silu reference when testing fp32 weight + bf16 conv_states.
            if w_dtype == torch.bfloat16 or conv_states_ref is None:
                pfx_triton = (
                    prefix_lengths
                    if prefix_lengths is not None
                    else torch.zeros((batch,), device=self.device, dtype=torch.int32)
                )
                conv_out = causal_conv1d_fn(
                    x=x.transpose(0, 1),
                    weight=weight,
                    bias=bias,
                    conv_states=(
                        conv_states_ref.transpose(1, 2)
                        if conv_states_ref is not None
                        else None
                    ),
                    query_start_loc=query_start_loc,
                    block_map=block_map,
                    seq_size_per_block=seq_size_per_block,
                    prefix_lengths=pfx_triton,
                ).transpose(0, 1)
                q_ref, k_ref, v_ref = fused_scatter_qkv_l2norm(
                    conv_out, Hk, Hv, Dk, Dv, eps=1e-6
                )
            else:
                conv_out = self._ref_conv1d_fp32_weights(
                    x=x,
                    weight=weight,
                    bias=bias,
                    conv_states_ref=conv_states_ref,
                    prefix_lengths=prefix_lengths,
                    block_map=block_map,
                    seqlens=seqlens,
                    cu=cu,
                    seq_size_per_block=seq_size_per_block,
                )
                q_ref, k_ref, v_ref = fused_scatter_qkv_l2norm(
                    conv_out, Hk, Hv, Dk, Dv, eps=1e-6
                )

            # Fused CUDA op
            q_fused, k_fused, v_fused = rtp_llm_ops.causal_conv1d_silu_scatter_l2norm(
                x=x,
                weight=weight,
                bias=bias,
                conv_states=conv_states_fused,
                query_start_loc=query_start_loc,
                block_map=block_map,
                prefix_lengths=prefix_lengths,
                seq_size_per_block=seq_size_per_block,
                num_k_heads=Hk,
                num_v_heads=Hv,
                head_k_dim=Dk,
                head_v_dim=Dv,
                eps=1e-6,
            )
            torch.cuda.synchronize()

            for name, a, b in [
                ("q", q_fused, q_ref),
                ("k", k_fused, k_ref),
                ("v", v_fused, v_ref),
            ]:
                cos = _cos_sim(a, b)
                md = float((a.float() - b.float()).abs().max().item())
                self.assertGreater(
                    cos, 0.9999, f"O12 {name} cos={cos} for seqlens={seqlens}"
                )
                self.assertLess(
                    md, 0.05, f"O12 {name} maxdiff={md} for seqlens={seqlens}"
                )

            if use_cache:
                cs_cos = _cos_sim(conv_states_fused, conv_states_ref)
                cs_md = float(
                    (conv_states_fused.float() - conv_states_ref.float())
                    .abs()
                    .max()
                    .item()
                )
                self.assertGreater(cs_cos, 0.99999, f"O12 conv_states cos={cs_cos}")
                self.assertLess(cs_md, 1e-3, f"O12 conv_states maxdiff={cs_md}")

        # 16K prefill SM103 benchmark
        for M, seqlens, Hk, Hv in [
            (16384, [16384], 16, 32),
            (16384, [4096, 4096, 4096, 4096], 16, 32),
            (16384, [16384], 16, 64),
            (4096, [4096], 16, 32),
        ]:
            Dk, Dv, W = 128, 128, 4
            seq_size_per_block = 64
            D = 2 * Hk * Dk + Hv * Dv
            batch = len(seqlens)
            cu = [0]
            for s in seqlens:
                cu.append(cu[-1] + s)
            query_start_loc = torch.tensor(cu, device=self.device, dtype=torch.int32)
            prefix_lengths = torch.zeros(
                (batch,), device=self.device, dtype=torch.int32
            )
            max_blocks = max(
                (s + seq_size_per_block - 1) // seq_size_per_block for s in seqlens
            )
            num_blocks = batch * max_blocks + 2
            block_map = torch.arange(
                batch * max_blocks, device=self.device, dtype=torch.int32
            ).reshape(batch, max_blocks)
            conv_states = torch.zeros(
                (num_blocks, W - 1, D), device=self.device, dtype=torch.bfloat16
            )
            x = torch.randn((M, D), device=self.device, dtype=torch.bfloat16) * 0.5
            weight = (
                torch.randn((D, W), device=self.device, dtype=torch.bfloat16) * 0.25
            )

            def _run_o12_base():
                co = causal_conv1d_fn(
                    x=x.transpose(0, 1),
                    weight=weight,
                    bias=None,
                    conv_states=conv_states.transpose(1, 2),
                    query_start_loc=query_start_loc,
                    block_map=block_map,
                    seq_size_per_block=seq_size_per_block,
                    prefix_lengths=prefix_lengths,
                ).transpose(0, 1)
                return fused_scatter_qkv_l2norm(co, Hk, Hv, Dk, Dv, eps=1e-6)

            def _run_o12_fused():
                return rtp_llm_ops.causal_conv1d_silu_scatter_l2norm(
                    x=x,
                    weight=weight,
                    bias=None,
                    conv_states=conv_states,
                    query_start_loc=query_start_loc,
                    block_map=block_map,
                    prefix_lengths=prefix_lengths,
                    seq_size_per_block=seq_size_per_block,
                    num_k_heads=Hk,
                    num_v_heads=Hv,
                    head_k_dim=Dk,
                    head_v_dim=Dv,
                    eps=1e-6,
                )

            q_b, k_b, v_b = _run_o12_base()
            q_f, k_f, v_f = _run_o12_fused()
            torch.cuda.synchronize()
            self.assertGreater(_cos_sim(q_f, q_b), 0.9999)
            self.assertGreater(_cos_sim(k_f, k_b), 0.9999)
            self.assertGreater(_cos_sim(v_f, v_b), 0.9999)

            base_us = _bench_cuda_us(_run_o12_base, warmup=5, iters=20, use_graph=False)
            fused_us = _bench_cuda_us(
                _run_o12_fused, warmup=5, iters=20, use_graph=False
            )
            print(
                f"[O12-BENCH] M={M} seqlens={seqlens} Hk={Hk} Hv={Hv} D={D}: "
                f"base={base_us:.2f}us vs fused={fused_us:.2f}us ({base_us / fused_us:.2f}x)"
            )

    def test_o8_fp8_deepgemm_linear_module_e2e(self) -> None:
        if not has_deep_gemm() or not is_deep_gemm_e8m0_used():
            self.skipTest("DeepGEMM E8M0 required")

        from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
            CudaFp8DeepGEMMLinear,
        )

        N = 5120
        for K, expect_splitk in [(17408, True), (6144, False)]:
            w_bf16 = (
                torch.randn((N, K), device=self.device, dtype=torch.bfloat16) * 0.05
            )
            w_fp8, w_s = quant_weight_ue8m0_packed(w_bf16)
            bias = torch.randn((N,), device=self.device, dtype=torch.bfloat16) * 0.1
            layer = CudaFp8DeepGEMMLinear.__new__(CudaFp8DeepGEMMLinear)
            torch.nn.Module.__init__(layer)
            layer.K = K
            layer.N = N
            layer.weight = w_fp8
            layer.weight_scales = w_s
            layer.bias = bias
            layer.scale_ue8m0 = True
            layer.cached_scales = None
            layer.cached_scales_max_len = 0

            for M in [1, 4, 8, 16, 32, 64, 72]:
                expected_s = (2 if M <= 16 else 4) if expect_splitk else 0
                self.assertEqual(layer._select_sm103_splitk(M), expected_s)
                x = torch.randn((M, K), device=self.device, dtype=torch.bfloat16) * 0.2
                x_fp8, x_s = layer.quantize_input(x)

                ref = torch.empty((M, N), device=self.device, dtype=torch.bfloat16)
                fp8_gemm_nt(
                    (x_fp8, x_s), (w_fp8, w_s), ref, c=None, disable_ue8m0_cast=False
                )
                ref.add_(bias)

                out = layer.forward_quantized(x_fp8, x_s)
                self.assertEqual(tuple(out.shape), (M, N))
                self.assertGreater(_cos_sim(out, ref), 0.9999)
                self.assertLess(
                    float((out.float() - ref.float()).abs().max().item()), 0.05
                )

                out_buf = torch.empty((M, N), device=self.device, dtype=torch.bfloat16)
                ret_buf = layer.forward_quantized(x_fp8, x_s, out=out_buf)
                self.assertIs(ret_buf, out_buf)
                self.assertGreater(_cos_sim(out_buf, ref), 0.9999)

    def _verify_k1_attention_hook(self) -> None:
        from types import SimpleNamespace
        from rtp_llm.models_py.model_desc.qwen3_next import Qwen3NextAttention
        from rtp_llm.models_py.modules.factory.attention.cuda_impl.trtllm_gen import (
            FlashInferTRTLLMDecodeImpl,
        )

        head_num, kv_head_num, head_dim = 16, 4, 256
        qkv_size = (head_num + 2 * kv_head_num) * head_dim
        qkv_gate = (
            torch.randn((8, 14336), device=self.device, dtype=torch.bfloat16) * 0.3
        )
        q_w = (
            torch.randn(head_dim, device=self.device, dtype=torch.bfloat16) * 0.4 + 1.0
        )
        k_w = (
            torch.randn(head_dim, device=self.device, dtype=torch.bfloat16) * 0.4 + 1.0
        )

        attn = object.__new__(Qwen3NextAttention)
        torch.nn.Module.__init__(attn)
        attn.qk_fuse_norm = FusedQKRMSNorm(
            q_w, k_w, head_num, kv_head_num, head_dim, eps=1e-6
        )
        attn._qkv_gate_fused = True
        attn._qkv_size = qkv_size

        cfg = self._make_rope_cfg(head_num, kv_head_num, head_dim)
        page_size = cfg.kernel_tokens_per_block
        kv_base_fused = torch.zeros(
            (16, 2, kv_head_num, page_size, head_dim),
            device=self.device,
            dtype=torch.float8_e4m3fn,
        )
        kv_base_ref = kv_base_fused.clone()
        kv_fused = SimpleNamespace(
            kv_cache_base=kv_base_fused.view(16, -1), seq_size_per_block=page_size
        )

        block_tables = torch.arange(16, device=self.device, dtype=torch.int32).view(
            8, 2
        )
        seq_lens = torch.tensor(
            [12, 20, 8, 35, 16, 44, 63, 70], device=self.device, dtype=torch.int32
        )
        pos_ids = (
            torch.arange(8, device=self.device, dtype=torch.int32)
            .repeat_interleave(3)
            .contiguous()
        )

        captured = {}

        class _MockBackend:
            def forward(self, q, kv_cache, params, out_dtype=None):
                captured["q"] = q.clone()
                return torch.ones(
                    (q.shape[0], head_num, head_dim), device=q.device, dtype=out_dtype
                )

        impl = object.__new__(FlashInferTRTLLMDecodeImpl)
        impl.attn_configs = cfg
        impl.need_rope_kv_cache = True
        impl._use_fused_rope_fp8 = True
        impl._fused_decode_seq_lens = seq_lens
        impl._fused_rope_cache = None
        impl.write_cache_store_impl = None
        impl.attn_inputs = SimpleNamespace(is_prefill=False, combo_position_ids=pos_ids)
        impl.fmha_params = SimpleNamespace(block_tables=block_tables)
        impl.fmha_impl = _MockBackend()

        out = attn._try_forward_fused_qk_norm_rope_fp8(qkv_gate, kv_fused, impl)
        self.assertIsNotNone(out)

        qkv_norm_ref = attn.qk_fuse_norm.forward_split_qkv(qkv_gate, qkv_size)
        q_ref = rtp_llm_ops.fused_rope_fp8_kvcache(
            qkv=qkv_norm_ref,
            kv_cache=kv_base_ref,
            block_tables=block_tables,
            seq_lens=seq_lens,
            cu_seqlens=None,
            position_ids=pos_ids,
            rope_cache=None,
            head_num=head_num,
            kv_head_num=kv_head_num,
            head_dim=head_dim,
            page_size=page_size,
            is_prefill=False,
            uniform_q_len=1,
            rope_style=int(cfg.rope_config.style),
            rope_dim=cfg.rope_config.dim,
            rope_base=float(cfg.rope_config.base),
            rope_scale=float(cfg.rope_config.scale),
            rope_offset=int(cfg.rope_config.offset),
            rope_index_factor=int(cfg.rope_config.index_factor),
            rope_mrope_dim1=int(cfg.rope_config.mrope_dim1),
            rope_mrope_dim2=int(cfg.rope_config.mrope_dim2),
            rope_mrope_dim3=int(cfg.rope_config.mrope_dim3),
            mrope_interleaved=bool(cfg.rope_config.mrope_interleaved),
        )
        self.assertGreater(_cos_sim(captured["q"], q_ref), 0.9997)
        self.assertGreater(_cos_sim(kv_base_fused, kv_base_ref), 0.9998)

    def _verify_k2_mtp_hooks(self) -> None:
        from rtp_llm.models_py.model_desc.qwen3_next import Qwen3NextModel
        from rtp_llm.models_py.model_desc.qwen3_next_mtp import Qwen3NextMTPModel
        from rtp_llm.models_py.modules.base.common.embedding import Embedding
        from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
            CudaFp8DeepGEMMLinear,
        )

        vocab, k_dim = 4096, 5120
        embed_w = (
            torch.randn((vocab, k_dim), device=self.device, dtype=torch.bfloat16) * 0.2
        )
        e_norm_w = (
            torch.randn(k_dim, device=self.device, dtype=torch.bfloat16) * 0.4 + 1.0
        )
        h_norm_w = (
            torch.randn(k_dim, device=self.device, dtype=torch.bfloat16) * 0.4 + 1.0
        )
        fc_w = (
            torch.randn((k_dim, 2 * k_dim), device=self.device, dtype=torch.bfloat16)
            * 0.04
        )
        fc_fp8, fc_s = quant_weight_ue8m0_packed(fc_w)

        fc_layer = CudaFp8DeepGEMMLinear.__new__(CudaFp8DeepGEMMLinear)
        torch.nn.Module.__init__(fc_layer)
        fc_layer.K = 2 * k_dim
        fc_layer.N = k_dim
        fc_layer.weight = fc_fp8
        fc_layer.weight_scales = fc_s
        fc_layer.bias = None
        fc_layer.scale_ue8m0 = True
        fc_layer.cached_scales = None
        fc_layer.cached_scales_max_len = 0

        mtp = object.__new__(Qwen3NextMTPModel)
        torch.nn.Module.__init__(mtp)
        mtp.embed_tokens = object.__new__(Embedding)
        torch.nn.Module.__init__(mtp.embed_tokens)
        mtp.embed_tokens.weight = torch.nn.Parameter(embed_w, requires_grad=False)
        mtp.embed_tokens.tp_size = 1
        mtp.pre_fc_norm_embedding = RMSNorm(e_norm_w, eps=1e-6)
        mtp.pre_fc_norm_hidden = RMSNorm(h_norm_w, eps=1e-6)
        mtp.fc = fc_layer
        mtp.norm = RMSResNorm(e_norm_w, eps=1e-6)

        ids = torch.randint(0, vocab, (16,), device=self.device, dtype=torch.int32)
        h_in = torch.randn((16, k_dim), device=self.device, dtype=torch.bfloat16)
        mask = torch.randint(0, 2, (16,), device=self.device, dtype=torch.int32)
        fused_fc = mtp._try_fused_draft_embed_dual_norm_fc(ids, h_in, mask)
        self.assertIsNotNone(fused_fc)

        emb = mtp.embed_tokens(ids, text_tokens_mask=mask)
        cat_ref = dual_rms_norm_cat_bf16(emb, h_in, e_norm_w, h_norm_w, eps=1e-6)
        ref_fc = fc_layer(cat_ref)
        self.assertGreater(_cos_sim(fused_fc, ref_fc), 0.9999)

        fin_tup = mtp.forward_final_norm_quantized_ue8m0(
            h_in.clone(), h_in.clone(), return_bf16=True
        )
        self.assertIsNotNone(fin_tup)
        q_out, s_out, bf16_out, r_out = fin_tup
        self.assertEqual(q_out.dtype, torch.float8_e4m3fn)
        self.assertEqual(s_out.dtype, torch.int32)
        main_m = object.__new__(Qwen3NextModel)
        torch.nn.Module.__init__(main_m)
        main_m.norm = mtp.norm
        fin_main = main_m.forward_final_norm_quantized_ue8m0(
            h_in.clone(), None, return_bf16=True
        )
        self.assertIsNotNone(fin_main)
        self.assertEqual(fin_main[0].dtype, torch.float8_e4m3fn)

    def _verify_o12_prefill_hook(self) -> None:
        from types import SimpleNamespace
        from rtp_llm.models_py.model_desc.qwen3_next import (
            Qwen3NextGatedDeltaNetPrefill,
            Qwen3NextMetadata,
        )
        from rtp_llm.models_py.utils.typed_storage_view import LinearCacheConverter

        hk, hv, dk, dv, w_k = 4, 8, 128, 128, 4
        qkv_sz = 2 * hk * dk + hv * dv
        gdn = object.__new__(Qwen3NextGatedDeltaNetPrefill)
        torch.nn.Module.__init__(gdn)
        gdn.head_k_dim = dk
        gdn.head_v_dim = dv
        gdn.local_num_k_heads = hk
        gdn.local_num_v_heads = hv
        gdn.num_key_value_heads = hv // hk
        gdn.linear_conv_kernel_dim = w_k
        gdn.qkv_size = qkv_sz
        gdn.conv_state_size = (w_k - 1) * qkv_sz
        gdn.ssm_state_size = hv * dk * dv
        gdn.ssm_state_dtype = torch.bfloat16
        gdn.conv_state_dtype = torch.bfloat16
        gdn.linear_cache_converter = LinearCacheConverter(
            local_num_v_heads=hv,
            head_v_dim=dv,
            head_k_dim=dk,
            ssm_state_dtype=torch.bfloat16,
            linear_conv_kernel_dim=w_k,
            qkv_size=qkv_sz,
            conv_state_dtype=torch.bfloat16,
        )
        gdn.conv_weights = (
            torch.randn((qkv_sz, w_k), device=self.device, dtype=torch.bfloat16) * 0.25
        )
        gdn.dt_bias = torch.randn((hv,), device=self.device, dtype=torch.bfloat16)
        gdn.alog = torch.randn((hv,), device=self.device, dtype=torch.float32) * 0.1

        seqlens = [16, 48]
        seq_size_per_block = 64
        M = sum(seqlens)
        num_blocks = 4
        blk_bytes = ((gdn.linear_cache_converter.block_size_bytes + 15) // 16) * 16
        kv_base_fused = torch.zeros(
            (num_blocks, blk_bytes), device=self.device, dtype=torch.int8
        )
        kv_base_ref = kv_base_fused.clone()
        kv_fused = SimpleNamespace(
            kv_cache_base=kv_base_fused, seq_size_per_block=seq_size_per_block
        )
        kv_ref = SimpleNamespace(
            kv_cache_base=kv_base_ref, seq_size_per_block=seq_size_per_block
        )

        cu = torch.tensor([0, 16, 64], device=self.device, dtype=torch.int32)
        attn_inputs = SimpleNamespace(
            is_prefill=True,
            input_lengths=torch.tensor(seqlens, device="cpu", dtype=torch.int32),
            cu_seqlens_device=cu,
            prefix_lengths_device=torch.zeros(
                (2,), device=self.device, dtype=torch.int32
            ),
            kv_cache_kernel_block_id_device=torch.arange(
                2, device=self.device, dtype=torch.int32
            ).view(2, 1),
            cache_store_inputs=None,
            cache_store_writer=None,
        )
        meta_f = Qwen3NextMetadata(None, is_target_verify=False, is_cuda_graph=False)
        meta_r = Qwen3NextMetadata(None, is_target_verify=False, is_cuda_graph=False)

        x = torch.randn((M, qkv_sz), device=self.device, dtype=torch.bfloat16) * 0.4
        b = torch.randn((M, hv), device=self.device, dtype=torch.bfloat16) * 0.3
        a = torch.randn((M, hv), device=self.device, dtype=torch.bfloat16) * 0.3

        from unittest.mock import patch

        with patch.object(
            gdn,
            "_conv1d",
            side_effect=AssertionError("O12-conv unexpectedly fell back"),
        ):
            out_fused = gdn.forward(x.clone(), b, a, attn_inputs, kv_fused, meta_f)
        kvr_2d = kv_ref.kv_cache_base.reshape(num_blocks, -1)
        conv_ref = gdn._conv1d(x.clone(), kvr_2d, seq_size_per_block, attn_inputs)
        out_ref = gdn._fla(
            conv_ref, b, a, kvr_2d, seq_size_per_block, attn_inputs, meta_r
        )
        self.assertGreater(_cos_sim(out_fused, out_ref), 0.9999)
        cs_f = gdn._get_conv_states(kv_fused.kv_cache_base.reshape(num_blocks, -1))
        cs_r = gdn._get_conv_states(kvr_2d)
        self.assertGreater(_cos_sim(cs_f, cs_r), 0.99999)

    def test_model_hooks_e2e_parity(self) -> None:
        if not has_deep_gemm() or not is_deep_gemm_e8m0_used():
            self.skipTest("DeepGEMM E8M0 required")
        self._verify_k1_attention_hook()
        self._verify_k2_mtp_hooks()
        self._verify_o12_prefill_hook()


if __name__ == "__main__":
    unittest.main()
