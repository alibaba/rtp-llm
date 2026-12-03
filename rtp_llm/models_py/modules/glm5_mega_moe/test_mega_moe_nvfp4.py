"""SM100 kernel and CUDA Graph tests for native NVFP4 MegaMoE and MegaMoE+SE."""

import os
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

os.environ.setdefault(
    "DG_JIT_CACHE_DIR",
    os.path.join(os.environ.get("TEST_TMPDIR", tempfile.gettempdir()), "deep_gemm"),
)


def _quant_fp8_block128_ue8m0(
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = value.shape
    padded = F.pad(value.float(), (0, -cols % 128, 0, -rows % 128))
    blocks = padded.view(padded.shape[0] // 128, 128, padded.shape[1] // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1.0e-4)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    q_blocks = (
        (blocks * scale.reciprocal()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    )
    q_fp8 = q_blocks.reshape(padded.shape)[:rows, :cols].contiguous()
    exp_u8 = (
        (scale.squeeze(3).squeeze(1).contiguous().view(torch.int32) >> 23) & 0xFF
    ).to(torch.uint8)
    return q_fp8, exp_u8.view(torch.float8_e8m0fnu)


def _quant_routed_nvfp4(shape: tuple[int, int], experts: int):
    from deep_gemm.utils import per_block_cast_to_nvfp4

    packed_list, sf_list, gsf_list = [], [], []
    for i in range(experts):
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.04
        gsf = torch.tensor(0.0011 * (i + 1), device="cuda", dtype=torch.float32)
        packed, sf = per_block_cast_to_nvfp4(x, weight_gsf=gsf)
        packed_list.append(packed.view(torch.uint8))
        sf_list.append(sf.to(torch.float8_e4m3fn))
        gsf_list.append(gsf)
    return torch.stack(packed_list), torch.stack(sf_list), torch.stack(gsf_list)


def _dequant_nvfp4(packed: torch.Tensor, sf: torch.Tensor, gsf) -> torch.Tensor:
    magnitudes = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device
    )
    bits = packed.view(torch.uint8)
    codes = torch.stack((bits & 15, bits >> 4), dim=-1).flatten(-2)
    values = magnitudes[(codes & 7).long()]
    values = torch.where((codes & 8) != 0, -values, values)
    return values * sf.float().repeat_interleave(16, dim=-1) * gsf


def _verify_cuda_graph_replay(moe, x, weights, ids, num_experts: int) -> None:
    isolated = moe.clone_for_cuda_graph(share_mega_buf=False)
    assert isolated._mega_buf is not moe._mega_buf
    torch.testing.assert_close(
        isolated(x, weights, ids), moe(x, weights, ids), rtol=0, atol=0
    )

    clone = moe.clone_for_cuda_graph(share_mega_buf=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        clone(x, weights, ids)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = clone(x, weights, ids)
    for _ in range(3):
        x.normal_()
        ids.add_(1).remainder_(num_experts)
        expected = moe(x, weights, ids).clone()
        graph.replay()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class MegaMoeNvfp4KernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import torch.distributed as dist

        if torch.cuda.get_device_capability()[0] != 10:
            raise unittest.SkipTest("SM100/SM103 required")
        cls._owns_pg = not dist.is_initialized()
        if cls._owns_pg:
            cls.directory = tempfile.TemporaryDirectory()
            dist.init_process_group(
                "nccl",
                init_method="file://" + cls.directory.name + "/init",
                rank=0,
                world_size=1,
            )

    @classmethod
    def tearDownClass(cls) -> None:
        import torch.distributed as dist

        if getattr(cls, "_owns_pg", False) and dist.is_initialized():
            dist.destroy_process_group()
            cls.directory.cleanup()

    def test_triton_input_quantizer_matches_deepgemm_per_token_cast(self) -> None:
        from types import SimpleNamespace

        from deep_gemm.utils import per_token_cast_to_nvfp4

        from rtp_llm.models_py.modules.glm5_mega_moe.nvfp4_input_triton import (
            pack_nvfp4_mega_moe_inputs,
        )

        torch.manual_seed(42)
        topk = 8
        for rows, hidden in ((1, 256), (9, 4096), (64, 6144), (256, 7168)):
            backing = torch.randn(rows, hidden + 64, dtype=torch.bfloat16, device="cuda")
            value = backing[:, :hidden]  # non-contiguous view
            value[0, :16] = -0.0
            weights = torch.rand(rows, topk, dtype=torch.bfloat16, device="cuda")
            indices = torch.randint(0, 64, (rows, topk), dtype=torch.int32, device="cuda")
            for candidate in (value, torch.zeros_like(value), -torch.zeros_like(value)):
                expected = per_token_cast_to_nvfp4(
                    candidate.contiguous(), use_packed_ue4m3=True
                )
                buf = SimpleNamespace(
                    x=torch.empty((rows, hidden // 2), dtype=torch.int8, device="cuda"),
                    x_sf=torch.empty(
                        (rows, hidden // 64), dtype=torch.int32, device="cuda"
                    ),
                    x_gsf=torch.empty(rows, dtype=torch.float32, device="cuda"),
                    topk_weights=torch.empty(
                        (rows, topk), dtype=torch.float32, device="cuda"
                    ),
                    topk_idx=torch.empty(
                        (rows, topk), dtype=torch.int64, device="cuda"
                    ),
                )
                pack_nvfp4_mega_moe_inputs(candidate, weights, indices, buf, rows)
                for ref_part, got_part in zip(expected, (buf.x, buf.x_sf, buf.x_gsf)):
                    torch.testing.assert_close(got_part, ref_part, rtol=0, atol=0)
                torch.testing.assert_close(
                    buf.topk_weights, weights.float(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    buf.topk_idx, indices.to(torch.int64), rtol=0, atol=0
                )

    def test_triton_input_quantizer_shared_fp8_448_boundaries(self) -> None:
        from types import SimpleNamespace

        from deep_gemm.utils import per_token_cast_to_nvfp4

        from rtp_llm.models_py.modules.glm5_mega_moe.nvfp4_input_triton import (
            pack_nvfp4_mega_moe_inputs,
        )
        from rtp_llm.models_py.modules.glm5_mega_moe.shared_fp8_scale import (
            shared_fp8_scale_row_indices,
        )

        # Exact 448 * 2^k maxima must keep UE8M0 exponent 127 + k (no +1 ULP
        # doubling) and quantize to +-448.0; +1 BF16 ULP (450 * 2^k) must step
        # up to 127 + k + 1. Exercise both non-power-of-two single-tile H=384
        # and GLM-5 production multi-tile H=6144 in DeepGEMM's MN-major SF layout.
        exps = (-10, -3, -1, 0, 1, 2, 5, 10, 100)
        n_exact = len(exps)
        rows = 2 * n_exact
        topk = 8
        shared_block_m = 16
        aligned_block_m = ((shared_block_m + 127) // 128) * 128

        for hidden in (384, 6144):
            with self.subTest(hidden=hidden):
                grid_rows = (
                    (rows + shared_block_m - 1) // shared_block_m
                ) * aligned_block_m
                max_aligned_rows = grid_rows + 128

                x = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
                pattern_template = torch.empty(384, dtype=torch.float32, device="cuda")
                pattern_template[:128] = 448.0
                pattern_template[128:256] = -448.0
                pattern_template[256:384:2] = 448.0
                pattern_template[257:384:2] = -224.0
                repeats = hidden // 384
                expected_fp8_row = pattern_template.repeat(repeats).to(
                    torch.float8_e4m3fn
                )

                for idx, k in enumerate(exps):
                    scale = 2.0**k
                    x[idx] = (pattern_template * scale).repeat(repeats).to(
                        torch.bfloat16
                    )
                    x[n_exact + idx] = 450.0 * scale

                weights = torch.rand((rows, topk), dtype=torch.float32, device="cuda")
                indices = torch.randint(
                    0, 64, (rows, topk), dtype=torch.int64, device="cuda"
                )
                # DeepGEMM allocates shared_l1_acts_sf MN-major: stride=(1, max_aligned_rows).
                shared_sf = torch.full(
                    (hidden // 128, max_aligned_rows),
                    -1,
                    dtype=torch.int32,
                    device="cuda",
                ).T
                self.assertEqual(shared_sf.stride(), (1, max_aligned_rows))
                buf = SimpleNamespace(
                    x=torch.empty((rows, hidden // 2), dtype=torch.int8, device="cuda"),
                    x_sf=torch.empty(
                        (rows, hidden // 64), dtype=torch.int32, device="cuda"
                    ),
                    x_gsf=torch.empty(rows, dtype=torch.float32, device="cuda"),
                    topk_weights=torch.empty(
                        (rows, topk), dtype=torch.float32, device="cuda"
                    ),
                    topk_idx=torch.empty(
                        (rows, topk), dtype=torch.int64, device="cuda"
                    ),
                    shared_l1_acts=torch.empty(
                        (rows, hidden), dtype=torch.float8_e4m3fn, device="cuda"
                    ),
                    shared_l1_acts_sf=shared_sf,
                )
                pack_nvfp4_mega_moe_inputs(
                    x,
                    weights,
                    indices,
                    buf,
                    rows,
                    shared_block_m=shared_block_m,
                    pack_shared_fp8=True,
                )

                expected_nvfp4 = per_token_cast_to_nvfp4(x, use_packed_ue4m3=True)
                for ref_part, got_part in zip(
                    expected_nvfp4, (buf.x, buf.x_sf, buf.x_gsf)
                ):
                    torch.testing.assert_close(got_part, ref_part, rtol=0, atol=0)

                dest_rows = shared_fp8_scale_row_indices(
                    rows, shared_block_m, x.device
                )
                sf_bytes = (
                    buf.shared_l1_acts_sf[:grid_rows]
                    .contiguous()
                    .view(torch.uint8)
                    .reshape(grid_rows, hidden // 128, 4)
                )

                for idx, k in enumerate(exps):
                    exact_dest = int(dest_rows[idx].item())
                    self.assertEqual(
                        sf_bytes[exact_dest].cpu().tolist(),
                        [[127 + k] * 4] * (hidden // 128),
                    )
                    torch.testing.assert_close(
                        buf.shared_l1_acts[idx].float(),
                        expected_fp8_row.float(),
                        rtol=0,
                        atol=0,
                    )
                    above_dest = int(dest_rows[n_exact + idx].item())
                    self.assertEqual(
                        sf_bytes[above_dest].cpu().tolist(),
                        [[127 + k + 1] * 4] * (hidden // 128),
                    )

                pad_mask = torch.ones(grid_rows, dtype=torch.bool, device="cuda")
                pad_mask[dest_rows] = False
                self.assertTrue(
                    (buf.shared_l1_acts_sf[:grid_rows][pad_mask] == 0).all().item()
                )
                self.assertTrue(
                    (buf.shared_l1_acts_sf[grid_rows:] == -1).all().item()
                )

                # Decode M=1: 1 CTA must write the single token and zero all 127 pad rows.
                buf.shared_l1_acts_sf.fill_(-1)
                pack_nvfp4_mega_moe_inputs(
                    x[:1],
                    weights[:1],
                    indices[:1],
                    buf,
                    1,
                    shared_block_m=shared_block_m,
                    pack_shared_fp8=True,
                )
                dest_one = shared_fp8_scale_row_indices(1, shared_block_m, x.device)
                sf_one_bytes = (
                    buf.shared_l1_acts_sf[:aligned_block_m]
                    .contiguous()
                    .view(torch.uint8)
                    .reshape(aligned_block_m, hidden // 128, 4)
                )
                self.assertEqual(
                    sf_one_bytes[int(dest_one[0].item())].cpu().tolist(),
                    [[127 + exps[0]] * 4] * (hidden // 128),
                )
                pad_one = torch.ones(aligned_block_m, dtype=torch.bool, device="cuda")
                pad_one[dest_one] = False
                self.assertTrue(
                    (buf.shared_l1_acts_sf[:aligned_block_m][pad_one] == 0).all().item()
                )
                self.assertTrue(
                    (buf.shared_l1_acts_sf[aligned_block_m:] == -1).all().item()
                )

                buf.shared_l1_acts_sf.fill_(-1)
                pack_nvfp4_mega_moe_inputs(
                    x[:0],
                    weights[:0],
                    indices[:0],
                    buf,
                    0,
                    shared_block_m=shared_block_m,
                    pack_shared_fp8=True,
                )
                self.assertTrue((buf.shared_l1_acts_sf == 0).all().item())

        # Cover every DeepGEMM shared_block_m (including 96 -> aligned 128 and 192 -> aligned 256) on H=6144.
        hidden = 6144
        for block_m in (16, 32, 64, 96, 128, 192):
            with self.subTest(shared_block_m=block_m, hidden=hidden):
                m_rows = block_m + 5
                aligned_m = ((block_m + 127) // 128) * 128
                g_rows = ((m_rows + block_m - 1) // block_m) * aligned_m
                x_b = torch.randn((m_rows, hidden), dtype=torch.bfloat16, device="cuda")
                w_b = torch.rand((m_rows, topk), dtype=torch.float32, device="cuda")
                idx_b = torch.randint(0, 64, (m_rows, topk), dtype=torch.int64, device="cuda")
                sf_b = torch.full(
                    (hidden // 128, g_rows + 128), -1, dtype=torch.int32, device="cuda"
                ).T
                buf_b = SimpleNamespace(
                    x=torch.empty((m_rows, hidden // 2), dtype=torch.int8, device="cuda"),
                    x_sf=torch.empty((m_rows, hidden // 64), dtype=torch.int32, device="cuda"),
                    x_gsf=torch.empty(m_rows, dtype=torch.float32, device="cuda"),
                    topk_weights=torch.empty((m_rows, topk), dtype=torch.float32, device="cuda"),
                    topk_idx=torch.empty((m_rows, topk), dtype=torch.int64, device="cuda"),
                    shared_l1_acts=torch.empty(
                        (m_rows, hidden), dtype=torch.float8_e4m3fn, device="cuda"
                    ),
                    shared_l1_acts_sf=sf_b,
                )
                pack_nvfp4_mega_moe_inputs(
                    x_b,
                    w_b,
                    idx_b,
                    buf_b,
                    m_rows,
                    shared_block_m=block_m,
                    pack_shared_fp8=True,
                )
                ref_nvfp4 = per_token_cast_to_nvfp4(x_b, use_packed_ue4m3=True)
                for ref_part, got_part in zip(
                    ref_nvfp4, (buf_b.x, buf_b.x_sf, buf_b.x_gsf)
                ):
                    torch.testing.assert_close(got_part, ref_part, rtol=0, atol=0)
                dest = shared_fp8_scale_row_indices(m_rows, block_m, x_b.device)
                raw_sf = (
                    x_b.float()
                    .view(m_rows, hidden // 128, 128)
                    .abs()
                    .amax(dim=-1)
                    .clamp_min(1e-4)
                    / 448.0
                )
                bits = raw_sf.contiguous().view(torch.int32)
                exp_u8 = (
                    ((bits >> 23) & 0xFF) + ((bits & 0x007FFFFF) != 0).to(torch.int32)
                ).clamp(1, 254).to(torch.uint8)
                expected_sf = (
                    exp_u8.unsqueeze(-1).expand(-1, -1, 4).contiguous().view(torch.int32).squeeze(-1)
                )
                torch.testing.assert_close(
                    buf_b.shared_l1_acts_sf[dest], expected_sf, rtol=0, atol=0
                )
                pad_b = torch.ones(g_rows, dtype=torch.bool, device="cuda")
                pad_b[dest] = False
                self.assertTrue((buf_b.shared_l1_acts_sf[:g_rows][pad_b] == 0).all().item())
                self.assertTrue((buf_b.shared_l1_acts_sf[g_rows:] == -1).all().item())

    def test_routed_nvfp4_matches_reference_and_replays_graph(self) -> None:
        import torch.distributed as dist
        from deep_gemm.utils import per_block_cast_to_nvfp4, per_token_cast_to_nvfp4

        from rtp_llm.models_py.modules.glm5_mega_moe.mega_moe_nvfp4 import (
            GLM5MegaMoENVFP4,
        )

        torch.manual_seed(282)
        world, rank = dist.get_world_size(), dist.get_rank()
        e, d, n, topk = 4 * world, 256, 256, 2
        local = slice(4 * rank, 4 * (rank + 1))

        up, su, gu = _quant_routed_nvfp4((n, d), e)
        gate, sg, gg = _quant_routed_nvfp4((n, d), e)
        down, sd, gd = _quant_routed_nvfp4((d, n), e)
        gg = gg * 1.7
        with patch.dict(os.environ, {"GLM5_MEGA_MOE_JIT_WARMUP_TOKENS": "1,16"}):
            moe = GLM5MegaMoENVFP4.from_params(
                0,
                dim=d,
                moe_inter_dim=n,
                n_routed_experts=e,
                n_activated_experts=topk,
                ep_size=world,
                ep_rank=rank,
                max_tokens_per_rank=128,
            )
            moe.setup_weights_from_nvfp4(
                torch.cat((up, gate), 1)[local],
                torch.cat((su.view(torch.uint8), sg.view(torch.uint8)), 1).view(
                    torch.float8_e4m3fn
                )[local],
                torch.stack((gu, gg), 1)[local],
                down[local],
                sd[local],
                gd[local],
            )

        tokens = 7 + rank
        x = torch.randn(tokens, d, device="cuda", dtype=torch.bfloat16)
        ids = (
            torch.arange(tokens * topk, device="cuda").reshape(tokens, topk) + rank
        ) % e
        weights = torch.softmax(torch.randn(tokens, topk, device="cuda"), dim=-1)
        y = moe(x, weights, ids).clone()

        p, s, g = per_token_cast_to_nvfp4(x)
        xd = _dequant_nvfp4(p, s, g[:, None])
        ref = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(e):
            wg = _dequant_nvfp4(gate[expert], sg[expert], gg[expert])
            wu = _dequant_nvfp4(up[expert], su[expert], gu[expert])
            wd = _dequant_nvfp4(down[expert], sd[expert], gd[expert])
            gate_out = (xd @ wg.T).to(torch.bfloat16).float()
            up_out = (xd @ wu.T).to(torch.bfloat16).float()
            routing = ((ids == expert) * weights).sum(-1)
            hidden = F.silu(gate_out) * up_out * routing[:, None] * 16.0
            hp, hs = per_block_cast_to_nvfp4(hidden)
            ref += ((_dequant_nvfp4(hp, hs, 1.0) @ wd.T) / 16.0).to(torch.bfloat16).float()
        ref = ref.to(torch.bfloat16).float()
        relative = (y.float() - ref).square().mean().sqrt() / ref.square().mean().sqrt()
        self.assertLess(relative.item(), 0.03)
        _verify_cuda_graph_replay(moe, x, weights, ids, e)

    def test_fused_shared_expert_matches_reference_and_replays_graph(self) -> None:
        import torch.distributed as dist

        from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
            _transform_scale_ue8m0,
        )
        from rtp_llm.models_py.modules.glm5_mega_moe.mega_moe_nvfp4 import (
            GLM5MegaMoENVFP4,
            GLM5MegaMoENVFP4SE,
        )
        from rtp_llm.models_py.modules.glm5_mega_moe.quant_layouts import (
            per_token_cast_to_fp8_packed_ue8m0,
        )

        torch.manual_seed(618)
        world, rank = dist.get_world_size(), dist.get_rank()
        e, d, n, topk = 4 * world, 512, 256, 2
        local = slice(4 * rank, 4 * (rank + 1))

        up, su, gu = _quant_routed_nvfp4((n, d), e)
        gate, sg, gg = _quant_routed_nvfp4((n, d), e)
        down, sd, gd = _quant_routed_nvfp4((d, n), e)
        sh_w13_fp8, sh_s13_e8m0 = _quant_fp8_block128_ue8m0(
            torch.randn((2 * n, d), device="cuda", dtype=torch.bfloat16) * 0.05
        )
        sh_w2_fp8, sh_s2_e8m0 = _quant_fp8_block128_ue8m0(
            torch.randn((d, n), device="cuda", dtype=torch.bfloat16) * 0.05
        )
        sh_s13_packed = _transform_scale_ue8m0(sh_s13_e8m0, mn=2 * n)
        sh_s2_packed = _transform_scale_ue8m0(sh_s2_e8m0, mn=d)

        with patch.dict(
            os.environ,
            {
                "GLM5_MEGA_MOE_JIT_WARMUP_TOKENS": "1,16",
                "GLM5_MEGA_MOE_SE_JIT_WARMUP_TOKENS": "1,16",
            },
        ):
            routed_only = GLM5MegaMoENVFP4.from_params(
                1,
                dim=d,
                moe_inter_dim=n,
                n_routed_experts=e,
                n_activated_experts=topk,
                ep_size=world,
                ep_rank=rank,
                max_tokens_per_rank=128,
            )
            routed_only.setup_weights_from_nvfp4(
                torch.cat((up, gate), 1)[local],
                torch.cat((su.view(torch.uint8), sg.view(torch.uint8)), 1).view(
                    torch.float8_e4m3fn
                )[local],
                torch.stack((gu, gg), 1)[local],
                down[local],
                sd[local],
                gd[local],
            )
            moe_se = GLM5MegaMoENVFP4SE.from_params(
                1,
                dim=d,
                moe_inter_dim=n,
                n_routed_experts=e,
                n_activated_experts=topk,
                ep_size=world,
                ep_rank=rank,
                max_tokens_per_rank=128,
            )
            moe_se.setup_weights_from_nvfp4(
                torch.cat((up, gate), 1)[local],
                torch.cat((su.view(torch.uint8), sg.view(torch.uint8)), 1).view(
                    torch.float8_e4m3fn
                )[local],
                torch.stack((gu, gg), 1)[local],
                down[local],
                sd[local],
                gd[local],
            )
            moe_se.setup_shared_expert_from_fp8(
                sh_w13_fp8, sh_s13_packed, sh_w2_fp8, sh_s2_packed
            )
            moe_se.maybe_warmup_fused_shared_jit_once()

        tokens = 9 + rank
        x = torch.randn(tokens, d, device="cuda", dtype=torch.bfloat16)
        ids = (
            torch.arange(tokens * topk, device="cuda").reshape(tokens, topk) + rank
        ) % e
        weights = torch.softmax(torch.randn(tokens, topk, device="cuda"), dim=-1)
        y_fused = moe_se(x, weights, ids).clone()

        x_fp8, x_sf = per_token_cast_to_fp8_packed_ue8m0(x, gran_k=128)
        x_exp = (
            x_sf.contiguous().reshape(-1).view(torch.uint8).reshape(tokens, -1)[
                :, : d // 128
            ]
        )
        x_dq = x_fp8.float() * x_exp.view(torch.float8_e8m0fnu).float().repeat_interleave(
            128, dim=1
        )
        w13_dq = sh_w13_fp8.float() * sh_s13_e8m0.float().repeat_interleave(
            128, 0
        ).repeat_interleave(128, 1)
        w2_dq = sh_w2_fp8.float() * sh_s2_e8m0.float().repeat_interleave(
            128, 0
        ).repeat_interleave(128, 1)
        sh_g, sh_u = (x_dq @ w13_dq.T).to(torch.bfloat16).float().chunk(2, dim=-1)
        sh_inter = (F.silu(sh_g) * sh_u).to(torch.bfloat16)
        sh_l2_fp8, sh_l2_sf = per_token_cast_to_fp8_packed_ue8m0(sh_inter, gran_k=32)
        sh_l2_exp = (
            sh_l2_sf.contiguous().reshape(-1).view(torch.uint8).reshape(tokens, -1)[
                :, : n // 32
            ]
        )
        sh_l2_dq = sh_l2_fp8.float() * sh_l2_exp.view(
            torch.float8_e8m0fnu
        ).float().repeat_interleave(32, dim=1)
        sh_ref = (sh_l2_dq @ w2_dq.T).to(torch.bfloat16)
        combined_ref = (routed_only(x, weights, ids).float() + sh_ref.float()).to(
            torch.bfloat16
        )
        rel_err = (
            (y_fused.float() - combined_ref.float()).square().mean().sqrt()
            / combined_ref.float().square().mean().sqrt()
        ).item()
        self.assertLess(rel_err, 0.03)
        _verify_cuda_graph_replay(moe_se, x, weights, ids, e)

    def test_jit_warmup_token_counts_cover_nvfp4_buckets(self) -> None:
        import deep_gemm

        from rtp_llm.models_py.modules.glm5_mega_moe.mega_moe import GLM5MegaMoeCfg
        from rtp_llm.models_py.modules.glm5_mega_moe.mega_moe_nvfp4 import (
            GLM5MegaMoENVFP4SE,
            _nvfp4_jit_warmup_token_counts,
        )

        num_sms = 148
        max_tok = 8192
        glm5_cfg = GLM5MegaMoeCfg.from_params(0, ep_size=8, max_tokens_per_rank=max_tok)
        self.assertEqual(
            _nvfp4_jit_warmup_token_counts(glm5_cfg, num_sms),
            [1, 35, 67, 131, 259, 387, 769, 8192],
        )

        for ep_size, inter_dim in ((8, 2048), (2, 1536), (4, 1536), (2, 3072)):
            cfg = GLM5MegaMoeCfg.from_params(
                0,
                moe_inter_dim=inter_dim,
                ep_size=ep_size,
                max_tokens_per_rank=max_tok,
            )
            counts = _nvfp4_jit_warmup_token_counts(cfg, num_sms)
            self.assertEqual(counts, sorted(set(counts)))
            self.assertEqual(counts[0], 1)
            self.assertEqual(counts[-1], max_tok)
            reachable_block_m = {
                int(
                    deep_gemm.get_block_m_for_mega_moe_nvfp4(
                        cfg.ep_size,
                        cfg.n_routed_experts,
                        max_tok,
                        t,
                        cfg.n_activated_experts,
                    )
                )
                for t in range(1, max_tok + 1)
            }
            covered_block_m = {
                int(
                    deep_gemm.get_block_m_for_mega_moe_nvfp4(
                        cfg.ep_size,
                        cfg.n_routed_experts,
                        max_tok,
                        t,
                        cfg.n_activated_experts,
                    )
                )
                for t in counts
            }
            self.assertEqual(covered_block_m, reachable_block_m)

        with self.assertRaisesRegex(ValueError, "topk <= 31"):
            GLM5MegaMoENVFP4SE.from_params(
                0, n_routed_experts=64, n_activated_experts=32, ep_size=1
            )


if __name__ == "__main__":
    unittest.main()
