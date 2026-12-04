"""Numerical regression tests for GLM 5.3 DSpark CUDA fusions."""

import socket
import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.model_desc.glm_53_dspark.commit_kv import (
    can_use_fused_commit_kv,
    fused_commit_kv,
)
from rtp_llm.models_py.model_desc.glm_53_dspark.convolution import (
    DraftBlockConvolution,
    _try_triton_convolve,
)
from rtp_llm.models_py.model_desc.glm_53_dspark.model import Glm53DSparkModel
from rtp_llm.models_py.triton_kernels.gated_residual.norm import (
    grouped_rms_norm_triton,
    try_fused_inject_grouped_rms_norm,
)


def _conv_reference(hidden, base, dynamic, block=8, group=16):
    result = torch.empty_like(hidden)
    for row in range(hidden.shape[0]):
        value = torch.zeros_like(hidden[row])
        for tap in range(min(row % block + 1, base.shape[0])):
            # Explicit materializations preserve the checkpoint's BF16
            # coefficient, product and sum boundaries, including cancellation.
            gain = (
                base[tap].float() + dynamic[row, tap].float().repeat_interleave(group)
            ).to(hidden.dtype)
            term = (gain.float() * hidden[row - tap].float()).to(hidden.dtype)
            value = (value.float() + term.float()).to(hidden.dtype)
        result[row] = value
    return result


class Glm53FusedKernelsCudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A pinned GPU target must fail, not silently pass by skipping all tests.
        if not torch.cuda.is_available():
            raise RuntimeError("This target requires a real CUDA GPU")
        capability = torch.cuda.get_device_capability()
        print(
            f"host={socket.gethostname()} device={torch.cuda.get_device_name()} sm={capability}",
            flush=True,
        )
        if capability != (10, 3):
            raise RuntimeError(f"Expected B300/SM103, got {capability}")

    def setUp(self):
        torch.manual_seed(5303)

    def test_block8_convolution_bf16_rounding_strides_and_request_isolation(self):
        for width in (272, 6144):
            with self.subTest(width=width):
                # 272 exercises the final partial 256-wide Triton tile.
                storage = torch.randn(
                    24, width + 16, device="cuda", dtype=torch.bfloat16
                )
                hidden = storage[:, :width]
                base = torch.randn(2, width, device="cuda", dtype=torch.bfloat16)
                dynamic_all = torch.randn(
                    24, 2, 2, width // 16, device="cuda", dtype=torch.bfloat16
                )
                dynamic = dynamic_all[:, 1]  # actual saved-kernel row stride
                actual = _try_triton_convolve(hidden, base, dynamic, 8, 16, 2)
                self.assertIsNotNone(actual, "test must execute the fused kernel")
                expected = _conv_reference(hidden, base, dynamic)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                before = actual.clone()
                hidden[:8].fill_(1000)
                after = _try_triton_convolve(hidden, base, dynamic, 8, 16, 2)
                torch.testing.assert_close(after[8:], before[8:], rtol=0, atol=0)
                torch.testing.assert_close(
                    after, _conv_reference(hidden, base, dynamic), rtol=0, atol=0
                )

    def test_convolution_finish_reuses_input_kernel_on_cuda(self):
        width, rows = 272, 16
        base = torch.randn(2, 2, width, device="cuda", dtype=torch.bfloat16) * 0.1
        projection = (
            torch.randn(4 * (width // 16), width, device="cuda", dtype=torch.bfloat16)
            * 0.03
        )
        unit = DraftBlockConvolution(base, projection, 8, 16)
        hidden = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        prepared, saved = unit.prepare(hidden)
        dynamic = F.linear(hidden, projection).reshape(rows, 2, 2, width // 16)
        torch.testing.assert_close(
            prepared, _conv_reference(hidden, base[0], dynamic[:, 0]), rtol=0, atol=0
        )
        sublayer = hidden.square() + 2
        torch.testing.assert_close(
            unit.finish(sublayer, saved),
            _conv_reference(sublayer, base[1], dynamic[:, 1]),
            rtol=0,
            atol=0,
        )

    def test_inject_norm_real_glm_width_and_materialized_bf16_residual(self):
        hidden = 6144
        for rows in (1, 8, 17, 4096):
            with self.subTest(rows=rows):
                hyper = torch.randn(
                    rows, 4 * hidden, device="cuda", dtype=torch.bfloat16
                )
                sublayer = torch.randn(
                    rows, hidden, device="cuda", dtype=torch.bfloat16
                )
                gates = torch.rand(rows, 4, device="cuda", dtype=torch.bfloat16) * 2
                gamma = (
                    torch.randn(4 * hidden, device="cuda", dtype=torch.bfloat16) * 0.1
                )
                # Zero branch exposes missing epsilon; tiny nonzero gain exposes
                # erroneous BF16 pre-folding of the checkpoint's zero-centred gamma.
                hyper[0, :hidden].zero_()
                gates[0, 0] = 0
                gamma[hidden : 2 * hidden] = 0.00390625
                fused = try_fused_inject_grouped_rms_norm(
                    hyper, sublayer, gates, gamma, 1e-6
                )
                self.assertIsNotNone(fused)
                injection = (
                    sublayer.unsqueeze(1).float() * gates.unsqueeze(-1).float()
                ).bfloat16()
                residual = (hyper.float() + injection.flatten(1).float()).bfloat16()
                grouped = residual.float().reshape(rows, 4, hidden)
                norm = grouped * torch.rsqrt(
                    grouped.square().mean(-1, keepdim=True) + 1e-6
                )
                norm = (norm.flatten(1) * (1 + gamma.float())).bfloat16()
                torch.testing.assert_close(fused[0], residual, rtol=0, atol=0)
                torch.testing.assert_close(
                    fused[1],
                    grouped_rms_norm_triton(residual, gamma, hidden, 1e-6),
                    rtol=0,
                    atol=0,
                )
                # FP32 reduction trees may straddle one BF16 rounding boundary.
                torch.testing.assert_close(fused[1], norm, rtol=0.008, atol=0.001)
                torch.testing.assert_close(
                    fused[1][0, :hidden],
                    torch.zeros_like(fused[1][0, :hidden]),
                    rtol=0,
                    atol=0,
                )

    def _commit_case(self, local_heads, dtype, cp_rank, rope_dim):
        layers, dim, page_size, cp_size, owner_size = 2, 128, 4, 4, 8
        global_positions = [
            0,
            3,
            4,
            7,
            8,
            15,
            16,
            23,
            24,
            31,
            32,
            35,
            36,
            39,
            40,
            47,
            48,
            55,
            56,
            63,
        ]
        pairs = [(req, pos) for req in (0, 1) for pos in global_positions]
        pairs += [(-1, -1), (2, 7), (0, -1), (0, 96)]
        req = torch.tensor([r for r, _ in pairs], dtype=torch.int32, device="cuda")
        positions = torch.tensor(
            [p for _, p in pairs], dtype=torch.int32, device="cuda"
        )
        # Physical pages are deliberately non-monotonic; page 0 is padding.
        table_host = [[5, 2, 8, 1], [7, 4, 0, 6]]
        table = torch.full((2, 8), -1, dtype=torch.int32, device="cuda")
        table[:, ::2] = torch.tensor(table_host, dtype=torch.int32, device="cuda")
        table = table[:, ::2]  # exercise table column stride, not only row stride
        expected_req, expected_write = [], []
        # Oracle enumerates each rank's owned global token intervals in order.
        intervals = [
            range(block * owner_size, (block + 1) * owner_size)
            for block in range(cp_rank, 8, cp_size)
        ]
        owned_positions = [p for interval in intervals for p in interval]
        for r, pos in pairs:
            if 0 <= r < 2 and pos in owned_positions:
                local = owned_positions.index(pos)
                page = table_host[r][local // page_size]
                valid = page > 0
            else:
                valid, local = False, -1
            expected_req.append(r if valid else -1)
            expected_write.append(local if valid else -1)
        write_req, write_positions = Glm53DSparkModel._map_cp_sharded_commit_targets(
            req,
            positions,
            table,
            kernel_tokens_per_block=page_size,
            owner_tokens_per_block=owner_size,
            cp_size=cp_size,
            cp_rank=cp_rank,
        )
        torch.testing.assert_close(
            write_req.cpu(),
            torch.tensor(expected_req, dtype=torch.int32),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            write_positions.cpu(),
            torch.tensor(expected_write, dtype=torch.int32),
            rtol=0,
            atol=0,
        )
        rows = len(pairs)
        all_kv = torch.randn(
            rows, layers, 2, local_heads, dim, device="cuda", dtype=torch.bfloat16
        )
        # Exact RMS=1 avoids FP8 tie ambiguity while testing normalization,
        # gamma, rotation, per-head addressing and saturation independently.
        all_kv[:, :, 0] = torch.where(all_kv[:, :, 0] >= 0, 1.0, -1.0)
        all_kv[:, :, 1, :, 0] = 1000
        all_kv[:, :, 1, :, 1] = -1000
        gamma = (
            torch.arange(layers * dim, device="cuda").reshape(layers, dim) % 7 * 0.125
            + 1
        ).bfloat16()
        angles = (
            torch.arange(128, device="cuda").float()[:, None]
            * (torch.arange(rope_dim // 2, device="cuda").float()[None, :] + 1)
            / 19
        )
        cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()
        caches = [
            torch.full(
                (10, 2, local_heads, page_size, dim),
                -8.0,
                device="cuda",
                dtype=torch.float32,
            ).to(dtype)
            for _ in range(layers)
        ]
        expected = [cache.float().clone() for cache in caches]
        self.assertTrue(
            can_use_fused_commit_kv(
                all_kv,
                gamma,
                cos_sin,
                caches,
                table,
                write_req,
                positions,
                rope_dim,
                write_positions,
            )
        )
        for row, (r, pos) in enumerate(pairs):
            local = expected_write[row]
            if expected_req[row] < 0:
                continue
            page, slot = table_host[r][local // page_size], local % page_size
            for layer in range(layers):
                k = all_kv[row, layer, 0].float()
                k = (
                    (
                        k
                        * torch.rsqrt(k.square().mean(-1, keepdim=True) + 1e-6)
                        * gamma[layer].float()
                    )
                    .bfloat16()
                    .float()
                )
                first, second = k[:, : rope_dim // 2], k[:, rope_dim // 2 : rope_dim]
                cos, sin = cos_sin[pos].chunk(2)
                rotated = (
                    torch.cat(
                        (
                            first * cos - second * sin,
                            second * cos + first * sin,
                            k[:, rope_dim:],
                        ),
                        dim=-1,
                    )
                    .bfloat16()
                    .float()
                )
                v = all_kv[row, layer, 1].float()
                for plane, value in enumerate((rotated, v)):
                    if dtype == torch.float8_e4m3fn:
                        value = value.clamp(-448, 448)
                    expected[layer][page, plane, :, slot] = value.to(dtype).float()
        pointers = torch.tensor(
            [cache.data_ptr() for cache in caches], dtype=torch.int64, device="cuda"
        )
        fused_commit_kv(
            all_kv,
            gamma,
            cos_sin,
            pointers,
            caches[0],
            table,
            write_req,
            positions,
            rope_dim=rope_dim,
            eps=1e-6,
            write_positions=write_positions,
        )
        for actual, want in zip(caches, expected):
            # Full-cache comparison also checks padding, foreign-owner slots,
            # other requests and physical pages remain untouched.
            torch.testing.assert_close(actual.float(), want, rtol=0, atol=0)

    def test_commit_cp4_global_rope_local_pages_tp_heads_and_fp8(self):
        for heads in (1, 4, 8):  # GLM TP8 / TP2 / TP1 rank-local KV geometry
            for dtype in (torch.bfloat16, torch.float8_e4m3fn):
                for rank in range(4):
                    with self.subTest(heads=heads, dtype=dtype, rank=rank):
                        self._commit_case(heads, dtype, rank, 128)
        # Partial RoPE must preserve the non-rotary tail, too.
        self._commit_case(1, torch.bfloat16, 2, 64)
        self._commit_case(1, torch.float8_e4m3fn, 2, 64)

    def test_commit_invalid_row_and_page_metadata_preserves_cache(self):
        # Padding and stale/out-of-window rows must be rejected before the
        # corresponding table/cache pointer is dereferenced.
        all_kv = torch.ones(6, 1, 2, 1, 128, device="cuda", dtype=torch.bfloat16)
        gamma = torch.ones(1, 128, device="cuda", dtype=torch.bfloat16)
        cos_sin = torch.ones(16, 128, device="cuda")
        cache = torch.full((3, 2, 1, 4, 128), -8, device="cuda", dtype=torch.bfloat16)
        before = cache.clone()
        table = torch.tensor([[1, -1, 3]], device="cuda", dtype=torch.int32)
        req = torch.tensor([-1, 1, 0, 0, 0, 0], device="cuda", dtype=torch.int32)
        rope_pos = torch.ones(6, device="cuda", dtype=torch.int32)
        write_pos = torch.tensor([0, 0, -1, 12, 4, 8], device="cuda", dtype=torch.int32)
        pointers = torch.tensor([cache.data_ptr()], device="cuda", dtype=torch.int64)
        self.assertTrue(
            can_use_fused_commit_kv(
                all_kv, gamma, cos_sin, [cache], table, req, rope_pos, 128, write_pos
            )
        )
        fused_commit_kv(
            all_kv,
            gamma,
            cos_sin,
            pointers,
            cache,
            table,
            req,
            rope_pos,
            rope_dim=128,
            eps=1e-6,
            write_positions=write_pos,
        )
        torch.testing.assert_close(cache, before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
