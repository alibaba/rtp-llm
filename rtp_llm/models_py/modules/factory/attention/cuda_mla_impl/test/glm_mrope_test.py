import unittest

import torch

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm_mrope import (
    GlmMropeRows,
    RotaryParamsView,
    glm_mrope_axes,
    normalize_glm_position_rows,
    resolve_rotary_inputs,
)


class GlmMropeTest(unittest.TestCase):
    def setUp(self):
        self.axes = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
        inv = 1.0 / (8_000_000.0 ** (torch.arange(0, 64, 2).float() / 64))
        phase = torch.arange(128).float()[:, None] * inv
        self.cache = torch.cat((phase.cos(), phase.sin()), -1)
        self.op = GlmMropeRows(self.cache, [8, 12, 12])

    def test_provider_axes_after_temporal_exhaustion(self):
        self.assertEqual(glm_mrope_axes([8, 12, 12]), self.axes)

    def test_rows_match_independent_per_axis_gather(self):
        positions = torch.tensor([[17, 31, 47], [0, 1, 2], [90, 60, 30]])
        rows, ids = self.op.prepare(positions)
        # Reference computes each axis separately before choosing each lane.
        thw = self.cache[positions.T]
        ref = torch.stack(
            [thw[axis, :, lane] for lane, axis in enumerate(self.axes * 2)], -1
        )
        torch.testing.assert_close(rows, ref, rtol=0, atol=0)
        self.assertEqual(ids.tolist(), [0, 1, 2])
        self.assertEqual(positions.tolist(), [[17, 31, 47], [0, 1, 2], [90, 60, 30]])

    def test_text_scalar_equivalence_and_replay_refresh(self):
        text = torch.tensor([3, 9, 18], dtype=torch.int32)
        rows, ids = self.op.prepare(text[:, None].expand(-1, 3))
        torch.testing.assert_close(rows, self.cache[text], rtol=0, atol=0)
        addresses = (rows.data_ptr(), ids.data_ptr())
        updated, updated_ids = self.op.prepare(
            (text + 1)[:, None].expand(-1, 3), forbid_realloc=True
        )
        self.assertEqual(addresses, (updated.data_ptr(), updated_ids.data_ptr()))
        torch.testing.assert_close(updated, self.cache[text + 1], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            self.op.prepare(torch.zeros(4, 3, dtype=torch.int32), forbid_realloc=True)

    def test_empty_and_invalid_coordinates(self):
        rows, ids = self.op.prepare(torch.empty(0, 3, dtype=torch.int32))
        self.assertEqual(rows.shape, (0, 64))
        self.assertEqual(ids.numel(), 0)
        for bad in (
            torch.zeros(2, 3),
            torch.zeros(3, 2, dtype=torch.int64),
            torch.tensor([[-1, 0, 0]]),
            torch.tensor([[0, 128, 0]]),
        ):
            with self.assertRaises(ValueError):
                self.op.prepare(bad)

    def test_rotary_view_does_not_change_causal_or_slot_inputs(self):
        from types import SimpleNamespace

        original = SimpleNamespace(
            positions_d=torch.tensor([99, 100]), slot_mapping=torch.tensor([7, 8])
        )
        self.op.prepare(torch.tensor([[3, 4, 5], [3, 4, 6]]))
        view = RotaryParamsView(original, self.op)
        rows, ids = resolve_rotary_inputs(view.positions_d, self.cache)
        self.assertIs(rows, self.op.rows)
        self.assertEqual(ids.tolist(), [0, 1])
        self.assertEqual(original.positions_d.tolist(), [99, 100])
        self.assertIs(view.slot_mapping, original.slot_mapping)
        cache, positions = resolve_rotary_inputs(original.positions_d, self.cache)
        self.assertIs(cache, self.cache)
        self.assertIs(positions, original.positions_d)

    def test_graph_flat_and_cp_local_position_transport(self):
        scalar = torch.tensor([100, 104, 0], dtype=torch.int32)
        local = torch.tensor([[20, 21, 22], [20, 23, 24], [0, 0, 0]], dtype=torch.int32)
        for transported in (local, local.flatten()):
            got = normalize_glm_position_rows(transported, scalar)
            torch.testing.assert_close(got, local, rtol=0, atol=0)
            rows, _ = self.op.prepare(got)
            expected = self.cache[
                local[:, torch.tensor(self.axes * 2)], torch.arange(64)
            ]
            torch.testing.assert_close(rows, expected, rtol=0, atol=0)
        got = normalize_glm_position_rows(scalar, scalar)
        torch.testing.assert_close(got, scalar[:, None].expand(-1, 3), rtol=0, atol=0)
        for invalid in (local[:2], local.flatten()[:8]):
            with self.assertRaises(ValueError):
                normalize_glm_position_rows(invalid, scalar)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA rotary kernels")
    def test_fused_strided_rotation_and_graph_replay(self):
        import flashinfer.rope as rope

        cache = self.cache.cuda()
        context = GlmMropeRows(cache, [8, 12, 12])
        coords = torch.tensor(
            [[2, 11, 37], [9, 31, 47], [18, 22, 28]], device="cuda", dtype=torch.int32
        )
        rows, ids = context.prepare(coords)
        torch.manual_seed(167)
        q_source = torch.randn(3, 4, 96, device="cuda", dtype=torch.bfloat16)
        k_source = torch.randn(3, 1, 96, device="cuda", dtype=torch.bfloat16)
        q, k = q_source.clone(), k_source.clone()

        def rotate():
            rope._apply_rope_pos_ids_cos_sin_cache(
                q=q[..., 32:],
                k=k[..., 32:],
                q_rope=q[..., 32:],
                k_rope=k[..., 32:],
                cos_sin_cache=rows,
                pos_ids=ids,
                interleave=True,
            )

        def reference(source, coordinates):
            axes = torch.tensor(self.axes, device="cuda")
            lanes = torch.arange(32, device="cuda")
            c = cache[coordinates[:, axes], lanes][:, None, :]
            sn = cache[coordinates[:, axes], lanes + 32][:, None, :]
            x = source[..., 32:].float()
            out = torch.empty_like(x)
            out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * sn
            out[..., 1::2] = x[..., 1::2] * c + x[..., 0::2] * sn
            return out.to(source.dtype)

        for _ in range(2):
            q.copy_(q_source)
            k.copy_(k_source)
            rotate()
        torch.cuda.synchronize()
        for got, source in ((q, q_source), (k, k_source)):
            torch.testing.assert_close(got[..., :32], source[..., :32], rtol=0, atol=0)
            torch.testing.assert_close(
                got[..., 32:], reference(source, coords), rtol=0.008, atol=0.016
            )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rotate()
        next_coords = coords + torch.tensor([1, 3, 5], device="cuda")
        old_ptr = rows.data_ptr()
        context.prepare(next_coords, forbid_realloc=True)
        self.assertEqual(old_ptr, context.rows.data_ptr())
        q.copy_(q_source)
        k.copy_(k_source)
        graph.replay()
        torch.cuda.synchronize()
        for got, source in ((q, q_source), (k, k_source)):
            torch.testing.assert_close(
                got[..., 32:], reference(source, next_coords), rtol=0.008, atol=0.016
            )

    def test_half_cache_converts_to_fused_kernel_fp32(self):
        op = GlmMropeRows(self.cache.bfloat16(), [8, 12, 12])
        rows, _ = op.prepare(torch.tensor([[4, 4, 4]]))
        self.assertEqual(rows.dtype, torch.float32)
        torch.testing.assert_close(
            rows[0], self.cache[4].bfloat16().float(), rtol=0, atol=0
        )


if __name__ == "__main__":
    unittest.main()
