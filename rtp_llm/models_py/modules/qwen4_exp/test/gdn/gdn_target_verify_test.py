"""SM120 GDN verify layout and immediate state snapshot tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.model_desc.qwen3_next import (
    Qwen3NextGatedDeltaNetDecode,
    Qwen3NextMetadata,
)
from rtp_llm.models_py.triton_kernels.fla.fused_recurrent import (
    try_fused_recurrent_gdn_verify,
)


def _make_decode_gdn(
    layer_idx: int,
    *,
    num_k_heads: int = 8,
    num_v_heads: int = 24,
    head_dim: int = 128,
):
    """Build a minimal Qwen3NextGatedDeltaNetDecode without full model weights."""
    gdn = Qwen3NextGatedDeltaNetDecode.__new__(Qwen3NextGatedDeltaNetDecode)
    torch.nn.Module.__init__(gdn)
    gdn.local_num_k_heads = num_k_heads
    gdn.local_num_v_heads = num_v_heads
    gdn.head_k_dim = head_dim
    gdn.head_v_dim = head_dim
    gdn.alog = torch.randn(num_v_heads, device="cuda", dtype=torch.float32) * 0.2
    gdn.dt_bias = torch.randn(num_v_heads, device="cuda", dtype=torch.float32) * 0.1
    gdn._qwen4_layer_idx = layer_idx
    gdn._get_ssm_states = lambda kv_cache_tensor: kv_cache_tensor
    return gdn


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class GdnTargetVerifyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261202)

    def test_immediate_verify_rejects_unsupported_layouts(self):
        batch, steps, heads, value_heads, dim = 8, 4, 8, 24, 128
        q = torch.empty(batch, steps, heads, dim, device="cuda", dtype=torch.bfloat16)
        v = q.new_empty(batch, steps, value_heads, dim)
        a = q.new_empty(batch * steps, value_heads)
        bias = a.new_empty(value_heads, dtype=torch.float32)
        state = bias.new_empty(3, value_heads, dim, dim)
        table = a.new_empty(batch, steps, dtype=torch.int32)
        lengths = table.new_empty(batch)
        inputs = dict(
            q=q,
            k=q,
            v=v,
            a=a,
            b=a,
            A_log=bias,
            dt_bias=bias,
            initial_state=state,
            block_map=table,
            sequence_lengths=lengths,
            seq_size_per_block=128,
        )
        for name, unsupported in (
            ("k", q[:, :, :4]),
            ("q", q.transpose(0, 1).contiguous().transpose(0, 1)),
            ("v", v[:, :, :12]),
            ("b", a[:, :12]),
            ("A_log", bias[::2]),
            ("dt_bias", bias.cpu()),
            ("initial_state", state.transpose(-1, -2)),
            ("initial_state", state.bfloat16()),
            ("block_map", table[:, ::2]),
            ("sequence_lengths", lengths[::2]),
        ):
            with self.subTest(name=name, shape=unsupported.shape):
                self.assertIsNone(
                    try_fused_recurrent_gdn_verify(**(inputs | {name: unsupported}))
                )

    def test_sm120_immediate_verify_fused_gates_and_all_snapshots(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            self.skipTest("requires SM120 CUDA")
        heads, value_heads, dim, steps = 8, 24, 128, 4
        state_size = value_heads * dim * dim
        for batch, bias_dtype in ((8, torch.float32), (16, torch.bfloat16)):
            with self.subTest(batch=batch, bias_dtype=bias_dtype):
                gdn = _make_decode_gdn(0)
                gdn.dt_bias = gdn.dt_bias.to(bias_dtype)
                qkv = torch.randn(
                    batch * steps,
                    (2 * heads + value_heads) * dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                # b/a are views at different offsets in a wider fused projection.
                projection = qkv.new_empty(batch * steps, 2 * value_heads + 16)
                b, a = projection[:, 16:].chunk(2, dim=1)
                pages = batch * 6 + 1
                backing = torch.randn(pages, state_size + 7680, device="cuda")
                initial = backing.clone()
                reference = backing.clone()
                state = backing[:, :state_size].view(pages, value_heads, dim, dim)
                ref_state = reference[:, :state_size].view_as(state)
                table = torch.arange(1, pages, device="cuda", dtype=torch.int32).view(
                    batch, 6
                )
                seq = torch.full((batch,), 126, device="cuda", dtype=torch.int32)
                inputs = SimpleNamespace(
                    is_cuda_graph=True,
                    prefix_lengths=seq,
                    sequence_lengths_plus_1_device=seq,
                    kv_cache_kernel_block_id_device=table,
                )
                meta = Qwen3NextMetadata(is_cuda_graph=True, is_target_verify=True)
                projection.normal_()
                with patch(
                    "rtp_llm.models_py.model_desc.qwen3_next.fused_gdn_gating",
                    side_effect=AssertionError("unexpected separate gate launch"),
                ):
                    gdn._fla(qkv, b, a, state, 128, inputs, meta)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        actual = gdn._fla(qkv, b, a, state, 128, inputs, meta)

                del gdn._qwen4_layer_idx  # use separate gates for the reference
                for shift in range(4):
                    projection.normal_(0, 4)
                    a[:, :4] = 18 + shift  # softplus threshold
                    lengths = [126 + (i + shift) % 5 for i in range(batch)]
                    lengths[-1] = 0  # padded graph row
                    seq.copy_(torch.tensor(lengths, dtype=torch.int32))
                    table[-2].zero_()  # live row with a missing initial block
                    backing.copy_(initial)
                    reference.copy_(initial)
                    expected = gdn._fla(qkv, b, a, ref_state, 128, inputs, meta)
                    graph.replay()
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(torch.equal(backing, reference))
                graph.reset()


if __name__ == "__main__":
    unittest.main()
