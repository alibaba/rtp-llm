import logging
import math
import sys
import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.triton_kernels.causal_conv1d import causal_conv1d_update
from rtp_llm.models_py.triton_kernels.causal_conv1d.causal_conv1d import (
    _causal_conv1d_update_kernel,
)
from rtp_llm.test.utils.diff_util import compare_tensor_diff_with_ratio

logging.basicConfig(
    level="INFO",
    format="[process-%(process)d][%(name)s][%(asctime)s.%(msecs)03d][%(filename)s:%(funcName)s():%(lineno)s][%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)


def causal_conv1d_update_ref(
    x, conv_state, weight, bias=None, activation=None, cache_seqlens=None
):
    """
    x: (batch, dim) or (batch, dim, seqlen)
    conv_state: (batch, dim, state_len), where state_len >= width - 1
    weight: (dim, width)
    bias: (dim,)
    cache_seqlens: (batch,), dtype int32.
        If not None, the conv_state is treated as a circular buffer.
        The conv_state will be updated by copying x to the conv_state starting at the index
        @cache_seqlens % state_len before performing the convolution.

    out: (batch, dim) or (batch, dim, seqlen)
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")
    dtype_in = x.dtype
    unsqueeze = x.dim() == 2
    if unsqueeze:
        x = x.unsqueeze(-1)
    batch, dim, seqlen = x.shape
    width = weight.shape[1]
    state_len = conv_state.shape[-1]
    assert conv_state.shape == (batch, dim, state_len)
    assert weight.shape == (dim, width)
    if cache_seqlens is None:
        x_new = torch.cat([conv_state, x], dim=-1).to(
            weight.dtype
        )  # (batch, dim, state_len + seqlen)
        conv_state.copy_(x_new[:, :, -state_len:])
    else:
        width_idx = torch.arange(
            -(width - 1), 0, dtype=torch.long, device=x.device
        ).unsqueeze(0) + cache_seqlens.unsqueeze(1)
        width_idx = (
            torch.remainder(width_idx, state_len).unsqueeze(1).expand(-1, dim, -1)
        )
        x_new = torch.cat([conv_state.gather(2, width_idx), x], dim=-1).to(weight.dtype)
        copy_idx = torch.arange(seqlen, dtype=torch.long, device=x.device).unsqueeze(
            0
        ) + cache_seqlens.unsqueeze(1)
        copy_idx = torch.remainder(copy_idx, state_len).unsqueeze(1).expand(-1, dim, -1)
        conv_state.scatter_(2, copy_idx, x)
    out = F.conv1d(x_new, weight.unsqueeze(1), bias, padding=0, groups=dim)[
        :, :, -seqlen:
    ]
    if unsqueeze:
        out = out.squeeze(-1)
    return (out if activation is None else F.silu(out)).to(dtype=dtype_in)


class TestCausalConv1dUpdate(unittest.TestCase):
    def test_cuda_graph_padding_row_does_not_touch_cache(self):
        device = "cuda"
        dtype = torch.bfloat16
        valid_batch = 3
        graph_batch = 4
        seqlen = 8
        dim = 256
        width = 4
        seq_size_per_block = 64
        sequence_lengths = [130, 193, 257]

        torch.manual_seed(17)
        block_map = torch.zeros(
            graph_batch, 16, dtype=torch.int32, device=device
        )
        next_block = 1
        for row, sequence_length in enumerate(sequence_lengths):
            block_count = math.ceil(sequence_length / seq_size_per_block) + seqlen
            block_map[row, :block_count] = torch.arange(
                next_block,
                next_block + block_count,
                dtype=torch.int32,
                device=device,
            )
            next_block += block_count

        x = torch.randn(graph_batch, dim, seqlen, dtype=dtype, device=device)
        weight = torch.randn(dim, width, dtype=torch.float32, device=device)
        cache_seed = torch.randn(
            next_block, dim, width - 1, dtype=dtype, device=device
        )
        valid_cache = cache_seed.clone()
        padded_cache = cache_seed.clone()

        valid_out = causal_conv1d_update(
            x[:valid_batch],
            valid_cache,
            weight,
            activation="silu",
            block_map=block_map[:valid_batch],
            sequence_lengths=torch.tensor(
                sequence_lengths, dtype=torch.int32, device=device
            ),
            seq_size_per_block=seq_size_per_block,
        )
        padded_out = causal_conv1d_update(
            x,
            padded_cache,
            weight,
            activation="silu",
            block_map=block_map,
            sequence_lengths=torch.tensor(
                sequence_lengths + [0], dtype=torch.int32, device=device
            ),
            seq_size_per_block=seq_size_per_block,
        )
        torch.cuda.synchronize()

        torch.testing.assert_close(padded_out[:valid_batch], valid_out)
        torch.testing.assert_close(padded_cache, valid_cache)

    def test_causal_conv1d_update(self):
        itype = torch.bfloat16
        device = "cuda"
        dim = 4096
        width = 4
        seq_size_per_block = 128
        rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
        if itype == torch.bfloat16:
            rtol, atol = 1e-2, 5e-2
        # set seed
        torch.random.manual_seed(0)
        for batch in [1, 2, 10, 16, 32]:
            for seqlen in [1, 2, 4]:
                print(f"test_causal_conv1d_update batch {batch}")
                sequence_lengths = torch.randint(
                    10, 1024, (batch,), dtype=torch.int32, device=device
                )
                block_nums = [
                    math.ceil(seq_len / seq_size_per_block) + seqlen - 1
                    for seq_len in sequence_lengths.tolist()
                ]
                max_block_num = max(block_nums)
                total_block_num = sum(block_nums)
                block_map_storage = torch.zeros(
                    [batch, max_block_num + 1], dtype=torch.int32, device=device
                )
                block_map = block_map_storage[:, :max_block_num]
                offset = 0
                for i in range(batch):
                    block_map[i, : block_nums[i]] = torch.arange(
                        offset, offset + block_nums[i], dtype=torch.int32, device=device
                    )
                    offset += block_nums[i]

                x = torch.randn(
                    batch, seqlen, dim, device=device, dtype=itype
                ).transpose(-1, -2)
                x_ref = x.detach().clone()
                state_len = width - 1
                origin_conv_state = torch.randn(
                    total_block_num, state_len, dim, device=device, dtype=itype
                )
                conv_state = origin_conv_state.detach().clone().transpose(-1, -2)
                weight = torch.randn(
                    dim, width, device=device, dtype=torch.float32, requires_grad=True
                )
                bias = None

                activation = "silu"
                cache_seqlens = None
                out = causal_conv1d_update(
                    x,
                    conv_state,
                    weight,
                    bias,
                    activation=activation,
                    cache_seqlens=cache_seqlens,
                    block_map=block_map,
                    sequence_lengths=sequence_lengths,
                    seq_size_per_block=seq_size_per_block,
                    validate_data=True,
                )

                read_block_ids = [
                    block_map[i, (seq_len - 2) // seq_size_per_block].item()
                    for i, seq_len in enumerate(sequence_lengths.tolist())
                ]
                conv_state_ref = (
                    origin_conv_state[read_block_ids].contiguous().transpose(-1, -2)
                )

                out_refs = []
                conv_state_refs = []
                for i in range(seqlen):
                    out_refs.append(
                        causal_conv1d_update_ref(
                            x_ref[:, :, i : i + 1].contiguous(),
                            conv_state_ref,
                            weight,
                            bias,
                            activation=activation,
                            cache_seqlens=cache_seqlens,
                        )
                    )
                    conv_state_refs.append(conv_state_ref.detach().clone())

                cat_out_ref = torch.cat(out_refs, dim=-1)
                compare_tensor_diff_with_ratio(
                    out, cat_out_ref, rel_threshold=rtol, abs_threshold=atol, ratio=0.03
                )
                for seq in range(seqlen):
                    write_block_ids = [
                        block_map[i, (seq_len - 1) // seq_size_per_block + seq].item()
                        for i, seq_len in enumerate(sequence_lengths.tolist())
                    ]
                    compare_conv_state = conv_state[write_block_ids]
                    compare_tensor_diff_with_ratio(
                        compare_conv_state,
                        conv_state_refs[seq],
                        rel_threshold=rtol,
                        abs_threshold=atol,
                        ratio=0,
                    )

    def test_causal_conv1d_update_qwen38_k8_to_k15(self):
        """Verify Qwen3.8-27B channel_last conv1d across K=8..15 verify seqlen=9..16."""
        device = "cuda"
        dim = 10240
        width = 4
        seq_size_per_block = 64
        torch.manual_seed(2028)

        for batch in (1, 2, 3, 4, 6, 8):
            for seqlen in (1, 9, 11, 13, 16):
                x = torch.randn(batch, seqlen, dim, device=device, dtype=torch.bfloat16) * 0.2
                weight = torch.randn(dim, width, device=device, dtype=torch.bfloat16) * 0.2
                sequence_lengths = torch.full(
                    (batch,), 128, dtype=torch.int32, device=device
                )
                slots_per_req = 4 + seqlen
                total_blocks = batch * slots_per_req + 4
                block_map = torch.arange(
                    1, batch * slots_per_req + 1, dtype=torch.int32, device=device
                ).view(batch, slots_per_req)
                conv_state_seed = (
                    torch.randn(
                        total_blocks, width - 1, dim, device=device, dtype=torch.bfloat16
                    )
                    * 0.1
                )
                conv_state = conv_state_seed.clone()
                conv_state_base = conv_state_seed.clone()
                out_base = torch.empty_like(x)
                base_static = seqlen if 1 <= seqlen <= 8 else 0
                base_nw = 2 if (batch > 8 and seqlen > 1) else 4
                _causal_conv1d_update_kernel[(batch, (dim + 127) // 128)](
                    x,
                    weight,
                    None,
                    conv_state_base,
                    None,
                    block_map,
                    block_map.stride(0),
                    sequence_lengths,
                    None,
                    out_base,
                    batch,
                    dim,
                    seqlen,
                    width - 1,
                    x.stride(0),
                    x.stride(2),
                    x.stride(1),
                    weight.stride(0),
                    weight.stride(1),
                    conv_state_base.stride(0),
                    conv_state_base.stride(2),
                    conv_state_base.stride(1),
                    out_base.stride(0),
                    out_base.stride(2),
                    out_base.stride(1),
                    -1,
                    HAS_BIAS=False,
                    KERNEL_WIDTH=width,
                    SILU_ACTIVATION=True,
                    BLOCK_N=128,
                    SEQ_SIZE_PER_BLOCK=seq_size_per_block,
                    IS_DIM_DIVISIBLE=True,
                    STATIC_SEQLEN=base_static,
                    num_warps=base_nw,
                )

                with torch.inference_mode():
                    out = causal_conv1d_update(
                        x,
                        conv_state,
                        weight,
                        bias=None,
                        activation="silu",
                        cache_seqlens=None,
                        block_map=block_map,
                        sequence_lengths=sequence_lengths,
                        seq_size_per_block=seq_size_per_block,
                        channel_last=True,
                        validate_data=True,
                    )
                torch.cuda.synchronize()

                base_o_diff = (out - out_base).abs().max().item()
                base_o_cos = F.cosine_similarity(
                    out.float().reshape(-1), out_base.float().reshape(-1), dim=0
                ).item()
                self.assertLess(base_o_diff, 1e-3)
                self.assertGreater(base_o_cos, 0.99999)

                read_ids = [
                    int(block_map[i, (int(sl) - 2) // seq_size_per_block].item())
                    for i, sl in enumerate(sequence_lengths.tolist())
                ]
                conv_state_ref = (
                    conv_state_seed[read_ids].transpose(-1, -2).contiguous()
                )
                x_ref = x.transpose(-1, -2).contiguous()
                out_refs = []
                state_refs = []
                for step in range(seqlen):
                    out_refs.append(
                        causal_conv1d_update_ref(
                            x_ref[:, :, step : step + 1].contiguous(),
                            conv_state_ref,
                            weight.float(),
                            bias=None,
                            activation="silu",
                            cache_seqlens=None,
                        )
                    )
                    state_refs.append(conv_state_ref.detach().clone())

                out_ref = torch.cat(out_refs, dim=-1).transpose(-1, -2).to(out.dtype)
                o_diff = (out - out_ref).abs().max().item()
                o_cos = F.cosine_similarity(
                    out.float().reshape(-1), out_ref.float().reshape(-1), dim=0
                ).item()
                self.assertLess(
                    o_diff,
                    5e-3,
                    f"out max diff {o_diff} >= 5e-3 at batch={batch} seqlen={seqlen}",
                )
                self.assertGreater(o_cos, 0.99999)

                for step in range(seqlen):
                    write_ids = [
                        int(
                            block_map[
                                i, (int(sl) - 1) // seq_size_per_block + step
                            ].item()
                        )
                        for i, sl in enumerate(sequence_lengths.tolist())
                    ]
                    actual_step = conv_state[write_ids]
                    base_step = conv_state_base[write_ids]
                    self.assertLess((actual_step - base_step).abs().max().item(), 1e-3)
                    ref_step = state_refs[step].transpose(-1, -2).to(conv_state.dtype)
                    s_diff = (actual_step - ref_step).abs().max().item()
                    s_cos = F.cosine_similarity(
                        actual_step.float().reshape(-1),
                        ref_step.float().reshape(-1),
                        dim=0,
                    ).item()
                    self.assertLess(
                        s_diff,
                        5e-3,
                        f"state step={step} max diff {s_diff} at batch={batch} seqlen={seqlen}",
                    )
                    self.assertGreater(s_cos, 0.99999)

        # Also check CUDA Graph capture/replay for B=4, T=11
        x_g = torch.randn(4, 11, dim, device=device, dtype=torch.bfloat16) * 0.2
        w_g = torch.randn(dim, width, device=device, dtype=torch.bfloat16) * 0.2
        sl_g = torch.full((4,), 128, dtype=torch.int32, device=device)
        bmap_g = torch.arange(1, 4 * 15 + 1, dtype=torch.int32, device=device).view(4, 15)
        cs_seed = torch.randn(4 * 15 + 4, width - 1, dim, device=device, dtype=torch.bfloat16) * 0.1
        cs_eager = cs_seed.clone()
        cs_graph = cs_seed.clone()
        with torch.inference_mode():
            out_eager = causal_conv1d_update(
                x_g, cs_eager, w_g, activation="silu",
                block_map=bmap_g, sequence_lengths=sl_g,
                seq_size_per_block=seq_size_per_block, channel_last=True,
            )
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_graph = causal_conv1d_update(
                    x_g, cs_graph, w_g, activation="silu",
                    block_map=bmap_g, sequence_lengths=sl_g,
                    seq_size_per_block=seq_size_per_block, channel_last=True,
                )
            cs_graph.copy_(cs_seed)
            g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_graph, out_eager)
        torch.testing.assert_close(cs_graph, cs_eager)


if __name__ == "__main__":
    unittest.main()
