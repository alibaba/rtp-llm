import logging
import math
import random
import unittest
from typing import List

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.triton_kernels.common.offset import linear_offset_64
from rtp_llm.models_py.triton_kernels.fla import (
    load_initial_state_from_block_map,
    store_ssm_state_to_block_map,
)

logging.basicConfig(
    level="INFO",
    format="[process-%(process)d][%(name)s][%(asctime)s.%(msecs)03d][%(filename)s:%(funcName)s():%(lineno)s][%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

SSM_STATE_DTYPES = [torch.bfloat16, torch.float32]
INTERMEDIATE_DTYPE = torch.float32


@triton.jit
def _linear_offset_test_kernel(output, index, stride):
    tl.store(output, linear_offset_64(index, stride))


@triton.jit
def _constexpr_linear_offset_test_kernel(output, stride):
    tl.store(output, linear_offset_64(8192, stride))


class BlockTest(unittest.TestCase):
    def test_chunk_boundaries_interleaved_and_decode(self):
        for block in (32, 64, 96, 128):
            with self.subTest(block=block):
                self._check_chunk_boundaries_interleaved_and_decode(block)

    def _check_chunk_boundaries_interleaved_and_decode(self, block):
        from rtp_llm.models_py.triton_kernels.causal_conv1d.causal_conv1d import (
            causal_conv1d_fn,
            causal_conv1d_update,
        )
        from rtp_llm.models_py.triton_kernels.fla import (
            fused_recurrent_gated_delta_rule,
        )
        from rtp_llm.models_py.triton_kernels.fla.chunk import chunk_gated_delta_rule
        from rtp_llm.models_py.triton_kernels.fla.utils import assert_close

        torch.manual_seed(42)
        heads, dim = 2, 64
        channels = 3 * heads * dim
        lengths = [2 * block + 2, 3 * block + 2]
        raw = [
            torch.randn(n + 4, channels, device="cuda", dtype=torch.bfloat16)
            for n in lengths
        ]
        gates = [
            torch.nn.functional.logsigmoid(torch.rand(n + 4, heads, device="cuda"))
            for n in lengths
        ]
        betas = [
            torch.rand(n + 4, heads, device="cuda", dtype=torch.bfloat16).sigmoid()
            for n in lengths
        ]
        weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
        # Disjoint physical slots and a non-contiguous table exercise batch reordering.
        table = torch.tensor(
            [[3, 1, 5, -1, -1], [7, 2, 6, 4, -1]], device="cuda", dtype=torch.int32
        )[:, :4]
        conv = torch.full(
            (9, 3, channels), 17, device="cuda", dtype=torch.bfloat16
        ).transpose(1, 2)
        ssm = torch.full((9, heads, dim, dim), 17, device="cuda", dtype=torch.float32)
        positions = [0, 0]

        def ints(values):
            return torch.tensor(values, device="cuda", dtype=torch.int32)

        def qkv(mixed, batch=1):
            return tuple(
                x.reshape(batch, -1, heads, dim).contiguous()
                for x in mixed.chunk(3, dim=-1)
            )

        def gather_chunks(values, rows, grants):
            return torch.cat(
                [
                    values[r][positions[r] : positions[r] + n]
                    for r, n in zip(rows, grants)
                ]
            )

        def assert_untouched(state, before, touched):
            untouched = [i for i in range(state.shape[0]) if i not in touched]
            torch.testing.assert_close(
                state[untouched], before[untouched], rtol=0, atol=0
            )

        def reference(request, end):
            ref_conv = torch.full_like(conv, 17)
            mixed = causal_conv1d_fn(
                raw[request][:end].T,
                weight,
                None,
                ref_conv,
                ints([0, end]),
                table[request : request + 1],
                ints([0]),
                block,
            ).T
            q, k, v = qkv(mixed)
            out, _, state = chunk_gated_delta_rule(
                q,
                k,
                v,
                gates[request][:end].unsqueeze(0),
                betas[request][:end].unsqueeze(0),
                output_final_state=True,
                cu_seqlens=ints([0, end]),
                use_qk_l2norm_in_kernel=True,
            )
            return out, state[0], ref_conv[int(table[request, (end - 1) // block])]

        def decode(rows, maps, conv_state, ssm_state):
            seq = ints([positions[r] + 1 for r in rows])
            mixed = causal_conv1d_update(
                torch.stack([raw[r][positions[r]] for r in rows]),
                conv_state,
                weight,
                activation="silu",
                block_map=maps,
                seq_size_per_block=block,
                sequence_lengths=seq,
            )
            q, k, v = qkv(mixed, batch=len(rows))
            out, _ = fused_recurrent_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=torch.stack([gates[r][positions[r]] for r in rows]).unsqueeze(1),
                beta=torch.stack([betas[r][positions[r]] for r in rows]).unsqueeze(1),
                initial_state=ssm_state,
                inplace_final_state=True,
                block_map=maps,
                sequence_lengths=seq,
                seq_size_per_block=block,
                use_qk_l2norm_in_kernel=True,
            )
            return out

        # Dynamic grants, reversed rows, a two-token tail, then four decode steps.
        # Non-64-aligned blocks use final states to continue each request; their
        # missing intermediate SSM states must not be treated as reusable prefixes.
        last_reference = {}
        for rows, grants in (
            ([0, 1], [block, 2 * block]),
            ([1, 0], [block, block]),
            ([0, 1], [2, 2]),
        ):
            before_conv, before_ssm = conv.clone(), ssm.clone()
            prefixes = ints([positions[r] for r in rows])
            maps = table[rows]
            cu = ints([0, grants[0], sum(grants)])
            mixed = gather_chunks(raw, rows, grants)
            mixed = causal_conv1d_fn(
                mixed.T, weight, None, conv, cu, maps, prefixes, block
            ).T
            initial = torch.empty(
                len(rows), heads, dim, dim, device="cuda", dtype=torch.float32
            )
            load_initial_state_from_block_map(prefixes, maps, ssm, initial, block)
            q, k, v = qkv(mixed)
            out, h, final = chunk_gated_delta_rule(
                q,
                k,
                v,
                gather_chunks(gates, rows, grants).unsqueeze(0),
                gather_chunks(betas, rows, grants).unsqueeze(0),
                initial_state=initial,
                output_final_state=True,
                cu_seqlens=cu,
                use_qk_l2norm_in_kernel=True,
            )
            store_ssm_state_to_block_map(h, final, prefixes, cu, maps, ssm, block, 64)
            touched_conv, touched_ssm = set(), set()
            offset = 0
            for r, n in zip(rows, grants):
                start, end = positions[r], positions[r] + n
                ref_out, ref_ssm, ref_conv = reference(r, end)
                last_reference[r] = (ref_ssm, ref_conv)
                assert_close(
                    "chunk output",
                    ref_out[:, start:end],
                    out[:, offset : offset + n],
                    0.005,
                )
                for boundary in list(range(start + block, end, block)) + [end]:
                    if boundary != end:
                        _, ref_ssm, ref_conv = reference(r, boundary)
                    else:
                        ref_ssm, ref_conv = last_reference[r]
                    slot = int(table[r, (boundary - 1) // block])
                    touched_conv.add(slot)
                    torch.testing.assert_close(conv[slot], ref_conv, rtol=0, atol=0)
                    if boundary == end or (boundary - start) % 64 == 0:
                        touched_ssm.add(slot)
                        assert_close("boundary SSM", ref_ssm, ssm[slot], 0.005)
                positions[r] = end
                offset += n
            assert_untouched(conv, before_conv, touched_conv)
            assert_untouched(ssm, before_ssm, touched_ssm)

        # Compare full-prefill -> recurrent decode against chunked-prefill ->
        # recurrent decode, using the same backend on both sides. A full-prefill
        # rerun over each extra token changes the native BF16 algorithm instead.
        baseline_conv = torch.full_like(conv, 17)
        baseline_ssm = torch.full_like(ssm, 17)
        for r, length in enumerate(lengths):
            state, conv_state = last_reference[r]
            slot = int(table[r, (length - 1) // block])
            baseline_ssm[slot] = state
            baseline_conv[slot] = conv_state

        for step in range(4):
            rows = [1, 0] if step % 2 == 0 else [0, 1]
            before_conv, before_ssm = conv.clone(), ssm.clone()
            out = decode(rows, table[rows], conv, ssm)
            # The reference keeps a stable row order while the chunked request
            # batch reverses it on alternate decode steps.
            ref_output = decode([0, 1], table, baseline_conv, baseline_ssm)
            touched = set()
            for row, r in enumerate(rows):
                positions[r] += 1
                slot = int(table[r, (positions[r] - 1) // block])
                ref_out = ref_output[r : r + 1]
                ref_ssm, ref_conv = baseline_ssm[slot], baseline_conv[slot]
                touched.add(slot)
                assert_close(
                    "decode output", ref_out[:, -1:], out[row : row + 1], 0.005
                )
                assert_close("decode SSM", ref_ssm, ssm[slot], 0.005)
                torch.testing.assert_close(conv[slot], ref_conv, rtol=0, atol=0)
            assert_untouched(conv, before_conv, touched)
            assert_untouched(ssm, before_ssm, touched)

    def test_large_chunk_state_offset_uses_int64(self):
        output = torch.empty(1, dtype=torch.int64, device="cuda")
        cases = [
            (8192, 16 * 128 * 128),
            (4096, 32 * 128 * 128),
        ]
        for chunk_index, ssm_per_chunk in cases:
            with self.subTest(chunk_index=chunk_index, ssm_per_chunk=ssm_per_chunk):
                _linear_offset_test_kernel[(1,)](output, chunk_index, ssm_per_chunk)
                self.assertEqual(output.item(), chunk_index * ssm_per_chunk)
                self.assertEqual(output.item(), 1 << 31)

        _constexpr_linear_offset_test_kernel[(1,)](output, 16 * 128 * 128)
        self.assertEqual(output.item(), 1 << 31)

    def test_load_initial_state_from_block_map(self):
        device = torch.device("cuda")
        head_nums = [1, 4, 8, 16]
        k_sizes = [128, 256]
        v_size = 128
        batch_size = [1, 4, 16]
        seq_size_per_block = 16

        def test_one_case(
            k_size: int,
            head_num: int,
            bs: int,
            ssm_state_dtype: torch.dtype,
            use_narrow_block_map: bool = False,
        ):
            logging.info(
                f"test_load_initial_state_from_block_map: k_size={k_size} head_num={head_num} bs={bs} "
                f"ssm_state_dtype={ssm_state_dtype} initial_dtype={INTERMEDIATE_DTYPE}"
            )
            if bs > 1:
                prefix_length = [random.randint(10, 1024) for _ in range(bs - 1)] + [0]
            else:
                prefix_length = [random.randint(10, 1024)]
            block_num = [
                math.ceil(prefix_length[i] / seq_size_per_block) for i in range(bs)
            ]
            total_block_num = sum(block_num)

            ssm_element_size = torch.tensor([], dtype=ssm_state_dtype).element_size()
            ssm_elements_per_block = head_num * v_size * k_size
            padding_bytes = 1024
            padding_elements = padding_bytes // ssm_element_size
            total_elements_per_block = ssm_elements_per_block + padding_elements

            ssm_states_with_padding = torch.randn(
                total_block_num,
                total_elements_per_block,
                dtype=ssm_state_dtype,
                device=device,
            )
            ssm_states = ssm_states_with_padding[:, :ssm_elements_per_block].view(
                total_block_num, head_num, v_size, k_size
            )
            initial_states = torch.empty(
                bs, head_num, v_size, k_size, device=device, dtype=INTERMEDIATE_DTYPE
            )

            max_block_num = max(block_num)
            storage_width = max_block_num + int(use_narrow_block_map)
            block_map = torch.ones([bs, storage_width], dtype=torch.int32)
            offset = 0
            for i in range(bs):
                block_map[i, : block_num[i]] = torch.arange(
                    offset, offset + block_num[i], dtype=torch.int32
                )
                offset += block_num[i]
            block_map = block_map.to(device)
            if use_narrow_block_map:
                block_map = block_map[:, :max_block_num]
            prefix_length_t = torch.tensor(
                prefix_length, device=device, dtype=torch.int32
            )
            load_initial_state_from_block_map(
                prefix_length_t,
                block_map,
                ssm_states,
                initial_states,
                seq_size_per_block,
            )

            for i in range(bs):
                if prefix_length[i] > 0:
                    expect_value = ssm_states[
                        block_map[i][(prefix_length[i] - 1) // seq_size_per_block]
                    ].to(INTERMEDIATE_DTYPE)
                    torch.testing.assert_close(initial_states[i], expect_value)
                else:
                    torch.testing.assert_close(
                        initial_states[i], torch.zeros_like(initial_states[i])
                    )

        for ssm_state_dtype in SSM_STATE_DTYPES:
            for k_size in k_sizes:
                for head_num in head_nums:
                    for bs in batch_size:
                        test_one_case(k_size, head_num, bs, ssm_state_dtype)
        test_one_case(128, 4, 4, torch.float32, use_narrow_block_map=True)

    def test_store_ssm_state_to_block_map(self):
        device = torch.device("cuda")
        head_nums = [4, 8]
        k_sizes = [128]
        v_size = 128
        batch_size = [1, 4, 16]
        seq_size_per_block = 128
        chunk_size = 64

        def _test_one_case(
            k_size: int,
            head_num: int,
            bs: int,
            prefix_lengths: List[int],
            input_lengths: List[int],
            ssm_state_dtype: torch.dtype,
            use_narrow_block_map: bool = False,
        ):
            logging.info(
                f"test_store_ssm_state_to_block_map: k_size={k_size} head_num={head_num} bs={bs} "
                f"ssm_state_dtype={ssm_state_dtype} intermediate_dtype={INTERMEDIATE_DTYPE}"
            )
            block_num = [
                math.ceil((input_lengths[i] + prefix_lengths[i]) / seq_size_per_block)
                for i in range(bs)
            ]
            chunk_lengths = [
                math.ceil(input_lengths[i] / chunk_size) for i in range(bs)
            ]
            total_block_num = sum(block_num)
            total_chunk_size = sum(chunk_lengths)
            map_width = max(block_num)
            storage_width = map_width + int(use_narrow_block_map)
            block_map = torch.ones([bs, storage_width], dtype=torch.int32)
            offset = 0
            for i in range(bs):
                block_map[i, : block_num[i]] = torch.arange(
                    offset, offset + block_num[i], dtype=torch.int32
                )
                offset += block_num[i]

            ssm_element_size = torch.tensor([], dtype=ssm_state_dtype).element_size()
            ssm_elements_per_block = head_num * v_size * k_size
            padding_bytes = 1024
            padding_elements = padding_bytes // ssm_element_size
            total_elements_per_block = ssm_elements_per_block + padding_elements

            ssm_states_with_padding = torch.ones(
                total_block_num,
                total_elements_per_block,
                dtype=ssm_state_dtype,
                device=device,
            )
            ssm_states = ssm_states_with_padding[:, :ssm_elements_per_block].view(
                total_block_num, head_num, v_size, k_size
            )

            final_states = torch.randn(
                bs, head_num, v_size, k_size, device=device, dtype=INTERMEDIATE_DTYPE
            )
            h = torch.randn(
                total_chunk_size,
                head_num,
                v_size,
                k_size,
                device=device,
                dtype=INTERMEDIATE_DTYPE,
            )

            prefix_lengths_t = torch.tensor(
                prefix_lengths, device=device, dtype=torch.int32
            )
            cu_seq_len = [0]
            for length in input_lengths:
                cu_seq_len.append(cu_seq_len[-1] + length)
            cu_seq_len = torch.tensor(cu_seq_len, device=device, dtype=torch.int32)
            block_map_gpu = block_map.to(device)
            if use_narrow_block_map:
                block_map_gpu = block_map_gpu[:, :map_width]
            store_ssm_state_to_block_map(
                h,
                final_states,
                prefix_lengths_t,
                cu_seq_len,
                block_map_gpu,
                ssm_states,
                seq_size_per_block,
                chunk_size,
            )

            chunk_offset = 0
            for i in range(bs):
                prefix_offset = prefix_lengths[i] // seq_size_per_block
                for block_idx in range(block_num[i] - 1):
                    block_idx -= prefix_offset
                    if block_idx < 0:
                        continue
                    chunk_idx = (
                        chunk_offset
                        + (block_idx + 1) * seq_size_per_block // chunk_size
                    )
                    torch.testing.assert_close(
                        ssm_states[block_map[i][block_idx + prefix_offset]],
                        h[chunk_idx].to(ssm_state_dtype),
                    )
                torch.testing.assert_close(
                    ssm_states[block_map[i][block_num[i] - 1]],
                    final_states[i].to(ssm_state_dtype),
                )
                chunk_offset += chunk_lengths[i]

        for ssm_state_dtype in SSM_STATE_DTYPES:
            for k_size in k_sizes:
                for head_num in head_nums:
                    for bs in batch_size:
                        if bs > 1:
                            prefix_lengths = [
                                random.randint(1, 10) * seq_size_per_block
                                for _ in range(bs - 1)
                            ] + [0]
                        else:
                            prefix_lengths = [
                                random.randint(1, 10) * seq_size_per_block
                            ]
                        input_lengths = [random.randint(10, 1024) for _ in range(bs)]
                        _test_one_case(
                            k_size,
                            head_num,
                            bs,
                            prefix_lengths,
                            input_lengths,
                            ssm_state_dtype,
                        )
                        input_lengths = [
                            random.randint(1, 10) * seq_size_per_block
                            for _ in range(bs)
                        ]
                        _test_one_case(
                            k_size,
                            head_num,
                            bs,
                            prefix_lengths,
                            input_lengths,
                            ssm_state_dtype,
                        )
        _test_one_case(
            128,
            4,
            4,
            [128, 256, 384, 0],
            [64, 128, 192, 256],
            torch.float32,
            use_narrow_block_map=True,
        )

    def test_fused_gdn_gating_large_batch_stride_no_int32_overflow(self):
        # 262144 rows * 8240 elements/row exceeds 2^31: a/b element offsets must
        # be computed in int64 (linear_offset_64), otherwise the row offset
        # wraps negative and loads land far below the tensor (unmapped -> Xid).
        # Row 260616 is the last whose row offset still fits int32
        # (260616 * 8240 = 2147475840 <= 2^31 - 1), 260617 is the first to
        # overflow, and 262143 is the final row of the batch.
        from rtp_llm.models_py.triton_kernels.fla.gdn_gating import fused_gdn_gating

        batch = 262144
        qkvz_size = 8192
        num_heads = 24
        stride_ab = 8240  # qkvz_size + 2 * num_heads

        fused = torch.zeros((batch, stride_ab), dtype=torch.bfloat16, device="cuda")
        rows = torch.tensor(
            [0, 1, 260615, 260616, 260617, 262143], device="cuda", dtype=torch.long
        )
        # Distinct non-zero values per sampled row and head so a wrapped
        # (wrong-row) read cannot accidentally match the reference.
        fused[rows, qkvz_size:] = torch.linspace(
            -1.5,
            1.5,
            rows.numel() * 2 * num_heads,
            device="cuda",
            dtype=torch.bfloat16,
        ).reshape(rows.numel(), 2 * num_heads)

        b, a = torch.split(fused[:, qkvz_size:], [num_heads, num_heads], dim=1)
        self.assertEqual(a.stride(0), stride_ab)
        self.assertEqual(b.stride(0), stride_ab)

        A_log = torch.linspace(
            -0.5, 0.5, num_heads, device="cuda", dtype=torch.float32
        )
        dt_bias = torch.linspace(
            -1.0, 1.0, num_heads, device="cuda", dtype=torch.float32
        )

        g, beta_output = fused_gdn_gating(A_log, a, b, dt_bias)

        # Verify only the deterministic boundary rows; the other ~4.3GiB of
        # fused stays zero and is never compared row by row.
        a_rows = fused[rows, qkvz_size + num_heads :]
        b_rows = fused[rows, qkvz_size : qkvz_size + num_heads]
        expected_g = -A_log.float().exp() * torch.nn.functional.softplus(
            a_rows.float() + dt_bias.float(), beta=1.0, threshold=20.0
        )
        expected_beta = torch.sigmoid(b_rows.float()).to(beta_output.dtype)

        torch.testing.assert_close(g[0, rows], expected_g, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            beta_output[0, rows], expected_beta, rtol=1e-2, atol=1e-2
        )

        del fused, a, b, g, beta_output
        torch.cuda.empty_cache()

    def test_prepare_sm120_prefill_large_stride_no_int32_overflow(self):
        # 262140 rows * 8256 elements/row exceeds 2^31: mixed_qkv element
        # offsets must be computed in int64, otherwise the row offset wraps
        # negative and loads land far below the tensor (unmapped -> Xid).
        # Row 260111 is the last whose row offset still fits int32
        # (260111 * 8256 = 2147476416 <= 2^31 - 1), 260112 is the first to
        # overflow, and 262139 is the final row of the batch. 262140 is also
        # the largest batch the kernel can launch: _prepare's grid is
        # (key_heads, cdiv(rows, 4)) with BT=4, and cdiv(262140, 4) = 65535
        # is the CUDA gridDim.y limit, so any larger row count fails at
        # launch ("invalid argument") before offset math ever runs.
        from rtp_llm.models_py.triton_kernels.fla.gdn_prefill_prepare import (
            prepare_sm120_prefill,
        )

        rows = 262140
        key_heads = 8
        value_heads = 16
        qkv_cols = (2 * key_heads + value_heads) * 128
        xstride = 8256

        backing = torch.zeros((rows, xstride), dtype=torch.bfloat16, device="cuda")
        # Padded row view: only the first qkv_cols columns are read, but
        # stride(0) stays xstride so element offsets are rows * 8256.
        mixed_qkv = backing[:, :qkv_cols]
        self.assertEqual(mixed_qkv.stride(0), xstride)

        a = torch.zeros((rows, value_heads), dtype=torch.bfloat16, device="cuda")
        b = torch.zeros_like(a)
        alog = torch.linspace(
            -0.5, 0.5, value_heads, device="cuda", dtype=torch.float32
        )
        bias = torch.linspace(
            -1.0, 1.0, value_heads, device="cuda", dtype=torch.float32
        )

        sample_rows = torch.tensor(
            [0, 1, 260111, 260112, 262139], device="cuda", dtype=torch.long
        )
        # Distinct non-zero values per sampled row and column so a wrapped
        # (wrong-row) read cannot accidentally match the reference.
        mixed_qkv[sample_rows] = torch.linspace(
            -1.5,
            1.5,
            sample_rows.numel() * qkv_cols,
            device="cuda",
            dtype=torch.bfloat16,
        ).reshape(sample_rows.numel(), qkv_cols)
        a[sample_rows] = torch.linspace(
            -0.5,
            0.5,
            sample_rows.numel() * value_heads,
            device="cuda",
            dtype=torch.bfloat16,
        ).reshape(sample_rows.numel(), value_heads)
        b[sample_rows] = torch.linspace(
            -1.0,
            1.0,
            sample_rows.numel() * value_heads,
            device="cuda",
            dtype=torch.bfloat16,
        ).reshape(sample_rows.numel(), value_heads)

        q, k, v, alpha, beta = prepare_sm120_prefill(
            mixed_qkv, a, b, alog, bias, key_heads, value_heads
        )

        # Verify only the deterministic boundary rows; the other ~4.3GiB of
        # backing stays zero and is never compared row by row. The reference
        # mirrors the kernel contract: q/k normalized by rsqrt(sum(x^2) +
        # 1e-6), v copied bit-exactly, alpha = exp(-exp(alog) * softplus(a +
        # bias, beta=1.0, threshold=20.0)), beta = sigmoid(b) rounded through
        # b's dtype then widened back to fp32.
        sampled = mixed_qkv[sample_rows]
        q_end = key_heads * 128
        k_end = 2 * key_heads * 128
        q_ref = sampled[:, :q_end].float().reshape(-1, key_heads, 128)
        k_ref = sampled[:, q_end:k_end].float().reshape(-1, key_heads, 128)
        v_ref = sampled[:, k_end:].reshape(-1, value_heads, 128)
        q_ref = q_ref * torch.rsqrt((q_ref * q_ref).sum(-1, keepdim=True) + 1e-6)
        k_ref = k_ref * torch.rsqrt((k_ref * k_ref).sum(-1, keepdim=True) + 1e-6)
        expected_g = -torch.exp(alog) * torch.nn.functional.softplus(
            a[sample_rows].float() + bias, beta=1.0, threshold=20.0
        )
        expected_alpha = torch.exp(expected_g)
        expected_beta = torch.sigmoid(b[sample_rows].float()).to(b.dtype).float()

        torch.testing.assert_close(q[sample_rows].float(), q_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(k[sample_rows].float(), k_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(v[sample_rows], v_ref, rtol=0, atol=0)
        torch.testing.assert_close(
            alpha[sample_rows], expected_alpha, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            beta[sample_rows], expected_beta, rtol=1e-2, atol=1e-2
        )

        del backing, mixed_qkv, a, b, q, k, v, alpha, beta
        torch.cuda.empty_cache()

    def test_bfloat16_chunk_state_bitwise_matches_fp32_for_bf16_ssm_cache(self):
        from rtp_llm.models_py.triton_kernels.fla.chunk import chunk_gated_delta_rule

        torch.manual_seed(17)
        B, Hg, H, K, V = 1, 2, 4, 128, 128
        seq_size_per_block = 128
        cu_seqlens = torch.tensor([0, 192, 512], device="cuda", dtype=torch.int32)
        T = int(cu_seqlens[-1])
        N = cu_seqlens.numel() - 1

        q = torch.randn((B, T, Hg, K), device="cuda", dtype=torch.bfloat16)
        k = torch.randn((B, T, Hg, K), device="cuda", dtype=torch.bfloat16)
        v = torch.randn((B, T, H, V), device="cuda", dtype=torch.bfloat16)
        g = torch.nn.functional.logsigmoid(
            torch.rand((B, T, H), device="cuda", dtype=torch.float32)
        )
        beta = torch.rand((B, T, H), device="cuda", dtype=torch.bfloat16).sigmoid()
        h0 = torch.randn((N, H, V, K), device="cuda", dtype=torch.bfloat16)
        prefix_lengths = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
        block_map = torch.tensor(
            [[1, 2, 0, 0], [3, 4, 5, 0]], device="cuda", dtype=torch.int32
        )

        ssm_fp32 = torch.zeros((8, H, V, K), device="cuda", dtype=torch.bfloat16)
        ssm_bf16 = torch.zeros_like(ssm_fp32)

        with torch.inference_mode():
            out32, h32, ht32 = chunk_gated_delta_rule(
                q,
                k,
                v,
                g,
                beta,
                initial_state=h0,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=True,
                state_dtype=torch.float32,
            )
            store_ssm_state_to_block_map(
                h32,
                ht32,
                prefix_lengths,
                cu_seqlens,
                block_map,
                ssm_fp32,
                seq_size_per_block,
                chunk_size=64,
            )
            out16, h16, ht16 = chunk_gated_delta_rule(
                q,
                k,
                v,
                g,
                beta,
                initial_state=h0,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=True,
                state_dtype=torch.bfloat16,
            )
            store_ssm_state_to_block_map(
                h16,
                ht16,
                prefix_lengths,
                cu_seqlens,
                block_map,
                ssm_bf16,
                seq_size_per_block,
                chunk_size=64,
            )

        self.assertEqual(h16.dtype, torch.bfloat16)
        self.assertEqual(ht16.dtype, torch.float32)
        self.assertTrue(torch.equal(out32, out16))
        self.assertTrue(torch.equal(ht32, ht16))
        self.assertTrue(torch.equal(ssm_fp32, ssm_bf16))

    def _run_cuda_cache_store_parity(
        self,
        *,
        Hg: int,
        H: int,
        K: int,
        V: int,
        seq_lens: List[int],
        prefix_lengths: List[int],
        seq_size_per_block: int,
        ssm_state_dtype: torch.dtype,
        use_qk_l2norm_in_kernel: bool,
        with_initial_state: bool = False,
        output_final_state: bool = True,
        sparse_skip_intermediate: bool = False,
        narrow_block_map: bool = False,
        pad_ssm_stride: bool = False,
    ):
        import torch.nn.functional as F

        from rtp_llm.models_py.triton_kernels.fla.chunk import (
            chunk_gated_delta_rule,
            chunk_gated_delta_rule_cuda_with_cache_store,
        )
        from rtp_llm.models_py.triton_kernels.fla.utils import assert_close

        device = torch.device("cuda")
        N = len(seq_lens)
        T = sum(seq_lens)
        cu_seqlens = torch.tensor(
            [0] + list(torch.tensor(seq_lens).cumsum(0).tolist()),
            device=device,
            dtype=torch.int32,
        )
        prefix_t = torch.tensor(prefix_lengths, device=device, dtype=torch.int32)

        q = torch.randn((1, T, Hg, K), device=device, dtype=torch.bfloat16)
        k = torch.randn((1, T, Hg, K), device=device, dtype=torch.bfloat16)
        if not use_qk_l2norm_in_kernel:
            q = F.normalize(q.float(), p=2, dim=-1).to(torch.bfloat16)
            k = F.normalize(k.float(), p=2, dim=-1).to(torch.bfloat16)
        v = torch.randn((1, T, H, V), device=device, dtype=torch.bfloat16)
        g = F.logsigmoid(torch.rand((1, T, H), device=device, dtype=torch.float32))
        beta = torch.rand((1, T, H), device=device, dtype=torch.bfloat16).sigmoid()
        initial_state = (
            torch.randn((N, H, V, K), device=device, dtype=ssm_state_dtype) * 0.1
            if with_initial_state
            else None
        )

        blocks_per_seq = [
            math.ceil((prefix_lengths[i] + seq_lens[i]) / seq_size_per_block)
            for i in range(N)
        ]
        max_blocks = max(blocks_per_seq)
        map_storage_width = max_blocks + (2 if narrow_block_map else 0)
        # Reserve block 0 as sentinel unassigned; valid block ids start at 1.
        block_map_full = torch.zeros((N, map_storage_width), device=device, dtype=torch.int32)
        next_block_id = 1
        populated_blocks = []
        for i in range(N):
            prefix_blocks = prefix_lengths[i] // seq_size_per_block
            for b_pos in range(blocks_per_seq[i]):
                if sparse_skip_intermediate and b_pos < blocks_per_seq[i] - 1:
                    # Mix 0 and -1 unallocated intermediate slots like LinearCacheManager.
                    block_map_full[i, b_pos] = 0 if (b_pos % 2 == 0) else -1
                else:
                    block_map_full[i, b_pos] = next_block_id
                    if b_pos >= prefix_blocks:
                        populated_blocks.append(next_block_id)
                    next_block_id += 1
        block_map = block_map_full[:, :max_blocks] if narrow_block_map else block_map_full

        total_blocks = next_block_id + 1
        ssm_elems = H * V * K
        pad_elems = 512 if pad_ssm_stride else 0
        sentinel = -999.0
        ssm_ref_backing = torch.full(
            (total_blocks, ssm_elems + pad_elems),
            sentinel,
            device=device,
            dtype=ssm_state_dtype,
        )
        ssm_fused_backing = ssm_ref_backing.clone()
        ssm_ref = ssm_ref_backing[:, :ssm_elems].view(total_blocks, H, V, K)
        ssm_fused = ssm_fused_backing[:, :ssm_elems].view(total_blocks, H, V, K)

        with torch.inference_mode():
            ref_o, ref_h, ref_ht = chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                state_dtype=torch.float32,
            )
            store_ssm_state_to_block_map(
                h=ref_h,
                final_states=ref_ht,
                prefix_lengths=prefix_t,
                cu_seqlens=cu_seqlens,
                block_map=block_map,
                ssm_states=ssm_ref,
                seq_size_per_block=seq_size_per_block,
                chunk_size=64,
            )

            tri_o, tri_ht = chunk_gated_delta_rule_cuda_with_cache_store(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                prefix_lengths=prefix_t,
                block_map=block_map,
                ssm_states=ssm_fused,
                seq_size_per_block=seq_size_per_block,
                initial_state=initial_state,
                output_final_state=output_final_state,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )

        self.assertEqual(tri_o.shape, ref_o.shape)
        self.assertEqual(tri_o.dtype, ref_o.dtype)
        self.assertTrue(torch.isfinite(tri_o).all())
        assert_close("attn_out", ref_o, tri_o, 0.005)
        if not use_qk_l2norm_in_kernel:
            torch.testing.assert_close(tri_o, ref_o, rtol=1e-2, atol=1e-2)

        if output_final_state:
            self.assertIsNotNone(tri_ht)
            self.assertEqual(tri_ht.dtype, torch.float32)
            assert_close("final_state", ref_ht, tri_ht, 0.005)
            if K > 64:
                for label, sl in (("k_lo", slice(None, 64)), ("k_hi", slice(64, None))):
                    ref_slice = ref_ht[..., sl]
                    tri_slice = tri_ht[..., sl]
                    assert_close(f"final_state[{label}]", ref_slice, tri_slice, 0.005)
                    if ref_slice.float().norm().item() > 0:
                        self.assertGreater(tri_slice.float().norm().item(), 0.0)
            if not use_qk_l2norm_in_kernel:
                torch.testing.assert_close(tri_ht, ref_ht, rtol=1e-4, atol=1e-4)
        else:
            self.assertIsNone(tri_ht)

        # Verify exact block write set parity and populated block values.
        expected_written_mask = torch.any(ssm_ref != sentinel, dim=(1, 2, 3))
        actual_written_mask = torch.any(ssm_fused != sentinel, dim=(1, 2, 3))
        self.assertTrue(
            torch.equal(expected_written_mask, actual_written_mask),
            f"Written block set mismatch: ref={expected_written_mask.tolist()} "
            f"vs fused={actual_written_mask.tolist()}",
        )
        # Block 0 and any trailing padding must remain untouched.
        torch.testing.assert_close(ssm_fused[0], ssm_ref[0], rtol=0, atol=0)
        if pad_ssm_stride:
            torch.testing.assert_close(
                ssm_fused_backing[:, ssm_elems:],
                ssm_ref_backing[:, ssm_elems:],
                rtol=0,
                atol=0,
            )

        written_indices = torch.nonzero(expected_written_mask, as_tuple=False).flatten()
        for bi in written_indices.tolist():
            assert_close(f"ssm_states[{bi}]", ssm_ref[bi], ssm_fused[bi], 0.005)
            if K > 64:
                for label, sl in (("k_lo", slice(None, 64)), ("k_hi", slice(64, None))):
                    ref_slice = ssm_ref[bi, ..., sl]
                    fused_slice = ssm_fused[bi, ..., sl]
                    assert_close(
                        f"ssm_states[{bi}][{label}]", ref_slice, fused_slice, 0.005
                    )
                    if ref_slice.float().norm().item() > 0:
                        self.assertGreater(fused_slice.float().norm().item(), 0.0)
            if not use_qk_l2norm_in_kernel and ssm_state_dtype == torch.float32:
                torch.testing.assert_close(
                    ssm_fused[bi], ssm_ref[bi], rtol=1e-4, atol=1e-4
                )

    @unittest.skipIf(torch.version.hip is not None, "CUDA-only fused cache-store path")
    def test_cuda_cache_store_qwen35_shapes_and_lengths(self):
        torch.manual_seed(123)
        # Qwen3.5 exact shape: Hg=16, H=48, K=128, V=128, block=2048.
        shape_kwargs = dict(Hg=16, H=48, K=128, V=128, seq_size_per_block=2048)

        # All critical single-sequence boundary lengths + long sequences across both ssm dtypes.
        for seq_len in (1, 63, 64, 65, 2047, 2048, 2049, 4096, 7000, 8192, 28761):
            for ssm_dtype in (torch.bfloat16, torch.float32):
                with self.subTest(
                    seq_len=seq_len, prefix=0, ssm_dtype=ssm_dtype, l2norm=True
                ):
                    self._run_cuda_cache_store_parity(
                        **shape_kwargs,
                        seq_lens=[seq_len],
                        prefix_lengths=[0],
                        ssm_state_dtype=ssm_dtype,
                        use_qk_l2norm_in_kernel=True,
                    )

        # Prefix lengths [0, 2048, 4096] across l2norm True/False and both dtypes.
        for prefix in (0, 2048, 4096):
            for seq_len in (64, 2047, 2048, 2049, 4096):
                for use_l2norm in (True, False):
                    for ssm_dtype in (torch.bfloat16, torch.float32):
                        with self.subTest(
                            seq_len=seq_len,
                            prefix=prefix,
                            ssm_dtype=ssm_dtype,
                            l2norm=use_l2norm,
                            with_init=prefix > 0,
                        ):
                            self._run_cuda_cache_store_parity(
                                **shape_kwargs,
                                seq_lens=[seq_len],
                                prefix_lengths=[prefix],
                                ssm_state_dtype=ssm_dtype,
                                use_qk_l2norm_in_kernel=use_l2norm,
                                with_initial_state=(prefix > 0),
                            )

        # Mixed-batch varlen with mixed prefix_lengths=[0, 2048, 4096].
        for use_l2norm in (True, False):
            for ssm_dtype in (torch.bfloat16, torch.float32):
                with self.subTest(mixed_batch=True, ssm_dtype=ssm_dtype, l2norm=use_l2norm):
                    self._run_cuda_cache_store_parity(
                        **shape_kwargs,
                        seq_lens=[2047, 2048, 2049],
                        prefix_lengths=[0, 2048, 4096],
                        ssm_state_dtype=ssm_dtype,
                        use_qk_l2norm_in_kernel=use_l2norm,
                        with_initial_state=True,
                        narrow_block_map=True,
                        pad_ssm_stride=True,
                    )

    @unittest.skipIf(torch.version.hip is not None, "CUDA-only fused cache-store path")
    def test_cuda_cache_store_k64_sparse_and_edge_cases(self):
        from unittest import mock

        import torch.nn.functional as F

        from rtp_llm.models_py.triton_kernels.fla.chunk import (
            chunk_gated_delta_rule,
            chunk_gated_delta_rule_cuda_with_cache_store,
        )
        from rtp_llm.models_py.triton_kernels.fla.utils import assert_close

        torch.manual_seed(456)
        device = torch.device("cuda")

        # 1. K <= 64 shape works cleanly for both ssm_states dtypes and l2norm modes.
        for use_l2norm in (True, False):
            for ssm_dtype in (torch.bfloat16, torch.float32):
                with self.subTest(k64=True, ssm_dtype=ssm_dtype, l2norm=use_l2norm):
                    self._run_cuda_cache_store_parity(
                        Hg=4,
                        H=8,
                        K=64,
                        V=64,
                        seq_lens=[63, 193],
                        prefix_lengths=[0, 128],
                        seq_size_per_block=128,
                        ssm_state_dtype=ssm_dtype,
                        use_qk_l2norm_in_kernel=use_l2norm,
                        with_initial_state=True,
                    )

        # 2. Sparse block_map skipping intermediate 0 and -1 slots + output_final_state=False.
        with self.subTest(sparse_skip=True):
            self._run_cuda_cache_store_parity(
                Hg=4,
                H=8,
                K=128,
                V=128,
                seq_lens=[4096],
                prefix_lengths=[0],
                seq_size_per_block=2048,
                ssm_state_dtype=torch.bfloat16,
                use_qk_l2norm_in_kernel=True,
                output_final_state=False,
                sparse_skip_intermediate=True,
                pad_ssm_stride=True,
            )

        # 2b. Non-block-aligned prefix_lengths and non-64-multiple seq_size_per_block.
        with self.subTest(non_aligned_prefix=True):
            self._run_cuda_cache_store_parity(
                Hg=4,
                H=8,
                K=128,
                V=128,
                seq_lens=[128, 257],
                prefix_lengths=[64, 192],
                seq_size_per_block=96,
                ssm_state_dtype=torch.bfloat16,
                use_qk_l2norm_in_kernel=False,
                with_initial_state=True,
            )

        # Log compiled kernel register/spills/shared stats for diagnostics.
        from rtp_llm.models_py.triton_kernels.fla.chunk_delta_h import (
            chunk_gated_delta_rule_fwd_kernel_h_o_blockdim64,
        )

        jit_fn = getattr(
            chunk_gated_delta_rule_fwd_kernel_h_o_blockdim64,
            "fn",
            chunk_gated_delta_rule_fwd_kernel_h_o_blockdim64,
        )
        device_caches = getattr(jit_fn, "device_caches", None)
        if isinstance(device_caches, dict):
            for dev_id, entry in device_caches.items():
                cache_dict = entry[0] if isinstance(entry, tuple) else entry
                if isinstance(cache_dict, dict):
                    for key, ck in cache_dict.items():
                        logging.info(
                            "fused kernel stats dev=%s key=%s n_regs=%s n_spills=%s shared=%s",
                            dev_id,
                            key,
                            getattr(ck, "n_regs", None),
                            getattr(ck, "n_spills", None),
                            getattr(getattr(ck, "metadata", None), "shared", None),
                        )

        # 3. Verify zero h / v_new materialization: chunk_gated_delta_rule_fwd_h is not called.
        B, T, Hg, H, K, V = 2, 130, 4, 8, 128, 128
        q = torch.randn((B, T, Hg, K), device=device, dtype=torch.bfloat16)
        k = torch.randn((B, T, Hg, K), device=device, dtype=torch.bfloat16)
        v = torch.randn((B, T, H, V), device=device, dtype=torch.bfloat16)
        g = F.logsigmoid(torch.rand((B, T, H), device=device, dtype=torch.float32))
        beta = torch.rand((B, T, H), device=device, dtype=torch.bfloat16).sigmoid()
        h0 = torch.randn((B, H, V, K), device=device, dtype=torch.float32) * 0.1

        ref_o, _, ref_ht = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            state_dtype=torch.float32,
        )

        with mock.patch(
            "rtp_llm.models_py.triton_kernels.fla.chunk.chunk_gated_delta_rule_fwd_h",
            side_effect=AssertionError("unfused fwd_h must not be called for K<=128"),
        ), mock.patch(
            "rtp_llm.models_py.triton_kernels.fla.chunk.chunk_fwd_o",
            side_effect=AssertionError("unfused chunk_fwd_o must not be called for K<=128"),
        ):
            # Batched (cu_seqlens=None) and ssm_states=None mode.
            tri_o, tri_ht = chunk_gated_delta_rule_cuda_with_cache_store(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=h0,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            assert_close("batched attn_out", ref_o, tri_o, 0.005)
            assert_close("batched final_state", ref_ht, tri_ht, 0.005)

            # T=0 empty input guard.
            q0 = torch.empty((1, 0, Hg, K), device=device, dtype=torch.bfloat16)
            k0 = torch.empty((1, 0, Hg, K), device=device, dtype=torch.bfloat16)
            v0 = torch.empty((1, 0, H, V), device=device, dtype=torch.bfloat16)
            g0 = torch.empty((1, 0, H), device=device, dtype=torch.float32)
            b0 = torch.empty((1, 0, H), device=device, dtype=torch.bfloat16)
            h0_empty = torch.randn((1, H, V, K), device=device, dtype=torch.bfloat16)
            o0, ht0 = chunk_gated_delta_rule_cuda_with_cache_store(
                q=q0,
                k=k0,
                v=v0,
                g=g0,
                beta=b0,
                initial_state=h0_empty,
                output_final_state=True,
                cu_seqlens=torch.tensor([0, 0], device=device, dtype=torch.int32),
                use_qk_l2norm_in_kernel=True,
            )
            self.assertEqual(o0.shape, (1, 0, H, V))
            self.assertEqual(ht0.dtype, torch.float32)
            torch.testing.assert_close(ht0, h0_empty.float(), rtol=0, atol=0)

    @unittest.skipIf(torch.version.hip is not None, "CUDA-only fused cache-store path")
    def test_cuda_cache_store_noncontiguous_hg1_split_views(self):
        from rtp_llm.models_py.triton_kernels.fla.chunk import (
            chunk_gated_delta_rule,
            chunk_gated_delta_rule_cuda_with_cache_store,
        )
        from rtp_llm.models_py.triton_kernels.fla.l2norm import (
            fused_l2norm_qk,
            l2norm_fwd,
        )
        from rtp_llm.models_py.triton_kernels.fla.utils import assert_close

        torch.manual_seed(789)
        device = torch.device("cuda")
        Hg, H, K, V = 1, 3, 128, 128

        for T in (1, 65, 128, 257):
            with self.subTest(T=T, Hg=Hg, H=H):
                # Emulate high-TP GDN projection output split into non-contiguous
                # [1, T, Hg=1, K] slices along dim=-1.
                mixed = torch.randn(
                    (T, 2 * Hg * K + H * V + 2 * H),
                    device=device,
                    dtype=torch.bfloat16,
                )
                q_raw, k_raw, v_raw, gb_raw = torch.split(
                    mixed, [Hg * K, Hg * K, H * V, 2 * H], dim=-1
                )
                q = q_raw.view(1, T, Hg, K)
                k = k_raw.view(1, T, Hg, K)
                v = v_raw.view(1, T, H, V)
                if T > 1:
                    self.assertFalse(q.is_contiguous())
                    self.assertFalse(k.is_contiguous())

                # Directly verify fused_l2norm_qk matches contiguous l2norm_fwd.
                q_norm_fused, k_norm_fused = fused_l2norm_qk(q, k)
                q_norm_ref = l2norm_fwd(q.contiguous())
                k_norm_ref = l2norm_fwd(k.contiguous())
                torch.testing.assert_close(q_norm_fused, q_norm_ref, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(k_norm_fused, k_norm_ref, rtol=1e-2, atol=1e-2)

                g = -torch.rand((1, T, H), device=device, dtype=torch.float32) * 0.1
                beta = torch.rand((1, T, H), device=device, dtype=torch.bfloat16)
                h0 = torch.randn((1, H, V, K), device=device, dtype=torch.float32) * 0.1
                cu_seqlens = torch.tensor([0, T], device=device, dtype=torch.int32)

                ref_o, _, ref_ht = chunk_gated_delta_rule(
                    q=q.contiguous(),
                    k=k.contiguous(),
                    v=v.contiguous(),
                    g=g,
                    beta=beta,
                    initial_state=h0,
                    output_final_state=True,
                    cu_seqlens=cu_seqlens,
                    use_qk_l2norm_in_kernel=True,
                    state_dtype=torch.float32,
                )
                tri_o, tri_ht = chunk_gated_delta_rule_cuda_with_cache_store(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    initial_state=h0,
                    output_final_state=True,
                    cu_seqlens=cu_seqlens,
                    use_qk_l2norm_in_kernel=True,
                )
                assert_close("noncontig_hg1_o", ref_o, tri_o, 0.005)
                assert_close("noncontig_hg1_ht", ref_ht, tri_ht, 0.005)
                for label, sl in (("k_lo", slice(None, 64)), ("k_hi", slice(64, None))):
                    ref_slice = ref_ht[..., sl]
                    tri_slice = tri_ht[..., sl]
                    assert_close(
                        f"noncontig_hg1_ht[{label}]",
                        ref_slice,
                        tri_slice,
                        0.005,
                    )
                    if ref_slice.float().norm().item() > 0:
                        self.assertGreater(tri_slice.float().norm().item(), 0.0)

    @unittest.skipIf(torch.version.hip is not None, "CUDA-only fused cache-store path")
    def test_strided_checkpoint_remainder_prefill_parity(self):
        from rtp_llm.models_py.triton_kernels.causal_conv1d.causal_conv1d import (
            causal_conv1d_fn,
        )
        from rtp_llm.models_py.triton_kernels.fla.chunk import (
            chunk_gated_delta_rule,
            chunk_gated_delta_rule_cuda_with_cache_store,
        )
        from rtp_llm.models_py.triton_kernels.fla.utils import assert_close

        torch.manual_seed(77)
        device = torch.device("cuda")
        block = 64
        heads, dim = 2, 64
        channels = 3 * heads * dim
        total_len = 8 * block
        ckpt_prefix = 4 * block

        raw = torch.randn(total_len, channels, device=device, dtype=torch.bfloat16)
        weight = torch.randn(channels, 4, device=device, dtype=torch.bfloat16)
        g = torch.nn.functional.logsigmoid(torch.rand(1, total_len, heads, device=device, dtype=torch.float32))
        beta = torch.rand(1, total_len, heads, device=device, dtype=torch.bfloat16).sigmoid()

        # Full continuous reference over [0..8*block].
        ref_conv_pool = torch.full((2, 3, channels), -99.0, device=device, dtype=torch.bfloat16).transpose(1, 2)
        ref_map = torch.full((1, 8), -1, device=device, dtype=torch.int32)
        ref_map[0, 7] = 1
        ref_mixed = causal_conv1d_fn(
            raw.T,
            weight,
            None,
            ref_conv_pool,
            torch.tensor([0, total_len], device=device, dtype=torch.int32),
            ref_map,
            torch.tensor([0], device=device, dtype=torch.int32),
            block,
        ).T
        rq, rk, rv = (x.reshape(1, total_len, heads, dim).contiguous() for x in ref_mixed.chunk(3, dim=-1))
        ref_o, _, ref_ht = chunk_gated_delta_rule(
            rq,
            rk,
            rv,
            g,
            beta,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, total_len], device=device, dtype=torch.int32),
            use_qk_l2norm_in_kernel=True,
            state_dtype=torch.float32,
        )

        # Turn 1 (6 blocks) with checkpoint_stride=4 stores only pos=3 (slot 1) and active_tail pos=5 (slot 2).
        conv_pool = torch.full((4, 3, channels), -99.0, device=device, dtype=torch.bfloat16).transpose(1, 2)
        ssm_pool = torch.full((4, heads, dim, dim), -999.0, device=device, dtype=torch.float32)
        turn1_len = 6 * block
        map1 = torch.tensor([[-1, -1, -1, 1, -1, 2]], device=device, dtype=torch.int32)
        mixed1 = causal_conv1d_fn(
            raw[:turn1_len].T,
            weight,
            None,
            conv_pool,
            torch.tensor([0, turn1_len], device=device, dtype=torch.int32),
            map1,
            torch.tensor([0], device=device, dtype=torch.int32),
            block,
        ).T
        q1, k1, v1 = (x.reshape(1, turn1_len, heads, dim).contiguous() for x in mixed1.chunk(3, dim=-1))
        chunk_gated_delta_rule_cuda_with_cache_store(
            q=q1,
            k=k1,
            v=v1,
            g=g[:, :turn1_len],
            beta=beta[:, :turn1_len],
            prefix_lengths=torch.tensor([0], device=device, dtype=torch.int32),
            block_map=map1,
            ssm_states=ssm_pool,
            seq_size_per_block=block,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, turn1_len], device=device, dtype=torch.int32),
            use_qk_l2norm_in_kernel=True,
        )
        # Sentinel slot 0 and unused slot 3 must remain untouched.
        self.assertTrue(torch.all(ssm_pool[0] == -999.0))
        self.assertTrue(torch.all(ssm_pool[3] == -999.0))

        # Turn 2 truncates a 5-block prefix hit back to checkpoint pos=3 (ckpt_prefix=4*block),
        # reloads state from slot 1, and recomputes [4*block..8*block] storing slot 3 at pos=7.
        rem_len = total_len - ckpt_prefix
        map2 = torch.tensor([[-1, -1, -1, 1, -1, -1, -1, 3]], device=device, dtype=torch.int32)
        mixed2 = causal_conv1d_fn(
            raw[ckpt_prefix:].T,
            weight,
            None,
            conv_pool,
            torch.tensor([0, rem_len], device=device, dtype=torch.int32),
            map2,
            torch.tensor([ckpt_prefix], device=device, dtype=torch.int32),
            block,
        ).T
        q2, k2, v2 = (x.reshape(1, rem_len, heads, dim).contiguous() for x in mixed2.chunk(3, dim=-1))
        init_h = torch.empty((1, heads, dim, dim), device=device, dtype=torch.float32)
        load_initial_state_from_block_map(
            torch.tensor([ckpt_prefix], device=device, dtype=torch.int32),
            map2,
            ssm_pool,
            init_h,
            block,
        )
        tri_o, tri_ht = chunk_gated_delta_rule_cuda_with_cache_store(
            q=q2,
            k=k2,
            v=v2,
            g=g[:, ckpt_prefix:],
            beta=beta[:, ckpt_prefix:],
            prefix_lengths=torch.tensor([ckpt_prefix], device=device, dtype=torch.int32),
            block_map=map2,
            ssm_states=ssm_pool,
            seq_size_per_block=block,
            initial_state=init_h,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, rem_len], device=device, dtype=torch.int32),
            use_qk_l2norm_in_kernel=True,
        )
        assert_close("strided remainder attn_out", ref_o[:, ckpt_prefix:], tri_o, 0.005)
        assert_close("strided remainder final_state", ref_ht, tri_ht, 0.005)
        assert_close("strided final conv checkpoint", ref_conv_pool[1], conv_pool[3], 0.005)
        assert_close("strided final ssm checkpoint", ref_ht[0], ssm_pool[3], 0.005)

    @unittest.skipIf(torch.version.hip is not None, "CUDA-only fused cache-store path")
    def test_cuda_h_o_sm_aware_dispatch_and_split_intra(self):
        from unittest import mock

        from rtp_llm.models_py.triton_kernels.fla import chunk_delta_h

        # Verify SM-aware dispatch plan across SM103 (148 SMs) vs H20 (78 SMs).
        with mock.patch.object(
            chunk_delta_h, "get_multiprocessor_count", return_value=148
        ):
            self.assertEqual(
                chunk_delta_h._select_cuda_h_o_plan(
                    1, 512, 8, 48, 128, 128, 64, 0, False
                ),
                (False, 16, True),
            )
            self.assertEqual(
                chunk_delta_h._select_cuda_h_o_plan(
                    1, 1536, 24, 48, 128, 128, 64, 0, False
                ),
                (True, 16, True),
            )
            self.assertEqual(
                chunk_delta_h._select_cuda_h_o_plan(
                    2, 4096, 64, 48, 128, 128, 64, 0, False
                ),
                (False, 32, False),
            )
            self.assertEqual(
                chunk_delta_h._select_cuda_h_o_plan(
                    1, 2048, 32, 12, 128, 128, 64, 0, False
                ),
                (True, 16, True),
            )
            self.assertEqual(
                chunk_delta_h._select_cuda_h_o_plan(
                    1, 2048, 32, 48, 64, 64, 64, 0, False
                ),
                (False, 16, True),
            )
            self.assertEqual(
                chunk_delta_h._select_cuda_h_o_plan(
                    1, 2048, 32, 48, 128, 128, 64, 0, True
                ),
                (False, 32, False),
            )
        with mock.patch.object(
            chunk_delta_h, "get_multiprocessor_count", return_value=78
        ):
            self.assertEqual(
                chunk_delta_h._select_cuda_h_o_plan(
                    1, 9697, 152, 48, 128, 128, 64, 0, False
                ),
                (False, 32, False),
            )
            with mock.patch.object(
                chunk_delta_h.torch.cuda, "get_device_capability", return_value=(9, 0)
            ):
                self.assertEqual(
                    chunk_delta_h._select_cuda_h_o_plan(
                        1, 2048, 32, 12, 128, 128, 64, 0, False
                    ),
                    (True, 16, True),
                )
                self.assertEqual(
                    chunk_delta_h._select_cuda_h_o_plan(
                        1, 2048, 32, 24, 128, 128, 64, 0, False
                    ),
                    (True, 32, True),
                )
                self.assertEqual(
                    chunk_delta_h._select_cuda_h_o_plan(
                        2, 4096, 64, 12, 128, 128, 64, 0, False
                    ),
                    (True, 32, True),
                )
                self.assertEqual(
                    chunk_delta_h._select_split_intra_warps(0, 128, 128), (4, 4)
                )
            with mock.patch.object(
                chunk_delta_h.torch.cuda,
                "get_device_capability",
                return_value=(10, 3),
            ):
                self.assertEqual(
                    chunk_delta_h._select_split_intra_warps(0, 128, 128), (2, 8)
                )

        # Force SM103 SM count (148) so even L20/H20 CI workers exercise both
        # BV=16 K-first fused (seq_len=1535) and Arch-2 split intra (seq_len>=1536).
        torch.manual_seed(789)
        with mock.patch.object(
            chunk_delta_h, "get_multiprocessor_count", return_value=148
        ):
            for seq_len, prefix, l2norm in (
                (1535, 0, False),
                (1536, 2048, False),
                (2049, 2048, True),
            ):
                with self.subTest(
                    Hg=16, H=48, seq_len=seq_len, prefix=prefix, l2norm=l2norm
                ):
                    self._run_cuda_cache_store_parity(
                        Hg=16,
                        H=48,
                        K=128,
                        V=128,
                        seq_lens=[seq_len],
                        prefix_lengths=[prefix],
                        seq_size_per_block=2048,
                        ssm_state_dtype=torch.float32,
                        use_qk_l2norm_in_kernel=l2norm,
                        with_initial_state=(prefix > 0),
                    )
            with self.subTest(tp4=True, seq_len=2048):
                self._run_cuda_cache_store_parity(
                    Hg=4,
                    H=12,
                    K=128,
                    V=128,
                    seq_lens=[2048],
                    prefix_lengths=[2048],
                    seq_size_per_block=2048,
                    ssm_state_dtype=torch.float32,
                    use_qk_l2norm_in_kernel=False,
                    with_initial_state=True,
                )

    @unittest.skipIf(torch.version.hip is not None, "CUDA-only fused cache-store path")
    def test_cuda_h_o_cache_and_non_varlen_split_intra(self):
        from unittest import mock

        import torch.nn.functional as F

        from rtp_llm.models_py.triton_kernels.fla import chunk_delta_h
        from rtp_llm.models_py.triton_kernels.fla.chunk import (
            chunk_gated_delta_rule,
            chunk_gated_delta_rule_cuda_with_cache_store,
        )
        from rtp_llm.models_py.triton_kernels.fla.chunk_delta_h import (
            chunk_gated_delta_rule_fwd_h_o_cache,
        )
        from rtp_llm.models_py.triton_kernels.fla.chunk_scaled_dot_kkt import (
            chunk_scaled_dot_kkt_fwd,
        )
        from rtp_llm.models_py.triton_kernels.fla.cumsum import chunk_local_cumsum
        from rtp_llm.models_py.triton_kernels.fla.solve_tril import solve_tril
        from rtp_llm.models_py.triton_kernels.fla.utils import assert_close
        from rtp_llm.models_py.triton_kernels.fla.wy_fast import recompute_w_u_fwd

        torch.manual_seed(321)
        device = torch.device("cuda")
        with mock.patch.object(
            chunk_delta_h, "get_multiprocessor_count", return_value=148
        ):
            # 1. Batched non-varlen (cu_seqlens=None, B=2) via split intra path (4*2*12=96 < 296).
            B, T, Hg, H, K, V = 2, 2048, 4, 12, 128, 128
            q = F.normalize(
                torch.randn((B, T, Hg, K), device=device, dtype=torch.bfloat16).float(),
                p=2,
                dim=-1,
            ).to(torch.bfloat16)
            k = F.normalize(
                torch.randn((B, T, Hg, K), device=device, dtype=torch.bfloat16).float(),
                p=2,
                dim=-1,
            ).to(torch.bfloat16)
            v = torch.randn((B, T, H, V), device=device, dtype=torch.bfloat16)
            g = F.logsigmoid(torch.rand((B, T, H), device=device, dtype=torch.float32))
            beta = torch.rand((B, T, H), device=device, dtype=torch.bfloat16).sigmoid()
            h0 = torch.randn((B, H, V, K), device=device, dtype=torch.float32) * 0.1

            ref_o, _, ref_ht = chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=h0,
                output_final_state=True,
                use_qk_l2norm_in_kernel=False,
                state_dtype=torch.float32,
            )
            tri_o, tri_ht = chunk_gated_delta_rule_cuda_with_cache_store(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=h0,
                output_final_state=True,
                use_qk_l2norm_in_kernel=False,
            )
            assert_close("non_varlen split_intra o", ref_o, tri_o, 0.005)
            torch.testing.assert_close(tri_ht, ref_ht, rtol=1e-4, atol=1e-4)

            # 2. Direct chunk_gated_delta_rule_fwd_h_o_cache with g!=None and g=None.
            from rtp_llm.models_py.triton_kernels.fla.chunk_delta_h import (
                chunk_gated_delta_rule_fwd_h,
            )
            from rtp_llm.models_py.triton_kernels.fla.chunk_o import chunk_fwd_o

            g_cum = chunk_local_cumsum(g, chunk_size=64)
            A = chunk_scaled_dot_kkt_fwd(
                k=k,
                beta=beta,
                g_cumsum=g_cum,
                output_dtype=torch.float32,
            )
            Ai = solve_tril(A=A, output_dtype=k.dtype)
            w, u = recompute_w_u_fwd(
                k=k,
                v=v,
                beta=beta,
                A=Ai,
                g_cumsum=g_cum,
                cu_seqlens=None,
            )
            for use_g in (True, False):
                g_arg = g_cum if use_g else None
                ref_h_g, ref_vn_g, ref_ht_g = chunk_gated_delta_rule_fwd_h(
                    k=k,
                    w=w,
                    u=u,
                    g=g_arg,
                    initial_state=h0,
                    output_final_state=True,
                )
                ref_o_g = chunk_fwd_o(
                    q=q,
                    k=k,
                    v=ref_vn_g,
                    h=ref_h_g,
                    g=g_arg,
                )
                ho_o, ho_ht = chunk_gated_delta_rule_fwd_h_o_cache(
                    q=q,
                    k=k,
                    w=w,
                    u=u,
                    g=g_arg,
                    initial_state=h0,
                    output_final_state=True,
                )
                assert_close(f"fwd_h_o_cache use_g={use_g} o", ref_o_g, ho_o, 0.005)
                if use_g:
                    torch.testing.assert_close(ho_ht, ref_ht_g, rtol=1e-4, atol=1e-4)
                else:
                    # Without decay gate (g=None), un-attenuated 32-chunk bf16 ULP accumulation
                    # diverges slightly between K-first and V-first MMA summation order (~0.005 diff,
                    # both equally close to fp64).
                    assert_close("fwd_h_o_cache use_g=False ht", ref_ht_g, ho_ht, 0.005)


if __name__ == "__main__":
    unittest.main()
