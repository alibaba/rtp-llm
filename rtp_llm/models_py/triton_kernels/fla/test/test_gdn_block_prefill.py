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

logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
SSM_STATE_DTYPES = [torch.bfloat16, torch.float32]
INTERMEDIATE_DTYPE = torch.float32


@triton.jit
def _linear_offset_test_kernel(output, index, stride):
    tl.store(output, linear_offset_64(index, stride))


class BlockTest(unittest.TestCase):
    def test_chunk_boundaries_interleaved_and_decode(self):
        for block in (32, 64):
            with self.subTest(block=block):
                self._check_chunk_boundaries(block)

    def _check_chunk_boundaries(self, block):
        from rtp_llm.models_py.triton_kernels.causal_conv1d.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
        from rtp_llm.models_py.triton_kernels.fla import fused_recurrent_gated_delta_rule
        from rtp_llm.models_py.triton_kernels.fla.chunk import chunk_gated_delta_rule
        from rtp_llm.models_py.triton_kernels.fla.utils import assert_close

        torch.manual_seed(42)
        heads, dim = 2, 64
        channels = 3 * heads * dim
        lengths = [2 * block + 2, 3 * block + 2]
        raw = [torch.randn(n + 4, channels, device="cuda", dtype=torch.bfloat16) for n in lengths]
        gates = [torch.nn.functional.logsigmoid(torch.rand(n + 4, heads, device="cuda")) for n in lengths]
        betas = [torch.rand(n + 4, heads, device="cuda", dtype=torch.bfloat16).sigmoid() for n in lengths]
        weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
        table = torch.tensor([[3, 1, 5, -1, -1], [7, 2, 6, 4, -1]], device="cuda", dtype=torch.int32)[:, :4]
        conv = torch.full((9, 3, channels), 17, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        ssm = torch.full((9, heads, dim, dim), 17, device="cuda", dtype=torch.float32)
        positions, last_ref = [0, 0], {}

        def ints(vals):
            return torch.tensor(vals, device="cuda", dtype=torch.int32)

        def qkv(mixed, batch=1):
            return tuple(x.reshape(batch, -1, heads, dim).contiguous() for x in mixed.chunk(3, dim=-1))

        def gather_chunks(vals, rows, grants):
            return torch.cat([vals[r][positions[r] : positions[r] + n] for r, n in zip(rows, grants)])

        def reference(r, end):
            rc = torch.full_like(conv, 17)
            mx = causal_conv1d_fn(raw[r][:end].T, weight, None, rc, ints([0, end]), table[r : r + 1], ints([0]), block).T
            q, k, v = qkv(mx)
            o, _, st = chunk_gated_delta_rule(q, k, v, gates[r][:end].unsqueeze(0), betas[r][:end].unsqueeze(0), output_final_state=True, cu_seqlens=ints([0, end]), use_qk_l2norm_in_kernel=True)
            return o, st[0], rc[int(table[r, (end - 1) // block])]

        for rows, grants in (([0, 1], [block, 2 * block]), ([1, 0], [block, block]), ([0, 1], [2, 2])):
            b_conv, b_ssm = conv.clone(), ssm.clone()
            pfxs, maps, cu = ints([positions[r] for r in rows]), table[rows], ints([0, grants[0], sum(grants)])
            mixed = causal_conv1d_fn(gather_chunks(raw, rows, grants).T, weight, None, conv, cu, maps, pfxs, block).T
            init = torch.empty(len(rows), heads, dim, dim, device="cuda", dtype=torch.float32)
            load_initial_state_from_block_map(pfxs, maps, ssm, init, block)
            q, k, v = qkv(mixed)
            out, h, final = chunk_gated_delta_rule(q, k, v, gather_chunks(gates, rows, grants).unsqueeze(0), gather_chunks(betas, rows, grants).unsqueeze(0), initial_state=init, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
            store_ssm_state_to_block_map(h, final, pfxs, cu, maps, ssm, block, 64)
            t_conv, t_ssm, off = set(), set(), 0
            for r, n in zip(rows, grants):
                st_pos, end = positions[r], positions[r] + n
                ro, rs, rc = reference(r, end)
                last_ref[r] = (rs, rc)
                assert_close("chunk out", ro[:, st_pos:end], out[:, off : off + n], 0.005)
                for bnd in list(range(st_pos + block, end, block)) + [end]:
                    _, rs_b, rc_b = reference(r, bnd) if bnd != end else (None, *last_ref[r])
                    slot = int(table[r, (bnd - 1) // block])
                    t_conv.add(slot)
                    torch.testing.assert_close(conv[slot], rc_b, rtol=0, atol=0)
                    if bnd == end or (bnd - st_pos) % 64 == 0:
                        t_ssm.add(slot)
                        assert_close("boundary SSM", rs_b, ssm[slot], 0.005)
                positions[r], off = end, off + n
            unt_c = [i for i in range(conv.shape[0]) if i not in t_conv]
            unt_s = [i for i in range(ssm.shape[0]) if i not in t_ssm]
            torch.testing.assert_close(conv[unt_c], b_conv[unt_c], rtol=0, atol=0)
            torch.testing.assert_close(ssm[unt_s], b_ssm[unt_s], rtol=0, atol=0)

        b_conv, b_ssm = torch.full_like(conv, 17), torch.full_like(ssm, 17)
        for r, ln in enumerate(lengths):
            sl = int(table[r, (ln - 1) // block])
            b_ssm[sl], b_conv[sl] = last_ref[r]
        for step in range(2):
            rows = [1, 0] if step % 2 == 0 else [0, 1]
            for r_ids, maps, cs, ss in ((rows, table[rows], conv, ssm), ([0, 1], table, b_conv, b_ssm)):
                sq = ints([positions[r] + 1 for r in r_ids])
                mx = causal_conv1d_update(torch.stack([raw[r][positions[r]] for r in r_ids]), cs, weight, activation="silu", block_map=maps, seq_size_per_block=block, sequence_lengths=sq)
                q, k, v = qkv(mx, batch=len(r_ids))
                o_step, _ = fused_recurrent_gated_delta_rule(q=q, k=k, v=v, g=torch.stack([gates[r][positions[r]] for r in r_ids]).unsqueeze(1), beta=torch.stack([betas[r][positions[r]] for r in r_ids]).unsqueeze(1), initial_state=ss, inplace_final_state=True, block_map=maps, sequence_lengths=sq, seq_size_per_block=block, use_qk_l2norm_in_kernel=True)
                if r_ids is rows:
                    out = o_step
                else:
                    ref_out = o_step
            for row, r in enumerate(rows):
                positions[r] += 1
                sl = int(table[r, (positions[r] - 1) // block])
                assert_close("decode out", ref_out[r : r + 1, -1:], out[row : row + 1], 0.005)
                assert_close("decode SSM", b_ssm[sl], ssm[sl], 0.005)
                torch.testing.assert_close(conv[sl], b_conv[sl], rtol=0, atol=0)

    def test_large_offset_and_load_store_block_map(self):
        out = torch.empty(1, dtype=torch.int64, device="cuda")
        _linear_offset_test_kernel[(1,)](out, 8192, 16 * 128 * 128)
        self.assertEqual(out.item(), 1 << 31)
        device, seq_sz, v_sz = torch.device("cuda"), 16, 128
        for ssm_dtype in SSM_STATE_DTYPES:
            for k_sz, h_num, bs, narrow in ((128, 4, 4, False), (256, 8, 2, True)):
                pfxs = [random.randint(10, 512) for _ in range(bs - 1)] + [0]
                bnum = [math.ceil(p / seq_sz) for p in pfxs]
                tot = sum(bnum)
                elems = h_num * v_sz * k_sz
                pad_e = 1024 // torch.tensor([], dtype=ssm_dtype).element_size()
                ssm = torch.randn(tot, elems + pad_e, dtype=ssm_dtype, device=device)[:, :elems].view(tot, h_num, v_sz, k_sz)
                init = torch.empty(bs, h_num, v_sz, k_sz, device=device, dtype=INTERMEDIATE_DTYPE)
                mb = max(bnum)
                bmap = torch.ones([bs, mb + int(narrow)], dtype=torch.int32)
                off = 0
                for i in range(bs):
                    bmap[i, : bnum[i]] = torch.arange(off, off + bnum[i], dtype=torch.int32)
                    off += bnum[i]
                bmap = (bmap[:, :mb] if narrow else bmap).to(device)
                load_initial_state_from_block_map(torch.tensor(pfxs, device=device, dtype=torch.int32), bmap, ssm, init, seq_sz)
                for i in range(bs):
                    exp = ssm[bmap[i][(pfxs[i] - 1) // seq_sz]].to(INTERMEDIATE_DTYPE) if pfxs[i] > 0 else torch.zeros_like(init[i])
                    torch.testing.assert_close(init[i], exp)

    def test_bfloat16_chunk_state_bitwise_and_cuda_cache_store_parity(self):
        from rtp_llm.models_py.triton_kernels.fla.chunk import chunk_gated_delta_rule, chunk_gated_delta_rule_cuda_with_cache_store
        from rtp_llm.models_py.triton_kernels.fla.utils import assert_close

        torch.manual_seed(17)
        B, Hg, H, K, V, seq_sz = 1, 2, 4, 128, 128, 128
        cu = torch.tensor([0, 192, 512], device="cuda", dtype=torch.int32)
        T, N = int(cu[-1]), cu.numel() - 1
        q, k = torch.randn((B, T, Hg, K), device="cuda", dtype=torch.bfloat16), torch.randn((B, T, Hg, K), device="cuda", dtype=torch.bfloat16)
        v = torch.randn((B, T, H, V), device="cuda", dtype=torch.bfloat16)
        g, beta = torch.nn.functional.logsigmoid(torch.rand((B, T, H), device="cuda", dtype=torch.float32)), torch.rand((B, T, H), device="cuda", dtype=torch.bfloat16).sigmoid()
        h0, pfx = torch.randn((N, H, V, K), device="cuda", dtype=torch.bfloat16), torch.tensor([0, 0], device="cuda", dtype=torch.int32)
        bmap = torch.tensor([[1, 2, 0, 0], [3, 4, 5, 0]], device="cuda", dtype=torch.int32)
        s32, s16 = torch.zeros((8, H, V, K), device="cuda", dtype=torch.bfloat16), torch.zeros((8, H, V, K), device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            o32, h32, ht32 = chunk_gated_delta_rule(q, k, v, g, beta, initial_state=h0, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True, state_dtype=torch.float32)
            store_ssm_state_to_block_map(h32, ht32, pfx, cu, bmap, s32, seq_sz, chunk_size=64)
            o16, h16, ht16 = chunk_gated_delta_rule(q, k, v, g, beta, initial_state=h0, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True, state_dtype=torch.bfloat16)
            store_ssm_state_to_block_map(h16, ht16, pfx, cu, bmap, s16, seq_sz, chunk_size=64)
        self.assertTrue(torch.equal(o32, o16) and torch.equal(ht32, ht16) and torch.equal(s32, s16))

        if torch.version.hip is None:
            for seq_lens, pfx_l, ssb, sdtype, use_l2, sparse, pad in (([128, 70], [0, 32], 16, torch.bfloat16, True, False, False), ([90, 150], [0, 0], 64, torch.float32, False, True, True)):
                N, T = len(seq_lens), sum(seq_lens)
                cu = torch.tensor([0] + list(torch.tensor(seq_lens).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
                pt = torch.tensor(pfx_l, device="cuda", dtype=torch.int32)
                q, k = torch.randn((1, T, 4, 128), device="cuda", dtype=torch.bfloat16), torch.randn((1, T, 4, 128), device="cuda", dtype=torch.bfloat16)
                if not use_l2:
                    q = torch.nn.functional.normalize(q.float(), p=2, dim=-1).to(torch.bfloat16)
                    k = torch.nn.functional.normalize(k.float(), p=2, dim=-1).to(torch.bfloat16)
                v, g, beta = torch.randn((1, T, 12, 128), device="cuda", dtype=torch.bfloat16), torch.nn.functional.logsigmoid(torch.rand((1, T, 12), device="cuda", dtype=torch.float32)), torch.rand((1, T, 12), device="cuda", dtype=torch.bfloat16).sigmoid()
                bps = [math.ceil((pfx_l[i] + seq_lens[i]) / ssb) for i in range(N)]
                bm = torch.zeros((N, max(bps)), device="cuda", dtype=torch.int32)
                nid = 1
                for i in range(N):
                    for bp in range(bps[i]):
                        bm[i, bp] = (0 if bp % 2 == 0 else -1) if (sparse and bp < bps[i] - 1) else nid
                        if not (sparse and bp < bps[i] - 1):
                            nid += 1
                elems, pad_e = 12 * 128 * 128, (512 if pad else 0)
                sr_b = torch.full((nid + 1, elems + pad_e), -999.0, device="cuda", dtype=sdtype)
                sf_b = sr_b.clone()
                sr, sf = sr_b[:, :elems].view(nid + 1, 12, 128, 128), sf_b[:, :elems].view(nid + 1, 12, 128, 128)
                with torch.inference_mode():
                    ro, rh, rht = chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=use_l2, state_dtype=torch.float32)
                    store_ssm_state_to_block_map(rh, rht, pt, cu, bm, sr, ssb, chunk_size=64)
                    to, tht = chunk_gated_delta_rule_cuda_with_cache_store(q, k, v, g, beta, prefix_lengths=pt, block_map=bm, ssm_states=sf, seq_size_per_block=ssb, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=use_l2)
                assert_close("attn_out", ro, to, 0.005)
                assert_close("final_state", rht, tht, 0.005)
                self.assertTrue(torch.equal(torch.any(sr != -999.0, dim=(1, 2, 3)), torch.any(sf != -999.0, dim=(1, 2, 3))))
                torch.testing.assert_close(sf[0], sr[0], rtol=0, atol=0)
                for bi in torch.nonzero(torch.any(sr != -999.0, dim=(1, 2, 3)), as_tuple=False).flatten().tolist():
                    assert_close(f"ssm[{bi}]", sr[bi], sf[bi], 0.005)


if __name__ == "__main__":
    unittest.main()
