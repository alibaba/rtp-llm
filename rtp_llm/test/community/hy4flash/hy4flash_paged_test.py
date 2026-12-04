import tempfile
import unittest
from types import SimpleNamespace
import torch
from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashModel
from unittest.mock import patch
import rtp_llm.models_py.modules.hy4flash.paged_kernels as pk
from rtp_llm.models_py.modules.hy4flash.paged import (PagedHy4Cache, _LayerPool)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (_FakeAttn, _FakeInputs, _FakeMM, _TestRefKVCache, write_fake_engram_ckpt as _fake_engram_ckpt, _mini_args, _r, build_paged_test_attention_inputs, build_paged_test_cache, make_fake_model_config as _fake_config, make_fake_model_weights)
from rtp_llm.models_py.modules.hy4flash.transformer import build_ngram_tokens
from rtp_llm.ops.compute_ops import PyModelInputs
from rtp_llm.utils.model_weight import W
torch.manual_seed(5)
TOL = dict(rtol=1e-2, atol=1e-2)  # bf16 contract per the M2b brief
TOKENS_PER_BLOCK = 3  # deliberately misaligned with window/ratio boundaries
_CUDA = torch.cuda.is_available()
NUM_BLOCKS = 16  # headroom: B=3 requests never exhaust the 16-block pool
def _fake_model_weights(args, quant_fp8: bool = True, device: str = "cpu"):
    return make_fake_model_weights(args, quant_fp8=quant_fp8, device=device, fp8_attn=False)
def _set_step(attn_map, *, is_prefill, starts, counts, device, is_target_verify=False):
    for entry in attn_map.values():
        entry.is_prefill = is_prefill
        entry.is_target_verify = is_target_verify
        entry.prefix_lengths = torch.tensor(starts if (is_prefill or is_target_verify) else [0] * len(starts),
            dtype=torch.int32, device=device)
        entry.input_lengths = torch.tensor(counts, dtype=torch.int32, device=device)
        entry.sequence_lengths = torch.tensor([] if (is_prefill or is_target_verify) else starts, dtype=torch.int32,
            device=device)
def _paged_prefill(model, attn_map, ids, start, count, device, windows=None):
    _set_step(attn_map, is_prefill=True, starts=[start], counts=[count], device=device)
    inputs = PyModelInputs(
        input_ids=ids[start : start + count].to(torch.int32).to(device),
        attention_inputs=attn_map,
    )
    if windows is not None:
        inputs.engram_token_windows = windows
    return model.forward(inputs).hidden_states  # [count, C] engine flat rows
def _paged_decode(model, attn_map, ids_per_request, starts, device, windows=None):
    count = len(starts)
    _set_step(attn_map, is_prefill=False, starts=starts, counts=[1] * count, device=device)
    row = (torch.stack([ids_r[start] for ids_r, start in zip(ids_per_request, starts)]) .to(torch.int32) .to(device))
    inputs = PyModelInputs(input_ids=row, attention_inputs=attn_map)
    if windows is not None:
        inputs.engram_token_windows = windows
    return model.forward(inputs).hidden_states  # [count, C] packed
def _paged_verify(model, attn_map, ids_per_request, prefixes, width, device):
    batch = len(prefixes)
    _set_step(attn_map, is_prefill=False, starts=prefixes, counts=[width] * batch, device=device,
        is_target_verify=True)
    row = (
        torch.cat([ids_r[p : p + width] for ids_r, p in zip(ids_per_request, prefixes)])
        .to(torch.int32)
        .to(device)
    )
    inputs = PyModelInputs(input_ids=row, attention_inputs=attn_map)
    return model.forward(inputs).hidden_states  # [B * width, C] packed
def _oracle_forward(model, ids, cache, start, count):
    args = model.hy4_args
    device = model.transformer.embed.device
    ids_long = ids.to(device).long()
    hidden = model.transformer.embed[ids_long[start : start + count].view(1, count)]
    positions = torch.arange(start, start + count, device=device).view(1, count)
    ngram = None
    mask = None
    if args.engram_layer_ids:
        full = build_ngram_tokens(ids_long.view(1, -1), None, args.engram_pad_id, args.engram_max_ngram)
        ngram = full[:, start : start + count, :]
        live = _engram_mask(args, ids_long)
        mask = live[start : start + count].view(1, count)
    return model.transformer.forward(hidden=hidden, position_ids=positions, cache=cache, ngram_tokens=ngram,
        engram_mask=mask, indexer_position_ids=torch.arange(start + count, device=device).view(1, -1))
def _engram_mask(args, ids):
    return ((ids != args.image_token_id) & (ids != args.video_token_id) & (ids != args.engram_pad_id))
def _random_ids(args, total, device):
    low = max(args.engram_pad_id, args.video_token_id) + 1
    return torch.randint(low, args.vocab_size, (total,), device=device)
def _prefill_batch(model, totals, ids, device, prefill_counts=None, windows_of=None):
    if prefill_counts is None:
        prefill_counts = [total - 2 for total in totals]
    next_block = 0
    for request_idx, total in enumerate(totals):
        prefill_map = build_paged_test_attention_inputs([total], tokens_per_block=TOKENS_PER_BLOCK, device=device,
            first_block=next_block)
        next_block += -(-total // TOKENS_PER_BLOCK)  # ceil
        windows = None if windows_of is None else windows_of[request_idx]
        count = prefill_counts[request_idx]
        got = _paged_prefill(model, prefill_map, ids[request_idx], 0, count, device, windows=windows)
        full = _oracle_forward(model, ids[request_idx], _TestRefKVCache(), 0, count)
        torch.testing.assert_close(got, full[:, :count][0], **TOL)
def _fresh_model(args, device):
    cfg = _fake_config(args)
    mw = _fake_model_weights(args, device=device)
    model = Hy4FlashModel(cfg, None, mw, max_generate_batch_size=8)
    model._ckpt_path = None
    with tempfile.TemporaryDirectory() as tmp:
        if args.engram_layer_ids:
            _fake_engram_ckpt(tmp, args)
            model._ckpt_path = tmp
        assert model.initialize(SimpleNamespace(kv_cache=None))
    model.kv_cache = build_paged_test_cache(
        args, tokens_per_block=TOKENS_PER_BLOCK, num_blocks=NUM_BLOCKS, device=device
    )
    return model
class PagedStepwiseDecodeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.args = _mini_args()  # no engram layers: ngram path stays None
        self.cfg = _fake_config(self.args)
        self.mw = _fake_model_weights(self.args, device=self.device)
        self.model = Hy4FlashModel(self.cfg, None, self.mw, max_generate_batch_size=4)
        self.assertTrue(self.model.initialize(SimpleNamespace(kv_cache=None)))
        self.assertIsNone(self.model.kv_cache)  # warmup default preserved
        self.model.kv_cache = build_paged_test_cache(self.args, tokens_per_block=TOKENS_PER_BLOCK, num_blocks=8,
            device=self.device)
        self.attn = build_paged_test_attention_inputs([10], tokens_per_block=TOKENS_PER_BLOCK, device=self.device)
        self.ids = _random_ids(self.args, 10, self.device)
    def test_prefill_chunks_and_decode_match_oracle(self):
        full = _oracle_forward(self.model, self.ids, _TestRefKVCache(), 0, 10)
        oracle_cache = _TestRefKVCache()
        chunks = [(0, 2), (2, 2), (4, 1)]
        for start, count in chunks:
            got = _paged_prefill(self.model, self.attn, self.ids, start, count, self.device)
            self.assertEqual(tuple(got.shape), (count, self.args.dim))
            torch.testing.assert_close(got, full[:, start : start + count][0], **TOL)
            oracle = _oracle_forward(self.model, self.ids, oracle_cache, start, count)
            torch.testing.assert_close(got, oracle[0], **TOL)
        for step in range(5, 10):
            got = _paged_decode(self.model, self.attn, [self.ids], [step], self.device)
            self.assertEqual(tuple(got.shape), (1, self.args.dim))
            torch.testing.assert_close(got, full[:, step], **TOL)
            oracle = _oracle_forward(self.model, self.ids, oracle_cache, step, 1)
            torch.testing.assert_close(got, oracle[0], **TOL)
        self.assertEqual(oracle_cache.kv_len(0), 10)
    def test_packed_prefill_batch_and_decode_match_oracle(self):
        totals = (8, 5, 7)
        args = _mini_args()
        model = _fresh_model(args, self.device)
        ids = [_random_ids(args, total, self.device) for total in totals]
        prefill_map = build_paged_test_attention_inputs(
            list(totals), tokens_per_block=TOKENS_PER_BLOCK, device=self.device
        )
        full = [_oracle_forward(model, ids_r, _TestRefKVCache(), 0, total) for ids_r, total in zip(ids, totals)]
        starts1 = [0, 0, 0]
        counts1 = [4, 2, 5]
        _set_step(prefill_map, is_prefill=True, starts=starts1, counts=counts1, device=self.device,)
        flat1 = torch.cat([ids_r[s : s + c] for ids_r, s, c in zip(ids, starts1, counts1)]).to(torch.int32)
        got1 = model.forward(PyModelInputs(input_ids=flat1, attention_inputs=prefill_map)).hidden_states
        self.assertEqual(tuple(got1.shape), (sum(counts1), args.dim))
        off = 0
        for req_idx, (s, c) in enumerate(zip(starts1, counts1)):
            torch.testing.assert_close(got1[off : off + c], full[req_idx][:, s : s + c][0], **TOL)
            off += c
        starts2 = [4, 2, 5]
        counts2 = [3, 2, 1]
        _set_step(prefill_map, is_prefill=True, starts=starts2, counts=counts2, device=self.device,)
        flat2 = torch.cat([ids_r[s : s + c] for ids_r, s, c in zip(ids, starts2, counts2)]).to(torch.int32)
        got2 = model.forward(PyModelInputs(input_ids=flat2, attention_inputs=prefill_map)).hidden_states
        self.assertEqual(tuple(got2.shape), (sum(counts2), args.dim))
        off = 0
        for req_idx, (s, c) in enumerate(zip(starts2, counts2)):
            torch.testing.assert_close(got2[off : off + c], full[req_idx][:, s : s + c][0], **TOL)
            off += c
        decode_starts = [7, 4, 6]
        got_dec = _paged_decode(model, prefill_map, ids, decode_starts, self.device)
        self.assertEqual(tuple(got_dec.shape), (3, args.dim))
        for req_idx, st in enumerate(decode_starts):
            torch.testing.assert_close(got_dec[req_idx : req_idx + 1], full[req_idx][:, st], **TOL)

    def test_packed_prefill_swa_prefix_window_and_token_indexer(self):
        for use_comp in (True, False):
            args = _mini_args(sliding_window=4, use_compressed_indexer=use_comp)
            model = _fresh_model(args, self.device)
            totals = (11, 6)
            ids = [_random_ids(args, total, self.device) for total in totals]
            prefill_map = build_paged_test_attention_inputs(
                list(totals), tokens_per_block=TOKENS_PER_BLOCK, device=self.device
            )
            full = [_oracle_forward(model, ids_r, _TestRefKVCache(), 0, total) for ids_r, total in zip(ids, totals)]
            # Stage 1: build prefix (6, 2)
            for starts, counts in (([0, 0], [6, 2]), ([6, 2], [5, 4])):
                _set_step(prefill_map, is_prefill=True, starts=starts, counts=counts, device=self.device)
                flat = torch.cat([ids_r[s : s + c] for ids_r, s, c in zip(ids, starts, counts)]).to(torch.int32)
                got = model.forward(PyModelInputs(input_ids=flat, attention_inputs=prefill_map)).hidden_states
                self.assertEqual(tuple(got.shape), (sum(counts), args.dim))
                off = 0
                for req_idx, (s, c) in enumerate(zip(starts, counts)):
                    torch.testing.assert_close(got[off : off + c], full[req_idx][:, s : s + c][0], **TOL)
                    off += c
class BatchedDecodeOracleTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.args = _mini_args()  # candidate_topk = 6, window 4, no engram
        self.model = _fresh_model(self.args, self.device)
    def test_batched_decode_mixed_lengths_vs_oracle(self):
        totals = (8, 6, 3)
        ids = [_random_ids(self.args, total, self.device) for total in totals]
        _prefill_batch(self.model, totals, ids, self.device)
        full = [_oracle_forward(self.model, ids_r, _TestRefKVCache(), 0, total) for ids_r, total in zip(ids, totals)]
        decode_map = build_paged_test_attention_inputs(
            list(totals), tokens_per_block=TOKENS_PER_BLOCK, device=self.device
        )
        starts = [total - 2 for total in totals]
        for _ in range(2):
            got = _paged_decode(self.model, decode_map, ids, starts, self.device)
            self.assertEqual(tuple(got.shape), (3, self.args.dim))
            for request_idx in range(3):
                row = got[request_idx : request_idx + 1]
                ref = full[request_idx][:, starts[request_idx]]
                torch.testing.assert_close(row, ref, **TOL)
            starts = [s + 1 for s in starts]
    def test_batched_target_verify(self):
        width = 3
        totals = (8, 6)
        prefixes = (5, 3)
        ids = [_random_ids(self.args, total, self.device) for total in totals]
        _prefill_batch(self.model, totals, ids, self.device, prefill_counts=list(prefixes))
        full = [_oracle_forward(self.model, ids_r, _TestRefKVCache(), 0, total) for ids_r, total in zip(ids, totals)]
        verify_map = build_paged_test_attention_inputs(
            list(totals), tokens_per_block=TOKENS_PER_BLOCK, device=self.device
        )
        got = _paged_verify(self.model, verify_map, ids, list(prefixes), width, self.device)
        self.assertEqual(tuple(got.shape), (2 * width, self.args.dim))
        for request_idx, prefix in enumerate(prefixes):
            rows = got[request_idx * width : (request_idx + 1) * width]
            ref = full[request_idx][:, prefix : prefix + width][0]
            torch.testing.assert_close(rows, ref, **TOL)
class _Holder:
    """Minimal layer_cache stand-in for _LayerPool construction."""

    def __init__(self, seq, entry, layer_id=0):
        self.kv_cache_base = None
        self.seq_size_per_block = seq
        self.layer_id = layer_id


def _mk_layer_pool(seq, n_blocks, entry, B, width, seed=0):
    torch.manual_seed(seed)
    pool = torch.zeros((n_blocks, seq * entry), dtype=torch.bfloat16, device="cuda")
    table = torch.zeros((B, width), dtype=torch.int32, device="cuda")
    # 3 DISTINCT blocks per request: a request spanning (start, start+S)
    # with start up to 2*seq crosses 3 blocks, and the engine allocator
    # NEVER maps two live requests to the same block — duplicate flat
    # indices (an under-allocated table) are undefined, not a contract.
    blocks_per_req = 3
    for b in range(B):
        table[b, :blocks_per_req] = torch.arange(
            b * blocks_per_req, b * blocks_per_req + blocks_per_req, dtype=torch.int32
        )
    holder = _Holder(seq, entry)
    holder.kv_cache_base = pool
    lp = _LayerPool("hy_kv", holder, table, entry)
    return lp


@unittest.skipUnless(_CUDA, "requires CUDA")
class PagedKernelWriteReadTest(unittest.TestCase):
    def test_prepare_decode_step_meta_parity_and_cuda_graph(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from rtp_llm.models_py.modules.hy4flash.paged_kernels import (prepare_decode_step_meta,)
        device = torch.device("cuda")
        vocab = 1000
        pad_id, img_id, vid_id = 0, 998, 999
        for B, Q, sub_one, compute_pos, use_win in (
            (1, 1, True, True, True),
            (8, 6, False, True, True),
            (4, 6, False, False, False),
        ):
            starts_src = torch.randint(5, 500, (B,), dtype=torch.int32, device=device)
            ids = torch.tensor(
                [(-3 if i % 7 == 0 else (vocab + 5 if i % 11 == 0 else (i * 37) % vocab)) for i in range(B * Q)],
                dtype=torch.int32, device=device)
            windows = (
                torch.tensor(
                    [
                        [
                            (
                                -1
                                if (r + c) % 5 == 0
                                else (img_id if r % 9 == 0 and c == 0 else (vid_id if r % 13 == 0 and c == 0 else (r * 7 + c) % vocab))
                            )
                            for c in range(4)
                        ]
                        for r in range(B * Q)
                    ],
                    dtype=torch.int32,
                    device=device,
                )
                if use_win
                else None
            )
            with torch.inference_mode():
                got = prepare_decode_step_meta(starts_src, ids, B, Q, vocab, sub_one=sub_one, compute_pos=compute_pos,
                    windows=windows, max_ngram=3 if use_win else 0, engram_pad_id=pad_id, image_token_id=img_id,
                    video_token_id=vid_id)
            self.assertIsNotNone(got)
            ws_g, ends_g, pos_g, lid_g, ng_g, live_g = got
            ref_ws = starts_src.long() - (1 if sub_one else 0)
            ref_ends = ref_ws + Q
            ref_lid = ids.view(B, Q).long()
            ref_lid = torch.where((ref_lid >= 0) & (ref_lid < vocab), ref_lid, torch.zeros_like(ref_lid))
            self.assertTrue(torch.equal(ws_g, ref_ws))
            self.assertTrue(torch.equal(ends_g, ref_ends))
            self.assertTrue(torch.equal(lid_g, ref_lid))
            if compute_pos:
                ref_pos = ((ref_ws[:, None] + torch.arange(Q, device=device)) .unsqueeze(0) .expand(3, -1, -1))
                self.assertTrue(torch.equal(pos_g, ref_pos))
            else:
                self.assertIsNone(pos_g)
            if use_win:
                raw = windows[:, :3].reshape(B, Q, 3)
                ref_ng = torch.where(raw < 0, torch.full_like(raw, pad_id), raw).long()
                cur = windows[:, 0].reshape(B, Q)
                ref_live = ((cur >= 0) & (cur != img_id) & (cur != vid_id) & (cur != pad_id))
                self.assertTrue(torch.equal(ng_g, ref_ng))
                self.assertTrue(torch.equal(live_g, ref_live))
            else:
                self.assertIsNone(ng_g)
                self.assertIsNone(live_g)
        B, Q = 4, 6
        starts_g = torch.tensor([10, 20, 30, 40], dtype=torch.int32, device=device)
        ids_g = torch.arange(B * Q, dtype=torch.int32, device=device)
        win_g = torch.arange(B * Q * 4, dtype=torch.int32, device=device).view(B * Q, 4)
        ws_b = torch.empty((B,), dtype=torch.int64, device=device)
        en_b = torch.empty((B,), dtype=torch.int64, device=device)
        ps_b = torch.empty((3, B, Q), dtype=torch.int64, device=device)
        li_b = torch.empty((B, Q), dtype=torch.int64, device=device)
        ng_b = torch.empty((B, Q, 3), dtype=torch.int64, device=device)
        lv_b = torch.empty((B, Q), dtype=torch.bool, device=device)
        with torch.inference_mode():
            prepare_decode_step_meta(starts_g, ids_g, B, Q, vocab, sub_one=True, compute_pos=True,
                windows=win_g, max_ngram=3, engram_pad_id=pad_id, image_token_id=img_id, video_token_id=vid_id)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                r_ws, r_en, r_ps, r_li, r_ng, r_lv = prepare_decode_step_meta(
                    starts_g, ids_g, B, Q, vocab, sub_one=True, compute_pos=True,
                    windows=win_g, max_ngram=3, engram_pad_id=pad_id, image_token_id=img_id, video_token_id=vid_id)
                ws_b.copy_(r_ws)
                en_b.copy_(r_en)
                ps_b.copy_(r_ps)
                li_b.copy_(r_li)
                ng_b.copy_(r_ng)
                lv_b.copy_(r_lv)
            starts_g.copy_(torch.tensor([101, 202, 303, 404], dtype=torch.int32, device=device))
            ids_g.fill_(vocab + 10)
            ids_g[0] = 42
            win_g.fill_(-1)
            win_g[0, 0] = 55
            g.replay()
            torch.cuda.synchronize()
            e_ws, e_en, e_ps, e_li, e_ng, e_lv = prepare_decode_step_meta(
                starts_g, ids_g, B, Q, vocab, sub_one=True, compute_pos=True,
                windows=win_g, max_ngram=3, engram_pad_id=pad_id, image_token_id=img_id, video_token_id=vid_id)
        self.assertTrue(torch.equal(ws_b, e_ws))
        self.assertTrue(torch.equal(en_b, e_en))
        self.assertTrue(torch.equal(ps_b, e_ps))
        self.assertTrue(torch.equal(li_b, e_li))
        self.assertTrue(torch.equal(ng_b, e_ng))
        self.assertTrue(torch.equal(lv_b, e_lv))

    def test_r3b_packed_cp_write_qpos_validate_once_and_combo_pos(self):
        """Parity for paged_write_packed_cp (KV + indexer), build_cp_qpos_triton,
        arange_i64_triton, scalar_i64_triton, PagedHy4Cache.validate_tag_once
        CPU fast path, and combo_pos (1D [T] & 1D [3*T]) in prepare_decode_step_meta."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from rtp_llm.models_py.modules.hy4flash import paged_kernels
        from rtp_llm.models_py.modules.hy4flash.paged import _CpSeg, _resolve_positions

        device = torch.device("cuda")
        torch.manual_seed(123)

        # 1) paged_write_packed_cp (576 + 128 = 704 packed) bit-exact vs write_pair
        seq, n_blocks, S = 16, 16, 75
        lp_kv_got = _mk_layer_pool(seq=seq, n_blocks=n_blocks, entry=576, B=1, width=8)
        lp_kv_ref = _mk_layer_pool(seq=seq, n_blocks=n_blocks, entry=576, B=1, width=8)
        lp_kv_got.flat.zero_()
        lp_kv_ref.flat.zero_()
        kv_tbl = torch.arange(8, dtype=torch.int32, device=device).view(1, 8)
        lp_kv_got.table.copy_(kv_tbl)
        lp_kv_ref.table.copy_(kv_tbl)
        lp_idx_got = _mk_layer_pool(seq=seq, n_blocks=n_blocks, entry=128, B=1, width=8)
        lp_idx_ref = _mk_layer_pool(seq=seq, n_blocks=n_blocks, entry=128, B=1, width=8)
        lp_idx_got.flat.zero_()
        lp_idx_ref.flat.zero_()
        lp_idx_got.table.copy_(kv_tbl.flip(1))
        lp_idx_ref.table.copy_(lp_idx_got.table)

        packed = (torch.randn((S, 704), device=device) * 0.5).to(torch.bfloat16)
        starts = paged_kernels.scalar_i64_triton(19, device)
        self.assertEqual(tuple(starts.shape), (1,))
        self.assertEqual(int(starts[0].item()), 19)
        with torch.inference_mode():
            ok = paged_kernels.paged_write_packed_cp(
                packed,
                starts,
                lp_kv_got.table,
                lp_kv_got.flat,
                lp_kv_got.seq,
                lp_kv_got.row,
                lp_kv_got.width,
                lp_kv_got.n_blocks,
                512,
                64,
                idx_table=lp_idx_got.table,
                idx_pool_flat=lp_idx_got.flat,
                idx_seq=lp_idx_got.seq,
                idx_row=lp_idx_got.row,
                idx_width=lp_idx_got.width,
                idx_n_blocks=lp_idx_got.n_blocks,
                idx_d=128,
            )
            self.assertTrue(ok)
            lp_kv_ref.write_pair(
                starts,
                packed[:, :512].contiguous().unsqueeze(0),
                packed[:, 512:576].contiguous().unsqueeze(0),
                validate=False,
            )
            lp_idx_ref.write_pair(
                starts, packed[:, 576:].contiguous().unsqueeze(0), None, validate=False
            )
        self.assertTrue(torch.equal(lp_kv_got.flat, lp_kv_ref.flat))
        self.assertTrue(torch.equal(lp_idx_got.flat, lp_idx_ref.flat))

        # 2) build_cp_qpos_triton (1-seg & 2-seg) + arange_i64_triton
        segs_2 = (
            _CpSeg(req_idx=0, s0=0, s1=100, q_start=32, real_q=100, kv_end=132),
            _CpSeg(req_idx=0, s0=100, s1=250, q_start=500, real_q=150, kv_end=650),
        )
        with torch.inference_mode():
            qp, qg = paged_kernels.build_cp_qpos_triton(segs_2, device, ratio=4)
            ar = paged_kernels.arange_i64_triton(2049, device)
        ref_qp = torch.cat(
            [
                torch.arange(32, 132, dtype=torch.long, device=device),
                torch.arange(500, 650, dtype=torch.long, device=device),
            ]
        ).unsqueeze(0)
        self.assertTrue(torch.equal(qp, ref_qp))
        self.assertEqual(qg.dtype, torch.int32)
        self.assertTrue(torch.equal(qg, (ref_qp // 4).to(torch.int32)))
        self.assertTrue(torch.equal(ar, torch.arange(2049, dtype=torch.long, device=device)))

        # 3) prepare_decode_step_meta combo_pos (1D [T] and 1D [3*T] M-RoPE)
        B, Q, vocab = 3, 6, 1000
        T = B * Q
        starts_c = torch.tensor([5, 10, 15], dtype=torch.int32, device=device)
        ids_c = torch.arange(T, dtype=torch.int32, device=device)
        combo_1d = torch.randint(0, 500, (T,), dtype=torch.int32, device=device)
        combo_3d = torch.randint(0, 500, (3 * T,), dtype=torch.int32, device=device)
        with torch.inference_mode():
            _, _, pos1, _, _, _ = paged_kernels.prepare_decode_step_meta(
                starts_c, ids_c, B, Q, vocab, compute_pos=False, combo_pos=combo_1d
            )
            _, _, pos3, _, _, _ = paged_kernels.prepare_decode_step_meta(
                starts_c, ids_c, B, Q, vocab, compute_pos=False, combo_pos=combo_3d
            )
        ref_pos1 = _resolve_positions(combo_1d, starts_c, Q, device)
        ref_pos3 = _resolve_positions(combo_3d, starts_c, Q, device)
        self.assertTrue(torch.equal(pos1, ref_pos1))
        self.assertTrue(torch.equal(pos3, ref_pos3))

        # 4) validate_tag_once CPU fast path: valid caches False, invalid raises
        args = _mini_args()
        kv_cache = build_paged_test_cache(
            args, tokens_per_block=TOKENS_PER_BLOCK, num_blocks=8, device="cuda"
        )
        cpu_tbl_ok = torch.arange(4, dtype=torch.int32).view(1, 4)
        attn_ok = {
            tag: _FakeAttn(
                kv_cache_kernel_block_id=cpu_tbl_ok,
                kv_cache_kernel_block_id_device=cpu_tbl_ok.to(device),
            )
            for tag in ("hy_kv", "indexer_kv", "swa_kv")
        }
        bridge_ok = PagedHy4Cache(args, kv_cache, attn_ok, 0, 8, device)
        pool0 = bridge_ok._pool(0, "hy_kv")
        self.assertFalse(bridge_ok.validate_tag_once(0, "hy_kv", pool0))
        self.assertFalse(bridge_ok.validate_tag_once(1, "hy_kv", pool0))

        cpu_tbl_bad = torch.tensor([[0, 99, 2, 3]], dtype=torch.int32)
        attn_bad = dict(attn_ok)
        attn_bad["hy_kv"] = _FakeAttn(
            kv_cache_kernel_block_id=cpu_tbl_bad,
            kv_cache_kernel_block_id_device=cpu_tbl_bad.to(device),
        )
        bridge_bad = PagedHy4Cache(args, kv_cache, attn_bad, 0, 8, device)
        pool_bad = bridge_bad._pool(0, "hy_kv")
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
            bridge_bad.validate_tag_once(0, "hy_kv", pool_bad)

        # 5) R4: fused src_idx (unpad_restore) + atomic bad-id validation in
        #    paged_write_packed_cp + str device support on scalar/arange/qpos.
        S_raw, S_real = 96, 75
        raw_gathered = torch.randn((S_raw, 704), dtype=torch.bfloat16, device=device)
        src_idx = torch.randperm(S_raw, dtype=torch.long, device=device)[:S_real]
        lp_kv_g2 = _mk_layer_pool(seq=16, n_blocks=16, entry=576, B=1, width=8)
        lp_kv_r2 = _mk_layer_pool(seq=16, n_blocks=16, entry=576, B=1, width=8)
        lp_kv_g2.flat.zero_()
        lp_kv_r2.flat.zero_()
        lp_kv_g2.table.copy_(kv_tbl)
        lp_kv_r2.table.copy_(kv_tbl)
        lp_idx_g2 = _mk_layer_pool(seq=16, n_blocks=16, entry=128, B=1, width=8)
        lp_idx_r2 = _mk_layer_pool(seq=16, n_blocks=16, entry=128, B=1, width=8)
        lp_idx_g2.flat.zero_()
        lp_idx_r2.flat.zero_()
        lp_idx_g2.table.copy_(kv_tbl.flip(1))
        lp_idx_r2.table.copy_(lp_idx_g2.table)
        kv_f = lp_kv_g2._flags()
        idx_f = lp_idx_g2._flags()
        with torch.inference_mode():
            ok_g = paged_kernels.paged_write_packed_cp(
                raw_gathered,
                starts,
                lp_kv_g2.table,
                lp_kv_g2.flat,
                lp_kv_g2.seq,
                lp_kv_g2.row,
                lp_kv_g2.width,
                lp_kv_g2.n_blocks,
                512,
                64,
                idx_table=lp_idx_g2.table,
                idx_pool_flat=lp_idx_g2.flat,
                idx_seq=lp_idx_g2.seq,
                idx_row=lp_idx_g2.row,
                idx_width=lp_idx_g2.width,
                idx_n_blocks=lp_idx_g2.n_blocks,
                idx_d=128,
                src_idx=src_idx,
                kv_flags=kv_f,
                idx_flags=idx_f,
            )
            self.assertTrue(ok_g)
            self.assertFalse(bool(kv_f.any()))
            self.assertFalse(bool(idx_f.any()))
            mat = raw_gathered.index_select(0, src_idx)
            lp_kv_r2.write_pair(
                starts,
                mat[:, :512].contiguous().unsqueeze(0),
                mat[:, 512:576].contiguous().unsqueeze(0),
                validate=False,
            )
            lp_idx_r2.write_pair(
                starts, mat[:, 576:].contiguous().unsqueeze(0), None, validate=False
            )
            # String device ("cuda") regression pin (hy4flash_1m_chunked_prefill_test_x86)
            sc_str = paged_kernels.scalar_i64_triton(12345, "cuda")
            ar_str = paged_kernels.arange_i64_triton(32, "cuda")
            qp_str, qg_str = paged_kernels.build_cp_qpos_triton(segs_2, "cuda", ratio=4)
            from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels

            fi_str = indexer_score_kernels.fill_i32_triton(8, 7, "cuda")
            str_cache = PagedHy4Cache(args, kv_cache, attn_ok, 0, 16, "cuda")
            idx_pos_str = str_cache.indexer_position_ids
        self.assertTrue(torch.equal(lp_kv_g2.flat, lp_kv_r2.flat))
        self.assertTrue(torch.equal(lp_idx_g2.flat, lp_idx_r2.flat))
        self.assertEqual(int(sc_str.item()), 12345)
        self.assertTrue(torch.equal(ar_str, torch.arange(32, dtype=torch.long, device=device)))
        self.assertTrue(torch.equal(qp_str, ref_qp))
        self.assertTrue(torch.equal(qg_str, (ref_qp // 4).to(torch.int32)))
        self.assertTrue(torch.equal(fi_str, torch.full((8,), 7, dtype=torch.int32, device=device)))
        self.assertEqual(str_cache.device.type, "cuda")
        self.assertTrue(torch.equal(idx_pos_str[0], torch.arange(16, dtype=torch.long, device=device)))

    def test_cp_ragged_scatter_and_meta_parity(self):
        """Bit-exact parity for ragged CP KV scatter + metadata builders across
        B=1, B=3 (with empty req + unpad src_idx), B=7 mixed lengths, and padded
        CP chunks (all_real=False)."""
        if not _CUDA:
            self.skipTest("CUDA unavailable")
        from rtp_llm.models_py.modules.hy4flash.paged import CpPrefillPlan, _CpSeg

        device = torch.device("cuda")
        torch.manual_seed(707)

        # 1) B=7 heterogeneous lengths [0, 17, 129, 3, 64, 255, 42] + fused src_idx
        req_specs = [
            (0, 0),
            (19, 17),
            (5, 129),
            (128, 3),
            (0, 64),
            (37, 255),
            (91, 42),
        ]
        B = len(req_specs)
        seq = 16
        total_ends = [p + l for p, l in req_specs]
        req_ranges = []
        off = 0
        for p, l in req_specs:
            req_ranges.append((off, l, p, p + l))
            off += l
        S_real = off
        S_raw = S_real + 97
        width = max((e + seq - 1) // seq for e in total_ends)
        n_blocks = B * width + 8

        lp_kv_got = _mk_layer_pool(seq=seq, n_blocks=n_blocks, entry=576, B=B, width=width)
        lp_kv_ref = _mk_layer_pool(seq=seq, n_blocks=n_blocks, entry=576, B=B, width=width)
        lp_kv_got.flat.zero_()
        lp_kv_ref.flat.zero_()
        tbl = torch.arange(B * width, dtype=torch.int32, device=device).view(B, width)
        lp_kv_got.table.copy_(tbl)
        lp_kv_ref.table.copy_(tbl)

        lp_idx_got = _mk_layer_pool(seq=seq, n_blocks=n_blocks, entry=128, B=B, width=width)
        lp_idx_ref = _mk_layer_pool(seq=seq, n_blocks=n_blocks, entry=128, B=B, width=width)
        lp_idx_got.flat.zero_()
        lp_idx_ref.flat.zero_()
        idx_tbl = (torch.arange(B * width, dtype=torch.int32, device=device) + 4).view(B, width)
        lp_idx_got.table.copy_(idx_tbl)
        lp_idx_ref.table.copy_(idx_tbl)

        raw = (torch.randn((S_raw, 704), device=device) * 0.5).to(torch.bfloat16)
        src_idx = torch.randperm(S_raw, dtype=torch.long, device=device)[:S_real]

        with torch.inference_mode():
            req_id_t, slot_t = pk.build_cp_scatter_ragged_meta(req_ranges, S_real, device)
            kv_f = lp_kv_got._flags()
            idx_f = lp_idx_got._flags()
            ok = pk.paged_write_packed_cp_ragged(
                raw,
                req_id_t,
                slot_t,
                lp_kv_got.table,
                lp_kv_got.flat,
                lp_kv_got.seq,
                lp_kv_got.row,
                lp_kv_got.width,
                lp_kv_got.n_blocks,
                512,
                64,
                idx_table=lp_idx_got.table,
                idx_pool_flat=lp_idx_got.flat,
                idx_seq=lp_idx_got.seq,
                idx_row=lp_idx_got.row,
                idx_width=lp_idx_got.width,
                idx_n_blocks=lp_idx_got.n_blocks,
                idx_d=128,
                src_idx=src_idx,
                kv_flags=kv_f,
                idx_flags=idx_f,
            )
            self.assertTrue(ok)
            self.assertFalse(bool(kv_f.any()))
            self.assertFalse(bool(idx_f.any()))
            unpadded = raw.index_select(0, src_idx)
            for b, (off_b, len_b, pref_b, _) in enumerate(req_ranges):
                if len_b <= 0:
                    continue
                st = torch.tensor([pref_b], dtype=torch.long, device=device)
                lp_kv_ref._table = lp_kv_ref.table[b : b + 1]
                lp_idx_ref._table = lp_idx_ref.table[b : b + 1]
                row_b = unpadded[off_b : off_b + len_b].contiguous()
                ok_b = pk.paged_write_packed_cp(
                    row_b,
                    st,
                    lp_kv_ref.table[b : b + 1],
                    lp_kv_ref.flat,
                    lp_kv_ref.seq,
                    lp_kv_ref.row,
                    lp_kv_ref.width,
                    lp_kv_ref.n_blocks,
                    512,
                    64,
                    idx_table=lp_idx_ref.table[b : b + 1],
                    idx_pool_flat=lp_idx_ref.flat,
                    idx_seq=lp_idx_ref.seq,
                    idx_row=lp_idx_ref.row,
                    idx_width=lp_idx_ref.width,
                    idx_n_blocks=lp_idx_ref.n_blocks,
                    idx_d=128,
                )
                self.assertTrue(ok_b)
        self.assertTrue(torch.equal(lp_kv_got.flat, lp_kv_ref.flat))
        self.assertTrue(torch.equal(lp_idx_got.flat, lp_idx_ref.flat))

        # 2) PagedHy4Cache._scatter_cp_packed & get_cp_indexer_groups parity across B=3 + padding
        args = _mini_args(n_layers=2, heads=2, swa_heads=2, layer_types=["sliding_attention", "indexed_attention"])
        kv_cache = build_paged_test_cache(args, tokens_per_block=8, num_blocks=64, device="cuda")
        attn = build_paged_test_attention_inputs([128, 128, 128], tokens_per_block=8, device="cuda")
        plan = CpPrefillPlan(
            cp_ctx=None,
            B_req=3,
            req_ranges=((0, 20, 10, 30), (20, 0, 5, 5), (20, 35, 16, 51)),
            req_totals=(30, 5, 51),
            req_segs=(
                (_CpSeg(0, 0, 10, 10, 10, 20), _CpSeg(0, 15, 25, 20, 10, 30)),
                (),
                (_CpSeg(2, 30, 65, 16, 35, 51),),
            ),
        )
        starts = torch.tensor([10, 5, 16], dtype=torch.long, device=device)
        cache = PagedHy4Cache(args, kv_cache, attn, starts, 1, device, cp_plan=plan)
        with torch.inference_mode():
            t_req, t_pos, t_grp, t_real, all_real = cache.get_cp_ragged_attn_meta(70, ratio=4)
            grp_info = cache.get_cp_indexer_groups(70, ratio=4)
        self.assertFalse(all_real)
        self.assertEqual(int(t_real.sum().item()), 55)
        self.assertTrue(torch.equal(t_pos[0:10], torch.arange(10, 20, device=device)))
        self.assertTrue(torch.equal(t_pos[15:25], torch.arange(20, 30, device=device)))
        self.assertTrue(torch.equal(t_pos[30:65], torch.arange(16, 51, device=device)))
        self.assertEqual(int(t_real[10:15].sum().item()), 0)
        self.assertEqual(int(t_real[65:70].sum().item()), 0)
        self.assertFalse(grp_info["uniform"])
        self.assertEqual(len(grp_info["groups"]), 1)

        # 3) Skewed group scatter_ragged_phys_topk parity
        out_idx = torch.full((70, 64), -1, dtype=torch.int32, device=device)
        out_len = torch.ones((70,), dtype=torch.int32, device=device)
        g0 = grp_info["groups"][0]
        m_g = int(g0["b_g"]) * int(g0["s_max_g"])
        fake_src_idx = torch.arange(m_g * 64, dtype=torch.int32, device=device).view(m_g, 64)
        fake_src_len = torch.arange(1, m_g + 1, dtype=torch.int32, device=device)
        with torch.inference_mode():
            pk.scatter_ragged_phys_topk(fake_src_idx, fake_src_len, g0["scatter_dst_1d"], out_idx, out_len)
        self.assertTrue(torch.equal(out_len[0:10], fake_src_len[0:10]))
        self.assertTrue(torch.equal(out_len[15:25], fake_src_len[10:20]))
        self.assertTrue(torch.equal(out_len[30:65], fake_src_len[int(g0["s_max_g"]) : int(g0["s_max_g"]) + 35]))



@unittest.skipUnless(_CUDA, "requires CUDA")
class SwaPrefixEvictionTest(unittest.TestCase):
    """Comprehensive SWA evicted prefix (-1) verification across validate_tag_once,
    _LayerPool read/write/pad-divert, prefill, CP prefill, decode, and verify
    at seq_len > 640 (768), 2048, and 65536."""

    def _build_swa_layer(self, device, *, sliding_window=512):
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.utils.model_weight import W

        args = Hy4Args(
            n_layers=1,
            dim=256,
            q_lora_rank=512,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=4,
            swa_heads=4,
            layer_types=["sliding_attention"],
            mlp_layer_types=["dense"],
            sliding_window=sliding_window,
            engram_layer_ids=[],
        )
        rope = Hy4Rope(args)
        lw = {
            W.hy4_q_a_w: (torch.randn(512, 256, device=device) * 0.04).to(torch.bfloat16),
            W.mla_q_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_q_b_w: (torch.randn(4 * 256, 512, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_kv_a_w: (torch.randn(576, 256, device=device) * 0.04).to(torch.bfloat16),
            W.mla_kv_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_kv_kc: (torch.randn(4 * 192 * 512, device=device) * 0.03).to(torch.bfloat16),
            W.hy4_kv_vc: (torch.randn(4 * 256 * 512, device=device) * 0.03).to(torch.bfloat16),
            W.hy4_gate_w: (torch.randn(4 * 256, 256, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_o_w: (torch.randn(256, 4 * 256, device=device) * 0.04).to(torch.bfloat16),
            W.hy4_post_proj_norm: torch.ones(256, device=device, dtype=torch.bfloat16),
            W.hy4_attn_sink: torch.zeros(4, device=device, dtype=torch.float32),
        }
        return args, Hy4GatedMla(args, lw, 0, rope)

    def test_validate_and_read_write_with_evicted_prefix_blocks(self):
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache, _LayerPool

        device = torch.device("cuda")
        torch.manual_seed(41)
        seq = 128
        tail = 5
        args, _ = self._build_swa_layer(device, sliding_window=512)
        kv_cache = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=12, device=str(device))
        for grp in kv_cache.get_layer_cache_groups(0):
            grp.kv_cache_base.normal_(0, 0.2)

        for seq_len in (768, 2048, 65536):
            n_cols = seq_len // seq
            tbl = torch.full((1, n_cols), -1, dtype=torch.int32, device=device)
            tbl[0, -tail:] = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32, device=device)
            attn_ok = {
                "swa_kv": _FakeAttn(
                    kv_cache_kernel_block_id_device=tbl,
                    kv_cache_kernel_block_id=tbl.cpu(),
                    is_prefill=True,
                )
            }
            # Decode validate_tag_once at seq_len - 1 succeeds with -1 evicted prefix
            # (CPU fast path returns False when host table is present; GPU path returns True).
            c_dec = PagedHy4Cache(args, kv_cache, attn_ok, seq_len - 1, 1, device)
            p_dec = c_dec._pool(0, "swa_kv")
            self.assertFalse(c_dec.swa_needs_cur_kv(0))
            self.assertFalse(c_dec.validate_tag_once(0, "swa_kv", p_dec))
            c_gpu = PagedHy4Cache(
                args,
                kv_cache,
                {"swa_kv": _FakeAttn(kv_cache_kernel_block_id_device=tbl, kv_cache_kernel_block_id=None, is_prefill=True)},
                seq_len - 1,
                1,
                device,
            )
            self.assertTrue(c_gpu.validate_tag_once(0, "swa_kv", c_gpu._pool(0, "swa_kv")))

            # Missing block inside active tail raises HY4_PAGED_BLOCK_ID
            bad_tail_tbl = tbl.clone()
            bad_tail_tbl[0, -2] = -1
            c_bad_tail = PagedHy4Cache(
                args,
                kv_cache,
                {"swa_kv": _FakeAttn(kv_cache_kernel_block_id_device=bad_tail_tbl, kv_cache_kernel_block_id=bad_tail_tbl.cpu())},
                seq_len - 1,
                1,
                device,
            )
            with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
                c_bad_tail.validate_tag_once(0, "swa_kv", c_bad_tail._pool(0, "swa_kv"))

            # Corrupt -2 in prefix or OOB block id raises HY4_PAGED_BLOCK_ID
            bad_pfx_tbl = tbl.clone()
            bad_pfx_tbl[0, 0] = -2
            c_bad_pfx = PagedHy4Cache(
                args,
                kv_cache,
                {"swa_kv": _FakeAttn(kv_cache_kernel_block_id_device=bad_pfx_tbl, kv_cache_kernel_block_id=bad_pfx_tbl.cpu())},
                seq_len - 1,
                1,
                device,
            )
            with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
                c_bad_pfx.validate_tag_once(0, "swa_kv", c_bad_pfx._pool(0, "swa_kv"))

            # Prefill S > tail * seq detects evicted prefix in window
            c_pre = PagedHy4Cache(args, kv_cache, attn_ok, 0, seq_len, device)
            self.assertTrue(c_pre.swa_needs_cur_kv(0))

            # Triton vs Python read parity with table[:, 0] == -1 & right-padding
            tbl_b2 = torch.full((2, n_cols), -1, dtype=torch.int32, device=device)
            tbl_b2[0, -tail:] = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32, device=device)
            tbl_b2[1, -tail:] = torch.tensor([6, 7, 8, 9, 10], dtype=torch.int32, device=device)
            lp_evicted = _LayerPool("swa_kv", kv_cache.get_layer_cache_groups(0)[0], tbl_b2, 576)
            unevicted_tbl = tbl_b2.clamp_min(0)
            lp_full = _LayerPool("swa_kv", kv_cache.get_layer_cache_groups(0)[0], unevicted_tbl, 576)
            r_starts = torch.tensor([seq_len - 400, seq_len - 512], dtype=torch.long, device=device)
            r_ends = torch.tensor([seq_len - 100, seq_len], dtype=torch.long, device=device)
            with torch.inference_mode():
                got_triton = lp_evicted.read(r_starts, r_ends, 512, validate=True)
                ref_triton = lp_full.read(r_starts, r_ends, 512, validate=True)
                with patch.object(pk, "_paged_gate", lambda *a, **k: False):
                    got_py = lp_evicted.read(r_starts, r_ends, 512, validate=True)
            self.assertTrue(torch.equal(got_triton, ref_triton))
            self.assertTrue(torch.equal(got_triton, got_py))

    def test_prefill_cp_decode_verify_match_unevicted_bit_exact(self):
        from rtp_llm.models_py.modules.hy4flash.paged import CpPrefillPlan, PagedHy4Cache

        device = torch.device("cuda")
        torch.manual_seed(42)
        seq = 128
        tail = 5
        args, mod = self._build_swa_layer(device, sliding_window=512)

        def _verify_decode_steps(step_start, kv_a, attn_a, kv_b, attn_b, *, amp):
            for dec_len in (1, 6):
                dec_hidden = (torch.randn(1, dec_len, 256, device=device) * amp).to(torch.bfloat16)
                dec_pos = (
                    torch.arange(step_start, step_start + dec_len, dtype=torch.long, device=device)
                    .view(1, 1, dec_len)
                    .expand(3, 1, dec_len)
                )
                for use_flash in (True, False):
                    mod.use_flash_mla_decode = use_flash
                    with torch.inference_mode():
                        ce = PagedHy4Cache(args, kv_a, attn_a, step_start, dec_len, device)
                        cr = PagedHy4Cache(args, kv_b, attn_b, step_start, dec_len, device)
                        de, _ = mod._forward_impl(dec_hidden, dec_pos, cache=ce, step_index_cache={})
                        dr, _ = mod._forward_impl(dec_hidden, dec_pos, cache=cr, step_index_cache={})
                    torch.testing.assert_close(de, dr, rtol=0, atol=0)
                mod.use_flash_mla_decode = True

        # 1) Full eager prefill (768, 2048) with evicted table[:, :-5] == -1 vs un-evicted cache
        for seq_len in (768, 2048):
            n_cols = seq_len // seq
            kv_ev = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=12, device=str(device))
            kv_ref = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=n_cols + 4, device=str(device))
            tbl_ev = torch.full((1, n_cols), -1, dtype=torch.int32, device=device)
            tbl_ev[0, -tail:] = torch.arange(1, tail + 1, dtype=torch.int32, device=device)
            tbl_ref = torch.arange(n_cols, dtype=torch.int32, device=device).view(1, n_cols)
            attn_ev = {"swa_kv": _FakeAttn(kv_cache_kernel_block_id_device=tbl_ev, kv_cache_kernel_block_id=tbl_ev.cpu(), is_prefill=True)}
            attn_ref = {"swa_kv": _FakeAttn(kv_cache_kernel_block_id_device=tbl_ref, kv_cache_kernel_block_id=tbl_ref.cpu(), is_prefill=True)}

            hidden = (torch.randn(1, seq_len, 256, device=device) * 0.25).to(torch.bfloat16)
            pos = torch.arange(seq_len, dtype=torch.long, device=device).view(1, 1, seq_len).expand(3, 1, seq_len)
            with torch.inference_mode():
                c_ev = PagedHy4Cache(args, kv_ev, attn_ev, 0, seq_len, device)
                c_ref = PagedHy4Cache(args, kv_ref, attn_ref, 0, seq_len, device)
                out_ev, _ = mod._forward_impl(hidden, pos, cache=c_ev, step_index_cache={})
                out_ref, _ = mod._forward_impl(hidden, pos, cache=c_ref, step_index_cache={})
            torch.testing.assert_close(out_ev, out_ref, rtol=0, atol=0)
            # Evicted tail pool blocks must hold exact same last tail*seq rows!
            ev_tail_rows = kv_ev.get_layer_cache_groups(0)[0].kv_cache_base[1 : tail + 1]
            ref_tail_rows = kv_ref.get_layer_cache_groups(0)[0].kv_cache_base[n_cols - tail : n_cols]
            self.assertTrue(torch.equal(ev_tail_rows, ref_tail_rows))

            # 2) Subsequent decode (S=1) and target verify (S=6) inside tail after prefix eviction
            _verify_decode_steps(seq_len - 64, kv_ev, attn_ev, kv_ref, attn_ref, amp=0.25)

        # 3) Long sequence 65536 (512 logical blocks) on a tiny 12-block SWA pool vs real 516-block un-evicted cache:
        #    chunked tail prefill with 502 evicted prefix blocks (-1), decode (S=1), verify (S=6), & CP write!
        seq_64k = 65536
        n_cols_64k = seq_64k // seq
        chunk = 5 * seq  # 640 tokens written at tail [65536-640, 65536)
        kv_ev64 = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=12, device=str(device))
        kv_ref64 = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=n_cols_64k + 4, device=str(device))
        # Seed 5 resident prefix tail blocks (cols 502..506) identically in both pools.
        for blk_i in range(5):
            seed_blk = (torch.randn(128, 576, device=device) * 0.2).to(torch.bfloat16)
            kv_ev64.get_layer_cache_groups(0)[0].kv_cache_base[blk_i + 1].copy_(seed_blk.reshape(-1))
            kv_ref64.get_layer_cache_groups(0)[0].kv_cache_base[502 + blk_i].copy_(seed_blk.reshape(-1))

        tbl_ev64 = torch.full((1, n_cols_64k), -1, dtype=torch.int32, device=device)
        tbl_ev64[0, -10:] = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.int32, device=device)
        tbl_ref64 = torch.arange(n_cols_64k, dtype=torch.int32, device=device).view(1, n_cols_64k)
        attn_ev64 = {"swa_kv": _FakeAttn(kv_cache_kernel_block_id_device=tbl_ev64, kv_cache_kernel_block_id=tbl_ev64.cpu(), is_prefill=True)}
        attn_ref64 = {"swa_kv": _FakeAttn(kv_cache_kernel_block_id_device=tbl_ref64, kv_cache_kernel_block_id=tbl_ref64.cpu(), is_prefill=True)}

        h_chunk = (torch.randn(1, chunk, 256, device=device) * 0.2).to(torch.bfloat16)
        start_ev64 = seq_64k - chunk  # 64896 (col 507); window reaches col 503 (resident!)
        pos_ev = torch.arange(start_ev64, start_ev64 + chunk, dtype=torch.long, device=device).view(1, 1, chunk).expand(3, 1, chunk)
        with torch.inference_mode():
            c64 = PagedHy4Cache(args, kv_ev64, attn_ev64, start_ev64, chunk, device)
            crf = PagedHy4Cache(args, kv_ref64, attn_ref64, start_ev64, chunk, device)
            out64, _ = mod._forward_impl(h_chunk, pos_ev, cache=c64, step_index_cache={})
            outrf, _ = mod._forward_impl(h_chunk, pos_ev, cache=crf, step_index_cache={})
        torch.testing.assert_close(out64, outrf, rtol=0, atol=0)
        _verify_decode_steps(seq_64k - 64, kv_ev64, attn_ev64, kv_ref64, attn_ref64, amp=0.2)

        # CP write_cp_full_kv_packed with S=2048 and table[:, :-5] == -1 skips null prefix cleanly
        kv_cp = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=12, device=str(device))
        n_cp = 2048 // seq
        tbl_cp = torch.full((1, n_cp), -1, dtype=torch.int32, device=device)
        tbl_cp[0, -tail:] = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32, device=device)
        attn_cp = {"swa_kv": _FakeAttn(kv_cache_kernel_block_id_device=tbl_cp, kv_cache_kernel_block_id=tbl_cp.cpu(), is_prefill=True)}
        cp_plan = CpPrefillPlan(
            cp_ctx=None,
            B_req=1,
            req_ranges=((0, 2048, 0, 2048),),
            req_totals=(2048,),
            req_segs=(),
        )
        packed_cp = (torch.randn(1, 2048, 576, device=device) * 0.2).to(torch.bfloat16)
        with torch.inference_mode():
            c_cp = PagedHy4Cache(args, kv_cp, attn_cp, torch.tensor([0], dtype=torch.long, device=device), 2048, device, cp_plan=cp_plan)
            swa_reqs = c_cp.write_cp_full_kv_packed(0, packed_cp, return_swa_req_kv=True)
        self.assertEqual(len(swa_reqs), 1)
        req_kv_eff, start_eff = swa_reqs[0]
        self.assertEqual(start_eff, 0)
        self.assertTrue(torch.equal(req_kv_eff, packed_cp[0]))
        cp_tail_got = kv_cp.get_layer_cache_groups(0)[0].kv_cache_base[1 : tail + 1].view(tail * seq, 576)
        self.assertTrue(torch.equal(cp_tail_got, packed_cp[0, -tail * seq :]))

    def test_swa_real_engine_3d_and_2d_pool_layout_eviction_parity(self):
        """Real engine 3-D [blocks, seq, entry] and 2-D [blocks, row] SWA pools
        normalize zero-copy and match bit-for-bit across Triton reads/writes."""
        device = torch.device("cuda")
        torch.manual_seed(2029)
        seq = 128
        tail = 5
        seq_len = 768
        n_cols = seq_len // seq
        args, mod = self._build_swa_layer(device, sliding_window=512)

        kv_2d = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=12, device=str(device))
        base_2d = kv_2d.get_layer_cache_groups(0)[0].kv_cache_base
        base_3d = torch.zeros((12, seq, 576), dtype=torch.bfloat16, device=device)
        kv_3d_holder = SimpleNamespace(layer_id=0, tag="swa_kv", seq_size_per_block=seq, kv_cache_base=base_3d)
        kv_3d = SimpleNamespace(
            get_layer_cache_groups=lambda lid: [kv_3d_holder] if int(lid) == 0 else kv_2d.get_layer_cache_groups(lid),
            get_layer_cache=lambda lid, tag=None: kv_3d_holder if int(lid) == 0 else kv_2d.get_layer_cache(lid, tag),
        )

        # Reject invalid dims (1-D, 4-D) and non-contiguous 3-D tensors cleanly.
        tbl_dummy = torch.zeros((1, 1), dtype=torch.int32, device=device)
        for bad in (
            torch.zeros(128, dtype=torch.bfloat16, device=device),
            torch.zeros((2, 4, seq, 576), dtype=torch.bfloat16, device=device),
            base_3d.transpose(1, 2),
        ):
            with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_POOL_LAYOUT"):
                _LayerPool(
                    "swa_kv",
                    SimpleNamespace(layer_id=0, tag="swa_kv", seq_size_per_block=seq, kv_cache_base=bad),
                    tbl_dummy,
                    576,
                )

        # Verify uint8 3-D [blocks, seq, 656] FP8-style pool normalizes zero-copy too.
        u8_3d = torch.zeros((4, seq, 656), dtype=torch.uint8, device=device)
        lp_u8 = _LayerPool(
            "swa_kv",
            SimpleNamespace(layer_id=0, tag="swa_kv", seq_size_per_block=seq, kv_cache_base=u8_3d),
            tbl_dummy,
            656,
        )
        self.assertEqual(lp_u8.n_blocks, 4)
        self.assertEqual(lp_u8.row, seq * 656)
        self.assertEqual(lp_u8.flat.data_ptr(), u8_3d.data_ptr())

        # Bit-exact end-to-end forward parity with evicted prefix (-1) on 3-D vs 2-D pool.
        tbl_ev = torch.full((1, n_cols), -1, dtype=torch.int32, device=device)
        tbl_ev[0, -tail:] = torch.arange(1, tail + 1, dtype=torch.int32, device=device)
        attn_ev = {"swa_kv": _FakeAttn(kv_cache_kernel_block_id_device=tbl_ev, kv_cache_kernel_block_id=tbl_ev.cpu(), is_prefill=True)}
        hidden = (torch.randn(1, seq_len, 256, device=device) * 0.25).to(torch.bfloat16)
        pos = torch.arange(seq_len, dtype=torch.long, device=device).view(1, 1, seq_len).expand(3, 1, seq_len)
        with torch.inference_mode():
            c_2d = PagedHy4Cache(args, kv_2d, attn_ev, 0, seq_len, device)
            c_3d = PagedHy4Cache(args, kv_3d, attn_ev, 0, seq_len, device)
            out_2d, _ = mod._forward_impl(hidden, pos, cache=c_2d, step_index_cache={})
            out_3d, _ = mod._forward_impl(hidden, pos, cache=c_3d, step_index_cache={})
        torch.testing.assert_close(out_3d, out_2d, rtol=0, atol=0)
        self.assertTrue(torch.equal(base_3d.view(12, -1), base_2d))


    def test_fp8_kv_656b_kernels_cp_pack_fused_write_and_bridge(self):
        """Native 656 B FP8 KV container across paged_kernels, fused_kv_write,
        and PagedHy4Cache (write, read, read_indices, CP scatter, BF16 parity)."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from rtp_llm.models_py.modules.hy4flash import fused_kv_write, paged_kernels

        device = torch.device("cuda")
        torch.manual_seed(91)

        # 1) Exact pack_mla_kv_fp8 / unpack_mla_kv_fp8 vs reference UE8M0 math.
        B, S = 2, 19
        lat = (torch.randn((B, S, 512), device=device) * 0.6).to(torch.bfloat16)
        rp = (torch.randn((B, S, 64), device=device) * 0.4).to(torch.bfloat16)
        packed_u8 = paged_kernels.pack_mla_kv_fp8(lat, rp)
        self.assertEqual(packed_u8.dtype, torch.uint8)
        self.assertEqual(tuple(packed_u8.shape), (B, S, 656))
        unpacked = paged_kernels.unpack_mla_kv_fp8(packed_u8)
        self.assertEqual(unpacked.dtype, torch.bfloat16)
        self.assertEqual(tuple(unpacked.shape), (B, S, 576))
        self.assertTrue(torch.equal(unpacked[..., 512:], rp))
        # UE8M0 powers-of-two scales preserved in bytes 512..528 (4 fp32 scales).
        sc_f32 = packed_u8.view(-1, 656)[:, 512:528].view(torch.float32)
        exp_bits = (sc_f32.view(torch.int32) & 0x7F800000) == sc_f32.view(torch.int32)
        self.assertTrue(bool((exp_bits | (sc_f32 == 0)).all()))
        cos_lat = float(
            torch.nn.functional.cosine_similarity(
                unpacked[..., :512].float().reshape(-1), lat.float().reshape(-1), dim=0
            ).item()
        )
        self.assertGreater(cos_lat, 0.999)

        # 2) _LayerPool(uint8, entry=656) write / read / read_indices roundtrip.
        seq, n_blocks, width = 16, 16, 4
        pool_u8 = torch.zeros((n_blocks, seq * 656), dtype=torch.uint8, device=device)
        tbl = torch.arange(B * width, dtype=torch.int32, device=device).view(B, width)

        class _U8Holder:
            def __init__(self):
                self.layer_id = 0
                self.seq_size_per_block = seq
                self.kv_cache_base = pool_u8

        lp_fp8 = _LayerPool("hy_kv", _U8Holder(), tbl, 656)
        self.assertTrue(lp_fp8.is_fp8)
        starts = torch.tensor([5, 9], dtype=torch.long, device=device)
        with torch.inference_mode():
            lp_fp8.write_pair(starts, lat, rp, validate=True)
            k_tot = 9 + S
            got_all = lp_fp8.read(
                torch.zeros(B, dtype=torch.long, device=device),
                starts + S,
                k_tot,
                validate=True,
            )
            idx_q = torch.tensor([[3, 5, 11, 20, -1], [0, 9, 15, 27, 4]], dtype=torch.int32, device=device)
            got_idx = lp_fp8.read_indices(
                idx_q,
                torch.full((B,), k_tot, dtype=torch.long, device=device),
                validate=True,
            )
        for b_i in range(B):
            st = int(starts[b_i].item())
            torch.testing.assert_close(
                got_all[b_i, st : st + S], unpacked[b_i], rtol=0, atol=0
            )
        # Indexed positions mapped to starts+offset match unpacked bit-exact; -1 zeroes out.
        self.assertTrue(torch.equal(got_idx[0, 1], unpacked[0, 0]))
        self.assertTrue(torch.equal(got_idx[0, 3], unpacked[0, 15]))
        self.assertEqual(float(got_idx[0, 4].abs().max().item()), 0.0)
        self.assertTrue(torch.equal(got_idx[1, 1], unpacked[1, 0]))
        self.assertTrue(torch.equal(got_idx[1, 3], unpacked[1, 18]))

        # 3) CP packed BF16 transport (328 + 128 = 456 bf16) -> paged_write_packed_cp
        S_cp = 75
        lat_cp = (torch.randn((S_cp, 512), device=device) * 0.5).to(torch.bfloat16)
        rp_cp = (torch.randn((S_cp, 64), device=device) * 0.5).to(torch.bfloat16)
        idx_cp = (torch.randn((S_cp, 128), device=device) * 0.3).to(torch.bfloat16)
        cp_pool = torch.zeros((n_blocks, seq * 656), dtype=torch.uint8, device=device)
        cp_idx_pool = torch.zeros((n_blocks, seq * 128), dtype=torch.bfloat16, device=device)
        cp_tbl = torch.arange(8, dtype=torch.int32, device=device).view(1, 8)
        cp_st = paged_kernels.scalar_i64_triton(19, device)
        with torch.inference_mode():
            cp_packed_kv = paged_kernels.pack_mla_kv_cp_bf16(lat_cp, rp_cp, idx_cp)
            self.assertEqual(tuple(cp_packed_kv.shape), (S_cp, 328 + 128))
            self.assertEqual(cp_packed_kv.dtype, torch.bfloat16)
            ok = paged_kernels.paged_write_packed_cp(
                cp_packed_kv,
                cp_st,
                cp_tbl,
                cp_pool.view(-1),
                seq,
                seq * 656,
                8,
                n_blocks,
                512,
                64,
                idx_table=cp_tbl,
                idx_pool_flat=cp_idx_pool.view(-1),
                idx_seq=seq,
                idx_row=seq * 128,
                idx_width=8,
                idx_n_blocks=n_blocks,
                idx_d=128,
            )
            self.assertTrue(ok)
            cp_deq = paged_kernels.paged_read(
                cp_pool.view(-1),
                cp_st,
                None,
                cp_tbl,
                S_cp,
                seq,
                seq * 656,
                8,
                n_blocks,
                656,
                None,
                validate=False,
            ).squeeze(0)
            cp_idx_read = paged_kernels.paged_read(
                cp_idx_pool.view(-1),
                cp_st,
                None,
                cp_tbl,
                S_cp,
                seq,
                seq * 128,
                8,
                n_blocks,
                128,
                None,
                validate=False,
            ).squeeze(0)
        torch.testing.assert_close(
            cp_deq, paged_kernels.unpack_mla_kv_fp8(paged_kernels.pack_mla_kv_fp8(lat_cp, rp_cp)), rtol=0, atol=0
        )
        torch.testing.assert_close(cp_idx_read, idx_cp, rtol=0, atol=0)

        # 4) fused_qkv_norm_rope_paged_write (FP8_KV=True + dual indexer) &
        #    fused_qkv_norm_rope(..., fp8_kv=True) vs BF16 + unpack parity.
        q_lora, kv_lora, rope_dim, idx_dim = 512, 512, 64, 128
        S_f = 13
        qkv_all = (torch.randn((B, S_f, q_lora + kv_lora + rope_dim + idx_dim), device=device) * 0.4).to(torch.bfloat16)
        q_ln = torch.ones((q_lora,), dtype=torch.bfloat16, device=device)
        kv_ln = torch.ones((kv_lora,), dtype=torch.bfloat16, device=device)
        idx_ln = torch.ones((idx_dim,), dtype=torch.bfloat16, device=device)
        cos = torch.randn((B, S_f, rope_dim), dtype=torch.float32, device=device)
        sin = torch.randn((B, S_f, rope_dim), dtype=torch.float32, device=device)

        f_kv_pool = torch.zeros((n_blocks, seq * 656), dtype=torch.uint8, device=device)
        f_idx_pool = torch.zeros((n_blocks, seq * 128), dtype=torch.bfloat16, device=device)
        f_flags = torch.zeros((B,), dtype=torch.int32, device=device)
        f_iflags = torch.zeros((B,), dtype=torch.int32, device=device)
        f_starts = torch.tensor([2, 6], dtype=torch.long, device=device)
        with torch.inference_mode():
            q_out = fused_kv_write.fused_qkv_norm_rope_paged_write(
                qkv_all,
                q_ln,
                kv_ln,
                cos,
                sin,
                f_kv_pool.view(-1),
                f_starts,
                tbl,
                f_flags,
                q_lora=q_lora,
                kv_lora=kv_lora,
                rope_dim=rope_dim,
                seq=seq,
                row_stride=seq * 656,
                n_blocks=n_blocks,
                eps=1e-6,
                validate=True,
                idx_k_offset=q_lora + kv_lora + rope_dim,
                idx_k_ln=idx_ln,
                idx_pool_flat=f_idx_pool.view(-1),
                idx_table=tbl,
                idx_flags=f_iflags,
                idx_seq=seq,
                idx_row_stride=seq * 128,
                idx_n_blocks=n_blocks,
            )
            self.assertIsNotNone(q_out)
            self.assertFalse(bool(f_flags.any()))
            self.assertFalse(bool(f_iflags.any()))

            q_cp, cp_packed_fused = fused_kv_write.fused_qkv_norm_rope(
                qkv_all,
                q_ln,
                kv_ln,
                cos,
                sin,
                q_lora=q_lora,
                kv_lora=kv_lora,
                rope_dim=rope_dim,
                eps=1e-6,
                idx_k_ln=idx_ln,
                idx_src_off=q_lora + kv_lora + rope_dim,
                idx_dim=idx_dim,
                fp8_kv=True,
            )
            self.assertEqual(tuple(cp_packed_fused.shape), (B, S_f, 328 + idx_dim))
            torch.testing.assert_close(q_cp, q_out, rtol=0, atol=0)

            # Dequantize fused paged write & fused CP output and compare against BF16 fused norm+rope.
            bf_q_ref, bf_kv_ref = fused_kv_write.fused_qkv_norm_rope(
                qkv_all,
                q_ln,
                kv_ln,
                cos,
                sin,
                q_lora=q_lora,
                kv_lora=kv_lora,
                rope_dim=rope_dim,
                eps=1e-6,
                idx_k_ln=idx_ln,
                idx_src_off=q_lora + kv_lora + rope_dim,
                idx_dim=idx_dim,
                fp8_kv=False,
            )
            torch.testing.assert_close(q_out, bf_q_ref, rtol=0, atol=0)
            deq_fused_paged = paged_kernels.paged_read(
                f_kv_pool.view(-1),
                f_starts,
                f_starts + S_f,
                tbl,
                S_f,
                seq,
                seq * 656,
                width,
                n_blocks,
                656,
                None,
                validate=False,
            )
            deq_fused_cp = paged_kernels.unpack_mla_kv_fp8(cp_packed_fused[..., :328])
            torch.testing.assert_close(deq_fused_paged, deq_fused_cp, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(deq_fused_cp[..., 512:], bf_kv_ref[..., 512:576], rtol=0, atol=0)
            self.assertGreater(
                float(
                    torch.nn.functional.cosine_similarity(
                        deq_fused_cp[..., :512].float().reshape(-1),
                        bf_kv_ref[..., :512].float().reshape(-1),
                        dim=0,
                    ).item()
                ),
                0.999,
            )
            torch.testing.assert_close(cp_packed_fused[..., 328:], bf_kv_ref[..., 576:], rtol=0, atol=0)

        # 5) Real PagedHy4Cache fail-loud check: rejecting mismatched pool dtype.
        bad_args = _mini_args(kv_lora_rank=512, qk_rope=64, fp8_kv_cache=True)
        bad_kv = build_paged_test_cache(
            _mini_args(kv_lora_rank=512, qk_rope=64, fp8_kv_cache=False),
            tokens_per_block=8,
            num_blocks=8,
            device="cuda",
        )
        attn_ok = {
            t: _FakeAttn(
                kv_cache_kernel_block_id=torch.arange(4, dtype=torch.int32).view(1, 4),
                kv_cache_kernel_block_id_device=torch.arange(4, dtype=torch.int32, device=device).view(1, 4),
            )
            for t in ("hy_kv", "indexer_kv", "swa_kv")
        }
        bad_bridge = PagedHy4Cache(bad_args, bad_kv, attn_ok, 0, 8, device)
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_POOL_LAYOUT"):
            bad_bridge._pool(0, "hy_kv")
        for g in bad_kv.get_layer_cache_groups(0):
            if g.tag in ("hy_kv", "swa_kv"):
                g.kv_cache_base = torch.zeros((8, 8 * 656), dtype=torch.bfloat16, device=device)
        bad_bridge_dtype = PagedHy4Cache(bad_args, bad_kv, attn_ok, 0, 8, device)
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_POOL_DTYPE"):
            bad_bridge_dtype._pool(0, "hy_kv")

    def test_fp8_swa_eviction_allow_null_and_cp_return_swa_reqs(self):
        """656 B uint8 FP8 KV works end-to-end with SWA evicted prefix (-1):
        write_pair(allow_null=True) in both Triton & Python, _LayerPool.read
        tail-divert under validate=True, and write_cp_full_kv(return_swa_req_kv=True)."""
        if not _CUDA:
            self.skipTest("CUDA unavailable")
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.paged import CpPrefillPlan

        device = torch.device("cuda")
        torch.manual_seed(92)
        seq, tail, n_blocks = 16, 4, 10
        seq_len = 128  # 8 blocks -> prefix cols [0..3] evicted (-1)
        n_cols = seq_len // seq
        args = Hy4Args(
            n_layers=1,
            dim=128,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=4,
            swa_heads=4,
            layer_types=["sliding_attention"],
            mlp_layer_types=["dense"],
            sliding_window=48,
            engram_layer_ids=[],
            fp8_kv_cache=True,
        )
        tbl = torch.full((1, n_cols), -1, dtype=torch.int32, device=device)
        tbl[0, -tail:] = torch.arange(1, tail + 1, dtype=torch.int32, device=device)

        kv_triton = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=n_blocks, device=str(device))
        kv_py = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=n_blocks, device=str(device))
        lp_tri = _LayerPool("swa_kv", kv_triton.get_layer_cache_groups(0)[0], tbl, 656)
        lp_py = _LayerPool("swa_kv", kv_py.get_layer_cache_groups(0)[0], tbl, 656)

        starts = torch.zeros(1, dtype=torch.long, device=device)
        lat = (torch.randn(1, seq_len, 512, device=device) * 0.25).to(torch.bfloat16)
        rp = (torch.randn(1, seq_len, 64, device=device) * 0.25).to(torch.bfloat16)
        with torch.inference_mode():
            lp_tri.write_pair(starts, lat, rp, validate=True, allow_null=True)
            with patch.object(pk, "_paged_gate", lambda *a, **k: False):
                lp_py.write_pair(starts, lat, rp, validate=True, allow_null=True)
        self.assertTrue(torch.equal(lp_tri.flat, lp_py.flat))

        r_starts = torch.tensor([seq_len - 40], dtype=torch.long, device=device)
        r_ends = torch.tensor([seq_len], dtype=torch.long, device=device)
        with torch.inference_mode():
            got_tri = lp_tri.read(r_starts, r_ends, 64, validate=True)
            with patch.object(pk, "_paged_gate", lambda *a, **k: False):
                got_py = lp_py.read(r_starts, r_ends, 64, validate=True)
        self.assertTrue(torch.equal(got_tri[:, :40], got_py[:, :40]))
        expected_tail = pk.unpack_mla_kv_fp8(pk.pack_mla_kv_fp8(lat, rp))
        torch.testing.assert_close(got_tri[:, :40], expected_tail[:, -40:], rtol=0, atol=0)

        # CP write_cp_full_kv with return_swa_req_kv=True on 656B uint8 swa_kv + evicted prefix
        kv_cp = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=n_blocks, device=str(device))
        attn_cp = {"swa_kv": _FakeAttn(kv_cache_kernel_block_id_device=tbl, kv_cache_kernel_block_id=tbl.cpu(), is_prefill=True)}
        cp_plan = CpPrefillPlan(
            cp_ctx=None,
            B_req=1,
            req_ranges=((0, seq_len, 0, seq_len),),
            req_totals=(seq_len,),
            req_segs=(),
        )
        with torch.inference_mode():
            c_cp = PagedHy4Cache(args, kv_cp, attn_cp, starts, seq_len, device, cp_plan=cp_plan)
            swa_reqs = c_cp.write_cp_full_kv(0, lat, rp, return_swa_req_kv=True)
        self.assertEqual(len(swa_reqs), 1)
        req_kv_eff, start_eff = swa_reqs[0]
        self.assertEqual(start_eff, 0)
        self.assertEqual(req_kv_eff.dtype, torch.bfloat16)
        self.assertEqual(tuple(req_kv_eff.shape), (seq_len, 576))
        torch.testing.assert_close(req_kv_eff, expected_tail[0], rtol=0, atol=0)
        cp_tail_u8 = kv_cp.get_layer_cache_groups(0)[0].kv_cache_base[1 : tail + 1].view(tail * seq, 656)
        self.assertTrue(torch.equal(cp_tail_u8, pk.pack_mla_kv_fp8(lat, rp)[0, -tail * seq :]))

    def test_indexer_kv_132b_fp8_roundtrip_and_cp_ragged(self):
        """132B uint8 indexer_kv packs/unpacks identically across Triton & PyTorch,
        serves _LayerPool write/write_pair/read/read_indices, fused_kv_write,
        and ragged CP scatter with 656B KV."""
        if not _CUDA:
            self.skipTest("CUDA unavailable")
        from rtp_llm.models_py.modules.hy4flash import fused_kv_write
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.paged import (
            CpPrefillPlan,
            PagedHy4Cache,
            _CpSeg,
        )

        device = torch.device("cuda")
        torch.manual_seed(141)
        B, S, seq, n_blocks = 2, 16, 16, 12
        x = (torch.randn(B, S, 128, device=device) * 0.5).to(torch.bfloat16)
        p_u8 = pk.pack_indexer_kv_fp8(x)
        self.assertEqual(p_u8.dtype, torch.uint8)
        self.assertEqual(tuple(p_u8.shape), (B, S, 132))
        x_back = pk.unpack_indexer_kv_fp8(p_u8)
        self.assertGreater(
            float(torch.nn.functional.cosine_similarity(x.float().reshape(-1), x_back.float().reshape(-1), dim=0)),
            0.998,
        )

        idx_tbl = torch.arange(B * 4, dtype=torch.int32, device=device).view(B, 4)
        idx_pool_buf = torch.zeros((n_blocks, seq * 132), dtype=torch.uint8, device=device)
        idx_grp = SimpleNamespace(layer_id=0, seq_size_per_block=seq, tag="indexer_kv", kv_cache_base=idx_pool_buf)
        lp_idx = _LayerPool("indexer_kv", idx_grp, idx_tbl, 132)
        starts = torch.zeros(B, dtype=torch.long, device=device)
        with torch.inference_mode():
            lp_idx.write_pair(starts, x, None, validate=True)
            read_back = lp_idx.read(starts, torch.full((B,), S, dtype=torch.long, device=device), S, validate=True)
        torch.testing.assert_close(read_back, x_back, rtol=1e-3, atol=1e-3)

        # CP ragged scatter with 656B KV + 132B indexer_kv
        args = Hy4Args(
            n_layers=1,
            dim=128,
            q_lora_rank=512,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=32,
            swa_heads=64,
            layer_types=["indexed_attention"],
            mlp_layer_types=["dense"],
            engram_layer_ids=[],
            fp8_kv_cache=True,
        )
        args.kv_cache_spec_descs_use_fp8_indexer = True
        kv_base = torch.zeros((n_blocks, seq * 656), dtype=torch.uint8, device=device)
        idx_base = torch.zeros((n_blocks, seq * 132), dtype=torch.uint8, device=device)
        kv_tbl = torch.arange(B * 4, dtype=torch.int32, device=device).view(B, 4)
        k_groups = [
            SimpleNamespace(layer_id=0, seq_size_per_block=seq, tag="hy_kv", kv_cache_base=kv_base),
            SimpleNamespace(layer_id=0, seq_size_per_block=seq, tag="indexer_kv", kv_cache_base=idx_base),
        ]
        kvc = SimpleNamespace(get_layer_cache_groups=lambda _lid: k_groups)
        attn_in = {
            "hy_kv": _FakeAttn(kv_cache_kernel_block_id_device=kv_tbl, kv_cache_kernel_block_id=kv_tbl.cpu(), is_prefill=True),
            "indexer_kv": _FakeAttn(kv_cache_kernel_block_id_device=kv_tbl, kv_cache_kernel_block_id=kv_tbl.cpu(), is_prefill=True),
        }
        cp_plan = CpPrefillPlan(
            cp_ctx=None,
            B_req=2,
            req_ranges=((0, S, 0, S), (S, S, 0, S)),
            req_totals=(S, S),
            req_segs=((_CpSeg(0, 0, S, 0, S, S),), (_CpSeg(1, S, 2 * S, 0, S, S),)),
        )
        c_rag = PagedHy4Cache(args, kvc, attn_in, starts, 2 * S, device, cp_plan=cp_plan)
        lat = (torch.randn(1, 2 * S, 512, device=device) * 0.25).to(torch.bfloat16)
        rp = (torch.randn(1, 2 * S, 64, device=device) * 0.25).to(torch.bfloat16)
        tk = x.reshape(1, 2 * S, 128)
        with torch.inference_mode():
            c_rag.write_cp_full_kv(0, lat, rp, tk)
            tk_r0 = c_rag.read_req_indexer(0, 0, 0, S)
            tk_r1 = c_rag.read_req_indexer(0, 1, 0, S)
        torch.testing.assert_close(tk_r0, x_back[:1], rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(tk_r1, x_back[1:2], rtol=1e-3, atol=1e-3)

        # fused_kv_write with 132B fp8_idx_k
        q_ln = torch.ones(512, device=device, dtype=torch.bfloat16)
        kv_ln = torch.ones(512, device=device, dtype=torch.bfloat16)
        ik_ln = torch.ones(128, device=device, dtype=torch.bfloat16)
        qkv = (torch.randn(1, 8, 512 + 576 + 16 + 128, device=device) * 0.2).to(torch.bfloat16)
        cos = torch.ones(1, 8, 64, device=device, dtype=torch.float32)
        sin = torch.zeros(1, 8, 64, device=device, dtype=torch.float32)
        with torch.inference_mode():
            _, packed_out = fused_kv_write.fused_qkv_norm_rope(
                qkv, q_ln, kv_ln, cos, sin,
                q_lora=512, kv_lora=512, rope_dim=64, eps=1e-6,
                idx_k_ln=ik_ln, idx_src_off=512 + 576 + 16, idx_dim=128,
                fp8_kv=True, fp8_idx_k=True,
            )
        self.assertEqual(tuple(packed_out.shape), (1, 8, 328 + 66))



class MultimodalChunkedPrefillTest(unittest.TestCase):
    def test_multimodal_chunked_prefill_matches_full_prefill(self):
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs
        def _clone_mw(src):
            dst = ModelWeights(len(src.weights), src.device, src._dtype)
            dst.global_weights = dict(src.global_weights)
            dst.weights = [dict(lw) for lw in src.weights]
            return dst
        def _make_dfly_weights(d_args, dev):
            mw = ModelWeights(d_args.n_layers, dev, torch.bfloat16)
            gw = mw.global_weights
            gw[W.embedding] = _r(d_args.vocab_size, d_args.dim).to(torch.bfloat16).to(dev)
            gw[W.final_ln_gamma] = torch.ones(d_args.dim, device=dev)
            gw[W.lm_head] = _r(d_args.vocab_size, d_args.dim).to(torch.bfloat16).to(dev)
            gw[W.hy4_dfly_fusion_eh_proj] = _r(d_args.dim, 2 * d_args.dim).to(torch.bfloat16).to(dev)
            gw[W.hy4_dfly_fusion_enorm] = torch.ones(d_args.dim, device=dev)
            gw[W.hy4_dfly_fusion_hnorm] = torch.ones(d_args.dim, device=dev)
            gw[W.hy4_dfly_fusion_gate] = _r(d_args.dim).to(dev)
            gw[W.hy4_dfly_corr_gate] = _r(64, 2 * d_args.dim).to(torch.bfloat16).to(dev)
            gw[W.hy4_dfly_corr_up] = _r(64, 2 * d_args.dim).to(torch.bfloat16).to(dev)
            gw[W.hy4_dfly_corr_down] = _r(d_args.dim, 64).to(torch.bfloat16).to(dev)
            gw[W.hy4_dfly_corr_hidden_norm] = torch.ones(d_args.dim, device=dev)
            gw[W.hy4_dfly_corr_embed_norm] = torch.ones(d_args.dim, device=dev)
            gw[W.hy4_dfly_conf_w] = _r(1, d_args.dim).to(torch.bfloat16).to(dev)
            gw[W.hy4_dfly_conf_b] = _r(1).to(dev)
            def _fp8(out_d, in_d):
                kernel = _r(out_d, in_d).to(torch.float8_e4m3fn).to(dev)
                scale = _r(max(1, out_d // 128), max(1, in_d // 128)).to(torch.bfloat16).to(dev)
                return kernel, scale
            for layer_id in range(d_args.n_layers):
                raw = mw.weights[layer_id]
                heads = d_args.heads_for(layer_id)
                qk = d_args.qk_nope + d_args.qk_rope
                raw[W.hy4_q_a_w] = _r(d_args.q_lora_rank, d_args.dim).to(torch.bfloat16).to(dev)
                raw[W.mla_q_a_ln_gamma] = torch.ones(d_args.q_lora_rank, device=dev)
                raw[W.hy4_kv_a_w] = _r(d_args.kv_lora_rank + d_args.qk_rope, d_args.dim).to(torch.bfloat16).to(dev)
                raw[W.mla_kv_a_ln_gamma] = torch.ones(d_args.kv_lora_rank, device=dev)
                raw[W.hy4_kv_kc] = _r(heads * d_args.qk_nope * d_args.kv_lora_rank).to(torch.bfloat16).to(dev)
                raw[W.hy4_kv_vc] = _r(heads * d_args.v_head * d_args.kv_lora_rank).to(torch.bfloat16).to(dev)
                raw[W.hy4_post_proj_norm] = torch.ones(d_args.dim, device=dev)
                raw[W.hy4_attn_sink] = _r(heads).to(dev)
                raw[W.pre_ln_gamma] = torch.ones(d_args.dim, device=dev)
                raw[W.post_ln_gamma] = torch.ones(d_args.dim, device=dev)
                inter = d_args.dense_inter_dim
                for name, out_d, in_d, scale_name in (
                    (d_args.q_b_key(layer_id), heads * qk, d_args.q_lora_rank, W.hy4_q_b_s),
                    (d_args.gate_key(layer_id), heads * d_args.v_head, d_args.dim, W.hy4_gate_s),
                    (d_args.o_key(layer_id), d_args.dim, heads * d_args.v_head, W.hy4_o_s),
                    (W.hy4_dense_w1, inter, d_args.dim, W.hy4_dfly_dense_s1),
                    (W.hy4_dense_w2, d_args.dim, inter, W.hy4_dfly_dense_s2),
                    (W.hy4_dense_w3, inter, d_args.dim, W.hy4_dfly_dense_s3),
                ):
                    kernel, scale = _fp8(out_d, in_d)
                    raw[name] = kernel
                    raw[scale_name] = scale
            return mw
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(2027)
        args = _mini_args()
        cfg = _fake_config(args)
        total = 12
        chunk0 = 6
        chunk1 = 6
        img_loc = 4
        img_len = 4  # straddles chunk0 [0, 6) and chunk1 [6, 12)
        feat = (_r(img_len, args.dim).to(device) * 0.5).to(torch.bfloat16)
        ids = _random_ids(args, total, device).to(torch.int32)
        ids[img_loc : img_loc + img_len] = int(args.image_token_id)
        pos_3d = torch.empty((total, 3), dtype=torch.int32, device=device)
        now_id = 0
        for pos in range(total):
            if pos < img_loc or pos >= img_loc + img_len:
                pos_3d[pos] = now_id
                now_id += 1
            else:
                rel = pos - img_loc
                pos_3d[pos, 0] = now_id
                pos_3d[pos, 1] = now_id + (rel // 2)
                pos_3d[pos, 2] = now_id + (rel % 2)
                if pos == img_loc + img_len - 1:
                    now_id = int(pos_3d[pos].max().item()) + 1
        combo_full = pos_3d.reshape(-1)
        def _make_target(mw_src):
            m = Hy4FlashModel(cfg, None, _clone_mw(mw_src), max_generate_batch_size=4)
            self.assertTrue(m.initialize(SimpleNamespace(kv_cache=None)))
            m.kv_cache = build_paged_test_cache(args, tokens_per_block=TOKENS_PER_BLOCK, num_blocks=16, device=device)
            return m
        def _make_attn(prefix_len: int, inp_len: int, *, tags=None, is_prefill: bool = True):
            kw = {"tags": tags} if tags is not None else {}
            attn = build_paged_test_attention_inputs(
                [total + 8], tokens_per_block=TOKENS_PER_BLOCK, device=device, **kw
            )
            p_t = torch.tensor([prefix_len], dtype=torch.int32)
            l_t = torch.tensor([inp_len], dtype=torch.int32)
            for entry in attn.values():
                entry.is_prefill = is_prefill
                entry.is_target_verify = False
                entry.is_cuda_graph = False
                entry.prefix_lengths = p_t
                entry.input_lengths = l_t
            return attn
        mw_t = _fake_model_weights(args, device=device)
        m_full = _make_target(mw_t)
        m_chunk = _make_target(mw_t)
        with torch.inference_mode():
            h_full = m_full.forward(
                _FakeInputs(
                    input_ids=ids,
                    attention_inputs=_make_attn(0, total),
                    combo_position_ids=combo_full,
                    multimodal_inputs=_FakeMM(
                        multimodal_features=[feat],
                        mm_features_locs=torch.tensor([img_loc], dtype=torch.int32),
                    ),
                )
            ).hidden_states
            h_c0 = m_chunk.forward(
                _FakeInputs(
                    input_ids=ids[:chunk0],
                    attention_inputs=_make_attn(0, chunk0),
                    combo_position_ids=combo_full[: chunk0 * 3],
                    multimodal_inputs=_FakeMM(
                        multimodal_features=[feat[:2]],
                        mm_features_locs=torch.tensor([img_loc], dtype=torch.int32),
                    ),
                )
            ).hidden_states
            h_c1 = m_chunk.forward(
                _FakeInputs(
                    input_ids=ids[chunk0:],
                    attention_inputs=_make_attn(chunk0, chunk1),
                    combo_position_ids=combo_full[chunk0 * 3 :],
                    multimodal_inputs=_FakeMM(
                        multimodal_features=[feat[2:]],
                        mm_features_locs=torch.tensor([0], dtype=torch.int32),
                    ),
                )
            ).hidden_states
        h_cat = torch.cat([h_c0, h_c1], dim=0)
        torch.testing.assert_close(h_cat, h_full, **TOL)
        d_args = Hy4DflyArgs(dim=args.dim, n_layers=2, vocab_size=args.vocab_size, norm_eps=args.norm_eps,
            heads=args.heads, swa_heads=args.swa_heads, q_lora_rank=args.q_lora_rank, kv_lora_rank=args.kv_lora_rank,
            qk_nope=args.qk_nope, qk_rope=args.qk_rope, v_head=args.v_head, mrope_section=list(args.mrope_section),
            num_speculative_tokens=3, layer_types=["indexed_attention"] * 2, mlp_layer_types=["dense"] * 2,
            dense_inter_dim=args.dense_inter_dim, target_kv_layers=[0, 1], target_index_layers=[0, 1],
            image_token_id=args.image_token_id, video_token_id=args.video_token_id)
        d_cfg = _fake_config(d_args)
        d_cfg.num_layers = d_args.n_layers
        d_cfg.moe_layer_index = []
        d_cfg.is_mtp = True
        d_cfg.gen_num_per_cycle = d_args.num_speculative_tokens
        d_cfg.hy4_config.update(
            {"num_hidden_layers": d_args.n_layers, "dfly_num_hidden_layers": d_args.n_layers,
                "dfly_target_kv_layers": [0, 1], "dfly_target_index_layer": [0, 1], "dfly_target_index_topk": 8,
                "dfly_mask_token_id": d_args.mask_token_id, "dfly_mtp_fusion": "slot0",
                "dfly_enable_hidden_correction": True}
        )
        mw_d = _make_dfly_weights(d_args, device)
        d_full = Hy4FlashDflyModel(d_cfg, None, _clone_mw(mw_d), max_generate_batch_size=4)
        d_chunk = Hy4FlashDflyModel(d_cfg, None, _clone_mw(mw_d), max_generate_batch_size=4)
        dfly_kv_full = build_paged_test_cache(
            d_full.dfly_args, tokens_per_block=TOKENS_PER_BLOCK, num_blocks=16, device=device
        )
        dfly_kv_chunk = build_paged_test_cache(
            d_chunk.dfly_args, tokens_per_block=TOKENS_PER_BLOCK, num_blocks=16, device=device
        )
        self.assertTrue(d_full.initialize(SimpleNamespace(kv_cache=dfly_kv_full)))
        self.assertTrue(d_chunk.initialize(SimpleNamespace(kv_cache=dfly_kv_chunk)))
        dfly_tags = ("hy_kv", "dfly_anchor")
        with torch.inference_mode():
            d_full.forward_commit(
                _FakeInputs(
                    input_ids=ids,
                    input_hiddens=h_full,
                    attention_inputs=_make_attn(0, total, tags=dfly_tags),
                    combo_position_ids=combo_full,
                    multimodal_inputs=_FakeMM(
                        multimodal_features=[feat],
                        mm_features_locs=torch.tensor([img_loc], dtype=torch.int32),
                    ),
                )
            )
            d_chunk.forward_commit(
                _FakeInputs(
                    input_ids=ids[:chunk0],
                    input_hiddens=h_c0,
                    attention_inputs=_make_attn(0, chunk0, tags=dfly_tags),
                    combo_position_ids=combo_full[: chunk0 * 3],
                    multimodal_inputs=_FakeMM(
                        multimodal_features=[feat[:2]],
                        mm_features_locs=torch.tensor([img_loc], dtype=torch.int32),
                    ),
                )
            )
            d_chunk.forward_commit(
                _FakeInputs(
                    input_ids=ids[chunk0:],
                    input_hiddens=h_c1,
                    attention_inputs=_make_attn(chunk0, chunk1, tags=dfly_tags),
                    combo_position_ids=combo_full[chunk0 * 3 :],
                    multimodal_inputs=_FakeMM(
                        multimodal_features=[feat[2:]],
                        mm_features_locs=torch.tensor([0], dtype=torch.int32),
                    ),
                )
            )
            probe_q = torch.full((1, d_full.dfly_args.query_width), d_args.mask_token_id, dtype=torch.int32, device=device)
            probe_q[0, 0] = 7
            propose_attn = _make_attn(total, d_full.dfly_args.query_width, tags=dfly_tags, is_prefill=False)
            out_full = d_full.forward_propose(
                _FakeInputs(input_ids=probe_q.reshape(-1), attention_inputs=propose_attn)
            ).hidden_states
            out_chunk = d_chunk.forward_propose(
                _FakeInputs(input_ids=probe_q.reshape(-1), attention_inputs=propose_attn)
            ).hidden_states
        torch.testing.assert_close(out_chunk, out_full, **TOL)
    def test_engram_host_table_uva_cuda_graph_parity(self):
        from dataclasses import replace
        from rtp_llm.models_py.modules.hy4flash.engram import Hy4EngramLayer
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        args = replace(_mini_args(), engram_layer_ids=[1], engram_fp8_embedding=True)
        device = torch.device("cuda:0")
        c, n, hd, nh = args.dim, args.hc_mult, 4, 4
        w = {
            "value_proj_w": torch.randn(c, nh * hd, device=device, dtype=torch.bfloat16) * 0.02,
            "value_proj_b": torch.randn(c, device=device, dtype=torch.bfloat16) * 0.02,
            "key_projs": [torch.randn(c, nh * hd, device=device, dtype=torch.bfloat16) * 0.02 for _ in range(n)],
            "key_biases": [torch.randn(c, device=device, dtype=torch.bfloat16) * 0.02 for _ in range(n)],
            "norm_key": [torch.ones(c, device=device, dtype=torch.bfloat16) for _ in range(n)],
            "norm_query": [torch.ones(c, device=device, dtype=torch.bfloat16) for _ in range(n)],
            "head_norms": [torch.ones(hd, device=device, dtype=torch.bfloat16) for _ in range(nh)],
            "pre_gamma": torch.ones(c, device=device, dtype=torch.bfloat16),
            "per_hc_scales": [torch.ones(c, device=device, dtype=torch.bfloat16) for _ in range(n)],
        }
        table = torch.randn(26, hd, dtype=torch.bfloat16) * 0.02
        lookup = torch.arange(args.engram_lookup_table_size, dtype=torch.int32)
        layer = Hy4EngramLayer(args, 1, w, table, lookup)
        self.assertEqual(layer.table_q.device.type, "cpu")
        streams = torch.randn(2, 1, n, c, device=device, dtype=torch.bfloat16) * 0.02
        ngram = torch.tensor([[[1, 2, 3]], [[4, 5, 6]]], dtype=torch.int32, device=device)
        mask = torch.tensor([[True], [False]], dtype=torch.bool, device=device)
        with torch.inference_mode():
            _ = layer(streams, ngram, mask)
            g = torch.cuda.CUDAGraph()
            out_buf = torch.empty_like(streams)
            with torch.cuda.graph(g):
                out_buf.copy_(layer(streams, ngram, mask))
            streams.copy_(torch.randn(2, 1, n, c, device=device, dtype=torch.bfloat16) * 0.02)
            ngram.copy_(torch.tensor([[[7, 8, 9]], [[0, 1, 2]]], dtype=torch.int32, device=device))
            mask.copy_(torch.tensor([[False], [True]], dtype=torch.bool, device=device))
            g.replay()
            torch.cuda.synchronize()
            expected = layer(streams, ngram, mask)
        self.assertTrue(torch.equal(out_buf, expected))
if __name__ == "__main__":
    unittest.main()
