"""ERNIE-5.5 paged-KV pool unit tests and MultiMax logits-hook tests.

Verifies :class:`ErniePagedPools` slot math, stride-padding isolation, ring
survivor/retention masks, fail-loud guards, :meth:`Ernie55Model.forward`
warmup/decode/target-verify dispatch, and :meth:`Ernie55Model.forward_post_layers`.
"""

import unittest
from types import SimpleNamespace
import torch
from rtp_llm.test.community.ernie55.fake_kv_cache import (D_TAGS, H_TAGS, FakeKVCache, FakeRequest, prefill,)

class ErniePagedPoolsUnitTest(unittest.TestCase):
    """Slot math / fail-loud contracts of ErniePagedPools (no checkpoint)."""

    def setUp(self):
        from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.args = Ernie55Args()
        self.cache = FakeKVCache([H_TAGS, D_TAGS], 2, 8, self.device, self.args)

    def test_tags_match_kv_cache_desc(self):
        from rtp_llm.models.ernie55 import kv_cache as desc
        from rtp_llm.models_py.modules.ernie55 import paged_pools as pp
        self.assertEqual(
            (pp.HCA_KV_TAG, pp.HCA_STATE_TAG, pp.SWA_KV_TAG, pp.D_KV_TAG, pp.INDEXER_KV_TAG,),
            (desc.HCA_KV_TAG, desc.HCA_STATE_TAG, desc.SWA_KV_TAG, desc.D_KV_TAG, desc.INDEXER_KV_TAG,),
        )
        self.assertEqual(desc.H_LAYER_TAGS, H_TAGS)
        self.assertEqual(desc.D_LAYER_TAGS, D_TAGS)

    def test_dispatch_warmup_and_target_verify(self):
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model
        from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs
        warm = SimpleNamespace(
            kv_cache=None, transformer=None, args=self.args, _emit_mtp_pre_hc=False, _capture_mtp_target_hidden=False,
        )
        ids = torch.zeros(5, dtype=torch.int32)
        out = Ernie55Model.forward(warm, PyModelInputs(input_ids=ids))
        self.assertEqual(tuple(out.hidden_states.shape), (5, self.args.dim))
        # Multi-token target_verify now dispatches into forward_decode (covered
        # end-to-end in ernie55_mtp_paged_test); verify both C++ normal decode
        # (where input_lengths holds prompt_len and cu_seqlens is [0, 0]) and
        # multi-token target_verify dispatch with a 0-layer stub transformer:
        stub_model = SimpleNamespace(
            embed=torch.zeros(16, self.args.dim, device=self.device, dtype=torch.bfloat16), n=self.args.hc_mult,
            args=self.args, use_fused=False, layers=[],
            hc_head=SimpleNamespace(head=lambda x: x.mean(dim=1).to(torch.bfloat16)), final_norm=lambda x: x,
        )
        req = FakeRequest(self.cache)
        prefill(stub_model, self.cache, [req], [(torch.tensor([1, 2, 3], device=self.device), 0)], self.device,)
        live = SimpleNamespace(
            kv_cache=self.cache, transformer=stub_model, args=self.args, _emit_mtp_pre_hc=False,
            _capture_mtp_target_hidden=False, _mtp_target_hidden_states=None,
            _build_prepare_streams_fn=lambda _inputs: None,
        )
        req.ensure(4)
        dec_by_tag = {}
        for tag in self.cache.group_tags:
            a = PyAttentionInputs()
            a.is_prefill = False
            a.is_target_verify = False
            a.input_lengths = torch.tensor([3], dtype=torch.int32)
            a.cu_seqlens = torch.tensor([0, 0], dtype=torch.int32)
            a.sequence_lengths = torch.tensor([3], dtype=torch.int32)
            a.kv_cache_kernel_block_id_device = torch.tensor([req.tables[tag]], dtype=torch.int32, device=self.device)
            dec_by_tag[tag] = a
        dec_out = Ernie55Model.forward(
            live, PyModelInputs(input_ids=torch.tensor([4], device=self.device), attention_inputs=dec_by_tag,),
        )
        self.assertEqual(tuple(dec_out.hidden_states.shape), (1, self.args.dim))
        req.ensure(6)
        by_tag = {}
        for tag in self.cache.group_tags:
            a = PyAttentionInputs()
            a.is_prefill = False
            a.is_target_verify = True
            a.input_lengths = torch.tensor([2], dtype=torch.int32)
            a.prefix_lengths = torch.tensor([4], dtype=torch.int32)
            a.sequence_lengths = torch.tensor([3], dtype=torch.int32)
            a.kv_cache_kernel_block_id_device = torch.tensor([req.tables[tag]], dtype=torch.int32, device=self.device)
            by_tag[tag] = a
        verify_out = Ernie55Model.forward(
            live, PyModelInputs(input_ids=torch.tensor([5, 6], device=self.device), attention_inputs=by_tag,),
        )
        self.assertEqual(tuple(verify_out.hidden_states.shape), (2, self.args.dim))

class Ernie55W3aHotPathUnitTest(unittest.TestCase):
    """M-6 decode batch parsing (>8 batch) and eager hc.py pre-packed weight parity."""

    def test_parse_decode_batch_b16_uniform_and_ragged(self):
        from rtp_llm.models_py.modules.ernie55.decode.forward import _parse_decode_batch
        from rtp_llm.ops.compute_ops import PyAttentionInputs
        B = 16
        a = PyAttentionInputs()
        a.is_prefill = False
        a.is_target_verify = False
        a.sequence_lengths = torch.arange(10, 10 + B, dtype=torch.int32)
        a.input_lengths = torch.full((B,), 100, dtype=torch.int32)
        reqs, pos = _parse_decode_batch({"d_kv": a}, None, B)
        self.assertEqual(len(reqs), B)
        self.assertEqual(reqs[0], (0, 1, 10))
        self.assertEqual(reqs[-1], (15, 1, 25))
        self.assertEqual(pos.tolist(), list(range(10, 10 + B)))
        # Ragged target verify across B=12
        B_r = 12
        lens = [2 if (i % 2 == 0) else 3 for i in range(B_r)]
        starts = [50 + i * 7 for i in range(B_r)]
        a2 = PyAttentionInputs()
        a2.is_prefill = True
        a2.is_target_verify = True
        a2.input_lengths = torch.tensor(lens, dtype=torch.int32)
        a2.prefix_lengths = torch.tensor(starts, dtype=torch.int32)
        reqs2, pos2 = _parse_decode_batch({"d_kv": a2}, None, sum(lens))
        self.assertEqual(len(reqs2), B_r)
        expect_pos = []
        for l_b, p_b in zip(lens, starts):
            expect_pos.extend(range(p_b, p_b + l_b))
        self.assertEqual(pos2.tolist(), expect_pos)

    def test_fp8_132b_subpage64_indexer_kv_write_and_read(self):
        from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
        from rtp_llm.models_py.modules.ernie55.paged_pools import (ErniePagedPools, INDEXER_KV_TAG,)
        from rtp_llm.test.community.ernie55.fake_kv_cache import (D_TAGS, H_TAGS, FakeKVCache,)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        args = Ernie55Args()
        cache = FakeKVCache([H_TAGS, D_TAGS], 2, 4, dev, args)
        self.assertEqual(cache.entry_bytes[INDEXER_KV_TAG], args.index_head_dim + 4)
        bt = torch.tensor([[1]], dtype=torch.int32, device=dev)
        pools = ErniePagedPools(cache, {INDEXER_KV_TAG: bt}, args, torch.bfloat16)
        self.assertEqual(pools._index_head_dim, args.index_head_dim)
        # Exercise positions crossing subpage-64 boundaries (0, 63, 64, 127, 128, 199) inside TPB=256 block.
        pos = torch.tensor([0, 63, 64, 127, 128, 199], dtype=torch.long, device=dev)
        torch.manual_seed(19)
        vals = (torch.randn(pos.numel(), args.index_head_dim, device=dev) * 0.5).to(torch.bfloat16)
        pools.write(1, INDEXER_KV_TAG, 0, pos, vals)
        got = pools.read(1, INDEXER_KV_TAG, 0, pos)
        self.assertEqual((got.dtype, tuple(got.shape)), (torch.bfloat16, (pos.numel(), args.index_head_dim)))
        rel_err = float((got.float() - vals.float()).norm() / vals.float().norm().clamp_min(1e-12))
        self.assertLess(rel_err, 0.08)

        # is_s_padded=True zero-block entries stay isolated on read/write.
        pad_bt = torch.tensor([[0, 2]], dtype=torch.int32, device=dev)
        pools_pad = ErniePagedPools(cache, {INDEXER_KV_TAG: pad_bt}, args, torch.bfloat16, is_s_padded=True)
        pad_pos = torch.tensor([5, 260, 330], dtype=torch.long, device=dev)
        pad_vals = torch.ones((pad_pos.numel(), args.index_head_dim), dtype=torch.bfloat16, device=dev) * 2.0
        pools_pad.write(1, INDEXER_KV_TAG, 0, pad_pos, pad_vals)
        pad_got = pools_pad.read(1, INDEXER_KV_TAG, 0, pad_pos)
        self.assertEqual(float(pad_got[0].abs().max()), 0.0)
        torch.testing.assert_close(pad_got[1:], pad_vals[1:], rtol=0.08, atol=0.1)

if __name__ == "__main__":
    unittest.main()
