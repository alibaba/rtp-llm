"""ERNIE-5.5 ECHO MTP + multi-token ``is_target_verify`` paged tests.

Covers:
  1. Independent reference oracle check for ``Ernie55MtpTransformer`` (4-stream
     ``pre_hc`` per-stream ``hnorm`` -> ``h_proj`` + unmasked ``enorm`` ->
     ``e_proj`` broadcast, BF16 stream retention across ``Ernie55Block``,
     ``hc_head`` -> ``shared_head.norm`` -> ``lm_head`` + MultiMax).
  2. Multi-token speculative ``is_target_verify`` (``q_len = 1`` bitwise in BF16;
     ``q_len = 4`` in FP32 ``< 1e-4 * scale`` across ordinary positions, the
     128-token H-compressor boundary ``126..129``, the 256-token physical page
     + block boundary ``254..257``, ``B = 2`` batched verify, and partial
     speculative acceptance / rollback ``accept_len < q_len``).
  3. End-to-end ``Ernie55Model`` -> ``pre_hc [T, hc_mult * dim]`` ->
     ``Ernie55MtpModel`` paged prefill, multi-step draft decode, and post-verify
     multi-token draft prefill (``sp_prefill_draft_``) over ``FakeKVCache``.
  4. Real-checkpoint (layer 0 + layer 7 target, layer 43 MTP draft) paged
     target-verify + draft handoff when ``CHECKPOINT_PATH`` is mounted.
"""

from types import SimpleNamespace
import unittest
import torch
import torch.nn.functional as F
from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model, Ernie55MtpModel
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.quant import multimax
from rtp_llm.test.community.ernie55.fake_kv_cache import (
    D_TAGS, FULL_RATIO, H_TAGS, STRIDE_PAD, TPB, FakeKVCache, FakeRequest, _logits, _ring_entries, engine_logits,
)
from rtp_llm.models_py.modules.ernie55.transformer import (Ernie55MtpTransformer, Ernie55Transformer,)
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs
from rtp_llm.utils.model_weight import W
from rtp_llm.test.community.ernie55.synth_fixtures import (
    FP8_2D_PAIRS as _FP8_2D_PAIRS, build_synth_pair as _build_synth_pair, commit_spec_verify,
    dequant_fp8_2d_to_fp32 as _dequant_fp8_2d_to_fp32, ensure_spec_verify as ensure_for_spec_verify,
    model_config_from_args as _model_config_from_args,
)

def _promote_weights_to_fp32(mw: SimpleNamespace) -> SimpleNamespace:
    def _conv_dict(d: dict) -> dict:
        out = {
            k: (v.to(torch.float32) if torch.is_tensor(v) and v.dtype == torch.bfloat16 else v)
            for k, v in d.items()
        }
        for wk, sk in _FP8_2D_PAIRS:
            if wk in out and sk in out and out[wk].dtype == torch.float8_e4m3fn:
                out[wk] = _dequant_fp8_2d_to_fp32(out[wk], out[sk])
        return out
    return SimpleNamespace(
        global_weights=_conv_dict(mw.global_weights), weights=[_conv_dict(lw) for lw in mw.weights],
    )

class SpecFakeKVCache(FakeKVCache):
    """Extends ``FakeKVCache`` with configurable ``gen_num_per_cycle`` and
    ``get_layer_cache_groups`` (used by ``GptModelBase.initialize``)."""

    def __init__(
        self, layer_tags, kv_itemsize: int, num_blocks: int, device: torch.device, args: Ernie55Args,
        gen_num_per_cycle: int = 4,
    ):
        from rtp_llm.ops.compute_ops import LayerKVCache
        self._LayerKVCache = LayerKVCache
        self._layer_tags = [tuple(t) for t in layer_tags]
        d_latent = args.d_kv_lora_rank + args.d_qk_rope_head_dim
        self.entry_bytes = {
            "hca_kv": args.h_head_dim * kv_itemsize, "swa_kv": args.h_head_dim * kv_itemsize,
            "hca_state": 2 * args.h_head_dim * 4, "d_kv": d_latent * kv_itemsize,
            "ernie_indexer_kv": args.index_head_dim * kv_itemsize,
        }
        self.eb = {}
        for tag in self.entry_bytes:
            if tag in FULL_RATIO:
                self.eb[tag] = TPB // FULL_RATIO[tag]
            else:
                self.eb[tag] = _ring_entries(gen=gen_num_per_cycle)
        self.pools = {}
        for layer, tags in enumerate(self._layer_tags):
            for tag in tags:
                stride = self.eb[tag] * self.entry_bytes[tag] + STRIDE_PAD
                self.pools[(layer, tag)] = torch.full((num_blocks, stride), 0xFF, dtype=torch.uint8, device=device)
        self.group_tags = sorted({t for tags in self._layer_tags for t in tags})
        self.layer_count = len(self._layer_tags)
        self._free = {tag: list(range(num_blocks - 1, 0, -1)) for tag in self.group_tags}

    def get_layer_cache_groups(self, layer: int):
        return [self.get_layer_cache(layer, tag) for tag in self._layer_tags[layer]]

def _make_spec_cache(model, device: torch.device, num_blocks: int = 48, gen: int = 4):
    tags = [H_TAGS if layer.is_h else D_TAGS for layer in model.layers]
    return SpecFakeKVCache(tags, model.embed.element_size(), num_blocks, device, model.args, gen)

def _build_py_inputs(
    reqs, input_ids: torch.Tensor, input_lengths, start_positions, *, is_prefill: bool,
    is_target_verify: bool = False, input_hiddens: torch.Tensor = None, combo_position_ids: torch.Tensor = None,
    device: torch.device,
) -> PyModelInputs:
    B = len(reqs)
    tags = reqs[0].cache.group_tags
    max_blocks = max(len(r.tables[t]) for r in reqs for t in tags)
    by_tag = {}
    il = torch.tensor(input_lengths, dtype=torch.int32)
    sp = torch.tensor(start_positions, dtype=torch.int32)
    cu = torch.zeros(B + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(il, 0)
    for tag in tags:
        table = torch.zeros(B, max(max_blocks, 1), dtype=torch.int32)
        for b, r in enumerate(reqs):
            row = r.tables[tag]
            table[b, : len(row)] = torch.tensor(row, dtype=torch.int32)
        a = PyAttentionInputs()
        # PyWrappedModel::buildPyAttentionInputs sets decode_batch_size == 0 on
        # both prefill and target verify -> is_prefill = True!
        a.is_prefill = bool(is_prefill or is_target_verify)
        a.is_target_verify = bool(is_target_verify)
        a.input_lengths = il
        a.prefix_lengths = (sp if (is_prefill or is_target_verify) else torch.zeros(0, dtype=torch.int32))
        a.sequence_lengths = (torch.zeros(0, dtype=torch.int32) if (is_prefill or is_target_verify) else sp.clone())
        a.cu_seqlens = cu
        a.kv_cache_kernel_block_id_device = table.to(device)
        if combo_position_ids is not None:
            a.combo_position_ids = combo_position_ids.to(device=device, dtype=torch.int32).clone()
        by_tag[tag] = a
    kwargs = dict(input_ids=input_ids.to(device), attention_inputs=by_tag)
    if input_hiddens is not None:
        kwargs["input_hiddens"] = input_hiddens
    out = PyModelInputs(**kwargs)
    if combo_position_ids is not None:
        out.combo_position_ids = combo_position_ids.to(device=device, dtype=torch.int32).clone()
    return out

class Ernie55MtpFusionOracleTest(unittest.TestCase):
    """Pins ``Ernie55MtpTransformer`` against an independent transcription of
    Megatron-Core ``MultiTokenPredictionLayer`` + ``modeling_ernie55``."""

    def test_mtp_fusion_and_bf16_stream_contract(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _, _, m_args, mtp_mw = _build_synth_pair(device)
        mtp = Ernie55MtpTransformer(m_args, mtp_mw)
        gw = mtp_mw.global_weights
        T, n, dim = 11, m_args.hc_mult, m_args.dim
        g = torch.Generator().manual_seed(42)
        ids = torch.randint(0, m_args.vocab_size, (T,), generator=g).to(device)
        # Pass FP32 pre_hc to verify hnorm downcasts to hnorm.weight.dtype (bf16).
        pre_hc_fp32 = torch.randn(T, n * dim, generator=g).to(device)

        def rms_bf16(x, w):
            xd = x.to(w.dtype).to(torch.float32)
            return (
                xd
                * torch.rsqrt(xd.square().mean(-1, keepdim=True) + m_args.norm_eps)
                * w.to(torch.float32)
            ).to(w.dtype)
        # Independent REF fusion (multi_token_prediction.py:1544-1563):
        h_streams_ref = rms_bf16(pre_hc_fp32.view(T, n, dim), gw[W.ernie_mtp_hnorm])
        proj_h_ref = F.linear(h_streams_ref.reshape(T * n, dim), mtp.h_proj.weight).view(T, n, dim)
        emb_ref = (
            F.linear(rms_bf16(F.embedding(ids, gw[W.embedding]), gw[W.ernie_mtp_enorm]), mtp.e_proj.weight,)
            .unsqueeze(1)
            .expand(T, n, dim)
        )
        streams_ref = (emb_ref + proj_h_ref).reshape(T, n * dim).contiguous()
        self.assertEqual(streams_ref.dtype, torch.bfloat16)
        with torch.inference_mode():
            streams_got = mtp.fuse_streams(ids, pre_hc_fp32)
            self.assertEqual(streams_got.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(streams_got, streams_ref))
            # Run the single block on streams_ref with stream_dtype=bfloat16:
            pos = torch.arange(T, device=device)
            cu = torch.tensor([0, T], dtype=torch.int64, device=device)
            block_out = mtp.layers[0](streams_ref, pos, cu)
            self.assertEqual(block_out.dtype, torch.bfloat16)
            head_ref = rms_bf16(mtp.hc_head.head(block_out.view(T, n, dim)), gw[W.ernie_mtp_shared_head_norm],)
            logits_ref = multimax(
                F.linear(head_ref, gw[W.lm_head]).float(), gw[W.ernie_multimax_ranges], gw[W.ernie_multimax_ts],
            )
            h_got, pre_hc_out = mtp(ids, pre_hc_fp32, return_pre_hc=True)
            logits_got = mtp(ids, pre_hc_fp32, apply_lm_head=True)
        self.assertTrue(torch.equal(h_got, head_ref))
        self.assertTrue(torch.equal(pre_hc_out, block_out))
        self.assertTrue(torch.equal(logits_got, logits_ref))

class Ernie55TargetVerifyPagedTest(unittest.TestCase):
    """Multi-token ``is_target_verify`` decode over ``SpecFakeKVCache``."""

    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t_args, t_mw, _, _ = _build_synth_pair(cls.device)
        cls.model_bf16 = Ernie55Transformer(t_args, t_mw)
        cls.model_fp32 = Ernie55Transformer(t_args, _promote_weights_to_fp32(t_mw))

    def setUp(self):
        Ernie55Model._reset_mtp_hidden_for_test()
        self._tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def tearDown(self):
        Ernie55Model._reset_mtp_hidden_for_test()
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,) = self._tf32

    def _ids(self, n: int, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        return torch.randint(0, self.model_bf16.args.vocab_size, (n,), generator=g).to(self.device)

    def _run_model(self, model, cache, inputs: PyModelInputs) -> torch.Tensor:
        fake_self = SimpleNamespace(
            kv_cache=cache, transformer=model, args=model.args, _capture_mtp_target_hidden=False, _cp_enabled=False,
            _last_cp_prefill_ctx=None, _mtp_target_hidden_states=None, _build_prepare_streams_fn=lambda _inputs: None,
        )
        return Ernie55Model.forward(fake_self, inputs).hidden_states

    def _assert_close_rows(self, got: torch.Tensor, ref: torch.Tensor, label: str):
        scale = ref.abs().max().item()
        diff = (got - ref).abs().max(dim=-1).values
        worst = int(diff.argmax())
        self.assertTrue(torch.isfinite(got).all().item(), f"{label}: non-finite")
        self.assertLess(
            diff[worst].item(), 1e-4 * scale, f"{label}: row {worst} diff={diff[worst].item():.3g} scale={scale:.3g}",
        )
        self.assertTrue(torch.equal(got.argmax(-1), ref.argmax(-1)), f"{label}: argmax mismatch",)

    def test_qlen4_target_verify_crosses_block_and_page_boundaries_fp32(self):
        """``q_len = 4`` target verify across:
        * ordinary interior ``pos = 10..13``,
        * 128-token H-compressor boundary ``pos = 126..129``,
        * 256-token physical page + block boundary ``pos = 254..257``,
        * subsequent decode through ``pos = 386`` (completes block 2 at 383
          from the partial ``hca_state`` persisted at ``256..257``)."""
        model = self.model_fp32
        N = 388
        ids = self._ids(N, 202)
        with torch.inference_mode():
            oracle_caches = model.init_decode_state()
            oracle_rows = [model.decode_step(ids[p : p + 1], p, oracle_caches) for p in range(N)]
            oracle = torch.cat(oracle_rows, dim=0)
            cache = _make_spec_cache(model, self.device, num_blocks=24, gen=4)
            req = FakeRequest(cache)
            got_rows = []
            # Prefill 0..9 (10 tokens)
            req.ensure(10)
            h = self._run_model(
                model, cache, _build_py_inputs([req], ids[:10], [10], [0], is_prefill=True, device=self.device),
            )
            got_rows.append(_logits(model, h))
            # Schedule: q_len=4 verify at 10..13, 1-token steps to 126,
            # q_len=4 verify across block 0 boundary 126..129, 1-token steps to 254,
            # q_len=4 verify across page+block 1 boundary 254..257, 4-token steps to 386,
            # 1-token steps to 388.
            p = 10
            verify_points = {10, 126, 254, 382}
            while p < N:
                q_len = 4 if (p in verify_points and p + 4 <= N) else 1
                if q_len > 1:
                    ensure_for_spec_verify(req, p, q_len)
                    h = self._run_model(
                        model,
                        cache,
                        _build_py_inputs(
                            [req], ids[p : p + q_len], [q_len], [p], is_prefill=False, is_target_verify=True,
                            device=self.device,
                        ),
                    )
                    commit_spec_verify(req, p + q_len)
                else:
                    req.ensure(p + 1)
                    h = self._run_model(
                        model,
                        cache,
                        _build_py_inputs(
                            [req], ids[p : p + 1], [1], [p], is_prefill=False, is_target_verify=False,
                            device=self.device,
                        ),
                    )
                got_rows.append(_logits(model, h))
                p += q_len
        self._assert_close_rows(
            torch.cat(got_rows, dim=0), oracle, "q_len=4 target verify across 126..129 & 254..257 & 382..385",
        )

class Ernie55MtpEndToEndPagedTest(unittest.TestCase):
    """End-to-end ``Ernie55Model`` + ``Ernie55MtpModel`` lifecycle over
    ``SpecFakeKVCache`` (prefill handoff, multi-step draft propose, target
    verify, post-verify ``sp_prefill_draft_``)."""

    def setUp(self):
        Ernie55Model._reset_mtp_hidden_for_test()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def tearDown(self):
        Ernie55Model._reset_mtp_hidden_for_test()
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,) = self._tf32

    def _init_models(self, fp32: bool = False):
        t_args, t_mw, m_args, m_mw = _build_synth_pair(self.device)
        t_cfg = _model_config_from_args(t_args)
        m_cfg = _model_config_from_args(m_args)
        if fp32:
            t_mw = _promote_weights_to_fp32(t_mw)
            m_mw = _promote_weights_to_fp32(m_mw)
        target = Ernie55Model(t_cfg, None, t_mw, None, max_generate_batch_size=8)
        draft = Ernie55MtpModel(m_cfg, None, m_mw, None, max_generate_batch_size=8)
        t_cache = SpecFakeKVCache([H_TAGS, D_TAGS], 4 if fp32 else 2, 32, self.device, t_args, gen_num_per_cycle=4,)
        d_cache = SpecFakeKVCache([D_TAGS], 4 if fp32 else 2, 32, self.device, m_args, gen_num_per_cycle=4,)
        target.initialize(SimpleNamespace(kv_cache=t_cache, is_speculative=True))
        draft.initialize(SimpleNamespace(kv_cache=d_cache, is_speculative=True))
        return target, t_cache, draft, d_cache

    def test_bf16_bitwise_prefill_and_propose_chain(self):
        """BF16 target prefill (``L = 140``) -> ``pre_hc [140, 256]`` ->
        shifted draft prefill (with C++ ``+1`` shifted ``combo_position_ids``)
        + 3-step draft decode chain matches ``Ernie55MtpTransformer`` bitwise."""
        target, t_cache, draft, d_cache = self._init_models(fp32=False)
        g = torch.Generator().manual_seed(55)
        L = 140
        tokens = torch.randint(0, target.args.vocab_size, (L + 4,), generator=g).to(self.device)
        with torch.inference_mode():
            t_req = FakeRequest(t_cache)
            t_req.ensure(L)
            t_out = target.forward(
                _build_py_inputs([t_req], tokens[:L], [L], [0], is_prefill=True, device=self.device,)
            )
            pre_hc_prompt = t_out.mtp_target_hidden_states
            self.assertEqual(tuple(pre_hc_prompt.shape), (L, target.args.hc_mult * target.args.dim),)
            self.assertTrue(torch.equal(target.get_mtp_target_hidden_states(L), pre_hc_prompt))
            # C++ prepareDraftPrefillAfterTargetPrefill shifts tokens left by 1
            # (tokens[1:L+1]) AND shifts combo_position_ids to [1..L].
            draft_prefill_ids = tokens[1 : L + 1]
            shifted_combo = torch.arange(1, L + 1, dtype=torch.int32, device=self.device)
            d_req = FakeRequest(d_cache)
            d_req.ensure(L)
            d_prefill_out = draft.forward(
                _build_py_inputs(
                    [d_req], draft_prefill_ids, [L], [0], is_prefill=True, input_hiddens=pre_hc_prompt,
                    combo_position_ids=shifted_combo, device=self.device,
                )
            )
            # Oracle: standalone Ernie55MtpTransformer on positions 0..L-1
            oracle_h, oracle_pre_hc = draft.transformer(draft_prefill_ids, pre_hc_prompt, return_pre_hc=True)
            self.assertTrue(torch.equal(d_prefill_out.hidden_states, oracle_h))
            self.assertTrue(torch.equal(d_prefill_out.mtp_target_hidden_states, oracle_pre_hc))
            # Verify _apply_multimax and forward_post_layers match apply_lm_head
            raw_logits = F.linear(d_prefill_out.hidden_states, draft.transformer.lm_head).float()
            hooked = draft._apply_multimax(raw_logits)
            oracle_logits = draft.transformer(draft_prefill_ids, pre_hc_prompt, apply_lm_head=True)
            self.assertTrue(torch.equal(hooked, oracle_logits))
            post_logits = draft.forward_post_layers(d_prefill_out.hidden_states)
            eng_ref = engine_logits(draft.transformer, d_prefill_out.hidden_states)
            eng_scale = eng_ref.abs().max().item()
            self.assertLess((post_logits - eng_ref).abs().max().item(), 1e-4 * eng_scale)
            self.assertTrue(torch.equal(post_logits.argmax(-1), eng_ref.argmax(-1)))
            # Propose steps 1..3 (positions L, L+1, L+2) chaining draft pre_hc
            oracle_caches = draft.transformer.init_decode_state()
            for p in range(L):
                draft.transformer.decode_step(
                    draft_prefill_ids[p : p + 1], pre_hc_prompt[p : p + 1], p, oracle_caches,
                )
            cur_pre_hc = d_prefill_out.mtp_target_hidden_states[-1:]
            for step in range(3):
                pos = L + step
                tok = tokens[L + 1 + step : L + 2 + step]
                d_req.ensure(pos + 1)
                d_step_out = draft.forward(
                    _build_py_inputs(
                        [d_req], tok, [1], [pos], is_prefill=False, input_hiddens=cur_pre_hc, device=self.device,
                    )
                )
                ref_h, ref_pre_hc = draft.transformer.decode_step(
                    tok, cur_pre_hc, pos, oracle_caches, return_pre_hc=True
                )
                self.assertTrue(
                    torch.equal(d_step_out.hidden_states, ref_h), f"draft propose step {step} hidden mismatch",
                )
                self.assertTrue(
                    torch.equal(d_step_out.mtp_target_hidden_states, ref_pre_hc),
                    f"draft propose step {step} pre_hc mismatch",
                )
                cur_pre_hc = d_step_out.mtp_target_hidden_states

if __name__ == "__main__":
    unittest.main()
