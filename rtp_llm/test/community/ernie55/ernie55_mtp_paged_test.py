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

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model, Ernie55MtpModel
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.quant import multimax
from rtp_llm.models_py.modules.ernie55.transformer import (
    Ernie55MtpTransformer,
    Ernie55Transformer,
)
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs
from rtp_llm.test.community.ernie55.fake_kv_cache import (
    D_TAGS,
    FULL_RATIO,
    H_TAGS,
    STRIDE_PAD,
    TPB,
    FakeKVCache,
    FakeRequest,
    _logits,
    _ring_entries,
    engine_logits,
)
from rtp_llm.test.community.ernie55.synth_fixtures import FP8_2D_PAIRS as _FP8_2D_PAIRS
from rtp_llm.test.community.ernie55.synth_fixtures import (
    build_synth_pair as _build_synth_pair,
)
from rtp_llm.test.community.ernie55.synth_fixtures import commit_spec_verify
from rtp_llm.test.community.ernie55.synth_fixtures import (
    dequant_fp8_2d_to_fp32 as _dequant_fp8_2d_to_fp32,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    ensure_spec_verify as ensure_for_spec_verify,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    model_config_from_args as _model_config_from_args,
)
from rtp_llm.utils.model_weight import W

# ---------------------------------------------------------------------------
# Deterministic synthetic mini-ERNIE-5.5 builders (no 3fs dependency)
# ---------------------------------------------------------------------------




def _promote_weights_to_fp32(mw: SimpleNamespace) -> SimpleNamespace:
    def _conv_dict(d: dict) -> dict:
        out = {
            k: (
                v.to(torch.float32)
                if torch.is_tensor(v) and v.dtype == torch.bfloat16
                else v
            )
            for k, v in d.items()
        }
        for wk, sk in _FP8_2D_PAIRS:
            if wk in out and sk in out and out[wk].dtype == torch.float8_e4m3fn:
                out[wk] = _dequant_fp8_2d_to_fp32(out[wk], out[sk])
        return out

    return SimpleNamespace(
        global_weights=_conv_dict(mw.global_weights),
        weights=[_conv_dict(lw) for lw in mw.weights],
    )


# ---------------------------------------------------------------------------
# Speculative KVCache stand-in (supports gen_num_per_cycle >= 1 & reserve_step)
# ---------------------------------------------------------------------------


class SpecFakeKVCache(FakeKVCache):
    """Extends ``FakeKVCache`` with configurable ``gen_num_per_cycle`` and
    ``get_layer_cache_groups`` (used by ``GptModelBase.initialize``)."""

    def __init__(
        self,
        layer_tags,
        kv_itemsize: int,
        num_blocks: int,
        device: torch.device,
        args: Ernie55Args,
        gen_num_per_cycle: int = 4,
    ):
        from rtp_llm.ops.compute_ops import LayerKVCache

        self._LayerKVCache = LayerKVCache
        self._layer_tags = [tuple(t) for t in layer_tags]
        d_latent = args.d_kv_lora_rank + args.d_qk_rope_head_dim
        self.entry_bytes = {
            "hca_kv": args.h_head_dim * kv_itemsize,
            "swa_kv": args.h_head_dim * kv_itemsize,
            "hca_state": 2 * args.h_head_dim * 4,
            "d_kv": d_latent * kv_itemsize,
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
                self.pools[(layer, tag)] = torch.full(
                    (num_blocks, stride), 0xFF, dtype=torch.uint8, device=device
                )
        self.group_tags = sorted({t for tags in self._layer_tags for t in tags})
        self.layer_count = len(self._layer_tags)
        self._free = {
            tag: list(range(num_blocks - 1, 0, -1)) for tag in self.group_tags
        }

    def get_layer_cache_groups(self, layer: int):
        return [self.get_layer_cache(layer, tag) for tag in self._layer_tags[layer]]


def _make_spec_cache(model, device: torch.device, num_blocks: int = 48, gen: int = 4):
    tags = [H_TAGS if layer.is_h else D_TAGS for layer in model.layers]
    return SpecFakeKVCache(
        tags, model.embed.element_size(), num_blocks, device, model.args, gen
    )


def _build_py_inputs(
    reqs,
    input_ids: torch.Tensor,
    input_lengths,
    start_positions,
    *,
    is_prefill: bool,
    is_target_verify: bool = False,
    input_hiddens: torch.Tensor = None,
    combo_position_ids: torch.Tensor = None,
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
        a.prefix_lengths = (
            sp
            if (is_prefill or is_target_verify)
            else torch.zeros(0, dtype=torch.int32)
        )
        a.sequence_lengths = (
            torch.zeros(0, dtype=torch.int32)
            if (is_prefill or is_target_verify)
            else sp.clone()
        )
        a.cu_seqlens = cu
        a.kv_cache_kernel_block_id_device = table.to(device)
        if combo_position_ids is not None:
            a.combo_position_ids = combo_position_ids.to(
                device=device, dtype=torch.int32
            ).clone()
        by_tag[tag] = a
    kwargs = dict(input_ids=input_ids.to(device), attention_inputs=by_tag)
    if input_hiddens is not None:
        kwargs["input_hiddens"] = input_hiddens
    out = PyModelInputs(**kwargs)
    if combo_position_ids is not None:
        out.combo_position_ids = combo_position_ids.to(
            device=device, dtype=torch.int32
        ).clone()
    return out


# ---------------------------------------------------------------------------
# 1. Independent reference oracle check for Ernie55MtpTransformer
# ---------------------------------------------------------------------------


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
        proj_h_ref = F.linear(
            h_streams_ref.reshape(T * n, dim), mtp.h_proj.weight
        ).view(T, n, dim)
        emb_ref = (
            F.linear(
                rms_bf16(F.embedding(ids, gw[W.embedding]), gw[W.ernie_mtp_enorm]),
                mtp.e_proj.weight,
            )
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
            head_ref = rms_bf16(
                mtp.hc_head.head(block_out.view(T, n, dim)),
                gw[W.ernie_mtp_shared_head_norm],
            )
            logits_ref = multimax(
                F.linear(head_ref, gw[W.lm_head]).float(),
                gw[W.ernie_multimax_ranges],
                gw[W.ernie_multimax_ts],
            )

            h_got, pre_hc_out = mtp(ids, pre_hc_fp32, return_pre_hc=True)
            logits_got = mtp(ids, pre_hc_fp32, apply_lm_head=True)

        self.assertTrue(torch.equal(h_got, head_ref))
        self.assertTrue(torch.equal(pre_hc_out, block_out))
        self.assertTrue(torch.equal(logits_got, logits_ref))


# ---------------------------------------------------------------------------
# 2. Multi-token speculative target verify (is_target_verify) paged tests
# ---------------------------------------------------------------------------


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
        self._tf32 = (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def tearDown(self):
        Ernie55Model._reset_mtp_hidden_for_test()
        (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        ) = self._tf32

    def _ids(self, n: int, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        return torch.randint(0, self.model_bf16.args.vocab_size, (n,), generator=g).to(
            self.device
        )

    def _run_model(self, model, cache, inputs: PyModelInputs) -> torch.Tensor:
        fake_self = SimpleNamespace(
            kv_cache=cache,
            transformer=model,
            args=model.args,
            _capture_mtp_target_hidden=False,
            _cp_enabled=False,
            _last_cp_prefill_ctx=None,
            _mtp_target_hidden_states=None,
            _build_prepare_streams_fn=lambda _inputs: None,
        )
        return Ernie55Model.forward(fake_self, inputs).hidden_states

    def _assert_close_rows(self, got: torch.Tensor, ref: torch.Tensor, label: str):
        scale = ref.abs().max().item()
        diff = (got - ref).abs().max(dim=-1).values
        worst = int(diff.argmax())
        self.assertTrue(torch.isfinite(got).all().item(), f"{label}: non-finite")
        self.assertLess(
            diff[worst].item(),
            1e-4 * scale,
            f"{label}: row {worst} diff={diff[worst].item():.3g} scale={scale:.3g}",
        )
        self.assertTrue(
            torch.equal(got.argmax(-1), ref.argmax(-1)),
            f"{label}: argmax mismatch",
        )

    def test_qlen1_target_verify_bitwise_vs_decode(self):
        """At ``q_len == 1``, ``is_target_verify=True`` is 100% bitwise equal
        to ``decode_step`` across block (127, 255) and page (256) boundaries."""
        model = self.model_bf16
        N = 266
        ids = self._ids(N, 101)
        with torch.inference_mode():
            caches = model.init_decode_state()
            cache = _make_spec_cache(model, self.device, gen=1)
            req = FakeRequest(cache)
            req.ensure(1)
            h0 = self._run_model(
                model,
                cache,
                _build_py_inputs(
                    [req], ids[:1], [1], [0], is_prefill=True, device=self.device
                ),
            )
            self.assertTrue(
                torch.equal(_logits(model, h0), model.decode_step(ids[:1], 0, caches))
            )
            for p in range(1, N):
                ensure_for_spec_verify(req, p, 1)
                h = self._run_model(
                    model,
                    cache,
                    _build_py_inputs(
                        [req],
                        ids[p : p + 1],
                        [1],
                        [p],
                        is_prefill=False,
                        is_target_verify=True,
                        device=self.device,
                    ),
                )
                commit_spec_verify(req, p + 1)
                ref = model.decode_step(ids[p : p + 1], p, caches)
                self.assertTrue(
                    torch.equal(_logits(model, h), ref),
                    f"q_len=1 target verify != decode_step at pos {p}",
                )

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
            oracle_rows = [
                model.decode_step(ids[p : p + 1], p, oracle_caches) for p in range(N)
            ]
            oracle = torch.cat(oracle_rows, dim=0)

            cache = _make_spec_cache(model, self.device, num_blocks=24, gen=4)
            req = FakeRequest(cache)
            got_rows = []

            # Prefill 0..9 (10 tokens)
            req.ensure(10)
            h = self._run_model(
                model,
                cache,
                _build_py_inputs(
                    [req], ids[:10], [10], [0], is_prefill=True, device=self.device
                ),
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
                            [req],
                            ids[p : p + q_len],
                            [q_len],
                            [p],
                            is_prefill=False,
                            is_target_verify=True,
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
                            [req],
                            ids[p : p + 1],
                            [1],
                            [p],
                            is_prefill=False,
                            is_target_verify=False,
                            device=self.device,
                        ),
                    )
                got_rows.append(_logits(model, h))
                p += q_len

        self._assert_close_rows(
            torch.cat(got_rows, dim=0),
            oracle,
            "q_len=4 target verify across 126..129 & 254..257 & 382..385",
        )

    def test_batched_target_verify_isolation_fp32(self):
        """Concurrent ``B = 2`` target verify: req0 crosses ``126..129`` (q_len=4)
        while req1 crosses ``254..257`` (q_len=4)."""
        model = self.model_fp32
        ids0 = self._ids(134, 303)
        ids1 = self._ids(262, 304)
        with torch.inference_mode():
            ref0 = model(ids0)
            ref1 = model(ids1)

            cache = _make_spec_cache(model, self.device, num_blocks=32, gen=4)
            r0, r1 = FakeRequest(cache), FakeRequest(cache)
            r0.ensure(126)
            r1.ensure(254)
            self._run_model(
                model,
                cache,
                _build_py_inputs(
                    [r0, r1],
                    torch.cat([ids0[:126], ids1[:254]]),
                    [126, 254],
                    [0, 0],
                    is_prefill=True,
                    device=self.device,
                ),
            )

            ensure_for_spec_verify(r0, 126, 4)
            ensure_for_spec_verify(r1, 254, 4)
            h_v = self._run_model(
                model,
                cache,
                _build_py_inputs(
                    [r0, r1],
                    torch.cat([ids0[126:130], ids1[254:258]]),
                    [4, 4],
                    [126, 254],
                    is_prefill=False,
                    is_target_verify=True,
                    device=self.device,
                ),
            )
            commit_spec_verify(r0, 130)
            commit_spec_verify(r1, 258)
            lv = _logits(model, h_v)
            self._assert_close_rows(
                lv[:4], ref0[126:130], "batched verify req0 126..129"
            )
            self._assert_close_rows(
                lv[4:], ref1[254:258], "batched verify req1 254..257"
            )

            # Follow-up verify round at 130..133 and 258..261
            ensure_for_spec_verify(r0, 130, 4)
            ensure_for_spec_verify(r1, 258, 4)
            h_v2 = self._run_model(
                model,
                cache,
                _build_py_inputs(
                    [r0, r1],
                    torch.cat([ids0[130:134], ids1[258:262]]),
                    [4, 4],
                    [130, 258],
                    is_prefill=False,
                    is_target_verify=True,
                    device=self.device,
                ),
            )
            lv2 = _logits(model, h_v2)
            self._assert_close_rows(
                lv2[:4], ref0[130:134], "batched verify req0 130..133"
            )
            self._assert_close_rows(
                lv2[4:], ref1[258:262], "batched verify req1 258..261"
            )

    def test_speculative_partial_acceptance_rollback_fp32(self):
        """Partial speculative acceptance (``accept_len = 1``) right at the
        128-token compressor boundary (``P = 126``) and the 256-token page+block
        boundary (``P = 254``): rejected garbage tokens ``[P+1..P+3]`` must NOT
        corrupt ``swa_kv``, ``hca_state``, ``hca_kv``, ``d_kv``, or
        ``ernie_indexer_kv`` for the next verify round and subsequent blocks."""
        model = self.model_fp32
        true_ids = self._ids(390, 405)
        bad_draft = self._ids(16, 999)
        with torch.inference_mode():
            oracle = model(true_ids)
            cache = _make_spec_cache(model, self.device, num_blocks=24, gen=4)
            req = FakeRequest(cache)

            # Prefill 0..125
            req.ensure(126)
            self._run_model(
                model,
                cache,
                _build_py_inputs(
                    [req],
                    true_ids[:126],
                    [126],
                    [0],
                    is_prefill=True,
                    device=self.device,
                ),
            )

            # Verify at P=126 with [true[126], bad_draft[0..2]]; accept_len = 1!
            cand_126 = torch.cat([true_ids[126:127], bad_draft[:3]])
            ensure_for_spec_verify(req, 126, 4)
            h_126 = self._run_model(
                model,
                cache,
                _build_py_inputs(
                    [req],
                    cand_126,
                    [4],
                    [126],
                    is_prefill=False,
                    is_target_verify=True,
                    device=self.device,
                ),
            )
            commit_spec_verify(req, 127)
            self._assert_close_rows(
                _logits(model, h_126[:1]), oracle[126:127], "rollback P=126 row 0"
            )

            # Next verify at P'=127 with true_ids[127:131] (accept all 4 -> 131)
            ensure_for_spec_verify(req, 127, 4)
            h_127 = self._run_model(
                model,
                cache,
                _build_py_inputs(
                    [req],
                    true_ids[127:131],
                    [4],
                    [127],
                    is_prefill=False,
                    is_target_verify=True,
                    device=self.device,
                ),
            )
            commit_spec_verify(req, 131)
            self._assert_close_rows(
                _logits(model, h_127), oracle[127:131], "post-rollback P=127..130"
            )

            # Advance to 254 via prefill/decode continuation (1-token decode loop)
            for p in range(131, 254):
                req.ensure(p + 1)
                self._run_model(
                    model,
                    cache,
                    _build_py_inputs(
                        [req],
                        true_ids[p : p + 1],
                        [1],
                        [p],
                        is_prefill=False,
                        device=self.device,
                    ),
                )

            # Verify at P=254 across page boundary 256 with accept_len = 1!
            cand_254 = torch.cat([true_ids[254:255], bad_draft[4:7]])
            ensure_for_spec_verify(req, 254, 4)
            h_254 = self._run_model(
                model,
                cache,
                _build_py_inputs(
                    [req],
                    cand_254,
                    [4],
                    [254],
                    is_prefill=False,
                    is_target_verify=True,
                    device=self.device,
                ),
            )
            commit_spec_verify(req, 255)
            self._assert_close_rows(
                _logits(model, h_254[:1]), oracle[254:255], "rollback P=254 row 0"
            )

            # Next verify at P'=255 with true_ids[255:259] (completes block 1 at 255!)
            ensure_for_spec_verify(req, 255, 4)
            h_255 = self._run_model(
                model,
                cache,
                _build_py_inputs(
                    [req],
                    true_ids[255:259],
                    [4],
                    [255],
                    is_prefill=False,
                    is_target_verify=True,
                    device=self.device,
                ),
            )
            commit_spec_verify(req, 259)
            self._assert_close_rows(
                _logits(model, h_255), oracle[255:259], "post-rollback P=255..258"
            )

            # Decode through 386 so block 2 completion at 383 exercises hca_state
            tail_rows = []
            for p in range(259, 386):
                req.ensure(p + 1)
                hp = self._run_model(
                    model,
                    cache,
                    _build_py_inputs(
                        [req],
                        true_ids[p : p + 1],
                        [1],
                        [p],
                        is_prefill=False,
                        device=self.device,
                    ),
                )
                tail_rows.append(_logits(model, hp))
            self._assert_close_rows(
                torch.cat(tail_rows, dim=0),
                oracle[259:386],
                "post-rollback tail through block-2 completion 383",
            )


# ---------------------------------------------------------------------------
# 3. End-to-end Ernie55Model -> pre_hc -> Ernie55MtpModel paged lifecycle
# ---------------------------------------------------------------------------


class Ernie55MtpEndToEndPagedTest(unittest.TestCase):
    """End-to-end ``Ernie55Model`` + ``Ernie55MtpModel`` lifecycle over
    ``SpecFakeKVCache`` (prefill handoff, multi-step draft propose, target
    verify, post-verify ``sp_prefill_draft_``)."""

    def setUp(self):
        Ernie55Model._reset_mtp_hidden_for_test()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._tf32 = (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def tearDown(self):
        Ernie55Model._reset_mtp_hidden_for_test()
        (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        ) = self._tf32

    def _init_models(self, fp32: bool = False):
        t_args, t_mw, m_args, m_mw = _build_synth_pair(self.device)
        t_cfg = _model_config_from_args(t_args)
        m_cfg = _model_config_from_args(m_args)
        if fp32:
            t_mw = _promote_weights_to_fp32(t_mw)
            m_mw = _promote_weights_to_fp32(m_mw)

        target = Ernie55Model(t_cfg, None, t_mw, None, max_generate_batch_size=8)
        draft = Ernie55MtpModel(m_cfg, None, m_mw, None, max_generate_batch_size=8)
        t_cache = SpecFakeKVCache(
            [H_TAGS, D_TAGS],
            4 if fp32 else 2,
            32,
            self.device,
            t_args,
            gen_num_per_cycle=4,
        )
        d_cache = SpecFakeKVCache(
            [D_TAGS],
            4 if fp32 else 2,
            32,
            self.device,
            m_args,
            gen_num_per_cycle=4,
        )
        target.initialize(SimpleNamespace(kv_cache=t_cache, is_speculative=True))
        draft.initialize(SimpleNamespace(kv_cache=d_cache, is_speculative=True))
        return target, t_cache, draft, d_cache

    def test_warmup_and_error_guards(self):
        from rtp_llm.config.cuda_graph import (
            CudaGraphSelectionMode,
            GenerationPrefillCudaGraphUnsupportedBackend,
        )
        from rtp_llm.models.ernie55 import Ernie55Mtp

        t_args, t_mw, m_args, m_mw = _build_synth_pair(self.device)
        m_cfg = _model_config_from_args(m_args)
        # Verify Ernie55Mtp._create_python_model wiring on GPU worker:
        holder = Ernie55Mtp.__new__(Ernie55Mtp)
        holder.model_config = m_cfg
        holder.parallelism_config = None
        holder.weight = m_mw
        holder.moe_config = None
        holder.max_generate_batch_size = 4
        holder.fmha_config = None
        holder.hw_kernel_config = None
        holder._create_python_model()
        self.assertIsInstance(holder.py_model, Ernie55MtpModel)
        self.assertIsNone(holder.py_model.prepare_fmha_impl(None))
        with self.assertRaises(GenerationPrefillCudaGraphUnsupportedBackend):
            holder.py_model.prepare_fmha_impl(
                None,
                cuda_graph_selection_mode=CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH,
            )
        with self.assertRaisesRegex(NotImplementedError, "ERNIE55_CUDA_GRAPH_PENDING"):
            holder.py_model.prepare_fmha_impl(None, is_cuda_graph=True)

        target = Ernie55Model(
            _model_config_from_args(t_args), None, t_mw, None, max_generate_batch_size=4
        )
        draft = Ernie55MtpModel(m_cfg, None, m_mw, None, max_generate_batch_size=4)
        target.initialize(SimpleNamespace(kv_cache=None, is_speculative=True))
        draft.initialize(SimpleNamespace(kv_cache=None, is_speculative=True))
        first_target_transformer = target.transformer
        first_draft_transformer = draft.transformer
        # PyWrappedModel invokes initialize() a second time on the cuda_graph branch
        # (and MtpExecutor invokes it again on the shared py_model): verify reuse.
        target.initialize(SimpleNamespace(kv_cache=None, is_speculative=True))
        draft.initialize(SimpleNamespace(kv_cache=None, is_speculative=True))
        self.assertIs(target.transformer, first_target_transformer)
        self.assertIs(draft.transformer, first_draft_transformer)
        ids = torch.zeros(5, dtype=torch.int32, device=self.device)
        w_t = target.forward(PyModelInputs(input_ids=ids))
        w_d = draft.forward(PyModelInputs(input_ids=ids))
        self.assertEqual(tuple(w_t.hidden_states.shape), (5, t_args.dim))
        self.assertEqual(
            tuple(w_t.mtp_target_hidden_states.shape),
            (5, t_args.hc_mult * t_args.dim),
        )
        self.assertEqual(tuple(w_d.hidden_states.shape), (5, m_args.dim))
        self.assertTrue(target.has_mtp_hidden_buffer())
        self.assertTrue(draft.has_mtp_hidden_buffer())

        # Live draft forward without input_hiddens or with wrong width fails loud.
        _, _, live_draft, d_cache = self._init_models(fp32=False)
        d_req = FakeRequest(d_cache)
        d_req.ensure(4)
        with self.assertRaisesRegex(RuntimeError, "input_hiddens"):
            live_draft.forward(
                _build_py_inputs(
                    [d_req], ids[:4], [4], [0], is_prefill=True, device=self.device
                )
            )
        bad_h = torch.zeros(4, m_args.dim, dtype=torch.bfloat16, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "width"):
            live_draft.forward(
                _build_py_inputs(
                    [d_req],
                    ids[:4],
                    [4],
                    [0],
                    is_prefill=True,
                    input_hiddens=bad_h,
                    device=self.device,
                )
            )

    def test_bf16_bitwise_prefill_and_propose_chain(self):
        """BF16 target prefill (``L = 140``) -> ``pre_hc [140, 256]`` ->
        shifted draft prefill (with C++ ``+1`` shifted ``combo_position_ids``)
        + 3-step draft decode chain matches ``Ernie55MtpTransformer`` bitwise."""
        target, t_cache, draft, d_cache = self._init_models(fp32=False)
        g = torch.Generator().manual_seed(55)
        L = 140
        tokens = torch.randint(0, target.args.vocab_size, (L + 4,), generator=g).to(
            self.device
        )

        with torch.inference_mode():
            t_req = FakeRequest(t_cache)
            t_req.ensure(L)
            t_out = target.forward(
                _build_py_inputs(
                    [t_req],
                    tokens[:L],
                    [L],
                    [0],
                    is_prefill=True,
                    device=self.device,
                )
            )
            pre_hc_prompt = t_out.mtp_target_hidden_states
            self.assertEqual(
                tuple(pre_hc_prompt.shape),
                (L, target.args.hc_mult * target.args.dim),
            )
            self.assertTrue(
                torch.equal(target.get_mtp_target_hidden_states(L), pre_hc_prompt)
            )

            # C++ prepareDraftPrefillAfterTargetPrefill shifts tokens left by 1
            # (tokens[1:L+1]) AND shifts combo_position_ids to [1..L].
            draft_prefill_ids = tokens[1 : L + 1]
            shifted_combo = torch.arange(
                1, L + 1, dtype=torch.int32, device=self.device
            )
            d_req = FakeRequest(d_cache)
            d_req.ensure(L)
            d_prefill_out = draft.forward(
                _build_py_inputs(
                    [d_req],
                    draft_prefill_ids,
                    [L],
                    [0],
                    is_prefill=True,
                    input_hiddens=pre_hc_prompt,
                    combo_position_ids=shifted_combo,
                    device=self.device,
                )
            )

            # Oracle: standalone Ernie55MtpTransformer on positions 0..L-1
            oracle_h, oracle_pre_hc = draft.transformer(
                draft_prefill_ids, pre_hc_prompt, return_pre_hc=True
            )
            self.assertTrue(torch.equal(d_prefill_out.hidden_states, oracle_h))
            self.assertTrue(
                torch.equal(d_prefill_out.mtp_target_hidden_states, oracle_pre_hc)
            )

            # Verify _apply_multimax and forward_post_layers match apply_lm_head
            raw_logits = F.linear(
                d_prefill_out.hidden_states, draft.transformer.lm_head
            ).float()
            hooked = draft._apply_multimax(raw_logits)
            oracle_logits = draft.transformer(
                draft_prefill_ids, pre_hc_prompt, apply_lm_head=True
            )
            self.assertTrue(torch.equal(hooked, oracle_logits))
            post_logits = draft.forward_post_layers(d_prefill_out.hidden_states)
            eng_ref = engine_logits(draft.transformer, d_prefill_out.hidden_states)
            eng_scale = eng_ref.abs().max().item()
            self.assertLess(
                (post_logits - eng_ref).abs().max().item(), 1e-4 * eng_scale
            )
            self.assertTrue(torch.equal(post_logits.argmax(-1), eng_ref.argmax(-1)))

            # Propose steps 1..3 (positions L, L+1, L+2) chaining draft pre_hc
            oracle_caches = draft.transformer.init_decode_state()
            for p in range(L):
                draft.transformer.decode_step(
                    draft_prefill_ids[p : p + 1],
                    pre_hc_prompt[p : p + 1],
                    p,
                    oracle_caches,
                )
            cur_pre_hc = d_prefill_out.mtp_target_hidden_states[-1:]
            for step in range(3):
                pos = L + step
                tok = tokens[L + 1 + step : L + 2 + step]
                d_req.ensure(pos + 1)
                d_step_out = draft.forward(
                    _build_py_inputs(
                        [d_req],
                        tok,
                        [1],
                        [pos],
                        is_prefill=False,
                        input_hiddens=cur_pre_hc,
                        device=self.device,
                    )
                )
                ref_h, ref_pre_hc = draft.transformer.decode_step(
                    tok, cur_pre_hc, pos, oracle_caches, return_pre_hc=True
                )
                self.assertTrue(
                    torch.equal(d_step_out.hidden_states, ref_h),
                    f"draft propose step {step} hidden mismatch",
                )
                self.assertTrue(
                    torch.equal(d_step_out.mtp_target_hidden_states, ref_pre_hc),
                    f"draft propose step {step} pre_hc mismatch",
                )
                cur_pre_hc = d_step_out.mtp_target_hidden_states

    def test_fp32_target_verify_to_multi_token_draft_prefill_lifecycle(self):
        """Full speculative round in FP32 across the 128-token boundary:
        1) Target prefill ``0..125`` (``L = 126``) -> draft prefill ``0..125``;
        2) Target verify ``126..129`` (``q_len = 4``) -> partial acceptance
           ``accept_len = 2`` (``126, 127`` accepted);
        3) Post-verify compact draft prefill ``sp_prefill_draft_`` at
           ``prefix = 126, input_lengths = [2]`` consuming ``verify_pre_hc[:2]``;
        4) Draft propose decode at ``pos = 128``;
        5) Second target verify ``128..131`` (``accept_len = 4``) ->
           post-verify draft prefill ``prefix = 128, input_lengths = [4]``!"""
        target, t_cache, draft, d_cache = self._init_models(fp32=True)
        g = torch.Generator().manual_seed(88)
        true_tokens = torch.randint(0, target.args.vocab_size, (140,), generator=g).to(
            self.device
        )
        bad_tokens = torch.randint(0, target.args.vocab_size, (8,), generator=g).to(
            self.device
        )

        with torch.inference_mode():
            # Clean non-speculative oracle for target + draft over true_tokens[:133]
            _, true_pre_hc = target.transformer(
                true_tokens[:132], apply_lm_head=False, return_pre_hc=True
            )
            draft_oracle_logits = draft.transformer(
                true_tokens[1:133], true_pre_hc, apply_lm_head=True
            )

            t_req = FakeRequest(t_cache)
            d_req = FakeRequest(d_cache)

            # 1) Target & draft prefill 0..125
            t_req.ensure(126)
            t_pre = target.forward(
                _build_py_inputs(
                    [t_req],
                    true_tokens[:126],
                    [126],
                    [0],
                    is_prefill=True,
                    device=self.device,
                )
            )
            d_req.ensure(126)
            d_pre = draft.forward(
                _build_py_inputs(
                    [d_req],
                    true_tokens[1:127],
                    [126],
                    [0],
                    is_prefill=True,
                    input_hiddens=t_pre.mtp_target_hidden_states,
                    device=self.device,
                )
            )

            # 2) Target verify at P=126 with [true[126], true[127], bad[0], bad[1]]
            #    Rejection sampling accepts accept_len = 2 (126, 127) and samples
            #    bonus token true[128]!
            cand_126 = torch.cat([true_tokens[126:128], bad_tokens[:2]])
            ensure_for_spec_verify(t_req, 126, 4)
            t_ver1 = target.forward(
                _build_py_inputs(
                    [t_req],
                    cand_126,
                    [4],
                    [126],
                    is_prefill=False,
                    is_target_verify=True,
                    device=self.device,
                )
            )
            commit_spec_verify(t_req, 128)

            # 3) Post-verify compact draft prefill (sp_prefill_draft_):
            #    positions 126..127, tokens = [true[127], true[128]],
            #    input_hiddens = t_ver1.mtp_target_hidden_states[:2]
            d_req.ensure(128)
            d_post1 = draft.forward(
                _build_py_inputs(
                    [d_req],
                    true_tokens[127:129],
                    [2],
                    [126],
                    is_prefill=True,
                    input_hiddens=t_ver1.mtp_target_hidden_states[:2],
                    device=self.device,
                )
            )

            # 4) Second target verify at P=128 with true_tokens[128:132] (accept all 4)
            ensure_for_spec_verify(t_req, 128, 4)
            t_ver2 = target.forward(
                _build_py_inputs(
                    [t_req],
                    true_tokens[128:132],
                    [4],
                    [128],
                    is_prefill=False,
                    is_target_verify=True,
                    device=self.device,
                )
            )
            commit_spec_verify(t_req, 132)

            d_req.ensure(132)
            d_post2 = draft.forward(
                _build_py_inputs(
                    [d_req],
                    true_tokens[129:133],
                    [4],
                    [128],
                    is_prefill=True,
                    input_hiddens=t_ver2.mtp_target_hidden_states,
                    device=self.device,
                )
            )

            all_draft_h = torch.cat(
                [d_pre.hidden_states, d_post1.hidden_states, d_post2.hidden_states],
                dim=0,
            )
            all_draft_logits = draft.forward_post_layers(all_draft_h)

        scale = draft_oracle_logits.abs().max().item()
        max_diff = (all_draft_logits - draft_oracle_logits).abs().max().item()
        self.assertLess(max_diff, 1e-4 * scale)
        self.assertTrue(
            torch.equal(all_draft_logits.argmax(-1), draft_oracle_logits.argmax(-1))
        )


if __name__ == "__main__":
    unittest.main()
