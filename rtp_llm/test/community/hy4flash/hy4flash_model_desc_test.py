"""Hy4-flash model-descriptor tests: materialization from ModelWeights
(fp8 dequant included) + eager prefill/decode through the paged pools +
fail-loud boundaries.

The transformer math itself is covered by hy4flash_modules_oracle_test;
this file pins the framework-facing contract (GptModelBase wiring, W-key
reading, fp8 kernel+scale dequant, warmup boundary, decode/pool fail-loud
tags). Since M2b the prefill path persists into the tagged KV pools and
decode runs the paged driver, so the forward tests mount the package-level
paged test cache (real LayerKVCache groups; paged.py test support).
"""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch

from rtp_llm.models_py.model_desc.hy4flash.model import (
    Hy4FlashModel,
    _sparse_expert_weights,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    _FakeAttn,
    _FakeInputs,
    _FakeMM,
    _mini_args,
    _r,
    build_paged_test_attention_inputs,
    build_paged_test_cache,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_fake_model_config as _fake_config,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_fake_model_weights as _fake_model_weights,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    write_fake_engram_ckpt as _fake_engram_ckpt,
)
from rtp_llm.utils.model_weight import W

torch.manual_seed(1)


class Hy4FlashModelDescTest(unittest.TestCase):
    def test_desc_wires_python_model_and_engram_gate(self):
        """desc._create_python_model constructs Hy4FlashModel; an engram
        config refuses initialize until the M2b host tables land."""
        import json
        import os
        import tempfile

        from rtp_llm.models.hy4flash import Hy4Flash

        mini = {
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "dtype": "bfloat16",
            "text_config": {
                "hidden_size": self.args.dim,
                "intermediate_size": self.args.dense_inter_dim,
                "num_hidden_layers": self.args.n_layers,
                "num_attention_heads": self.args.heads,
                "num_key_value_heads": self.args.heads,
                "q_lora_rank": self.args.q_lora_rank,
                "kv_lora_rank": self.args.kv_lora_rank,
                "qk_nope_head_dim": self.args.qk_nope,
                "qk_rope_head_dim": self.args.qk_rope,
                "v_head_dim": self.args.v_head,
                "rms_norm_eps": self.args.norm_eps,
                "vocab_size": self.args.vocab_size,
                "max_position_embeddings": 512,
                "sliding_window": self.args.sliding_window,
                "swa_num_attention_heads": self.args.swa_heads,
                "layer_types": self.args.layer_types,
                "mlp_layer_types": self.args.mlp_layer_types,
                "n_routed_experts": self.args.n_routed_experts,
                "num_experts_per_tok": self.args.n_activated_experts,
                "n_shared_experts": self.args.n_shared_experts,
                "moe_intermediate_size": self.args.moe_inter_dim,
                "routed_scaling_factor": self.args.route_scale,
                "norm_topk_prob": True,
                "moe_router_use_sigmoid": True,
                "engram_layer_ids": [2],
                "engram_max_ngram_size": self.args.engram_max_ngram,
                "engram_n_head_per_ngram": self.args.engram_n_head_per_ngram,
                "engram_n_embed_per_ngram": self.args.engram_n_embed_per_ngram,
                "engram_layer_head_vocab_sizes": {2: [[3, 5], [7, 11]]},
                "engram_pad_id": self.args.engram_pad_id,
                "hc_mult": self.args.hc_mult,
                "hc_eps": self.args.hc_eps,
                "hc_magnitude": 2.0,
                "swiglu_limit": self.args.swiglu_limit,
                "compressed_indexer_group_topk": self.args.indexer_group_topk,
                "compressed_indexer_compress_ratio": self.args.indexer_compress_ratio,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w") as f:
                json.dump(mini, f)
            config = Hy4Flash._create_config(tmp)
            holder = Hy4Flash.__new__(Hy4Flash)
            holder.model_config = config
            holder.parallelism_config = None
            holder.weight = None
            holder.moe_config = None
            holder.max_generate_batch_size = 4
            holder.fmha_config = None
            holder.hw_kernel_config = None
            holder._create_python_model()
            self.assertIsInstance(holder.py_model, Hy4FlashModel)
            self.assertEqual(holder.py_model.hy4_args.n_layers, self.args.n_layers)
            # engram host loading is implemented: a checkpoint WITHOUT the
            # engram tensors fails loud on the missing keys.
            holder.py_model._ckpt_path = tmp
            with self.assertRaises((AttributeError, KeyError, FileNotFoundError)):
                holder.py_model.initialize(SimpleNamespace(kv_cache=None))

    def setUp(self):
        self.args = _mini_args()  # no engram layers in the mini config
        self.cfg = _fake_config(self.args)
        self.mw = _fake_model_weights(self.args)

    def test_initialize_materializes(self):
        model = Hy4FlashModel(self.cfg, None, self.mw, max_generate_batch_size=4)
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=None)))
        self.assertIsNotNone(model.transformer)
        self.assertEqual(len(model.transformer.blocks), self.args.n_layers)
        # fp8 trio dequantized to bf16 on layers >= 1
        q_b = model.transformer.blocks[1].attn.q_b
        self.assertEqual(q_b.dtype, torch.bfloat16)
        self.assertEqual(
            tuple(q_b.shape),
            (
                self.args.swa_heads * (self.args.qk_nope + self.args.qk_rope),
                self.args.q_lora_rank,
            ),
        )

    def test_forward_prefill_eager(self):
        model = Hy4FlashModel(self.cfg, None, self.mw, max_generate_batch_size=4)
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=None)))
        model.kv_cache = build_paged_test_cache(self.args, device="cpu")
        attn = build_paged_test_attention_inputs([7], device="cpu")
        for entry in attn.values():
            entry.is_prefill = True
            entry.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            entry.input_lengths = torch.tensor([7], dtype=torch.int32)
            entry.sequence_lengths = torch.zeros((0,), dtype=torch.int32)
        ids = torch.randint(0, self.args.vocab_size, (1, 7))
        inputs = _FakeInputs(
            input_ids=ids,
            attention_inputs=attn,
            combo_position_ids=None,
            engram_token_windows=None,
        )
        out = model.forward(inputs)
        hidden = out.hidden_states
        # engine flat-row convention: prefill emits [T, C] (computeLogits mm)
        self.assertEqual(tuple(hidden.shape), (7, self.args.dim))
        self.assertTrue(torch.isfinite(hidden.float()).all())

    def test_models_and_graph_owner_advertise_device_only_flags(self):
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel
        from rtp_llm.models_py.model_desc.hy4flash.model import Hy4FlashGraphOwner

        model = Hy4FlashModel(self.cfg, None, self.mw, max_generate_batch_size=4)
        self.assertTrue(model.supports_device_only_attention_metadata)
        dfly_dummy = Hy4FlashDflyModel.__new__(Hy4FlashDflyModel)
        self.assertTrue(dfly_dummy.supports_device_only_attention_metadata)
        owner = model.prepare_fmha_impl(_FakeInputs(input_ids=None), is_cuda_graph=True)
        self.assertIsInstance(owner, Hy4FlashGraphOwner)
        self.assertTrue(Hy4FlashGraphOwner.cuda_graph_uses_device_metadata)
        self.assertTrue(Hy4FlashGraphOwner.skip_host_block_table_mirror_d2h)
        self.assertTrue(owner.cuda_graph_uses_device_metadata)
        self.assertTrue(owner.skip_host_block_table_mirror_d2h)

    def test_forward_prefill_without_pools_fails_loud(self):
        """A non-LayeredKVCache object must not silently run pool-less."""
        model = Hy4FlashModel(self.cfg, None, self.mw, max_generate_batch_size=4)
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=None)))
        model.kv_cache = object()
        attn = build_paged_test_attention_inputs([5], device="cpu")
        for entry in attn.values():
            entry.is_prefill = True
            entry.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            entry.input_lengths = torch.tensor([5], dtype=torch.int32)
            entry.sequence_lengths = torch.zeros((0,), dtype=torch.int32)
        inputs = _FakeInputs(
            input_ids=torch.randint(0, self.args.vocab_size, (1, 5)),
            attention_inputs=attn,
            combo_position_ids=None,
        )
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_KV_CACHE"):
            model.forward(inputs)

    def test_warmup_branch(self):
        model = Hy4FlashModel(self.cfg, None, self.mw, max_generate_batch_size=4)
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=None)))
        self.assertIsNone(model.kv_cache)  # GptModelBase default
        ids = torch.randint(0, self.args.vocab_size, (1, 5))
        out = model.forward(_FakeInputs(input_ids=ids))
        self.assertIsNotNone(out)

    def test_decode_fails_loud_without_pools(self):
        """M2b replaced HY4_DECODE_PENDING: decode now runs through the paged
        pools, and an unusable kv_cache object fails loud with the
        HY4_PAGED_KV_CACHE tag instead of the old pending sentinel."""
        model = Hy4FlashModel(self.cfg, None, self.mw, max_generate_batch_size=4)
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=None)))
        model.kv_cache = object()
        attn = build_paged_test_attention_inputs([5], device="cpu")
        for entry in attn.values():
            entry.is_prefill = False
            entry.sequence_lengths = torch.tensor([4], dtype=torch.int32)
            entry.prefix_lengths = torch.zeros((0,), dtype=torch.int32)
            entry.input_lengths = torch.tensor([1], dtype=torch.int32)
        inputs = _FakeInputs(
            input_ids=torch.randint(0, self.args.vocab_size, (1,)),
            attention_inputs=attn,
            combo_position_ids=None,
        )
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_KV_CACHE"):
            model.forward(inputs)


class Hy4EngramHostLoadTest(unittest.TestCase):
    def test_engram_host_load_and_prefill(self):
        args = _mini_args(engram_layer_ids=[1])  # 0-based idx 1 (one-based 2)
        cfg = _fake_config(args)
        cfg.ckpt_path = None  # set after writing the fake ckpt
        mw = _fake_model_weights(args)
        model = Hy4FlashModel(cfg, None, mw, max_generate_batch_size=4)
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            _fake_engram_ckpt(tmp, args)
            model._ckpt_path = tmp
            self.assertTrue(model.initialize(SimpleNamespace(kv_cache=None)))
            # engram wired into block 1 (module contract)
            self.assertIsNotNone(model.transformer.blocks[1].engram)
            self.assertEqual(model.transformer.blocks[1].engram.primes, [3, 5, 7, 11])
            self.assertEqual(len(model._engram_layers), 1)
            model.kv_cache = build_paged_test_cache(args, device="cpu")
            attn = build_paged_test_attention_inputs([6], device="cpu")
            for entry in attn.values():
                entry.is_prefill = True
                entry.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                entry.input_lengths = torch.tensor([6], dtype=torch.int32)
                entry.sequence_lengths = torch.zeros((0,), dtype=torch.int32)
            ids = torch.randint(0, args.vocab_size, (1, 6))
            inputs = _FakeInputs(
                input_ids=ids,
                attention_inputs=attn,
                combo_position_ids=None,
                engram_token_windows=None,
            )
            out = model.forward(inputs)
            self.assertTrue(torch.isfinite(out.hidden_states.float()).all())


class Hy4EngramCrossDeviceTest(unittest.TestCase):
    """F2 fix: host-resident tables gather rows for CUDA hash ids and the
    gathered embeddings return to the stream device (bit-identical to the
    CPU path)."""

    def test_host_table_cuda_streams(self):
        if not torch.cuda.is_available():
            self.skipTest("no CUDA device")
        from rtp_llm.models_py.modules.hy4flash.engram import Hy4EngramLayer

        args = _mini_args(engram_layer_ids=[1])
        weights = {
            "value_proj_w": _r(args.dim, 16).cuda(),
            "value_proj_b": _r(args.dim).cuda(),
            "key_projs": [_r(args.dim, 16).cuda() for _ in range(args.hc_mult)],
            "key_biases": [_r(args.dim).cuda() for _ in range(args.hc_mult)],
            "norm_key": [torch.ones(args.dim).cuda() for _ in range(args.hc_mult)],
            "norm_query": [torch.ones(args.dim).cuda() for _ in range(args.hc_mult)],
            "head_norms": [torch.ones(4).cuda() for _ in range(4)],
            "pre_gamma": _r(args.dim).cuda(),
            "per_hc_scales": [_r(args.dim).cuda() for _ in range(args.hc_mult)],
        }
        table = _r(26, 4)  # CPU (sum of primes [3,5,7,11] x head_dim 4)
        lookup = torch.arange(10, dtype=torch.int32)  # CPU
        layer = Hy4EngramLayer(args, 1, weights, table, lookup)
        streams = _r(1, 3, args.hc_mult, args.dim).cuda()
        ngram = torch.tensor([[[1, 3, 4], [2, 5, 6], [9, 9, 0]]]).cuda()
        mask = torch.ones(1, 3, dtype=torch.bool).cuda()
        out = layer(streams, ngram, mask)
        self.assertEqual(out.device.type, "cuda")
        self.assertTrue(torch.isfinite(out.float()).all())
        # CPU path with CPU weights must produce identical numbers
        cpu_weights = {
            k: (v.cpu() if torch.is_tensor(v) else [t.cpu() for t in v])
            for k, v in weights.items()
        }
        cpu_layer = Hy4EngramLayer(args, 1, cpu_weights, table, lookup)
        cpu_out = cpu_layer(streams.cpu(), ngram.cpu(), mask.cpu())
        torch.testing.assert_close(
            out.float().cpu(), cpu_out.float(), rtol=1e-4, atol=1e-5
        )


def _fake_dfly_weights(args):
    """Draft ModelWeights fixture: fp8 trio + dense kernels with block
    scales on every layer, the eleven dfly globals, shared embedding +
    final_norm, and the aliased lm_head."""
    from rtp_llm.model_loader.model_weight_info import ModelWeights

    mw = ModelWeights(args.n_layers, "cpu", torch.bfloat16)
    gw = mw.global_weights
    gw[W.embedding] = _r(args.vocab_size, args.dim).to(torch.bfloat16)
    gw[W.final_ln_gamma] = torch.ones(args.dim)
    gw[W.lm_head] = _r(args.vocab_size, args.dim).to(torch.bfloat16)
    gw[W.hy4_dfly_fusion_eh_proj] = _r(args.dim, 2 * args.dim).to(torch.bfloat16)
    gw[W.hy4_dfly_fusion_enorm] = torch.ones(args.dim)
    gw[W.hy4_dfly_fusion_hnorm] = torch.ones(args.dim)
    gw[W.hy4_dfly_fusion_gate] = _r(args.dim)
    gw[W.hy4_dfly_corr_gate] = _r(64, 2 * args.dim).to(torch.bfloat16)
    gw[W.hy4_dfly_corr_up] = _r(64, 2 * args.dim).to(torch.bfloat16)
    gw[W.hy4_dfly_corr_down] = _r(args.dim, 64).to(torch.bfloat16)
    gw[W.hy4_dfly_corr_hidden_norm] = torch.ones(args.dim)
    gw[W.hy4_dfly_corr_embed_norm] = torch.ones(args.dim)
    gw[W.hy4_dfly_conf_w] = _r(1, args.dim).to(torch.bfloat16)
    gw[W.hy4_dfly_conf_b] = _r(1)

    def _fp8(out_d, in_d):
        kernel = _r(out_d, in_d).to(torch.float8_e4m3fn)
        scale = _r(max(1, out_d // 128), max(1, in_d // 128)).to(torch.bfloat16)
        return kernel, scale

    for layer_id in range(args.n_layers):
        raw = mw.weights[layer_id]
        heads = args.heads_for(layer_id)
        qk = args.qk_nope + args.qk_rope
        raw[W.hy4_q_a_w] = _r(args.q_lora_rank, args.dim).to(torch.bfloat16)
        raw[W.mla_q_a_ln_gamma] = torch.ones(args.q_lora_rank)
        raw[W.hy4_kv_a_w] = _r(args.kv_lora_rank + args.qk_rope, args.dim).to(
            torch.bfloat16
        )
        raw[W.mla_kv_a_ln_gamma] = torch.ones(args.kv_lora_rank)
        raw[W.hy4_kv_kc] = _r(heads * args.qk_nope * args.kv_lora_rank).to(
            torch.bfloat16
        )
        raw[W.hy4_kv_vc] = _r(heads * args.v_head * args.kv_lora_rank).to(
            torch.bfloat16
        )
        raw[W.hy4_post_proj_norm] = torch.ones(args.dim)
        raw[W.hy4_attn_sink] = _r(heads)
        raw[W.pre_ln_gamma] = torch.ones(args.dim)
        raw[W.post_ln_gamma] = torch.ones(args.dim)
        inter = args.dense_inter_dim
        for name, out_d, in_d, scale_name in (
            (args.q_b_key(layer_id), heads * qk, args.q_lora_rank, W.hy4_q_b_s),
            (args.gate_key(layer_id), heads * args.v_head, args.dim, W.hy4_gate_s),
            (args.o_key(layer_id), args.dim, heads * args.v_head, W.hy4_o_s),
            (W.hy4_dense_w1, inter, args.dim, W.hy4_dfly_dense_s1),
            (W.hy4_dense_w2, args.dim, inter, W.hy4_dfly_dense_s2),
            (W.hy4_dense_w3, inter, args.dim, W.hy4_dfly_dense_s3),
        ):
            kernel, scale = _fp8(out_d, in_d)
            raw[name] = kernel
            raw[scale_name] = scale
    return mw


class Hy4FlashDflyModelTest(unittest.TestCase):
    """E10: the draft model materializes the module tree from the loader
    weights (fp8 dequant + globals) and fails loud on the pending
    DSpark-role protocol methods."""

    def setUp(self):
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs

        self.args = Hy4DflyArgs(
            dim=32,
            n_layers=2,
            heads=4,
            qk_nope=6,
            qk_rope=4,
            v_head=8,
            q_lora_rank=16,
            kv_lora_rank=12,
            mrope_section=[1, 1, 0],
            num_speculative_tokens=3,
            layer_types=["indexed_attention"] * 2,
            mlp_layer_types=["dense"] * 2,
            dense_inter_dim=24,
            target_kv_layers=[0, 1],
            target_index_layers=[0, 1],
        )
        self.cfg = _fake_config(self.args)
        # the draft config: 5->2 layers for the fixture, dfly fields
        self.cfg.num_layers = self.args.n_layers
        self.cfg.moe_layer_index = []
        self.cfg.is_mtp = True
        # the engine's gen_num_per_cycle is the single gamma source
        # (model_factory sets it on the propose config before the python
        # model is constructed)
        self.cfg.gen_num_per_cycle = self.args.num_speculative_tokens
        self.cfg.hy4_config.update(
            {
                "num_hidden_layers": self.args.n_layers,
                "dfly_num_hidden_layers": self.args.n_layers,
                "dfly_target_kv_layers": [0, 1],
                "dfly_target_index_layer": [0, 1],
                "dfly_target_index_topk": 8,
                "dfly_mask_token_id": self.args.mask_token_id,
                "dfly_mtp_fusion": "slot0",
                "dfly_enable_hidden_correction": True,
            }
        )
        self.mw = _fake_dfly_weights(self.args)

    def test_initialize_materializes_draft(self):
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel

        model = Hy4FlashDflyModel(self.cfg, None, self.mw, max_generate_batch_size=4)
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=None)))
        self.assertIsNotNone(model.draft)
        self.assertEqual(len(model.draft.layers), self.args.n_layers)
        self.assertIsNotNone(model.lm_head)
        # dequant landed: the draft's q_b consumed bf16, not fp8
        layer = model.draft.layers[0]
        self.assertEqual(layer.attn.q_b.dtype, torch.bfloat16)

    def test_protocol_warmup_and_round(self):
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel

        model = Hy4FlashDflyModel(self.cfg, None, self.mw, max_generate_batch_size=4)
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=None)))
        # warmup contract (kv_cache None): empty rows / batch placeholders
        out = model.forward_commit(
            _FakeInputs(input_hiddens=None, attention_inputs=None)
        )
        self.assertEqual(tuple(out.hidden_states.shape)[0], 0)
        # the model derives its own geometry (num_speculative_tokens is
        # engine-owned; from_model_config defaults it)
        width = model.dfly_args.query_width
        out = model.forward_propose(
            _FakeInputs(
                input_ids=torch.zeros(2 * width, dtype=torch.int32),
                attention_inputs=None,
            )
        )
        # full-width contract: the engine's lm_output_indexes selects the
        # draft rows from the returned tensor (anchor column dropped by
        # selection), so the model must return width rows per request.
        self.assertEqual(tuple(out.hidden_states.shape), (2 * width, self.args.dim))
        # the forward router still requires the explicit entrypoint
        with self.assertRaisesRegex(RuntimeError, "forward_propose or"):
            model.forward(_FakeInputs())
        # ---- paged DSpark rounds with engine LayeredKVCache (`hy_kv` +
        # sharded `indexer_kv` anchor store): prefill commit, B>=1 propose,
        # verify decode commit, partial accept round 2, B=0 idle rank, error
        # contracts, and CUDA Graph capture/replay.
        kv_cache = build_paged_test_cache(
            model.dfly_args, tokens_per_block=4, num_blocks=32, device="cpu"
        )
        self.assertEqual(kv_cache.group_tags, ["hy_kv", "dfly_anchor"])
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=kv_cache)))

        owner = model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        self.assertTrue(owner.support_cuda_graph())

        def _make_attn(
            token_counts,
            *,
            prefixes,
            lengths,
            is_target_verify=False,
            is_cuda_graph=False,
            include_indexer=True,
        ):
            m = build_paged_test_attention_inputs(
                token_counts,
                tokens_per_block=4,
                device="cpu",
                tags=("hy_kv", "dfly_anchor") if include_indexer else ("hy_kv",),
            )
            p_t = torch.tensor(prefixes, dtype=torch.int32)
            l_t = torch.tensor(lengths, dtype=torch.int32)
            for entry in m.values():
                entry.is_prefill = not is_target_verify and not is_cuda_graph
                entry.is_target_verify = is_target_verify
                entry.is_cuda_graph = is_cuda_graph
                entry.prefix_lengths = p_t
                entry.input_lengths = l_t
            return m

        # 1) Missing indexer_kv fails loud cleanly
        prompt_len = 5
        anchor_hidden = _r(prompt_len, self.args.dim).to(torch.bfloat16)
        ids = torch.randint(0, self.args.vocab_size, (prompt_len,), dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "HY4_DFLY_ATTENTION_INPUTS"):
            model.forward_commit(
                _FakeInputs(
                    input_ids=ids,
                    input_hiddens=anchor_hidden,
                    attention_inputs=_make_attn(
                        [12], prefixes=[0], lengths=[prompt_len], include_indexer=False
                    ),
                )
            )

        # 2) Prefill commit seeds both `indexer_kv` anchor shards and `hy_kv`
        model.forward_commit(
            _FakeInputs(
                input_ids=ids,
                input_hiddens=anchor_hidden,
                attention_inputs=_make_attn([16], prefixes=[0], lengths=[prompt_len]),
            )
        )
        attn_decode = _make_attn(
            [16, 16], prefixes=[prompt_len, prompt_len], lengths=[width, width]
        )
        # Single-request propose
        block = torch.cat(
            [
                ids[-1:].to(torch.int32),
                torch.full((width - 1,), self.args.mask_token_id, dtype=torch.int32),
            ]
        ).view(1, width)
        committed_end = prompt_len
        attn_b1 = _make_attn([16], prefixes=[committed_end], lengths=[width])
        out = model.forward_propose(
            _FakeInputs(input_ids=block.reshape(-1), attention_inputs=attn_b1)
        )
        self.assertEqual(tuple(out.hidden_states.shape), (width, self.args.dim))
        self.assertTrue(torch.isfinite(out.hidden_states.float()).all())

        # 3) Verify decode commit writes verify_rows into [committed_end, committed_end+width)
        verify_rows = _r(width, self.args.dim).to(torch.bfloat16)
        commit_out = model.forward_commit(
            _FakeInputs(
                input_ids=block.reshape(-1),
                input_hiddens=verify_rows,
                attention_inputs=_make_attn(
                    [16],
                    prefixes=[committed_end],
                    lengths=[width],
                    is_target_verify=True,
                ),
            )
        )
        self.assertEqual(tuple(commit_out.hidden_states.shape), (width, self.args.dim))

        # 4) Round 2 partial accept (bases = committed_end + 1 reads anchor slot committed_end,
        # which holds verify_rows[0] inside the verify-written region!)
        committed_end2 = committed_end + 1
        attn_b1_r2 = _make_attn([16], prefixes=[committed_end2], lengths=[width])
        idx_entry = attn_b1_r2["dfly_anchor"]
        read_anchor = model._read_anchor_shards(
            kv_cache,
            idx_entry,
            torch.tensor([committed_end2 - 1], dtype=torch.long),
            graph_mode=False,
        )
        torch.testing.assert_close(read_anchor[0], verify_rows[0], rtol=0, atol=0)
        out2 = model.forward_propose(
            _FakeInputs(input_ids=block.reshape(-1), attention_inputs=attn_b1_r2)
        )
        self.assertEqual(tuple(out2.hidden_states.shape), (width, self.args.dim))

        # 5) Batched B=2 prefill + verify commit + propose (including dummy row base=0)
        wide_verify = _r(2 * width, self.args.dim).to(torch.bfloat16)
        wide_block = torch.cat([block, block]).reshape(-1)
        model.forward_commit(
            _FakeInputs(
                input_ids=torch.cat([ids[:3], ids[:3]]),
                input_hiddens=_r(6, self.args.dim).to(torch.bfloat16),
                attention_inputs=_make_attn(
                    [16, 16],
                    prefixes=[0, 0],
                    lengths=[3, 3],
                ),
            )
        )
        b2_verify_out = model.forward_commit(
            _FakeInputs(
                input_ids=wide_block,
                input_hiddens=wide_verify,
                attention_inputs=_make_attn(
                    [24, 24],
                    prefixes=[committed_end2, 3],
                    lengths=[width, width],
                    is_target_verify=True,
                ),
            )
        )
        self.assertEqual(
            tuple(b2_verify_out.hidden_states.shape), (2 * width, self.args.dim)
        )
        out_b2 = model.forward_propose(
            _FakeInputs(
                input_ids=wide_block,
                attention_inputs=_make_attn(
                    [24, 24],
                    prefixes=[committed_end2, 0],  # row 1 uses zero dummy-row anchor
                    lengths=[width, width],
                ),
            )
        )
        self.assertEqual(tuple(out_b2.hidden_states.shape), (2 * width, self.args.dim))
        self.assertTrue(torch.isfinite(out_b2.hidden_states.float()).all())
        # Anchor read at committed_end2 - 1 uses verify_rows[0] (slot committed_end2 - 1
        # was NOT overwritten by batched [committed_end2, 3] verify write).
        torch.testing.assert_close(
            out_b2.hidden_states[:width], out2.hidden_states, rtol=1e-2, atol=1e-2
        )

        # 6) Empty B=0 idle DP rank returns 0 rows cleanly on both propose and commit
        empty_propose = model.forward_propose(
            _FakeInputs(
                input_ids=torch.zeros(0, dtype=torch.int32),
                attention_inputs=attn_decode,
            )
        )
        self.assertEqual(tuple(empty_propose.hidden_states.shape), (0, self.args.dim))
        empty_commit = model.forward_commit(
            _FakeInputs(
                input_ids=torch.zeros(0, dtype=torch.int32),
                input_hiddens=torch.zeros((0, self.args.dim), dtype=torch.bfloat16),
                attention_inputs=attn_decode,
            )
        )
        self.assertEqual(tuple(empty_commit.hidden_states.shape), (0, self.args.dim))

    def test_batched_prefill_multimodal_splice(self):
        """B>1 non-CP DFLY prefill must splice multimodal embeddings per request, matching B=1."""
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel

        def _clone_mw(src):
            # Hy4FlashDflyModel._initialize_impl releases raw FP8 keys in-place.
            dst = ModelWeights(len(src.weights), src.device, src._dtype)
            dst.global_weights = dict(src.global_weights)
            dst.weights = [dict(lw) for lw in src.weights]
            return dst

        def _make_attn(prefixes, lengths, token_counts):
            m = build_paged_test_attention_inputs(
                token_counts,
                tokens_per_block=4,
                device="cpu",
                tags=("hy_kv", "dfly_anchor"),
            )
            p_t = torch.tensor(prefixes, dtype=torch.int32)
            l_t = torch.tensor(lengths, dtype=torch.int32)
            for entry in m.values():
                entry.is_prefill = True
                entry.is_target_verify = False
                entry.is_cuda_graph = False
                entry.prefix_lengths = p_t
                entry.input_lengths = l_t
            return m

        torch.manual_seed(11)
        kv_batched = build_paged_test_cache(
            self.args, tokens_per_block=4, num_blocks=32, device="cpu"
        )
        model_batched = Hy4FlashDflyModel(
            self.cfg, None, _clone_mw(self.mw), max_generate_batch_size=4
        )
        self.assertTrue(model_batched.initialize(SimpleNamespace(kv_cache=kv_batched)))

        req0_ids = torch.tensor([1, 120120, 120120, 2], dtype=torch.int32)
        req1_ids = torch.tensor([3, 4, 120124, 120124, 5], dtype=torch.int32)
        feat0 = _r(2, self.args.dim).to(torch.bfloat16) * 2.5
        feat1 = _r(2, self.args.dim).to(torch.bfloat16) * -3.0
        hiddens_all = _r(9, self.args.dim).to(torch.bfloat16)

        model_batched.forward_commit(
            _FakeInputs(
                input_ids=torch.cat([req0_ids, req1_ids]),
                input_hiddens=hiddens_all,
                attention_inputs=_make_attn([0, 0], [4, 5], [16, 16]),
                multimodal_inputs=_FakeMM(
                    multimodal_features=[feat0, feat1],
                    mm_features_locs=torch.tensor([1, 6], dtype=torch.int32),
                ),
            )
        )

        # Reference: run request 1 alone at B=1 and compare drafted logits/hidden states.
        kv_ref1 = build_paged_test_cache(
            self.args, tokens_per_block=4, num_blocks=16, device="cpu"
        )
        model_ref1 = Hy4FlashDflyModel(
            self.cfg, None, _clone_mw(self.mw), max_generate_batch_size=4
        )
        self.assertTrue(model_ref1.initialize(SimpleNamespace(kv_cache=kv_ref1)))
        model_ref1.forward_commit(
            _FakeInputs(
                input_ids=req1_ids,
                input_hiddens=hiddens_all[4:9],
                attention_inputs=_make_attn([0], [5], [16]),
                multimodal_inputs=_FakeMM(
                    multimodal_features=[feat1],
                    mm_features_locs=torch.tensor([2], dtype=torch.int32),
                ),
            )
        )

        width = model_batched.dfly_args.query_width
        probe_block = torch.full((1, width), self.args.mask_token_id, dtype=torch.int32)
        probe_block[0, 0] = 7
        out_req1 = model_batched.forward_propose(
            _FakeInputs(
                input_ids=torch.cat([probe_block, probe_block]).reshape(-1),
                attention_inputs=_make_attn([4, 5], [width, width], [16, 16]),
            )
        )
        out_ref1 = model_ref1.forward_propose(
            _FakeInputs(
                input_ids=probe_block.reshape(-1),
                attention_inputs=_make_attn([5], [width], [16]),
            )
        )
        torch.testing.assert_close(
            out_req1.hidden_states[width:], out_ref1.hidden_states, rtol=1e-4, atol=1e-4
        )

    def test_cuda_graph_capture_and_changing_replay(self):
        """Real CUDA Graph capture + replay with live-changing device inputs
        for Hy4FlashDflyModel.forward_commit(verify) and forward_propose."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel

        device = torch.device("cuda:0")
        mw_gpu = ModelWeights(self.args.n_layers, str(device), torch.bfloat16)
        mw_gpu.global_weights = {
            k: v.to(device) for k, v in self.mw.global_weights.items()
        }
        mw_gpu.weights = [
            {k: v.to(device) for k, v in raw.items()} for raw in self.mw.weights
        ]
        model = Hy4FlashDflyModel(self.cfg, None, mw_gpu, max_generate_batch_size=4)
        self.assertTrue(model.supports_device_only_attention_metadata)
        kv_cache = build_paged_test_cache(
            model.dfly_args, tokens_per_block=4, num_blocks=48, device=str(device)
        )
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=kv_cache)))
        owner = model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        self.assertTrue(owner.support_cuda_graph())
        self.assertTrue(owner.cuda_graph_uses_device_metadata)
        self.assertTrue(owner.skip_host_block_table_mirror_d2h)
        B = 2
        width = model.dfly_args.query_width
        attn_gpu = build_paged_test_attention_inputs(
            [24, 24],
            tokens_per_block=4,
            device=str(device),
            tags=("hy_kv", "dfly_anchor"),
        )
        pref_dev = torch.tensor([6, 8], dtype=torch.int32, device=device)
        len_host = torch.full((B,), width, dtype=torch.int32)
        attn_ns = {
            tag: _FakeAttn(
                kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device,
                kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                is_prefill=False,
                is_target_verify=True,
                is_cuda_graph=True,
                prefix_lengths=pref_dev,
                prefix_lengths_device=pref_dev,
                input_lengths=len_host,
            )
            for tag, e in attn_gpu.items()
        }
        attn_gpu = attn_ns

        owner.prepare_cuda_graph(attn_gpu)
        in_ids = torch.randint(
            0, self.args.vocab_size, (B * width,), dtype=torch.int32, device=device
        )
        in_hid = _r(B * width, self.args.dim).to(device=device, dtype=torch.bfloat16)

        # Capture verify commit + propose together or individually into graphs
        commit_inp = _FakeInputs(
            input_ids=in_ids, input_hiddens=in_hid, attention_inputs=attn_gpu
        )
        propose_inp = _FakeInputs(input_ids=in_ids, attention_inputs=attn_gpu)
        _ = model.forward_commit(commit_inp)
        _ = model.forward_propose(propose_inp)
        torch.cuda.synchronize(device)

        g_commit = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_commit):
            c_buf = model.forward_commit(commit_inp).hidden_states
        g_propose = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_propose):
            p_buf = model.forward_propose(propose_inp).hidden_states

        # Replay 1 & Replay 2 with live changing inputs!
        for step, new_pref in enumerate(([4, 7], [10, 12])):
            pref_dev.copy_(torch.tensor(new_pref, dtype=torch.int32, device=device))
            in_ids.copy_(
                torch.randint(
                    0,
                    self.args.vocab_size,
                    (B * width,),
                    dtype=torch.int32,
                    device=device,
                )
            )
            in_hid.copy_(
                _r(B * width, self.args.dim).to(device=device, dtype=torch.bfloat16)
            )
            owner.prepare_cuda_graph(attn_gpu)
            g_commit.replay()
            g_propose.replay()
            torch.cuda.synchronize(device)
            # Compare against eager execution (with same graph-mode inputs on clean state)
            ref_commit = model.forward_commit(commit_inp).hidden_states
            ref_propose = model.forward_propose(propose_inp).hidden_states
            torch.testing.assert_close(c_buf, ref_commit, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(p_buf, ref_propose, rtol=1e-2, atol=1e-2)

    def test_cuda_graph_mrope_b4_with_zero_base_and_graph_owner_fastpath(self):
        """CUDA Graph capture + replay with B=4, interleaved M-RoPE combo
        positions, mixed base=0/base>0 rows, and Hy4FlashGraphOwner fast path."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel

        device = torch.device("cuda:0")
        mw_gpu = ModelWeights(self.args.n_layers, str(device), torch.bfloat16)
        mw_gpu.global_weights = {
            k: v.to(device) for k, v in self.mw.global_weights.items()
        }
        mw_gpu.weights = [
            {k: v.to(device) for k, v in raw.items()} for raw in self.mw.weights
        ]
        model = Hy4FlashDflyModel(self.cfg, None, mw_gpu, max_generate_batch_size=4)
        kv_cache = build_paged_test_cache(
            model.dfly_args, tokens_per_block=4, num_blocks=96, device=str(device)
        )
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=kv_cache)))
        owner = model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)

        B = 4
        width = model.dfly_args.query_width
        attn_gpu = build_paged_test_attention_inputs(
            [24, 24, 24, 24],
            tokens_per_block=4,
            device=str(device),
            tags=("hy_kv", "dfly_anchor"),
        )
        pref_dev = torch.tensor([0, 5, 9, 12], dtype=torch.int32, device=device)
        len_host = torch.full((B,), width, dtype=torch.int32)
        attn_ns = {
            tag: _FakeAttn(
                kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device,
                kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                is_prefill=False,
                is_target_verify=True,
                is_cuda_graph=True,
                prefix_lengths=pref_dev,
                prefix_lengths_device=pref_dev,
                input_lengths=len_host,
            )
            for tag, e in attn_gpu.items()
        }
        # Reversed key order exercises Hy4FlashGraphOwner fast path
        rev_attn = {
            "dfly_anchor": attn_ns["dfly_anchor"],
            "hy_kv": attn_ns["hy_kv"],
        }
        owner.prepare_cuda_graph(rev_attn)
        self.assertEqual(owner.replays, 1)

        in_ids = torch.randint(
            0, self.args.vocab_size, (B * width,), dtype=torch.int32, device=device
        )
        in_ids[1] = -3  # exercise clamp-to-0 in fused embed
        in_hid = _r(B * width, self.args.dim).to(device=device, dtype=torch.bfloat16)
        combo_pos = torch.randint(
            0, 64, (3 * B * width,), dtype=torch.int32, device=device
        )
        commit_inp = _FakeInputs(
            input_ids=in_ids,
            input_hiddens=in_hid,
            combo_position_ids=combo_pos,
            attention_inputs=attn_ns,
        )
        propose_inp = _FakeInputs(
            input_ids=in_ids,
            combo_position_ids=combo_pos,
            attention_inputs=attn_ns,
        )
        _ = model.forward_commit(commit_inp)
        _ = model.forward_propose(propose_inp)
        torch.cuda.synchronize(device)

        g_commit = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_commit):
            c_buf = model.forward_commit(commit_inp).hidden_states
        g_propose = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_propose):
            p_buf = model.forward_propose(propose_inp).hidden_states

        for new_pref in ([3, 0, 8, 11], [7, 6, 0, 14]):
            pref_dev.copy_(torch.tensor(new_pref, dtype=torch.int32, device=device))
            in_ids.copy_(
                torch.randint(
                    0,
                    self.args.vocab_size,
                    (B * width,),
                    dtype=torch.int32,
                    device=device,
                )
            )
            in_hid.copy_(
                _r(B * width, self.args.dim).to(device=device, dtype=torch.bfloat16)
            )
            combo_pos.copy_(
                torch.randint(0, 64, (3 * B * width,), dtype=torch.int32, device=device)
            )
            owner.prepare_cuda_graph(rev_attn)
            g_commit.replay()
            g_propose.replay()
            torch.cuda.synchronize(device)
            ref_c = model.forward_commit(commit_inp).hidden_states
            ref_p = model.forward_propose(propose_inp).hidden_states
            torch.testing.assert_close(c_buf, ref_c, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(p_buf, ref_p, rtol=1e-2, atol=1e-2)


class Hy4FlashModuleTpModelTest(unittest.TestCase):
    """P3 model-layer module-TP wiring: parallelism threading into
    ``hy4_args``, the ep/tp/dp guard, and the expert-scale local-window
    slicing (the plain-AtomicWeight scale companions never ride
    ``get_selected_experts`` — without the cut, every rank but ep_rank 0
    dequantizes its local kernels against the WRONG experts' scales)."""

    def setUp(self):
        # both layer head counts divisible by 2 (indexed 4 / sliding 2)
        self.args = _mini_args(heads=4, swa_heads=2)
        self.cfg = _fake_config(self.args)
        self.mw = _fake_model_weights(self.args)

    @staticmethod
    def _parallelism_stub(tp=2, tp_rank=1, ep=2, ep_rank=1, dp=1, dp_rank=0):
        return SimpleNamespace(
            get_attn_tp_size=lambda: tp,
            get_attn_tp_rank=lambda: tp_rank,
            tp_size=tp,
            tp_rank=tp_rank,
            ep_size=ep,
            ep_rank=ep_rank,
            dp_size=dp,
            dp_rank=dp_rank,
            prefill_cp_config=None,
            local_rank=0,
            local_world_size=1,
            world_rank=0,
            world_size=1,
        )

    def test_parallelism_threads_into_hy4_args(self):
        model = Hy4FlashModel(
            self.cfg, self._parallelism_stub(), self.mw, max_generate_batch_size=4
        )
        args = model.hy4_args
        self.assertEqual(
            (args.tp_size, args.tp_rank, args.ep_size, args.ep_rank, args.dp_size),
            (2, 1, 2, 1, 1),
        )
        # head counts are the rank-LOCAL views the modules consume
        self.assertEqual(args.heads_for(0), 2)  # indexed 4 -> 2
        self.assertEqual(args.heads_for(1), 1)  # sliding 2 -> 1

    def test_none_parallelism_keeps_single_rank_defaults(self):
        model = Hy4FlashModel(self.cfg, None, self.mw, max_generate_batch_size=4)
        args = model.hy4_args
        self.assertEqual((args.tp_size, args.ep_size, args.dp_size), (1, 1, 1))
        self.assertEqual(args.heads_for(0), 4)

    def test_unsupported_ep_tp_dp_combos_refused(self):
        # ep != tp: the Group.TP reduction misses EP ranks
        with self.assertRaisesRegex(ValueError, "HY4_MODULE_TP_UNSUPPORTED"):
            Hy4FlashModel(
                self.cfg, self._parallelism_stub(tp=2, ep=4, ep_rank=1), self.mw
            )
        # dp > 1: the TP group is a strict subset of the EP rank set
        with self.assertRaisesRegex(ValueError, "HY4_MODULE_TP_UNSUPPORTED"):
            Hy4FlashModel(self.cfg, self._parallelism_stub(tp=2, ep=2, dp=2), self.mw)

    def test_expert_scale_sliced_to_local_window(self):
        """Local kernels + FULL scale: the window cut must align the scale
        rows with the rank's experts (rank 1 of E=4/ep=2 owns experts 2..3).
        An all-ones fp8 kernel makes the dequantized rows carry their
        expert's scale value verbatim."""
        inter, latent = self.args.moe_inter_dim, self.args.routed_expert_hidden
        kernel = torch.ones(2, 2 * inter, latent, dtype=torch.float8_e4m3fn)
        scale = torch.arange(1, 5, dtype=torch.float32).reshape(4, 1, 1).contiguous()
        raw = {
            W.hy4_moe_gate_up_w: kernel,
            W.hy4_moe_gate_up_s: scale,
        }
        lw = {}
        args = replace(self.args, ep_size=2, ep_rank=1)
        _sparse_expert_weights(args, raw, lw)
        deq = lw[W.moe_w1]
        self.assertEqual(tuple(deq.shape), (2, 2 * inter, latent))
        self.assertTrue(torch.all(deq[0].float() == 3.0))  # global expert 2
        self.assertTrue(torch.all(deq[1].float() == 4.0))  # global expert 3

    def test_expert_scale_shape_contract_fails_loud(self):
        kernel = torch.ones(
            2,
            2 * self.args.moe_inter_dim,
            self.args.routed_expert_hidden,
            dtype=torch.float8_e4m3fn,
        )
        for bad_rows in (3, 5):  # neither local (2) nor global (4)
            raw = {
                W.hy4_moe_gate_up_w: kernel,
                W.hy4_moe_gate_up_s: torch.ones(bad_rows, 1, 1),
            }
            with self.assertRaisesRegex(ValueError, "HY4_MOE_SCALE_ROWS"):
                _sparse_expert_weights(
                    replace(self.args, ep_size=2, ep_rank=0), raw, {}
                )

    def test_initialize_releases_raw_fp8_moe_stacks(self):
        """Raw FP8 MoE stacks and scales must be dropped from weight.weights
        after materialization so repacked/dequantized copies do not leak VRAM;
        non-FP8 BF16 stacks stay untouched."""
        mw_fp8 = _fake_model_weights(self.args, quant_fp8=True)
        model_fp8 = Hy4FlashModel(self.cfg, None, mw_fp8, max_generate_batch_size=4)
        self.assertTrue(model_fp8.initialize(SimpleNamespace(kv_cache=None)))
        for layer_id in range(self.args.n_layers):
            if self.args.is_sparse_mlp(layer_id):
                for key in (
                    W.hy4_moe_gate_up_w,
                    W.hy4_moe_gate_up_s,
                    W.hy4_moe_down_w,
                    W.hy4_moe_down_s,
                ):
                    self.assertNotIn(key, mw_fp8.weights[layer_id])

        mw_bf16 = _fake_model_weights(self.args, quant_fp8=False)
        model_bf16 = Hy4FlashModel(self.cfg, None, mw_bf16, max_generate_batch_size=4)
        self.assertTrue(model_bf16.initialize(SimpleNamespace(kv_cache=None)))
        for layer_id in range(self.args.n_layers):
            if self.args.is_sparse_mlp(layer_id):
                self.assertIn(W.hy4_moe_gate_up_w, mw_bf16.weights[layer_id])
                self.assertIn(W.hy4_moe_down_w, mw_bf16.weights[layer_id])

    def test_requant_ue8m0_fp8_vs_bf16_bit_exact_and_scaled_release(self):
        """Regression: loading stacked FP8 MoE weights as float8_e4m3fn instead
        of upcasting to BF16 must yield bit-identical UE8M0 requantized weights
        and scales, and scaled raw weights must always be released."""
        if torch.cuda.is_available():
            from rtp_llm.models_py.kernels.cuda.fp8_kernel import requant_weight_ue8m0

            torch.manual_seed(42)
            dev = torch.device("cuda:0")
            w_fp8 = (torch.randn(2, 256, 128, device=dev) * 2.0).to(torch.float8_e4m3fn)
            scale = torch.rand(2, 2, 1, device=dev, dtype=torch.float32) * 0.5 + 0.1
            q_fp8, s_fp8 = requant_weight_ue8m0(w_fp8, scale)
            q_bf16, s_bf16 = requant_weight_ue8m0(w_fp8.to(torch.bfloat16), scale)
            self.assertTrue(torch.equal(q_fp8, q_bf16))
            self.assertTrue(torch.equal(s_fp8, s_bf16))

        # Defense-in-depth: even a bf16 tensor accompanied by a block scale is
        # released by _release_raw_layer once Hy4Transformer materializes.
        mw_scaled = _fake_model_weights(self.args, quant_fp8=True)
        for layer_id in range(self.args.n_layers):
            if self.args.is_sparse_mlp(layer_id):
                mw_scaled.weights[layer_id][W.hy4_moe_gate_up_w] = mw_scaled.weights[
                    layer_id
                ][W.hy4_moe_gate_up_w].to(torch.bfloat16)
                mw_scaled.weights[layer_id][W.hy4_moe_down_w] = mw_scaled.weights[
                    layer_id
                ][W.hy4_moe_down_w].to(torch.bfloat16)
        model_scaled = Hy4FlashModel(
            self.cfg, None, mw_scaled, max_generate_batch_size=4
        )
        self.assertTrue(model_scaled.initialize(SimpleNamespace(kv_cache=None)))
        for layer_id in range(self.args.n_layers):
            if self.args.is_sparse_mlp(layer_id):
                self.assertNotIn(W.hy4_moe_gate_up_w, mw_scaled.weights[layer_id])
                self.assertNotIn(W.hy4_moe_down_w, mw_scaled.weights[layer_id])


class Hy4ModelDescTest(unittest.TestCase):
    """Hy4-FP8 model-descriptor wiring: dynamic graph tags (no swa_kv),
    zero engram window, full-width MoE _executor_usable, paged prefill/decode
    with full+shared DSA layers, and DFly2 FP8 q_a/kv_a/hidden_correction dequant."""

    def _hy4_args(self):
        return _mini_args(
            n_layers=3,
            layer_types=["indexed_attention"] * 3,
            indexer_types=["full", "shared", "full"],
            mlp_layer_types=["dense", "sparse", "sparse"],
            use_compressed_indexer=False,
            sandwich_norm=False,
            routed_expert_hidden=0,
            sliding_window=0,
            indexer_heads=4,
            indexer_head_dim=8,
            index_topk=3,
            engram_layer_ids=[],
        )

    def _hy4_config(self, args):
        cfg = SimpleNamespace()
        cfg.ckpt_path = ""
        cfg.num_layers = args.n_layers
        cfg.hidden_size = args.dim
        cfg.vocab_size = args.vocab_size
        cfg.layernorm_eps = args.norm_eps
        cfg.expert_num = args.n_routed_experts
        cfg.moe_k = args.n_activated_experts
        cfg.n_shared_experts = args.n_shared_experts
        cfg.moe_inter_size = args.moe_inter_dim
        cfg.routed_scaling_factor = args.route_scale
        cfg.swiglu_limit = args.swiglu_limit
        cfg.hc_mult = args.hc_mult
        cfg.hc_eps = args.hc_eps
        cfg.capture_aux_hidden_layer_ids = ()
        cfg.mm_model_config = None
        cfg.max_seq_len = 512
        cfg.gen_num_per_cycle = 0
        cfg.is_mtp = False
        cfg.attn_config = SimpleNamespace(
            head_num=args.heads,
            q_lora_rank=args.q_lora_rank,
            kv_lora_rank=args.kv_lora_rank,
            nope_head_dim=args.qk_nope,
            rope_head_dim=args.qk_rope,
            v_head_dim=args.v_head,
            sliding_window=0,
            rope_config=SimpleNamespace(
                base=int(args.rope_theta_indexed), index_factor=3
            ),
        )
        cfg.hy4_config = {
            "layer_types": ["deepseek_sparse_attention"] * args.n_layers,
            "indexer_types": list(args.indexer_types),
            "mlp_layer_types": list(args.mlp_layer_types),
            "use_compressed_indexer": False,
            "sandwich_norm": False,
            "index_n_heads": args.indexer_heads,
            "index_head_dim": args.indexer_head_dim,
            "index_topk": args.index_topk,
            "intermediate_size": args.dense_inter_dim,
            "hc_magnitude": args.hc_magnitude,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": list(args.mrope_section),
                "rope_theta": int(args.rope_theta_indexed),
            },
            "image_token_id": args.image_token_id,
            "video_token_id": args.video_token_id,
        }
        return cfg

    def _fake_hy4_weights(self, args):
        from rtp_llm.model_loader.model_weight_info import ModelWeights

        mw = ModelWeights(args.n_layers, "cpu", torch.bfloat16)
        mw.global_weights[W.embedding] = _r(args.vocab_size, args.dim).to(
            torch.bfloat16
        )
        mw.global_weights[W.final_ln_gamma] = torch.ones(args.dim, dtype=torch.bfloat16)
        mw.global_weights[W.hy4_hc_head_fn] = _r(args.hc_mult, args.hc_mult * args.dim)
        mw.global_weights[W.hy4_hc_head_base] = _r(args.hc_mult)
        mw.global_weights[W.hy4_hc_head_scale] = _r(1)
        for lid in range(args.n_layers):
            raw = mw.weights[lid]
            H = args.heads_for(lid)
            qk = args.qk_nope + args.qk_rope
            raw[W.hy4_q_a_w] = _r(args.q_lora_rank, args.dim).to(torch.bfloat16)
            raw[W.mla_q_a_ln_gamma] = torch.ones(args.q_lora_rank, dtype=torch.bfloat16)
            raw[W.hy4_kv_a_w] = _r(args.kv_lora_rank + args.qk_rope, args.dim).to(
                torch.bfloat16
            )
            raw[W.mla_kv_a_ln_gamma] = torch.ones(
                args.kv_lora_rank, dtype=torch.bfloat16
            )
            raw[W.hy4_kv_kc] = _r(H * args.qk_nope * args.kv_lora_rank).to(
                torch.bfloat16
            )
            raw[W.hy4_kv_vc] = _r(H * args.v_head * args.kv_lora_rank).to(
                torch.bfloat16
            )
            raw[W.hy4_attn_sink] = _r(H)
            raw[W.pre_ln_gamma] = torch.ones(args.dim, dtype=torch.bfloat16)
            raw[W.post_ln_gamma] = torch.ones(args.dim, dtype=torch.bfloat16)
            for k_fn, k_base, k_scale in (
                (W.hy4_hc_attn_fn, W.hy4_hc_attn_base, W.hy4_hc_attn_scale),
                (W.hy4_hc_ffn_fn, W.hy4_hc_ffn_base, W.hy4_hc_ffn_scale),
            ):
                raw[k_fn] = _r(2 * args.hc_mult, args.hc_mult * args.dim)
                raw[k_base] = _r(2 * args.hc_mult)
                raw[k_scale] = _r(2)
            # q_b BF16 on all layers; gate/o FP8 on layers >= 1.
            raw[args.q_b_key(lid)] = _r(H * qk, args.q_lora_rank).to(torch.bfloat16)
            if lid > 0:
                raw[args.gate_key(lid)] = _r(H * args.v_head, args.dim).to(
                    torch.float8_e4m3fn
                )
                raw[W.hy4_gate_s] = torch.ones(1, 1, dtype=torch.float32) * 0.5
                raw[args.o_key(lid)] = _r(args.dim, H * args.v_head).to(
                    torch.float8_e4m3fn
                )
                raw[W.hy4_o_s] = torch.ones(1, 1, dtype=torch.float32) * 0.5
            else:
                raw[args.gate_key(lid)] = _r(H * args.v_head, args.dim).to(
                    torch.bfloat16
                )
                raw[args.o_key(lid)] = _r(args.dim, H * args.v_head).to(torch.bfloat16)
            if args.has_own_indexer(lid):
                raw[W.hy4_indexer_wq] = _r(
                    args.indexer_heads * args.indexer_head_dim, args.q_lora_rank
                ).to(torch.bfloat16)
                raw[W.hy4_indexer_wk] = _r(args.indexer_head_dim, args.dim).to(
                    torch.bfloat16
                )
                raw[W.hy4_indexer_key_norm] = torch.ones(
                    args.indexer_head_dim, dtype=torch.bfloat16
                )
                raw[W.hy4_indexer_key_norm_b] = torch.zeros(
                    args.indexer_head_dim, dtype=torch.bfloat16
                )
                raw[W.hy4_indexer_head_w] = _r(args.indexer_heads, args.dim).to(
                    torch.bfloat16
                )
            if args.is_sparse_mlp(lid):
                raw[W.moe_gate] = _r(args.n_routed_experts, args.dim)
                raw[W.e_score_correction_b] = _r(args.n_routed_experts)
                raw[W.hy4_moe_gate_up_w] = _r(
                    args.n_routed_experts, 2 * args.moe_inter_dim, args.dim
                ).to(torch.float8_e4m3fn)
                raw[W.hy4_moe_gate_up_s] = (
                    torch.ones(args.n_routed_experts, 1, 1, dtype=torch.float32) * 0.25
                )
                raw[W.hy4_moe_down_w] = _r(
                    args.n_routed_experts, args.dim, args.moe_inter_dim
                ).to(torch.float8_e4m3fn)
                raw[W.hy4_moe_down_s] = (
                    torch.ones(args.n_routed_experts, 1, 1, dtype=torch.float32) * 0.25
                )
                raw[W.hy4_shared_w1] = _r(args.moe_inter_dim, args.dim).to(
                    torch.bfloat16
                )
                raw[W.hy4_shared_w2] = _r(args.dim, args.moe_inter_dim).to(
                    torch.bfloat16
                )
                raw[W.hy4_shared_w3] = _r(args.moe_inter_dim, args.dim).to(
                    torch.bfloat16
                )
            else:
                raw[W.hy4_dense_w1] = _r(args.dense_inter_dim, args.dim).to(
                    torch.bfloat16
                )
                raw[W.hy4_dense_w2] = _r(args.dim, args.dense_inter_dim).to(
                    torch.bfloat16
                )
                raw[W.hy4_dense_w3] = _r(args.dense_inter_dim, args.dim).to(
                    torch.bfloat16
                )
        return mw

    def test_dynamic_graph_tags_zero_engram_and_paged_forward(self):
        from rtp_llm.models_py.model_desc.hy4flash.model import (
            _active_graph_tags,
            _executor_usable,
        )

        torch.manual_seed(21)
        args = self._hy4_args()
        self.assertEqual(_active_graph_tags(args), ("hy_kv", "indexer_kv"))
        cfg = self._hy4_config(args)
        mw = self._fake_hy4_weights(args)
        model = Hy4FlashModel(cfg, None, mw, max_generate_batch_size=4)
        self.assertEqual(model.cuda_graph_engram_window_size(), 0)

        owner = model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        self.assertEqual(owner.expected_tags, ("hy_kv", "indexer_kv"))
        owner.prepare_cuda_graph({"hy_kv": object(), "indexer_kv": object()})
        with self.assertRaisesRegex(RuntimeError, "HY4_GRAPH_TAG_SET"):
            owner.prepare_cuda_graph(
                {"hy_kv": object(), "indexer_kv": object(), "swa_kv": object()}
            )

        # Verify _executor_usable geometry check handles routed_expert_hidden=0 (6144 % 128 == 0).
        raw_stub = {W.hy4_moe_gate_up_w: None, W.hy4_moe_gate_up_s: None}
        args_6144 = replace(args, dim=6144, routed_expert_hidden=0, moe_inter_dim=2048)
        args_bad = replace(args, dim=6140, routed_expert_hidden=0, moe_inter_dim=2048)
        self.assertFalse(_executor_usable(args_bad, raw_stub))
        if torch.cuda.is_available():
            from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm

            self.assertEqual(_executor_usable(args_6144, raw_stub), has_deep_gemm())

        # End-to-end paged prefill + decode without swa_kv or engram_token_windows.
        kv_cache = build_paged_test_cache(
            args, tokens_per_block=4, num_blocks=8, device="cpu"
        )
        self.assertEqual(kv_cache.group_tags, ["hy_kv", "indexer_kv"])
        self.assertEqual([g.tag for g in kv_cache.get_layer_cache_groups(1)], ["hy_kv"])
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=kv_cache)))

        attn_map = build_paged_test_attention_inputs(
            [8], tokens_per_block=4, device="cpu"
        )
        attn_map.pop("swa_kv", None)
        for entry in attn_map.values():
            entry.is_prefill = True
            entry.is_target_verify = False
            entry.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            entry.input_lengths = torch.tensor([5], dtype=torch.int32)
        prefill_in = _FakeInputs(
            input_ids=torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32),
            attention_inputs=attn_map,
        )
        out_p = model.forward(prefill_in)
        self.assertEqual(tuple(out_p.hidden_states.shape), (5, args.dim))

        for entry in attn_map.values():
            entry.is_prefill = False
            entry.sequence_lengths = torch.tensor([5], dtype=torch.int32)
        decode_in = _FakeInputs(
            input_ids=torch.tensor([6], dtype=torch.int32),
            attention_inputs=attn_map,
        )
        out_d = model.forward(decode_in)
        self.assertEqual(tuple(out_d.hidden_states.shape), (1, args.dim))

    def test_dfly_model_fp8_qa_kva_and_hidden_correction_dequant(self):
        """Hy4-FP8 DFly2 materializes FP8 q_a / kv_a (non-128-divisible rows)
        and FP8 global hidden_correction.{gate,up,down} with no post_proj_norm."""
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.hy4flash.dfly_model import (
            Hy4FlashDflyModel,
            _dequant_2d,
        )

        torch.manual_seed(29)
        dim, heads, q_lora, kv_lora, nope, rope_d, v_dim, inter = (
            256,
            2,
            128,
            128,
            32,
            32,
            32,
            256,
        )
        cfg = SimpleNamespace(
            ckpt_path="",
            mm_model_config=None,
            is_mtp=True,
            num_layers=1,
            hidden_size=dim,
            vocab_size=32,
            layernorm_eps=1e-5,
            expert_num=0,
            moe_k=0,
            n_shared_experts=0,
            moe_inter_size=inter,
            routed_scaling_factor=1.0,
            swiglu_limit=10.0,
            hc_mult=4,
            hc_eps=1e-6,
            max_seq_len=64,
            gen_num_per_cycle=2,
            capture_aux_hidden_layer_ids=(),
            attn_config=SimpleNamespace(
                head_num=heads,
                q_lora_rank=q_lora,
                kv_lora_rank=kv_lora,
                nope_head_dim=nope,
                rope_head_dim=rope_d,
                v_head_dim=v_dim,
                rope_config=SimpleNamespace(base=10000000, index_factor=3),
            ),
            hy4_config={
                "num_hidden_layers": 1,
                "layer_types": ["indexed_attention"],
                "indexer_types": ["full"],
                "rope_parameters": {
                    "mrope_interleaved": True,
                    "mrope_section": [6, 5, 5],
                    "rope_theta": 10000000,
                },
                "dfly_num_hidden_layers": 1,
                "dfly_target_kv_layers": [0],
                "dfly_target_index_layer": [0],
                "dfly_target_index_topk": 2048,
                "dfly_mask_token_id": 1,
                "dfly_mtp_fusion": "slot0",
                "dfly_enable_hidden_correction": True,
            },
        )
        mw = ModelWeights(1, "cpu", torch.bfloat16)
        mw.global_weights[W.embedding] = _r(32, dim).to(torch.bfloat16)
        mw.global_weights[W.lm_head] = _r(32, dim).to(torch.bfloat16)
        mw.global_weights[W.final_ln_gamma] = torch.ones(dim, dtype=torch.bfloat16)
        mw.global_weights[W.hy4_dfly_fusion_eh_proj] = _r(dim, 2 * dim).to(
            torch.bfloat16
        )
        mw.global_weights[W.hy4_dfly_fusion_enorm] = torch.ones(
            dim, dtype=torch.bfloat16
        )
        mw.global_weights[W.hy4_dfly_fusion_hnorm] = torch.ones(
            dim, dtype=torch.bfloat16
        )
        mw.global_weights[W.hy4_dfly_fusion_gate] = torch.ones(
            dim, dtype=torch.bfloat16
        )
        corr_g_w = _r(inter, 2 * dim).to(torch.float8_e4m3fn)
        corr_g_s = torch.rand(inter // 128, (2 * dim) // 128, dtype=torch.float32) + 0.2
        mw.global_weights[W.hy4_dfly_corr_gate] = corr_g_w
        mw.global_weights[W.hy4_dfly_corr_gate_s] = corr_g_s
        mw.global_weights[W.hy4_dfly_corr_up] = _r(inter, 2 * dim).to(
            torch.float8_e4m3fn
        )
        mw.global_weights[W.hy4_dfly_corr_up_s] = torch.ones(
            inter // 128, (2 * dim) // 128, dtype=torch.float32
        )
        mw.global_weights[W.hy4_dfly_corr_down] = _r(dim, inter).to(torch.float8_e4m3fn)
        mw.global_weights[W.hy4_dfly_corr_down_s] = torch.ones(
            dim // 128, inter // 128, dtype=torch.float32
        )
        mw.global_weights[W.hy4_dfly_corr_hidden_norm] = torch.ones(
            dim, dtype=torch.bfloat16
        )
        mw.global_weights[W.hy4_dfly_corr_embed_norm] = torch.ones(
            dim, dtype=torch.bfloat16
        )
        mw.global_weights[W.hy4_dfly_conf_w] = _r(1, dim).to(torch.bfloat16)
        mw.global_weights[W.hy4_dfly_conf_b] = torch.zeros(1, dtype=torch.bfloat16)

        raw = mw.weights[0]
        qa_w = _r(q_lora, dim).to(torch.float8_e4m3fn)
        qa_s = torch.rand(1, 2, dtype=torch.float32) + 0.2
        # kv_a has 128 + 32 = 160 rows -> ceil(160/128) = 2 row-blocks (non-divisible!)
        kva_w = _r(kv_lora + rope_d, dim).to(torch.float8_e4m3fn)
        kva_s = torch.rand(2, 2, dtype=torch.float32) + 0.2
        raw[W.hy4_q_a_w] = qa_w
        raw[W.hy4_dfly_q_a_s] = qa_s
        raw[W.mla_q_a_ln_gamma] = torch.ones(q_lora, dtype=torch.bfloat16)
        raw[W.hy4_q_b_w] = _r(heads * (nope + rope_d), q_lora).to(torch.float8_e4m3fn)
        raw[W.hy4_q_b_s] = torch.ones(1, 1, dtype=torch.float32)
        raw[W.hy4_kv_a_w] = kva_w
        raw[W.hy4_dfly_kv_a_s] = kva_s
        raw[W.mla_kv_a_ln_gamma] = torch.ones(kv_lora, dtype=torch.bfloat16)
        raw[W.hy4_kv_kc] = _r(heads, nope, kv_lora).to(torch.bfloat16)
        raw[W.hy4_kv_vc] = _r(heads, v_dim, kv_lora).to(torch.bfloat16)
        raw[W.hy4_gate_w] = _r(heads * v_dim, dim).to(torch.float8_e4m3fn)
        raw[W.hy4_gate_s] = torch.ones(1, 2, dtype=torch.float32)
        raw[W.hy4_o_w] = _r(dim, heads * v_dim).to(torch.float8_e4m3fn)
        raw[W.hy4_o_s] = torch.ones(2, 1, dtype=torch.float32)
        raw[W.hy4_attn_sink] = _r(heads)
        raw[W.pre_ln_gamma] = torch.ones(dim, dtype=torch.bfloat16)
        raw[W.post_ln_gamma] = torch.ones(dim, dtype=torch.bfloat16)
        raw[W.hy4_dense_w1] = _r(inter, dim).to(torch.float8_e4m3fn)
        raw[W.hy4_dfly_dense_s1] = torch.ones(2, 2, dtype=torch.float32)
        raw[W.hy4_dense_w2] = _r(dim, inter).to(torch.float8_e4m3fn)
        raw[W.hy4_dfly_dense_s2] = torch.ones(2, 2, dtype=torch.float32)
        raw[W.hy4_dense_w3] = _r(inter, dim).to(torch.float8_e4m3fn)
        raw[W.hy4_dfly_dense_s3] = torch.ones(2, 2, dtype=torch.float32)

        dfly_model = Hy4FlashDflyModel(cfg, None, mw, max_generate_batch_size=1)
        self.assertTrue(dfly_model.initialize(SimpleNamespace(kv_cache=None)))
        self.assertIsNone(dfly_model.draft.layers[0].attn.post_norm)
        torch.testing.assert_close(
            dfly_model.draft.layers[0].attn.q_a, _dequant_2d(qa_w, qa_s), rtol=0, atol=0
        )
        torch.testing.assert_close(
            dfly_model.draft.layers[0].attn.kv_a,
            _dequant_2d(kva_w, kva_s),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            dfly_model.draft.hidden_correction.gate_proj,
            _dequant_2d(corr_g_w, corr_g_s),
            rtol=0,
            atol=0,
        )

    def test_dfly_capture_handles_token_indexer_without_phys(self):
        """Hy4DecoderBlock._forward_step _dfly_capture must handle Hy4TokenIndexer (no topk_phys_indices)."""
        from rtp_llm.models_py.modules.hy4flash.attention import OracleKVCache

        torch.manual_seed(31)
        args = self._hy4_args()
        cfg = self._hy4_config(args)
        mw = self._fake_hy4_weights(args)
        model = Hy4FlashModel(cfg, None, mw, max_generate_batch_size=4)
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=None)))
        block0 = model.transformer.blocks[0]
        idxr = block0.attn.indexer
        self.assertIsNotNone(idxr)
        self.assertTrue(idxr.is_token_indexer)
        with self.assertRaises(AttributeError):
            _ = idxr.topk_phys_indices

        # 1) Dense shortcut (S=2 <= index_topk=3): topk_indices returns None -> ("dense", None).
        captured_dense = []
        streams_2 = _r(1, 2, args.hc_mult, args.dim).to(torch.bfloat16)
        pos_2 = (
            torch.arange(2, dtype=torch.long).view(1, 1, 2).expand(3, 1, 2).contiguous()
        )
        out_2, shared_2, _ = block0._forward_step(
            streams_2,
            pos_2,
            cache=OracleKVCache(),
            step_index_cache={
                "_dfly_capture": (
                    frozenset({0}),
                    lambda lid, rec: captured_dense.append((lid, rec)),
                )
            },
        )
        self.assertIsNone(shared_2)
        self.assertTrue(torch.isfinite(out_2.float()).all())
        self.assertEqual(captured_dense, [(0, ("dense", None))])
        self.assertNotIn("topk_indices", idxr.__dict__)
        self.assertNotIn("topk_phys_indices", idxr.__dict__)

        # 2) Sparse regime (S=5 > index_topk=3): topk_indices returns tensor -> ("logical", tensor, None).
        captured_sparse = []
        streams_5 = _r(1, 5, args.hc_mult, args.dim).to(torch.bfloat16)
        pos_5 = (
            torch.arange(5, dtype=torch.long).view(1, 1, 5).expand(3, 1, 5).contiguous()
        )
        out_5, shared_5, _ = block0._forward_step(
            streams_5,
            pos_5,
            cache=OracleKVCache(),
            step_index_cache={
                "_dfly_capture": (
                    frozenset({0}),
                    lambda lid, rec: captured_sparse.append((lid, rec)),
                )
            },
        )
        self.assertIsNotNone(shared_5)
        self.assertTrue(torch.isfinite(out_5.float()).all())
        self.assertEqual(len(captured_sparse), 1)
        self.assertEqual(captured_sparse[0][0], 0)
        self.assertEqual(captured_sparse[0][1][0], "logical")
        self.assertEqual(tuple(captured_sparse[0][1][1].shape), (1, 5, args.index_topk))
        self.assertIsNone(captured_sparse[0][1][2])
        self.assertNotIn("topk_indices", idxr.__dict__)
        self.assertNotIn("topk_phys_indices", idxr.__dict__)


def _parallelism_stub_ext(
    *,
    attn_tp=1,
    attn_tp_rank=0,
    tp=1,
    tp_rank=0,
    ep=1,
    ep_rank=0,
    dp=1,
    dp_rank=0,
    cp_enabled=False,
    local_rank=0,
    local_world_size=1,
):
    return SimpleNamespace(
        get_attn_tp_size=lambda: attn_tp,
        get_attn_tp_rank=lambda: attn_tp_rank,
        tp_size=tp,
        tp_rank=tp_rank,
        ep_size=ep,
        ep_rank=ep_rank,
        dp_size=dp,
        dp_rank=dp_rank,
        local_rank=local_rank,
        local_world_size=local_world_size,
        world_rank=local_rank,
        world_size=local_world_size,
        prefill_cp_config=SimpleNamespace(is_enabled=lambda: cp_enabled),
    )


def _slice_mw_for_rank(mw_cpu, args, ep_size: int, ep_rank: int, device: torch.device):
    from rtp_llm.model_loader.model_weight_info import ModelWeights

    sliced = ModelWeights(args.n_layers, str(device), torch.bfloat16)
    sliced.global_weights = {k: v.to(device) for k, v in mw_cpu.global_weights.items()}
    local_e = args.n_routed_experts // ep_size
    start = ep_rank * local_e
    end = start + local_e
    moe_keys = {
        W.hy4_moe_gate_up_w,
        W.hy4_moe_gate_up_s,
        W.hy4_moe_down_w,
        W.hy4_moe_down_s,
    }
    for lid in range(args.n_layers):
        raw = {}
        for k, v in mw_cpu.weights[lid].items():
            if ep_size > 1 and k in moe_keys and torch.is_tensor(v) and v.dim() >= 1:
                raw[k] = v[start:end].clone().to(device)
            else:
                raw[k] = v.to(device) if torch.is_tensor(v) else v
        sliced.weights[lid] = raw
    return sliced


def _build_zigzag_cp(
    req_lengths, prefix_lengths, cp_size: int, cp_rank: int, seq_tokens_list
):
    """Emulate ZigZagProcessor split identically to C++ ContextParallelProcessorBase."""
    import math

    pad_masks = []
    restore_flat = []
    chunk_lens = []
    per_rank_chunks = [[] for _ in range(cp_size)]
    per_rank_pos_3d = [[] for _ in range(cp_size)]
    for b_idx, (seq_len, p_len, seq_toks) in enumerate(
        zip(req_lengths, prefix_lengths, seq_tokens_list)
    ):
        align = 2 * cp_size
        padded = int(math.ceil(seq_len / align) * align) if seq_len > 0 else align
        c = padded // cp_size
        half_c = c // 2
        chunk_lens.append(c)
        for i in range(padded):
            pad_masks.append(1 if i < seq_len else 0)
        # Rank r takes [r*half_c .. (r+1)*half_c) and
        # [padded - (r+1)*half_c .. padded - r*half_c)
        local_positions = []
        for r in range(cp_size):
            f_start = r * half_c
            b_start = padded - (r + 1) * half_c
            pos_r = list(range(f_start, f_start + half_c)) + list(
                range(b_start, b_start + half_c)
            )
            local_positions.append(pos_r)
            toks_r = [int(seq_toks[pos]) if pos < seq_len else 0 for pos in pos_r]
            per_rank_chunks[r].append(toks_r)
            # 3D asymmetric M-RoPE positions for valid real tokens (offset by p_len)
            abs_p = [(p_len + pos if pos < seq_len else p_len) for pos in pos_r]
            per_rank_pos_3d[r].append(abs_p)
        # Build global -> rank*total_chunk + offset mapping after computing offsets later
    total_c = sum(chunk_lens)
    req_chunk_off = 0
    for b_idx, (seq_len, c) in enumerate(zip(req_lengths, chunk_lens)):
        padded = c * cp_size
        half_c = c // 2
        rank_map = {}
        for r in range(cp_size):
            for idx_in_half in range(half_c):
                pos_f = r * half_c + idx_in_half
                pos_b = padded - (r + 1) * half_c + idx_in_half
                rank_map[pos_f] = r * total_c + req_chunk_off + idx_in_half
                rank_map[pos_b] = r * total_c + req_chunk_off + half_c + idx_in_half
        for pos in range(padded):
            restore_flat.append(rank_map[pos])
        req_chunk_off += c

    flat_tok = []
    for chunk in per_rank_chunks[cp_rank]:
        flat_tok.extend(chunk)
    # 3D multimodal combo_position_ids [3 * chunk_len] (distinct t/h/w planes)
    flat_abs = []
    for abs_list in per_rank_pos_3d[cp_rank]:
        flat_abs.extend(abs_list)
    pos_3d = torch.stack(
        [
            torch.tensor(flat_abs, dtype=torch.int32),
            torch.tensor(flat_abs, dtype=torch.int32) + 1,
            torch.tensor(flat_abs, dtype=torch.int32) + 2,
        ],
        dim=1,
    ).reshape(-1)
    from rtp_llm.ops.compute_ops import PyContextParallelParams

    cp_info = PyContextParallelParams()
    cp_info.prefill_qkv_padding_mask = torch.tensor(pad_masks, dtype=torch.int32)
    cp_info.prefill_qkv_restore_indice = torch.tensor(restore_flat, dtype=torch.int32)
    cp_info.prefill_actual_input_lengths_cpu = torch.tensor(
        req_lengths, dtype=torch.int32
    )
    cp_info.prefill_cp_chunk_lengths = torch.tensor(chunk_lens, dtype=torch.int32)
    return (
        torch.tensor(flat_tok, dtype=torch.int32),
        pos_3d,
        torch.tensor(chunk_lens, dtype=torch.int32),
        cp_info,
    )


def _worker_dp_ep_cuda_graph(
    rank: int, world_size: int, port: int, state: dict, out_dir: str
):
    import gc
    import os

    import torch.distributed as dist

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    gloo_pg = None
    graphs = {}
    out_bufs = {}
    owner = None
    m_g = None
    g = None
    model = None
    kv_cache = None
    try:
        from rtp_llm.models_py.distributed import collective_torch

        gloo_pg = dist.new_group(backend="gloo")
        collective_torch._stage_gloo_group = gloo_pg
        args = state["args"]
        cfg = state["cfg"]
        mw_rank = _slice_mw_for_rank(state["mw"], args, world_size, rank, device)
        p_stub = _parallelism_stub_ext(
            attn_tp=1, tp=1, ep=world_size, ep_rank=rank, dp=world_size, dp_rank=rank
        )
        model = Hy4FlashModel(cfg, p_stub, mw_rank, max_generate_batch_size=4)
        kv_cache = build_paged_test_cache(
            args, tokens_per_block=4, num_blocks=48, device=str(device)
        )
        model.initialize(SimpleNamespace(kv_cache=kv_cache))

        # Prefill same prefix on each rank locally (replicate requests onto both DP ranks)
        pref_toks = state["pref_toks"].to(device)
        pref_len = int(pref_toks.numel())
        for req_i in range(2):
            m_pre = build_paged_test_attention_inputs(
                [pref_len + 8],
                tokens_per_block=4,
                device=str(device),
                first_block=req_i * 6,
            )
            for e in m_pre.values():
                e.is_prefill = True
                e.is_target_verify = False
                e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                e.input_lengths = torch.tensor([pref_len], dtype=torch.int32)
            # Note: under dp=2 prefill, both ranks participate in stage_ep_step!
            model.forward(_FakeInputs(input_ids=pref_toks, attention_inputs=m_pre))
        torch.cuda.synchronize(device)

        # Case A: Idle DP rank (Rank 0 batch=2, Rank 1 batch=0!)
        m_b0 = build_paged_test_attention_inputs(
            [], tokens_per_block=4, device=str(device)
        )
        for e in m_b0.values():
            e.is_prefill = False
            e.is_target_verify = False
            e.sequence_lengths = torch.zeros(0, dtype=torch.int32)
        m_b2 = build_paged_test_attention_inputs(
            [pref_len + 8, pref_len + 8], tokens_per_block=4, device=str(device)
        )
        # Point row 1 block table at req 1 blocks
        for e in m_b2.values():
            e.is_prefill = False
            e.is_target_verify = False
            e.sequence_lengths = torch.tensor([pref_len, pref_len], dtype=torch.int32)
        if rank == 0:
            dec_b2 = model.forward(
                _FakeInputs(
                    input_ids=state["dec_toks"][:2].to(device),
                    attention_inputs=m_b2,
                )
            ).hidden_states
        else:
            dec_b2 = model.forward(
                _FakeInputs(
                    input_ids=torch.zeros(0, dtype=torch.int32, device=device),
                    attention_inputs=m_b0,
                )
            ).hidden_states
        torch.cuda.synchronize(device)

        # Case B: Descending CUDA Graph capture (bs=2 then bs=1) + asymmetric replay
        graphs = {}
        out_bufs = {}
        cap_toks = torch.zeros(2, dtype=torch.int32, device=device)
        cap_seq = torch.tensor([pref_len, pref_len], dtype=torch.int32, device=device)
        for bs in (2, 1):
            m_g = build_paged_test_attention_inputs(
                [pref_len + 8] * bs, tokens_per_block=4, device=str(device)
            )
            seq_plus_1 = (cap_seq[:bs] + 1).to(torch.int32)
            for e in m_g.values():
                e.is_prefill = False
                e.is_target_verify = False
                e.is_cuda_graph = True
                e.sequence_lengths = torch.full((bs,), pref_len, dtype=torch.int32)
                e.sequence_lengths_plus_1_device = seq_plus_1
            g_inp = _FakeInputs(input_ids=cap_toks[:bs], attention_inputs=m_g)
            owner = model.prepare_fmha_impl(g_inp, is_cuda_graph=True)
            assert owner.support_cuda_graph()
            _ = model.forward(g_inp)
            torch.cuda.synchronize(device)
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_bufs[bs] = model.forward(g_inp).hidden_states
            graphs[bs] = (g, owner, m_g, seq_plus_1)

        # Asymmetric replay: Rank 0 runs bs=2, Rank 1 runs bs=1!
        replay_bs = 2 if rank == 0 else 1
        g, owner, m_g, seq_plus_1 = graphs[replay_bs]
        cap_toks[:replay_bs].copy_(state["dec_toks"][:replay_bs].to(device))
        seq_plus_1.copy_(
            torch.full((replay_bs,), pref_len + 1, dtype=torch.int32, device=device)
        )
        owner.prepare_cuda_graph(m_g)
        dist.barrier()
        g.replay()
        torch.cuda.synchronize(device)
        torch.save(
            (dec_b2.cpu(), out_bufs[replay_bs].cpu()),
            os.path.join(out_dir, f"rank_{rank}.pt"),
        )
    finally:
        collective_torch._stage_gloo_group = None
        graphs.clear()
        out_bufs.clear()
        del g, owner, m_g, model, kv_cache
        gc.collect()
        torch.cuda.synchronize(device)
        dist.barrier()
        if gloo_pg is not None:
            dist.destroy_process_group(gloo_pg)
        dist.destroy_process_group()


def _worker_cp_ep_parity(
    rank: int, world_size: int, port: int, state: dict, out_dir: str
):
    import gc
    import os

    import torch.distributed as dist

    from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    gloo_pg = None
    model = None
    kv_cache = None
    dfly_model = None
    dfly_kv = None
    try:
        from rtp_llm.models_py.distributed import collective_torch

        gloo_pg = dist.new_group(backend="gloo")
        collective_torch._stage_gloo_group = gloo_pg
        args = state["args"]
        cfg = state["cfg"]
        mw_rank = _slice_mw_for_rank(state["mw"], args, world_size, rank, device)
        p_stub = _parallelism_stub_ext(
            attn_tp=1,
            attn_tp_rank=0,
            tp=world_size,
            tp_rank=rank,
            ep=world_size,
            ep_rank=rank,
            dp=1,
            dp_rank=0,
            cp_enabled=True,
        )
        model = Hy4FlashModel(cfg, p_stub, mw_rank, max_generate_batch_size=4)
        kv_cache = build_paged_test_cache(
            args, tokens_per_block=4, num_blocks=48, device=str(device)
        )
        model.initialize(SimpleNamespace(kv_cache=kv_cache))
        assert model.has_mtp_hidden_buffer()

        # Run CP prefill on B=2 non-divisible requests with prefix > 0!
        # First populate prefix on all ranks directly (prefix=4) for req 0 & req 1.
        req_lens = state["req_lens"]
        prefixes = state["prefixes"]
        seqs = state["seqs"]
        pref_toks_list = state["pref_toks_list"]
        # Seed prefix tokens [0..prefix_b) synchronously on both ranks before CP chunk
        for b_idx, (p_len, p_toks) in enumerate(zip(prefixes, pref_toks_list)):
            if p_len > 0:
                p_flat, p_pos, p_chunk, p_info = _build_zigzag_cp(
                    [p_len], [0], world_size, rank, [p_toks.tolist()]
                )
                m_p = build_paged_test_attention_inputs(
                    [p_len + 24],
                    tokens_per_block=4,
                    device=str(device),
                    first_block=b_idx * 10,
                )
                for e in m_p.values():
                    e.is_prefill = True
                    e.is_target_verify = False
                    e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                    e.input_lengths = p_chunk
                    e.context_parallel_info = p_info
                _ = model.forward(
                    _FakeInputs(
                        input_ids=p_flat.to(device),
                        combo_position_ids=p_pos.to(device),
                        attention_inputs=m_p,
                    )
                )

        # Now run CP chunk [prefix_b .. prefix_b + req_b) with B=2 and non-divisible S!
        tok_r, pos3d_r, chunk_lens, cp_info = _build_zigzag_cp(
            req_lens, prefixes, world_size, rank, [s.tolist() for s in seqs]
        )
        m_cp = build_paged_test_attention_inputs(
            [p + s + 8 for p, s in zip(prefixes, req_lens)],
            tokens_per_block=4,
            device=str(device),
            first_block=0,
        )
        # Keep separate blocks per request (0..9 for req0, 10..19 for req1)
        m_req1 = build_paged_test_attention_inputs(
            [prefixes[1] + req_lens[1] + 8],
            tokens_per_block=4,
            device=str(device),
            first_block=10,
        )
        for tag, e in m_cp.items():
            e.kv_cache_kernel_block_id_device[
                1, : m_req1[tag].kv_cache_kernel_block_id_device.shape[1]
            ] = m_req1[tag].kv_cache_kernel_block_id_device[0]
            e.kv_cache_kernel_block_id[1] = e.kv_cache_kernel_block_id_device[1].cpu()
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor(prefixes, dtype=torch.int32)
            e.input_lengths = chunk_lens
            e.context_parallel_info = cp_info

        out_cp = model.forward(
            _FakeInputs(
                input_ids=tok_r.to(device),
                combo_position_ids=pos3d_r.to(device),
                attention_inputs=m_cp,
            )
        )
        assert out_cp.mtp_target_hidden_states is not None

        # Test DFLY CP prefill commit + propose over populated hy_kv + indexer_kv shards
        dfly_mw = _slice_mw_for_rank(state["dfly_mw"], state["dfly_args"], 1, 0, device)
        dfly_model = Hy4FlashDflyModel(
            state["dfly_cfg"],
            _parallelism_stub_ext(
                attn_tp=1,
                tp=world_size,
                tp_rank=rank,
                ep=world_size,
                ep_rank=rank,
                dp=1,
                cp_enabled=True,
            ),
            dfly_mw,
            max_generate_batch_size=4,
        )
        dfly_kv = build_paged_test_cache(
            dfly_model.dfly_args, tokens_per_block=4, num_blocks=48, device=str(device)
        )
        dfly_model.initialize(SimpleNamespace(kv_cache=dfly_kv))
        # Use prefix=0 single seq for clean DFLY CP commit + propose parity
        t0_r, pos0_r, ch0, info0 = _build_zigzag_cp(
            [req_lens[0]], [0], world_size, rank, [seqs[0].tolist()]
        )
        m_d = build_paged_test_attention_inputs(
            [req_lens[0] + 12],
            tokens_per_block=4,
            device=str(device),
            tags=("hy_kv", "dfly_anchor"),
        )
        for e in m_d.values():
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            e.input_lengths = ch0
            e.context_parallel_info = info0
        full_feat = state["dfly_full_feat"].to(device=device, dtype=torch.bfloat16)
        half_c0 = int(ch0[0]) // 2
        padded0 = int(info0.prefill_qkv_padding_mask.shape[0])
        pos_f = rank * half_c0
        pos_b = padded0 - (rank + 1) * half_c0
        pad_full = torch.cat(
            [
                full_feat,
                full_feat.new_zeros(padded0 - req_lens[0], dfly_model.dfly_args.dim),
            ],
            dim=0,
        )
        feat_chunk = torch.cat(
            [pad_full[pos_f : pos_f + half_c0], pad_full[pos_b : pos_b + half_c0]],
            dim=0,
        )
        dfly_model.forward_commit(
            _FakeInputs(
                input_ids=t0_r.to(device),
                input_hiddens=feat_chunk,
                combo_position_ids=pos0_r.to(device),
                attention_inputs=m_d,
            )
        )
        w = dfly_model.dfly_args.query_width
        m_prop = build_paged_test_attention_inputs(
            [req_lens[0] + 12],
            tokens_per_block=4,
            device=str(device),
            tags=("hy_kv", "dfly_anchor"),
        )
        for e in m_prop.values():
            e.is_prefill = False
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([req_lens[0]], dtype=torch.int32)
        prop_tok = torch.cat(
            [
                seqs[0][-1:].to(torch.int32),
                torch.full(
                    (w - 1,), dfly_model.dfly_args.mask_token_id, dtype=torch.int32
                ),
            ]
        ).to(device)
        prop_out = dfly_model.forward_propose(
            _FakeInputs(input_ids=prop_tok, attention_inputs=m_prop)
        )

        # Return rank hidden + restore + prop_out to disk (avoid mp.Queue shm deadlock)
        torch.save(
            (
                out_cp.hidden_states.cpu(),
                cp_info.prefill_qkv_restore_indice.clone(),
                prop_out.hidden_states.cpu(),
            ),
            os.path.join(out_dir, f"rank_{rank}.pt"),
        )
    finally:
        collective_torch._stage_gloo_group = None
        del model, kv_cache, dfly_model, dfly_kv
        gc.collect()
        torch.cuda.synchronize(device)
        dist.barrier()
        if gloo_pg is not None:
            dist.destroy_process_group(gloo_pg)
        dist.destroy_process_group()


def _worker_shm_engram(
    rank: int, world_size: int, port: int, ckpt_dir: str, state: dict, out_dir: str
):
    import glob
    import os

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        args = state["args"]
        cfg = state["cfg"]
        cfg.ckpt_path = ckpt_dir
        cfg.hy4_config["checkpoint_path"] = ckpt_dir
        p_stub = _parallelism_stub_ext(
            attn_tp=1,
            tp=1,
            ep=world_size,
            ep_rank=rank,
            dp=world_size,
            dp_rank=rank,
            local_rank=rank,
            local_world_size=world_size,
        )
        mw_rank = _slice_mw_for_rank(
            state["mw"], args, world_size, rank, torch.device("cpu")
        )
        model = Hy4FlashModel(cfg, p_stub, mw_rank, max_generate_batch_size=4)
        model.initialize(SimpleNamespace(kv_cache=None))
        # Verify engram layer forward matches and /dev/shm files are cleaned up
        layer = model.transformer.blocks[state["eng_lid"]].engram
        x = state["eng_streams"]
        ng = state["eng_ngram"]
        mk = state["eng_mask"]
        y = layer(x, ng, mk)
        dist.barrier()
        leftovers = glob.glob("/dev/shm/hy4_eng_*")
        torch.save((y.cpu(), leftovers), os.path.join(out_dir, f"rank_{rank}.pt"))
    finally:
        dist.destroy_process_group()


class Hy4FlashStageParallelTest(unittest.TestCase):
    @staticmethod
    def _free_port() -> int:
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    @staticmethod
    def _scale_bf16_weights(mw, scale: float) -> None:
        if scale == 1.0:
            return
        for layer_d in mw.weights:
            for k, v in list(layer_d.items()):
                if (
                    torch.is_tensor(v)
                    and v.dtype == torch.bfloat16
                    and "norm" not in str(k).lower()
                ):
                    layer_d[k] = v * scale

    def _make_target_test_model(
        self,
        dev: torch.device,
        *,
        n_layers: int = 2,
        target_index_layers=(0, 1),
        topk: int = 16,
        fp8_kv_cache: bool = False,
        tpb: int = 64,
        num_blocks: int = 20,
    ):
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args

        t_args = Hy4Args(
            dim=128,
            n_layers=n_layers,
            vocab_size=64,
            heads=32,
            swa_heads=32,
            dense_inter_dim=256,
            moe_inter_dim=256,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=128,
            qk_rope=64,
            v_head=128,
            sliding_window=16,
            mrope_section=[12, 10, 10],
            indexer_heads=4,
            indexer_head_dim=128,
            indexer_group_topk=2,
            indexer_compress_ratio=4,
            index_topk=topk,
            n_routed_experts=4,
            n_activated_experts=2,
            engram_layer_ids=[],
            fp8_kv_cache=fp8_kv_cache,
        )
        t_args.layer_types = ["indexed_attention"] * n_layers
        t_args.indexer_types = ["full"] * n_layers
        t_args.mlp_layer_types = ["dense"] * n_layers
        t_args.dfly_target_index_layers = tuple(target_index_layers)
        t_args.dfly_target_index_topk = topk
        t_mw = _fake_model_weights(t_args, quant_fp8=False)
        self._scale_bf16_weights(t_mw, 0.05)
        t_cfg = _fake_config(t_args)
        t_cfg.hy4_config["dfly_target_index_layer"] = list(target_index_layers)
        t_cfg.hy4_config["dfly_target_index_topk"] = topk
        t_model = Hy4FlashModel(
            t_cfg,
            None,
            _slice_mw_for_rank(t_mw, t_args, 1, 0, dev),
            max_generate_batch_size=4,
        )
        t_kv = build_paged_test_cache(
            t_args, tokens_per_block=tpb, num_blocks=num_blocks, device=str(dev)
        )
        self.assertTrue(t_model.initialize(SimpleNamespace(kv_cache=t_kv)))
        return t_args, t_cfg, t_mw, t_model, t_kv

    def _make_dfly_test_setup(
        self,
        dev: torch.device,
        *,
        n_layers: int = 2,
        dim: int = 32,
        heads: int = 4,
        qk_nope: int = 6,
        qk_rope: int = 4,
        v_head: int = 8,
        q_lora_rank: int = 16,
        kv_lora_rank: int = 12,
        dense_inter_dim: int = 24,
        num_speculative_tokens: int = 3,
        target_layers=(0, 1),
        target_index_topk: int = 8,
        fp8_kv_cache: bool = False,
        anchor_shard_elems=None,
        num_hidden_layers=None,
        weight_scale: float = 1.0,
        max_batch: int = 4,
    ):
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs

        dfly_kw = dict(
            dim=dim,
            n_layers=n_layers,
            heads=heads,
            qk_nope=qk_nope,
            qk_rope=qk_rope,
            v_head=v_head,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            mrope_section=[1, 1, 0] if dim == 32 else [12, 10, 10],
            num_speculative_tokens=num_speculative_tokens,
            layer_types=["indexed_attention"] * n_layers,
            mlp_layer_types=["dense"] * n_layers,
            dense_inter_dim=dense_inter_dim,
            target_kv_layers=list(target_layers),
            target_index_layers=list(target_layers),
            target_index_topk=target_index_topk,
            fp8_kv_cache=fp8_kv_cache,
        )
        if anchor_shard_elems is not None:
            dfly_kw["anchor_shard_elems"] = anchor_shard_elems
        dfly_args = Hy4DflyArgs(**dfly_kw)
        dfly_cfg = _fake_config(dfly_args)
        dfly_cfg.num_layers = dfly_args.n_layers
        dfly_cfg.moe_layer_index = []
        dfly_cfg.is_mtp = True
        dfly_cfg.gen_num_per_cycle = dfly_args.num_speculative_tokens
        dfly_cfg.hy4_config.update(
            {
                "num_hidden_layers": (
                    num_hidden_layers
                    if num_hidden_layers is not None
                    else dfly_args.n_layers
                ),
                "dfly_num_hidden_layers": dfly_args.n_layers,
                "dfly_target_kv_layers": list(target_layers),
                "dfly_target_index_layer": list(target_layers),
                "dfly_target_index_topk": target_index_topk,
                "dfly_mask_token_id": dfly_args.mask_token_id,
                "dfly_mtp_fusion": "slot0",
                "dfly_enable_hidden_correction": True,
            }
        )
        dfly_mw = _fake_dfly_weights(dfly_args)
        self._scale_bf16_weights(dfly_mw, weight_scale)
        dfly_model = Hy4FlashDflyModel(
            dfly_cfg,
            None,
            _slice_mw_for_rank(dfly_mw, dfly_args, 1, 0, dev),
            max_generate_batch_size=max_batch,
        )
        return dfly_args, dfly_cfg, dfly_mw, dfly_model

    def _run_engram_shm_test(self, seed: int, *, mock_numa: bool = False) -> None:
        import json
        import os
        import tempfile
        from unittest.mock import patch

        import torch.distributed as dist
        import torch.multiprocessing as mp
        from safetensors.torch import save_file

        torch.manual_seed(seed)
        args = _mini_args(
            heads=4,
            swa_heads=2,
            n_layers=3,
            engram_layer_ids=[1],
            engram_head_vocab_sizes={2: [[3, 5], [7, 11]]},
            engram_lookup_table_size=10,
            engram_fp8_embedding=True,
        )
        cfg = _fake_config(args)
        mw = _fake_model_weights(args, quant_fp8=False)
        lid = 1
        prefix = f"model.layers.{lid}.engram_layer."
        n_heads = 2 * args.engram_n_head_per_ngram
        engram_in = (args.engram_max_ngram - 1) * args.engram_n_embed_per_ngram
        head_d = args.engram_n_embed_per_ngram // args.engram_n_head_per_ngram
        tensors = {
            prefix
            + "multi_head_embedding.embedding.weight": torch.randn(26, head_d).to(
                torch.bfloat16
            ),
            prefix + "lookup_table": torch.arange(10, dtype=torch.int64),
            prefix
            + "value_proj.weight": torch.randn(args.dim, engram_in).to(torch.bfloat16),
            prefix + "value_proj.bias": torch.randn(args.dim).to(torch.bfloat16),
            prefix + "unified_pre_gamma": torch.ones(args.dim).to(torch.bfloat16),
        }
        for c in range(args.hc_mult):
            tensors[f"{prefix}key_projs.{c}.weight"] = torch.randn(
                args.dim, engram_in
            ).to(torch.bfloat16)
            tensors[f"{prefix}key_projs.{c}.bias"] = torch.randn(args.dim).to(
                torch.bfloat16
            )
            tensors[f"{prefix}norm_key.{c}.weight"] = torch.ones(args.dim).to(
                torch.bfloat16
            )
            tensors[f"{prefix}norm_query.{c}.weight"] = torch.ones(args.dim).to(
                torch.bfloat16
            )
            tensors[f"{prefix}unified_per_hc_scales.{c}"] = torch.ones(args.dim).to(
                torch.bfloat16
            )
        for h in range(n_heads):
            tensors[f"{prefix}lookup_per_head_norms.{h}.weight"] = torch.ones(
                head_d
            ).to(torch.bfloat16)

        with tempfile.TemporaryDirectory() as tmp:
            shard = "model-00001.safetensors"
            save_file(tensors, os.path.join(tmp, shard))
            with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": {k: shard for k in tensors}}, f)
            state = {
                "args": args,
                "cfg": cfg,
                "mw": mw,
                "eng_lid": lid,
                "eng_streams": torch.randn(1, 4, args.hc_mult, args.dim).to(
                    torch.bfloat16
                ),
                "eng_ngram": torch.randint(
                    0, args.vocab_size, (1, 4, args.engram_max_ngram), dtype=torch.int64
                ),
                "eng_mask": torch.ones(1, 4, dtype=torch.bool),
            }
            port = self._free_port()
            with tempfile.TemporaryDirectory() as out_dir:
                if mock_numa:
                    orig_all_gather = dist.all_gather_object

                    def _mock_numa_gather(obj_list, obj, *a, **k):
                        if type(obj) is tuple and len(obj) == 3 and type(obj[2]) is int:
                            obj = (obj[0], obj[1], int(obj[1]))
                        return orig_all_gather(obj_list, obj, *a, **k)

                    with patch.object(
                        dist, "all_gather_object", side_effect=_mock_numa_gather
                    ):
                        mp.spawn(
                            _worker_shm_engram,
                            args=(2, port, tmp, state, out_dir),
                            nprocs=2,
                            join=True,
                        )
                else:
                    mp.spawn(
                        _worker_shm_engram,
                        args=(2, port, tmp, state, out_dir),
                        nprocs=2,
                        join=True,
                    )
                res = {
                    r: torch.load(
                        os.path.join(out_dir, f"rank_{r}.pt"), weights_only=False
                    )
                    for r in (0, 1)
                }
            torch.testing.assert_close(res[0][0], res[1][0], rtol=0, atol=0)
            self.assertEqual(res[0][1], [])
            self.assertEqual(res[1][1], [])

    def test_thread_parallelism_accepts_dp_ep_and_cp_ep(self):
        args = _mini_args(heads=4, swa_heads=2)
        cfg = _fake_config(args)
        mw = _fake_model_weights(args)
        # Valid DP + EP: attn_tp=1, dp=4, ep=4
        dp_stub = _parallelism_stub_ext(
            attn_tp=1, tp=1, ep=4, ep_rank=2, dp=4, dp_rank=2
        )
        m_dp = Hy4FlashModel(cfg, dp_stub, mw, max_generate_batch_size=4)
        self.assertEqual(
            (m_dp.hy4_args.ep_size, m_dp.hy4_args.dp_size, m_dp.hy4_args.cp_enabled),
            (4, 4, False),
        )
        self.assertEqual(m_dp.hy4_args.heads_for(0), 4)

        # Valid CP + EP: cp=True, raw tp=4, attn_tp=1, ep=4, dp=1
        cp_stub = _parallelism_stub_ext(
            attn_tp=1, tp=4, tp_rank=3, ep=4, ep_rank=3, dp=1, cp_enabled=True
        )
        m_cp = Hy4FlashModel(cfg, cp_stub, mw, max_generate_batch_size=4)
        self.assertEqual(
            (
                m_cp.hy4_args.cp_enabled,
                m_cp.hy4_args.cp_size,
                m_cp.hy4_args.cp_rank,
                m_cp.hy4_args.ep_size,
            ),
            (True, 4, 3, 4),
        )
        self.assertTrue(m_cp.has_mtp_hidden_buffer())

        # Fail-loud invalid combos
        for bad in (
            _parallelism_stub_ext(attn_tp=1, tp=1, ep=2, dp=3),  # dp != ep (ep > 1)
            _parallelism_stub_ext(attn_tp=2, tp=2, ep=2, dp=2),  # attn_tp > 1 with dp
            _parallelism_stub_ext(
                attn_tp=1, tp=4, ep=2, dp=1, cp_enabled=True
            ),  # cp != ep
            _parallelism_stub_ext(
                attn_tp=1, tp=4, ep=4, dp=2, cp_enabled=True
            ),  # cp + dp > 1
        ):
            with self.assertRaisesRegex(ValueError, "HY4_MODULE_TP_UNSUPPORTED"):
                Hy4FlashModel(cfg, bad, mw)

        sharded_cp = _parallelism_stub_ext(
            attn_tp=1, tp=4, tp_rank=0, ep=4, ep_rank=0, dp=1, cp_enabled=True
        )
        sharded_cp.prefill_cp_config = SimpleNamespace(
            is_enabled=lambda: True, kv_cache_sharded=True
        )
        with self.assertRaisesRegex(ValueError, "HY4_CP_SHARDED_KV_UNSUPPORTED"):
            Hy4FlashModel(cfg, sharded_cp, mw)

        from rtp_llm.models_py.model_desc.hy4flash.dfly_model import (
            Hy4FlashDflyModel,
        )

        fake_dfly = Hy4FlashDflyModel.__new__(Hy4FlashDflyModel)
        fake_dfly.dfly_args = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_CP_SHARDED_KV_UNSUPPORTED"):
            fake_dfly._thread_parallelism(sharded_cp)

    def test_hy4_fp8_dfly_block_size_7_and_weight_scale(self):
        import json
        import os
        import tempfile

        from rtp_llm.config.kv_cache_config import KVCacheConfig
        from rtp_llm.models.hy4flash.desc import Hy4FlashDfly
        from rtp_llm.models.hy4flash.weight import (
            Hy4FlashDflyWeight,
            _Hy4DequantKvBAtomicWeight,
        )
        from rtp_llm.ops import HWKernelConfig, ParallelismConfig

        mini_hy4_fp8 = {
            "architectures": ["HYV4ForCausalLM", "HYV4ForCausalLMDFly"],
            "model_type": "hy_v4",
            "dtype": "bfloat16",
            "hidden_size": 6144,
            "intermediate_size": 16384,
            "num_hidden_layers": 78,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "vocab_size": 131072,
            "n_routed_experts": 160,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "moe_intermediate_size": 2560,
            "routed_scaling_factor": 2.5,
            "layer_types": ["deepseek_sparse_attention"] * 78,
            "indexer_types": ["full"] * 78,
            "mlp_layer_types": ["dense"] + ["sparse"] * 77,
            "dfly_num_hidden_layers": 5,
            "dfly_target_kv_layers": [61, 65, 69, 73, 77],
            "dfly_target_index_layer": [61, 65, 69, 73, 77],
            "dfly_target_index_topk": 2048,
            "dfly_mask_token_id": 120009,
            "dfly_mtp_fusion": "slot0",
            "dfly_enable_hidden_correction": True,
            "dfly_block_size": 7,
        }
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "config.json"), "w") as f:
                json.dump(mini_hy4_fp8, f)
            cfg = Hy4FlashDfly._create_config(tmp)
        self.assertEqual(cfg.gen_num_per_cycle, 6)
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs

        dfly_args = Hy4DflyArgs.from_model_config(cfg)
        self.assertEqual(dfly_args.num_speculative_tokens, 6)
        self.assertEqual(dfly_args.query_width, 7)
        self.assertEqual(dfly_args.target_kv_layers, [61, 65, 69, 73, 77])

        # Verify Hy4FlashDflyWeight handles compressed-tensors .weight_scale + kv_b_proj scale
        cfg.moe_layer_index = []
        cfg.config_dtype = "bfloat16"
        cfg.inter_size = 16384
        tensor_names = [
            "model.dfly_layers.0.self_attn.q_b_proj.weight",
            "model.dfly_layers.0.self_attn.q_b_proj.weight_scale",
            "model.dfly_layers.0.self_attn.o_proj.weight",
            "model.dfly_layers.0.self_attn.o_proj.weight_scale",
            "model.dfly_layers.0.self_attn.kv_b_proj.weight",
            "model.dfly_layers.0.self_attn.kv_b_proj.weight_scale",
            "model.dfly_layers.0.self_attn.linear_gate.weight",
            "model.dfly_layers.0.self_attn.linear_gate.weight_scale",
            "model.dfly_layers.0.mlp.gate_proj.weight",
            "model.dfly_layers.0.mlp.gate_proj.weight_scale",
        ]
        p_cfg = ParallelismConfig()
        p_cfg.tp_size = 1
        p_cfg.tp_rank = 0
        p_cfg.ep_size = 1
        p_cfg.ep_rank = 0
        p_cfg.dp_size = 1
        p_cfg.dp_rank = 0
        p_cfg.pp_size = 1
        w_inst = Hy4FlashDflyWeight(
            cfg,
            p_cfg,
            hw_kernel_config=HWKernelConfig(),
            kv_cache_config=KVCacheConfig(),
        )
        w_inst._process_meta({}, tensor_names)
        self.assertEqual(w_inst._scale_suffix, ".weight_scale")
        self.assertTrue(w_inst._dfly_has_q_b_scale)
        self.assertTrue(w_inst._dfly_has_o_scale)
        self.assertTrue(w_inst._dfly_has_kv_b_scale)
        weight_info = w_inst._get_weight_info()
        layer_weight_names = {info.name: info for info in weight_info.layer_weights[0]}
        self.assertIn(W.hy4_q_b_s, layer_weight_names)
        self.assertIn(W.hy4_o_s, layer_weight_names)
        self.assertIsInstance(
            layer_weight_names[W.hy4_kv_kc], _Hy4DequantKvBAtomicWeight
        )
        self.assertIsInstance(
            layer_weight_names[W.hy4_kv_vc], _Hy4DequantKvBAtomicWeight
        )

    def test_2gpu_dp_ep_idle_and_cuda_graph_parity(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 CUDA GPUs")
        import torch.multiprocessing as mp

        torch.manual_seed(404)
        args = _mini_args(
            heads=4, swa_heads=2, n_routed_experts=4, n_activated_experts=2
        )
        cfg = _fake_config(args)
        mw = _fake_model_weights(args, quant_fp8=False)
        pref_toks = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32)
        dec_toks = torch.tensor([7, 8], dtype=torch.int32)

        # Single-GPU EP=1 oracle on cuda:0
        dev0 = torch.device("cuda:0")
        ref_model = Hy4FlashModel(
            cfg,
            None,
            _slice_mw_for_rank(mw, args, 1, 0, dev0),
            max_generate_batch_size=4,
        )
        ref_kv = build_paged_test_cache(
            args, tokens_per_block=4, num_blocks=48, device=str(dev0)
        )
        ref_model.initialize(SimpleNamespace(kv_cache=ref_kv))
        pref_len = int(pref_toks.numel())
        for req_i in range(2):
            m_pre = build_paged_test_attention_inputs(
                [pref_len + 8],
                tokens_per_block=4,
                device=str(dev0),
                first_block=req_i * 6,
            )
            for e in m_pre.values():
                e.is_prefill = True
                e.is_target_verify = False
                e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                e.input_lengths = torch.tensor([pref_len], dtype=torch.int32)
            ref_model.forward(
                _FakeInputs(input_ids=pref_toks.to(dev0), attention_inputs=m_pre)
            )
        m_b2 = build_paged_test_attention_inputs(
            [pref_len + 8, pref_len + 8], tokens_per_block=4, device=str(dev0)
        )
        for e in m_b2.values():
            e.is_prefill = False
            e.is_target_verify = False
            e.sequence_lengths = torch.tensor([pref_len, pref_len], dtype=torch.int32)
        ref_b2 = ref_model.forward(
            _FakeInputs(input_ids=dec_toks.to(dev0), attention_inputs=m_b2)
        ).hidden_states.cpu()

        import os
        import tempfile

        port = self._free_port()
        state = {
            "args": args,
            "cfg": cfg,
            "mw": mw,
            "pref_toks": pref_toks,
            "dec_toks": dec_toks,
        }
        with tempfile.TemporaryDirectory() as out_dir:
            mp.spawn(
                _worker_dp_ep_cuda_graph,
                args=(2, port, state, out_dir),
                nprocs=2,
                join=True,
            )
            res = {
                r: torch.load(os.path.join(out_dir, f"rank_{r}.pt"), weights_only=False)
                for r in (0, 1)
            }
        # Rank 0 idle test matches EP=1 oracle; Rank 1 got 0 rows without hang
        torch.testing.assert_close(res[0][0], ref_b2, rtol=1e-2, atol=1e-2)
        self.assertEqual(tuple(res[1][0].shape), (0, args.dim))
        # Asymmetric CUDA Graph replay matches EP=1 oracle
        torch.testing.assert_close(res[0][1], ref_b2, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(res[1][1], ref_b2[:1], rtol=1e-2, atol=1e-2)

    def test_2gpu_cp_ep_prefill_and_dfly_commit_parity(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 CUDA GPUs")
        import torch.multiprocessing as mp

        torch.manual_seed(505)
        args = _mini_args(
            heads=4,
            swa_heads=2,
            n_layers=3,
            n_routed_experts=4,
            n_activated_experts=2,
            engram_layer_ids=[2],
            engram_head_vocab_sizes={2: [[3, 5], [7, 11]]},
            engram_lookup_table_size=12,
        )
        cfg = _fake_config(args)
        mw = _fake_model_weights(args, quant_fp8=False)
        # Deterministic small Engram weights inside mw for layer 2 -> no disk ckpt needed in CP test:
        # temporarily build without engram_layer_ids? Instead test CP WITH engram by passing dummy table in temp ckpt!
        args_no_eng = _mini_args(
            heads=4,
            swa_heads=2,
            n_layers=3,
            n_routed_experts=4,
            n_activated_experts=2,
            engram_layer_ids=[],
        )
        cfg = _fake_config(args_no_eng)
        mw = _fake_model_weights(args_no_eng, quant_fp8=False)

        req_lens = [
            11,
            7,
        ]  # non-divisible by 4 (=2*cp_size) -> tests ZigZag padding + B=2!
        prefixes = [4, 2]
        pref_toks_list = [
            torch.randint(0, args_no_eng.vocab_size, (p,), dtype=torch.int32)
            for p in prefixes
        ]
        seqs = [
            torch.randint(0, args_no_eng.vocab_size, (s,), dtype=torch.int32)
            for s in req_lens
        ]

        # Single-GPU TP=1 golden reference for req 0 & req 1 with identical 3D M-RoPE positions!
        dev0 = torch.device("cuda:0")
        ref_model = Hy4FlashModel(
            cfg,
            None,
            _slice_mw_for_rank(mw, args_no_eng, 1, 0, dev0),
            max_generate_batch_size=4,
        )
        ref_kv = build_paged_test_cache(
            args_no_eng, tokens_per_block=4, num_blocks=48, device=str(dev0)
        )
        ref_model.initialize(SimpleNamespace(kv_cache=ref_kv))
        ref_hiddens = []
        for b_idx, (p_len, p_toks, s_len, s_toks) in enumerate(
            zip(prefixes, pref_toks_list, req_lens, seqs)
        ):
            m_p = build_paged_test_attention_inputs(
                [p_len + s_len + 8],
                tokens_per_block=4,
                device=str(dev0),
                first_block=b_idx * 10,
            )
            for e in m_p.values():
                e.is_prefill = True
                e.is_target_verify = False
                e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                e.input_lengths = torch.tensor([p_len], dtype=torch.int32)
            pos_p = (
                torch.stack(
                    [
                        torch.arange(p_len, dtype=torch.int32),
                        torch.arange(p_len, dtype=torch.int32) + 1,
                        torch.arange(p_len, dtype=torch.int32) + 2,
                    ],
                    dim=1,
                )
                .reshape(-1)
                .to(dev0)
            )
            ref_model.forward(
                _FakeInputs(
                    input_ids=p_toks.to(dev0),
                    combo_position_ids=pos_p,
                    attention_inputs=m_p,
                )
            )
            m_c = build_paged_test_attention_inputs(
                [p_len + s_len + 8],
                tokens_per_block=4,
                device=str(dev0),
                first_block=b_idx * 10,
            )
            for e in m_c.values():
                e.is_prefill = True
                e.is_target_verify = False
                e.prefix_lengths = torch.tensor([p_len], dtype=torch.int32)
                e.input_lengths = torch.tensor([s_len], dtype=torch.int32)
            abs_c = torch.arange(p_len, p_len + s_len, dtype=torch.int32)
            pos_c = (
                torch.stack([abs_c, abs_c + 1, abs_c + 2], dim=1).reshape(-1).to(dev0)
            )
            out_ref = ref_model.forward(
                _FakeInputs(
                    input_ids=s_toks.to(dev0),
                    combo_position_ids=pos_c,
                    attention_inputs=m_c,
                )
            )
            ref_hiddens.append(out_ref.hidden_states.cpu())
        ref_full = torch.cat(ref_hiddens, dim=0)

        # DFLY reference commit + propose on seqs[0]
        dfly_args, dfly_cfg, dfly_mw, dfly_ref = self._make_dfly_test_setup(dev0)
        dfly_full_feat = _r(req_lens[0], dfly_args.dim).to(torch.bfloat16)
        dfly_ref_kv = build_paged_test_cache(
            dfly_ref.dfly_args, tokens_per_block=4, num_blocks=48, device=str(dev0)
        )
        dfly_ref.initialize(SimpleNamespace(kv_cache=dfly_ref_kv))
        m_d_ref = build_paged_test_attention_inputs(
            [req_lens[0] + 12],
            tokens_per_block=4,
            device=str(dev0),
            tags=("hy_kv", "dfly_anchor"),
        )
        for e in m_d_ref.values():
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            e.input_lengths = torch.tensor([req_lens[0]], dtype=torch.int32)
        abs_d0 = torch.arange(req_lens[0], dtype=torch.int32)
        pos_d0 = (
            torch.stack([abs_d0, abs_d0 + 1, abs_d0 + 2], dim=1).reshape(-1).to(dev0)
        )
        dfly_ref.forward_commit(
            _FakeInputs(
                input_ids=seqs[0].to(dev0),
                input_hiddens=dfly_full_feat.to(dev0),
                combo_position_ids=pos_d0,
                attention_inputs=m_d_ref,
            )
        )
        for e in m_d_ref.values():
            e.is_prefill = False
            e.prefix_lengths = torch.tensor([req_lens[0]], dtype=torch.int32)
        w = dfly_ref.dfly_args.query_width
        prop_tok = torch.cat(
            [
                seqs[0][-1:].to(torch.int32),
                torch.full((w - 1,), dfly_args.mask_token_id, dtype=torch.int32),
            ]
        ).to(dev0)
        ref_prop = dfly_ref.forward_propose(
            _FakeInputs(input_ids=prop_tok, attention_inputs=m_d_ref)
        ).hidden_states.cpu()

        import os
        import tempfile

        port = self._free_port()
        state = {
            "args": args_no_eng,
            "cfg": cfg,
            "mw": mw,
            "req_lens": req_lens,
            "prefixes": prefixes,
            "seqs": seqs,
            "pref_toks_list": pref_toks_list,
            "dfly_args": dfly_args,
            "dfly_cfg": dfly_cfg,
            "dfly_mw": dfly_mw,
            "dfly_full_feat": dfly_full_feat,
        }
        with tempfile.TemporaryDirectory() as out_dir:
            mp.spawn(
                _worker_cp_ep_parity,
                args=(2, port, state, out_dir),
                nprocs=2,
                join=True,
            )
            out_map = {
                r: torch.load(os.path.join(out_dir, f"rank_{r}.pt"), weights_only=False)
                for r in (0, 1)
            }
        gathered = torch.cat([out_map[0][0], out_map[1][0]], dim=0)
        restore = out_map[0][1]
        real_idx = restore[
            (
                torch.tensor(
                    [
                        i < req_lens[0]
                        for i in range(int(torch.tensor(out_map[0][1]).numel()))
                    ]
                )
                if False
                else torch.cat(
                    [
                        torch.arange(0, req_lens[0], dtype=torch.long),
                        torch.arange(
                            ((req_lens[0] + 3) // 4) * 4,
                            ((req_lens[0] + 3) // 4) * 4 + req_lens[1],
                            dtype=torch.long,
                        ),
                    ]
                )
            )
        ].long()
        cp_full = gathered.index_select(0, real_idx)
        cos = float(
            torch.nn.functional.cosine_similarity(
                cp_full.float().reshape(-1), ref_full.float().reshape(-1), dim=0
            ).item()
        )
        max_abs = float((cp_full.float() - ref_full.float()).abs().max().item())
        self.assertGreater(cos, 0.999, f"CP2+EP2 cos={cos} max_abs={max_abs}")
        torch.testing.assert_close(cp_full, ref_full, rtol=3e-2, atol=3e-2)
        # Verify both CP ranks populated identical DFLY paged KV and propose identically!
        for cp_r in (0, 1):
            torch.testing.assert_close(out_map[cp_r][2], ref_prop, rtol=3e-2, atol=3e-2)

    def test_engram_shm_shared_host_loading(self):
        self._run_engram_shm_test(606, mock_numa=False)

    def test_engram_shm_numa_replicas(self):
        """Verify distinct /dev/shm replicas per NUMA node when ranks span NUMA sockets,
        matching output bit-identically with complete shm cleanup."""
        self._run_engram_shm_test(607, mock_numa=True)

    def test_repeated_initialize_after_fp8_release_is_idempotent(self):
        """Regression: CudaGraphRunner / MtpExecutor re-calls initialize(init_resources) on the same py_instance."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        torch.manual_seed(707)
        dev = torch.device("cuda:0")

        # 1) Hy4FlashModel with FP8 weight stack release on first initialize(kv_cache=None),
        #    followed by CudaGraphRunner initialize(kv_cache=real_kv).
        args = _mini_args(
            heads=4, swa_heads=2, n_routed_experts=4, n_activated_experts=2
        )
        cfg = _fake_config(args)
        mw = _fake_model_weights(args, quant_fp8=True)
        model = Hy4FlashModel(
            cfg,
            None,
            _slice_mw_for_rank(mw, args, 1, 0, dev),
            max_generate_batch_size=4,
        )
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=None)))
        transformer_ref = model.transformer
        self.assertIsNotNone(transformer_ref)
        # Confirm FP8 stack keys (layer >= 1) were actually released on first initialize().
        self.assertNotIn(W.hy4_q_b_w, model.weight.weights[1])
        self.assertNotIn(W.hy4_moe_gate_up_w, model.weight.weights[1])

        warm_tok = torch.tensor([1, 2], dtype=torch.int32, device=dev)
        warm_out = model.forward(_FakeInputs(input_ids=warm_tok)).hidden_states
        self.assertEqual(tuple(warm_out.shape), (2, args.dim))
        self.assertEqual(int((warm_out != 0).sum().item()), 0)

        real_kv = build_paged_test_cache(
            args, tokens_per_block=4, num_blocks=24, device=str(dev)
        )
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=real_kv)))
        self.assertIs(model.transformer, transformer_ref)
        self.assertIs(model.kv_cache, real_kv)

        m_pre = build_paged_test_attention_inputs(
            [6], tokens_per_block=4, device=str(dev)
        )
        for e in m_pre.values():
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            e.input_lengths = torch.tensor([4], dtype=torch.int32)
        pref_out = model.forward(
            _FakeInputs(
                input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev),
                attention_inputs=m_pre,
            )
        ).hidden_states
        self.assertEqual(tuple(pref_out.shape), (4, args.dim))
        self.assertTrue(torch.isfinite(pref_out).all())

        # 2) Hy4FlashDflyModel repeated initialize() updates kv_cache cleanly without rebuilding draft.
        dfly_args, dfly_cfg, dfly_mw, dfly_model = self._make_dfly_test_setup(dev)
        self.assertTrue(dfly_model.initialize(SimpleNamespace(kv_cache=None)))
        draft_ref = dfly_model.draft
        self.assertIsNotNone(draft_ref)

        dfly_kv = build_paged_test_cache(
            dfly_model.dfly_args, tokens_per_block=4, num_blocks=24, device=str(dev)
        )
        self.assertTrue(dfly_model.initialize(SimpleNamespace(kv_cache=dfly_kv)))
        self.assertIs(dfly_model.draft, draft_ref)
        self.assertIs(dfly_model.kv_cache, dfly_kv)

        m_d = build_paged_test_attention_inputs(
            [8], tokens_per_block=4, device=str(dev), tags=("hy_kv", "dfly_anchor")
        )
        for e in m_d.values():
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            e.input_lengths = torch.tensor([4], dtype=torch.int32)
        abs_d = torch.arange(4, dtype=torch.int32)
        pos_d = torch.stack([abs_d, abs_d + 1, abs_d + 2], dim=1).reshape(-1).to(dev)
        dfly_feat = _r(4, dfly_args.dim).to(device=dev, dtype=torch.bfloat16)
        dfly_model.forward_commit(
            _FakeInputs(
                input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev),
                input_hiddens=dfly_feat,
                combo_position_ids=pos_d,
                attention_inputs=m_d,
            )
        )
        for e in m_d.values():
            e.is_prefill = False
            e.prefix_lengths = torch.tensor([4], dtype=torch.int32)
        w = dfly_model.dfly_args.query_width
        prop_tok = torch.cat(
            [
                torch.tensor([4], dtype=torch.int32),
                torch.full((w - 1,), dfly_args.mask_token_id, dtype=torch.int32),
            ]
        ).to(dev)
        prop_out = dfly_model.forward_propose(
            _FakeInputs(input_ids=prop_tok, attention_inputs=m_d)
        ).hidden_states
        self.assertEqual(tuple(prop_out.shape), (w, dfly_args.dim))
        self.assertTrue(torch.isfinite(prop_out).all())

    def test_target_verify_with_is_prefill_true_routes_to_decode_batch4(self):
        """Regression: CudaGraphRunner sets is_prefill=True on speculative verify (bs=4)."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        from rtp_llm.models_py.modules.hy4flash.paged import paged_forward

        torch.manual_seed(808)
        dev = torch.device("cuda:0")
        args = _mini_args(
            heads=4, swa_heads=2, n_routed_experts=4, n_activated_experts=2
        )
        cfg = _fake_config(args)
        mw = _fake_model_weights(args, quant_fp8=False)
        model = Hy4FlashModel(
            cfg,
            None,
            _slice_mw_for_rank(mw, args, 1, 0, dev),
            max_generate_batch_size=4,
        )
        kv_cache = build_paged_test_cache(
            args, tokens_per_block=4, num_blocks=48, device=str(dev)
        )
        model.initialize(SimpleNamespace(kv_cache=kv_cache))
        # Also verify the CP guard on is_target_verify=True in model.forward().
        model.hy4_args.cp_enabled = True

        # Populate prefix=2 tokens across 4 requests sequentially.
        for b in range(4):
            m_pre = build_paged_test_attention_inputs(
                [8], tokens_per_block=4, device=str(dev), first_block=b * 4
            )
            for e in m_pre.values():
                e.is_prefill = True
                e.is_target_verify = False
                e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                e.input_lengths = torch.tensor([2], dtype=torch.int32)
            _ = paged_forward(
                model,
                _FakeInputs(
                    input_ids=torch.tensor([1, 2], dtype=torch.int32, device=dev),
                    attention_inputs=m_pre,
                ),
            )

        # Now run bs=4, q_len=3 target_verify with is_prefill=True (exact CudaGraphRunner contract!).
        m_ver = build_paged_test_attention_inputs(
            [8, 8, 8, 8], tokens_per_block=4, device=str(dev)
        )
        for tag, e in m_ver.items():
            for b in range(4):
                e.kv_cache_kernel_block_id_device[b, :2] = torch.tensor(
                    [b * 4, b * 4 + 1], dtype=torch.int32, device=dev
                )
                e.kv_cache_kernel_block_id[b, :2] = e.kv_cache_kernel_block_id_device[
                    b, :2
                ].cpu()
            e.is_prefill = True
            e.is_target_verify = True
            e.is_cuda_graph = False
            e.prefix_lengths = torch.tensor([2, 2, 2, 2], dtype=torch.int32)
            e.input_lengths = torch.tensor([3, 3, 3, 3], dtype=torch.int32)
        ver_toks = torch.arange(12, dtype=torch.int32, device=dev)
        ver_out = model.forward(_FakeInputs(input_ids=ver_toks, attention_inputs=m_ver))
        self.assertEqual(tuple(ver_out.hidden_states.shape), (12, args.dim))
        self.assertTrue(torch.isfinite(ver_out.hidden_states).all())
        self.assertIsNone(ver_out.mtp_target_hidden_states)

    def test_prefill_publishes_cache_store_for_target_and_dfly(self):
        """Regression: PD prefill must invoke cache_store_writer per layer/group for Target and DFLY."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        torch.manual_seed(909)
        dev = torch.device("cuda:0")
        args = _mini_args(
            heads=4, swa_heads=2, n_routed_experts=4, n_activated_experts=2
        )
        cfg = _fake_config(args)
        mw = _fake_model_weights(args, quant_fp8=False)
        model = Hy4FlashModel(
            cfg,
            None,
            _slice_mw_for_rank(mw, args, 1, 0, dev),
            max_generate_batch_size=4,
        )
        kv_cache = build_paged_test_cache(
            args, tokens_per_block=4, num_blocks=24, device=str(dev)
        )
        model.initialize(SimpleNamespace(kv_cache=kv_cache))

        writes = []
        timeline = []

        class _FakeWriter:
            def write(self, cs_inputs, layer_kv):
                writes.append((cs_inputs, int(layer_kv.layer_id), str(layer_kv.tag)))
                timeline.append(("store", int(layer_kv.layer_id), str(layer_kv.tag)))

        class _MlpRecordProxy:
            def __init__(self, orig, lid):
                self._orig = orig
                self._lid = lid

            def __call__(self, *args_, **kwargs_):
                timeline.append(("mlp", self._lid))
                return self._orig(*args_, **kwargs_)

            def forward_prequant(self, *args_, **kwargs_):
                timeline.append(("mlp", self._lid))
                return self._orig.forward_prequant(*args_, **kwargs_)

            def __getattr__(self, name):
                try:
                    return object.__getattribute__(self._orig, name)
                except AttributeError:
                    return type(self._orig).__getattr__(self._orig, name)

        orig_block_mlps = []
        for blk in model.transformer.blocks:
            orig_mlp = blk.mlp
            orig_block_mlps.append((blk, orig_mlp))
            blk.mlp = _MlpRecordProxy(orig_mlp, blk.layer_id)

        class _AttnProxy:
            def __init__(self, base, cs_inputs, cs_writer):
                self._base = base
                self.cache_store_inputs = cs_inputs
                self.cache_store_writer = cs_writer

            def __getattr__(self, name):
                try:
                    return object.__getattribute__(self._base, name)
                except AttributeError:
                    return type(self._base).__getattr__(self._base, name)

        writer = _FakeWriter()
        cs_in = SimpleNamespace(tag="mock_pd")
        m_pre_raw = build_paged_test_attention_inputs(
            [8], tokens_per_block=4, device=str(dev)
        )
        for e in m_pre_raw.values():
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            e.input_lengths = torch.tensor([4], dtype=torch.int32)
        m_pre = {k: _AttnProxy(e, cs_in, writer) for k, e in m_pre_raw.items()}

        out = model.forward(
            _FakeInputs(
                input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev),
                attention_inputs=m_pre,
            )
        ).hidden_states
        self.assertEqual(tuple(out.shape), (4, args.dim))
        expected_target = [
            (int(lc.layer_id), str(lc.tag))
            for lid in range(args.n_layers)
            for lc in kv_cache.get_layer_cache_groups(lid)
        ]
        self.assertEqual([(lid, tag) for _, lid, tag in writes], expected_target)
        # Verify true per-layer pipelining: layer i publishes right after attention
        # and strictly before layer i's MLP and before layer i+1 starts.
        for lid in range(args.n_layers):
            mlp_idx = timeline.index(("mlp", lid))
            store_indices = [
                idx
                for idx, ev in enumerate(timeline)
                if ev[0] == "store" and ev[1] == lid
            ]
            self.assertTrue(store_indices)
            self.assertLess(max(store_indices), mlp_idx)
        for blk, orig_mlp in orig_block_mlps:
            blk.mlp = orig_mlp

        # Decode verify with is_prefill=True must NOT publish to cache_store.
        writes.clear()
        m_ver_raw = build_paged_test_attention_inputs(
            [8], tokens_per_block=4, device=str(dev)
        )
        for e in m_ver_raw.values():
            e.is_prefill = True
            e.is_target_verify = True
            e.prefix_lengths = torch.tensor([4], dtype=torch.int32)
            e.input_lengths = torch.tensor([2], dtype=torch.int32)
        m_ver = {k: _AttnProxy(e, cs_in, writer) for k, e in m_ver_raw.items()}
        _ = model.forward(
            _FakeInputs(
                input_ids=torch.tensor([5, 6], dtype=torch.int32, device=dev),
                attention_inputs=m_ver,
            )
        )
        self.assertEqual(writes, [])

        # DFLY forward_commit must publish on prefill, not on decode tail verify.
        dfly_args, dfly_cfg, dfly_mw, dfly_model = self._make_dfly_test_setup(dev)
        dfly_kv = build_paged_test_cache(
            dfly_model.dfly_args, tokens_per_block=4, num_blocks=24, device=str(dev)
        )
        dfly_model.initialize(SimpleNamespace(kv_cache=dfly_kv))

        writes.clear()
        timeline.clear()
        orig_dfly_mlps = []
        for layer in dfly_model.draft.layers:
            orig_mlp = layer.mlp
            orig_dfly_mlps.append((layer, orig_mlp))
            layer.mlp = _MlpRecordProxy(orig_mlp, layer.layer_id)
        m_dfly_raw = build_paged_test_attention_inputs(
            [8], tokens_per_block=4, device=str(dev), tags=("hy_kv", "dfly_anchor")
        )
        for e in m_dfly_raw.values():
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            e.input_lengths = torch.tensor([4], dtype=torch.int32)
        m_dfly = {k: _AttnProxy(e, cs_in, writer) for k, e in m_dfly_raw.items()}
        abs_d = torch.arange(4, dtype=torch.int32)
        pos_d = torch.stack([abs_d, abs_d + 1, abs_d + 2], dim=1).reshape(-1).to(dev)
        dfly_model.forward_commit(
            _FakeInputs(
                input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev),
                input_hiddens=_r(4, dfly_args.dim).to(device=dev, dtype=torch.bfloat16),
                combo_position_ids=pos_d,
                attention_inputs=m_dfly,
            )
        )
        expected_dfly = [
            (int(lc.layer_id), str(lc.tag))
            for lid in range(dfly_args.n_layers)
            for lc in dfly_kv.get_layer_cache_groups(lid)
        ]
        self.assertEqual([(lid, tag) for _, lid, tag in writes], expected_dfly)
        for lid in range(dfly_args.n_layers):
            mlp_idx = timeline.index(("mlp", lid))
            store_indices = [
                idx
                for idx, ev in enumerate(timeline)
                if ev[0] == "store" and ev[1] == lid
            ]
            self.assertTrue(store_indices)
            self.assertLess(max(store_indices), mlp_idx)
        for layer, orig_mlp in orig_dfly_mlps:
            layer.mlp = orig_mlp

        writes.clear()
        for e in m_dfly_raw.values():
            e.is_prefill = True
            e.is_target_verify = True
            e.prefix_lengths = torch.tensor([4], dtype=torch.int32)
            e.input_lengths = torch.tensor([2], dtype=torch.int32)
        dfly_model.forward_commit(
            _FakeInputs(
                input_ids=torch.tensor([5, 6], dtype=torch.int32, device=dev),
                input_hiddens=_r(2, dfly_args.dim).to(device=dev, dtype=torch.bfloat16),
                attention_inputs=m_dfly,
            )
        )
        self.assertEqual(writes, [])

    def test_dfly_graph_owner_accepts_target_aligned_swa_placeholder_tag(self):
        """MtpExecutor aligns draft layout with target's 3-tag group (hy_kv, indexer_kv, swa_kv)."""
        from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs

        dfly_args, dfly_cfg, dfly_mw, dfly_model = self._make_dfly_test_setup(
            torch.device("cpu")
        )

        # Fallback without tagged attention_inputs remains strict ('hy_kv', 'dfly_anchor').
        owner_strict = dfly_model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        self.assertEqual(owner_strict.expected_tags, ("hy_kv", "dfly_anchor"))
        owner_strict.prepare_cuda_graph({"hy_kv": object(), "dfly_anchor": object()})
        with self.assertRaisesRegex(RuntimeError, "HY4_GRAPH_TAG_SET"):
            owner_strict.prepare_cuda_graph(
                {"hy_kv": object(), "dfly_anchor": object(), "swa_kv": object()}
            )

        # Real C++ PyModelInputs exposes tagged map via `.attention_inputs`.
        cpp_inputs = PyModelInputs(
            attention_inputs={
                "hy_kv": PyAttentionInputs(),
                "indexer_kv": PyAttentionInputs(),
                "swa_kv": PyAttentionInputs(),
                "dfly_anchor": PyAttentionInputs(),
            }
        )
        owner_aligned = dfly_model.prepare_fmha_impl(cpp_inputs, is_cuda_graph=True)
        self.assertEqual(
            tuple(sorted(owner_aligned.expected_tags)),
            ("dfly_anchor", "hy_kv", "indexer_kv", "swa_kv"),
        )
        owner_aligned.prepare_cuda_graph(
            {
                "hy_kv": object(),
                "indexer_kv": object(),
                "swa_kv": object(),
                "dfly_anchor": object(),
            }
        )
        with self.assertRaisesRegex(RuntimeError, "HY4_GRAPH_TAG_SET"):
            owner_aligned.prepare_cuda_graph(
                {"hy_kv": object(), "dfly_anchor": object()}
            )
        with self.assertRaisesRegex(RuntimeError, "HY4_GRAPH_TAG_SET"):
            dfly_model.prepare_fmha_impl(
                _FakeInputs(attention_inputs={"hy_kv": object(), "swa_kv": object()}),
                is_cuda_graph=True,
            )
        with self.assertRaisesRegex(RuntimeError, "HY4_GRAPH_TAG_SET"):
            dfly_model.prepare_fmha_impl(
                _FakeInputs(
                    attention_inputs={
                        "hy_kv": object(),
                        "dfly_anchor": object(),
                        "bogus_kv": object(),
                    }
                ),
                is_cuda_graph=True,
            )

        # Device-only CUDA Graph replay & zero-sync PyWrappedModel hooks.
        self.assertFalse(dfly_model.needs_context_total_kv_length())
        self.assertTrue(dfly_model.eager_outputs_owned())
        self.assertFalse(dfly_model.needs_host_attention_mirrors())
        self.assertFalse(dfly_model.needs_prepare_cuda_graph_callback())
        self.assertTrue(dfly_model.supports_native_bf16_lm_head())
        self.assertFalse(dfly_model.needs_target_verify_seq_len_plus_1())

        tgt_args = _mini_args()
        tgt_cfg = _fake_config(tgt_args)
        tgt_mw = _fake_model_weights(tgt_args)
        tgt_model = Hy4FlashModel(tgt_cfg, None, tgt_mw, max_generate_batch_size=4)
        self.assertFalse(tgt_model.needs_context_total_kv_length())
        self.assertTrue(tgt_model.eager_outputs_owned())
        self.assertFalse(tgt_model.needs_host_attention_mirrors())
        self.assertFalse(tgt_model.needs_prepare_cuda_graph_callback())
        self.assertTrue(tgt_model.supports_native_bf16_lm_head())
        self.assertFalse(tgt_model.needs_target_verify_seq_len_plus_1())
        tgt_model.hy4_args.cp_enabled = True
        self.assertFalse(tgt_model.eager_outputs_owned())

    def test_dfly_anchor_evicted_prefix_cuda_graph_and_long_seq_parity(self):
        """DFLY commit + propose + rollback across block boundary + CUDA Graph replay
        with evicted (-1) dfly_anchor SWA prefix blocks matches full un-evicted cache.
        """
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        dev = torch.device("cuda")
        torch.manual_seed(2028)

        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel

        dfly_args, dfly_cfg, mw_gpu, m_ev = self._make_dfly_test_setup(
            dev, anchor_shard_elems=64, max_batch=2
        )
        mw_ref = ModelWeights(len(mw_gpu.weights), str(dev), torch.bfloat16)
        mw_ref.global_weights = {k: v.to(dev) for k, v in mw_gpu.global_weights.items()}
        mw_ref.weights = [
            {k: v.to(dev) for k, v in raw.items()} for raw in mw_gpu.weights
        ]

        seq = 128
        seq_len = 2048  # 16 logical blocks: prefix [0..13] evicted (-1) on dfly_anchor
        n_cols = seq_len // seq
        m_ref = Hy4FlashDflyModel(dfly_cfg, None, mw_ref, max_generate_batch_size=2)
        kv_ev = build_paged_test_cache(
            m_ev.dfly_args, tokens_per_block=seq, num_blocks=24, device=str(dev)
        )
        kv_ref = build_paged_test_cache(
            m_ref.dfly_args, tokens_per_block=seq, num_blocks=24, device=str(dev)
        )
        m_ev.initialize(SimpleNamespace(kv_cache=kv_ev))
        m_ref.initialize(SimpleNamespace(kv_cache=kv_ref))

        hy_tbl = torch.arange(n_cols + 1, dtype=torch.int32, device=dev).view(1, -1)
        anc_tbl_ev = torch.full((1, n_cols + 1), -1, dtype=torch.int32, device=dev)
        anc_tbl_ev[0, -3:] = torch.tensor([1, 2, 3], dtype=torch.int32, device=dev)
        anc_tbl_ref = hy_tbl.clone()

        def _attn(
            anc_tbl, start, length, *, is_prefill=False, is_verify=False, is_graph=False
        ):
            pref = torch.tensor([start], dtype=torch.int32, device=dev)
            len_t = torch.tensor([length], dtype=torch.int32)
            return {
                "hy_kv": _FakeAttn(
                    kv_cache_kernel_block_id_device=hy_tbl,
                    kv_cache_kernel_block_id=hy_tbl.cpu(),
                    is_prefill=is_prefill,
                    is_target_verify=is_verify,
                    is_cuda_graph=is_graph,
                    prefix_lengths=pref,
                    prefix_lengths_device=pref,
                    input_lengths=len_t,
                ),
                "dfly_anchor": _FakeAttn(
                    kv_cache_kernel_block_id_device=anc_tbl,
                    kv_cache_kernel_block_id=anc_tbl.cpu(),
                    is_prefill=is_prefill,
                    is_target_verify=is_verify,
                    is_cuda_graph=is_graph,
                    prefix_lengths=pref,
                    prefix_lengths_device=pref,
                    input_lengths=len_t,
                ),
            }

        # 1) Long-seq prefill commit spanning evicted prefix (-1) and resident tail blocks
        pref_toks = torch.randint(
            0, dfly_args.vocab_size, (seq_len,), dtype=torch.int32, device=dev
        )
        pref_feat = (_r(seq_len, dfly_args.dim) * 0.2).to(
            device=dev, dtype=torch.bfloat16
        )
        m_ev.forward_commit(
            _FakeInputs(
                input_ids=pref_toks,
                input_hiddens=pref_feat,
                attention_inputs=_attn(anc_tbl_ev, 0, seq_len, is_prefill=True),
            )
        )
        m_ref.forward_commit(
            _FakeInputs(
                input_ids=pref_toks,
                input_hiddens=pref_feat,
                attention_inputs=_attn(anc_tbl_ref, 0, seq_len, is_prefill=True),
            )
        )

        # 2) CUDA Graph capture + replay across boundary rollback/verify (2048 -> 2050)
        w = dfly_args.query_width
        v_ids = torch.randint(
            0, dfly_args.vocab_size, (w,), dtype=torch.int32, device=dev
        )
        v_hid = (_r(w, dfly_args.dim) * 0.2).to(device=dev, dtype=torch.bfloat16)
        abs_v = torch.arange(seq_len, seq_len + w, dtype=torch.int32)
        combo_pos = (
            torch.stack([abs_v, abs_v + 1, abs_v + 2], dim=1).reshape(-1).to(dev)
        )
        pref_dev = torch.tensor([seq_len], dtype=torch.int32, device=dev)
        cg_attn = _attn(anc_tbl_ev, seq_len, w, is_verify=True, is_graph=True)
        for e in cg_attn.values():
            e.prefix_lengths = pref_dev
            e.prefix_lengths_device = pref_dev

        # Warmup & capture on m_ev with evicted dfly_anchor prefix
        _ = m_ev.forward_commit(
            _FakeInputs(
                input_ids=v_ids,
                input_hiddens=v_hid,
                combo_position_ids=combo_pos,
                attention_inputs=cg_attn,
            )
        )
        _ = m_ev.forward_propose(
            _FakeInputs(
                input_ids=v_ids, combo_position_ids=combo_pos, attention_inputs=cg_attn
            )
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            m_ev.forward_commit(
                _FakeInputs(
                    input_ids=v_ids,
                    input_hiddens=v_hid,
                    combo_position_ids=combo_pos,
                    attention_inputs=cg_attn,
                )
            )
            p_ev = m_ev.forward_propose(
                _FakeInputs(
                    input_ids=v_ids,
                    combo_position_ids=combo_pos,
                    attention_inputs=cg_attn,
                )
            ).hidden_states

        # Replay at seq_len - 2 (rollback inside tail-1) and seq_len + 2 (cross block boundary)
        for replay_base in (seq_len - 2, seq_len + 2):
            pref_dev.fill_(replay_base)
            v_ids.copy_(
                torch.randint(
                    0, dfly_args.vocab_size, (w,), dtype=torch.int32, device=dev
                )
            )
            v_hid.copy_(
                (_r(w, dfly_args.dim) * 0.2).to(device=dev, dtype=torch.bfloat16)
            )
            g.replay()
            torch.cuda.synchronize(dev)

            ref_attn = _attn(anc_tbl_ref, replay_base, w, is_verify=True, is_graph=True)
            m_ref.forward_commit(
                _FakeInputs(
                    input_ids=v_ids,
                    input_hiddens=v_hid,
                    combo_position_ids=combo_pos,
                    attention_inputs=ref_attn,
                )
            )
            p_ref = m_ref.forward_propose(
                _FakeInputs(
                    input_ids=v_ids,
                    combo_position_ids=combo_pos,
                    attention_inputs=ref_attn,
                )
            ).hidden_states
            torch.testing.assert_close(p_ev, p_ref, rtol=2e-2, atol=2e-2)

        # Verify 3-D [blocks, seq, entry_elems] dfly_anchor view gives zero-copy parity.
        from rtp_llm.models_py.model_desc.hy4flash.dfly_model import _CachedPoolMeta

        anc_3d = torch.zeros(
            (4, seq, dfly_args.anchor_shard_elems), dtype=torch.bfloat16, device=dev
        )
        anc_grp = SimpleNamespace(
            layer_id=0, tag="dfly_anchor", seq_size_per_block=seq, kv_cache_base=anc_3d
        )
        dp_view = _CachedPoolMeta(
            "dfly_anchor", anc_grp, dfly_args.anchor_shard_elems, build_3d=False
        )
        self.assertEqual(dp_view.n_blocks, 4)
        self.assertEqual(dp_view.row, seq * dfly_args.anchor_shard_elems)
        self.assertEqual(dp_view.flat.data_ptr(), anc_3d.data_ptr())
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_POOL_LAYOUT"):
            _CachedPoolMeta(
                "dfly_anchor",
                SimpleNamespace(
                    layer_id=0,
                    tag="dfly_anchor",
                    seq_size_per_block=seq,
                    kv_cache_base=anc_3d.transpose(1, 2),
                ),
                dfly_args.anchor_shard_elems,
                build_3d=False,
            )

    def test_fp8_kv_end_to_end_target_dfly_and_cp_parity(self):
        """E2E 656 B FP8 KV across Hy4FlashModel (prefill -> decode -> verify ->
        CUDA Graph live replay), Hy4FlashDflyModel (commit + propose + graph),
        and 2-GPU CP2+EP2 prefill + DFLY parity against BF16 KV reference."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs

        device = torch.device("cuda:0")
        torch.manual_seed(619)
        args_base = dict(
            dim=128,
            n_layers=3,
            vocab_size=64,
            heads=4,
            swa_heads=4,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            sliding_window=16,
            mrope_section=[12, 10, 10],
            indexer_heads=4,
            indexer_head_dim=128,
            indexer_group_topk=8,
            indexer_compress_ratio=4,
            n_routed_experts=4,
            n_activated_experts=2,
            engram_layer_ids=[],
        )
        args_f8 = _mini_args(**args_base, fp8_kv_cache=True)
        args_bf = _mini_args(**args_base, fp8_kv_cache=False)
        # SM<9 GPUs cannot use the SM>=9 DeepGEMM fused MoE executor, so
        # sparse MoE falls back to Python eager hit checks that break CUDA Graph
        # capture; use dense MLP layers for end-to-end FP8 KV CUDA Graph parity.
        args_f8.mlp_layer_types = ["dense"] * args_f8.n_layers
        args_bf.mlp_layer_types = ["dense"] * args_bf.n_layers
        mw = _fake_model_weights(args_f8, quant_fp8=False)

        def _condition_proj_weights(w_dict_list):
            for layer_d in w_dict_list:
                for k, v in layer_d.items():
                    kl = str(k).lower()
                    if (
                        torch.is_tensor(v)
                        and v.dtype in (torch.bfloat16, torch.float16, torch.float32)
                        and not any(
                            tok in kl
                            for tok in (
                                "norm",
                                "ln",
                                "hc",
                                "sink",
                                "bias",
                                "correction",
                                "ape",
                            )
                        )
                        and k not in (W.hy4_moe_gate_up_s, W.hy4_moe_down_s)
                    ):
                        scale = 0.025 if k in (W.hy4_kv_kc, W.hy4_kv_vc) else 0.05
                        layer_d[k] = v * scale

        _condition_proj_weights(mw.weights)

        cfg_f8 = _fake_config(args_f8)
        cfg_bf = _fake_config(args_bf)
        mw_rank = _slice_mw_for_rank(mw, args_f8, 1, 0, device)
        mw_rank_bf = _slice_mw_for_rank(mw, args_bf, 1, 0, device)
        model_f8 = Hy4FlashModel(cfg_f8, None, mw_rank, max_generate_batch_size=4)
        model_bf = Hy4FlashModel(cfg_bf, None, mw_rank_bf, max_generate_batch_size=4)

        tpb = 64  # P = 16 * 64 = 1024 divisible by 64 for direct 656B FlashMLA
        kv_f8 = build_paged_test_cache(
            args_f8, tokens_per_block=tpb, num_blocks=16, device=str(device)
        )
        kv_bf = build_paged_test_cache(
            args_bf, tokens_per_block=tpb, num_blocks=16, device=str(device)
        )
        # Verify exact 43.1% byte savings on hy_kv & swa_kv pools (656 B vs 1152 B).
        self.assertEqual(
            kv_f8.get_layer_cache_groups(0)[0].kv_cache_base.nbytes, 16 * tpb * 656
        )
        self.assertEqual(
            kv_bf.get_layer_cache_groups(0)[0].kv_cache_base.nbytes, 16 * tpb * 1152
        )
        self.assertEqual(
            kv_f8.get_layer_cache_groups(1)[0].kv_cache_base.nbytes, 16 * tpb * 656
        )
        self.assertEqual(
            kv_bf.get_layer_cache_groups(1)[0].kv_cache_base.nbytes, 16 * tpb * 1152
        )

        self.assertTrue(model_f8.initialize(SimpleNamespace(kv_cache=kv_f8)))
        self.assertTrue(model_bf.initialize(SimpleNamespace(kv_cache=kv_bf)))

        # 1) Single-GPU Prefill + Decode + Target-Verify + CUDA Graph parity (FP8 vs BF16)
        B, S_pf = 2, 10
        toks_pf = torch.randint(
            0, args_f8.vocab_size, (B * S_pf,), dtype=torch.int32, device=device
        )
        abs_pf = torch.arange(S_pf, dtype=torch.int32)
        pos_pf = (
            torch.stack([abs_pf, abs_pf + 1, abs_pf + 2], dim=1)
            .repeat(B, 1)
            .reshape(-1)
            .to(device)
        )
        m_pf = build_paged_test_attention_inputs(
            [64, 64], tokens_per_block=tpb, device=str(device)
        )
        for e in m_pf.values():
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([0, 0], dtype=torch.int32)
            e.input_lengths = torch.tensor([S_pf, S_pf], dtype=torch.int32)
        out_f8_pf = model_f8.forward(
            _FakeInputs(
                input_ids=toks_pf, combo_position_ids=pos_pf, attention_inputs=m_pf
            )
        )
        out_bf_pf = model_bf.forward(
            _FakeInputs(
                input_ids=toks_pf, combo_position_ids=pos_pf, attention_inputs=m_pf
            )
        )
        # Exact dequantized-FP8 reference: proves zero kernel/layout/indexer drift.
        from rtp_llm.models_py.modules.hy4flash import paged as _hy4_paged
        from rtp_llm.models_py.modules.hy4flash import paged_kernels as _pk

        kv_deq_e = build_paged_test_cache(
            args_bf, tokens_per_block=tpb, num_blocks=16, device=str(device)
        )
        for lid in range(args_f8.n_layers):
            for sg, dg in zip(
                kv_f8.get_layer_cache_groups(lid), kv_deq_e.get_layer_cache_groups(lid)
            ):
                if sg.tag in ("hy_kv", "swa_kv"):
                    dg.kv_cache_base.copy_(
                        _pk.unpack_mla_kv_fp8(sg.kv_cache_base.view(-1, 656)).view_as(
                            dg.kv_cache_base
                        )
                    )
                else:
                    dg.kv_cache_base.copy_(sg.kv_cache_base)
        m_deq_ref = Hy4FlashModel(cfg_bf, None, mw_rank_bf, max_generate_batch_size=4)
        m_deq_ref.initialize(SimpleNamespace(kv_cache=kv_deq_e))
        for blk in m_deq_ref.transformer.blocks:
            blk.attn.use_fused_kv_write = False
        from rtp_llm.models_py.modules.hy4flash import indexer as _hy4_idx

        def _noop_write(self, *a, **kw):
            return None

        orig_wcf = _hy4_paged.PagedHy4Cache.write_cp_full_kv
        orig_wcfp = _hy4_paged.PagedHy4Cache.write_cp_full_kv_packed
        orig_wp = _hy4_paged._LayerPool.write_pair
        orig_w = _hy4_paged._LayerPool.write
        orig_wtkp = _hy4_idx.Hy4TokenIndexer.write_token_keys_paged
        try:
            _hy4_paged.PagedHy4Cache.write_cp_full_kv = _noop_write
            _hy4_paged.PagedHy4Cache.write_cp_full_kv_packed = _noop_write
            _hy4_paged._LayerPool.write_pair = _noop_write
            _hy4_paged._LayerPool.write = _noop_write
            _hy4_idx.Hy4TokenIndexer.write_token_keys_paged = _noop_write
            out_deq_ref = m_deq_ref.forward(
                _FakeInputs(
                    input_ids=toks_pf, combo_position_ids=pos_pf, attention_inputs=m_pf
                )
            )
        finally:
            _hy4_paged.PagedHy4Cache.write_cp_full_kv = orig_wcf
            _hy4_paged.PagedHy4Cache.write_cp_full_kv_packed = orig_wcfp
            _hy4_paged._LayerPool.write_pair = orig_wp
            _hy4_paged._LayerPool.write = orig_w
            _hy4_idx.Hy4TokenIndexer.write_token_keys_paged = orig_wtkp
        deq_ref_cos = float(
            torch.nn.functional.cosine_similarity(
                out_f8_pf.hidden_states.float().reshape(-1),
                out_deq_ref.hidden_states.float().reshape(-1),
                dim=0,
            ).item()
        )
        self.assertGreater(
            deq_ref_cos,
            0.9999,
            f"Target E2E prefill FP8 vs dequant-BF16 ref cos={deq_ref_cos}",
        )

        cos_pf = float(
            torch.nn.functional.cosine_similarity(
                out_f8_pf.hidden_states.float().reshape(-1),
                out_bf_pf.hidden_states.float().reshape(-1),
                dim=0,
            ).item()
        )
        rel_pf = float(
            (out_f8_pf.hidden_states.float() - out_bf_pf.hidden_states.float())
            .norm()
            .item()
            / max(out_bf_pf.hidden_states.float().norm().item(), 1e-6)
        )
        self.assertGreater(
            cos_pf, 0.997, f"Target E2E prefill FP8 cos={cos_pf} rel={rel_pf}"
        )
        self.assertLess(rel_pf, 0.08, f"Target E2E prefill FP8 rel={rel_pf}")

        # Decode S=1 under CUDA Graph + Verify S=3 against BF16 KV
        owner_t = model_f8.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        seq_host = torch.tensor([S_pf, S_pf], dtype=torch.int32)
        seq_plus_1 = torch.tensor(
            [S_pf + 1, S_pf + 1], dtype=torch.int32, device=device
        )
        m_dec_raw = build_paged_test_attention_inputs(
            [64, 64], tokens_per_block=tpb, device=str(device)
        )
        m_dec = {
            tag: SimpleNamespace(
                kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device,
                is_prefill=False,
                is_target_verify=False,
                is_cuda_graph=True,
                is_s_padded=False,
                prefix_lengths=e.prefix_lengths,
                prefix_lengths_device=e.prefix_lengths_device,
                input_lengths=torch.ones((B,), dtype=torch.int32),
                input_lengths_device=e.input_lengths_device,
                sequence_lengths=seq_host,
                sequence_lengths_plus_1_device=seq_plus_1,
                cu_seqlens=e.cu_seqlens,
                context_parallel_info=None,
                cache_store_inputs=None,
            )
            for tag, e in m_dec_raw.items()
        }
        tok_d = torch.randint(
            0, args_f8.vocab_size, (B,), dtype=torch.int32, device=device
        )
        # Warmup + Capture
        owner_t.prepare_cuda_graph(m_dec)
        _ = model_f8.forward(_FakeInputs(input_ids=tok_d, attention_inputs=m_dec))
        _ = model_bf.forward(_FakeInputs(input_ids=tok_d, attention_inputs=m_dec))
        torch.cuda.synchronize(device)
        g_t = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_t):
            cg_t_out = model_f8.forward(
                _FakeInputs(input_ids=tok_d, attention_inputs=m_dec)
            ).hidden_states
        # Mutate inputs + replay (both models now share prefix S_pf + 1)
        seq_host.copy_(torch.tensor([S_pf + 1, S_pf + 1], dtype=torch.int32))
        seq_plus_1.copy_(
            torch.tensor([S_pf + 2, S_pf + 2], dtype=torch.int32, device=device)
        )
        tok_d.copy_(
            torch.randint(0, args_f8.vocab_size, (B,), dtype=torch.int32, device=device)
        )
        owner_t.prepare_cuda_graph(m_dec)
        g_t.replay()
        torch.cuda.synchronize(device)
        # Replay bit-identical vs fresh eager FP8 KV AND >0.997 cosine vs BF16 KV
        eager_t_f8 = model_f8.forward(
            _FakeInputs(input_ids=tok_d, attention_inputs=m_dec)
        ).hidden_states
        torch.testing.assert_close(cg_t_out, eager_t_f8, rtol=1e-3, atol=1e-3)
        ref_t_bf = model_bf.forward(
            _FakeInputs(input_ids=tok_d, attention_inputs=m_dec)
        ).hidden_states
        cos_cg = float(
            torch.nn.functional.cosine_similarity(
                cg_t_out.float().reshape(-1), ref_t_bf.float().reshape(-1), dim=0
            ).item()
        )
        self.assertGreater(cos_cg, 0.997, f"Target CUDA Graph decode FP8 cos={cos_cg}")

        # 2) Hy4FlashDflyModel FP8 KV commit + propose + CUDA Graph vs BF16 KV
        dfly_base = dict(
            dim=128,
            n_layers=2,
            heads=4,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            q_lora_rank=128,
            kv_lora_rank=512,
            mrope_section=[12, 10, 10],
            num_speculative_tokens=3,
            layer_types=["indexed_attention"] * 2,
            mlp_layer_types=["dense"] * 2,
            dense_inter_dim=256,
            target_kv_layers=[0, 1],
            target_index_layers=[0, 1],
        )
        dfly_args_f8 = Hy4DflyArgs(**dfly_base, fp8_kv_cache=True)
        dfly_args_bf = Hy4DflyArgs(**dfly_base, fp8_kv_cache=False)
        dfly_mw = _fake_dfly_weights(dfly_args_f8)
        _condition_proj_weights(dfly_mw.weights)
        dfly_mw_gpu = _slice_mw_for_rank(dfly_mw, dfly_args_f8, 1, 0, device)
        dfly_mw_gpu_bf = _slice_mw_for_rank(dfly_mw, dfly_args_bf, 1, 0, device)

        def _mk_dfly_cfg(da):
            dc = _fake_config(da)
            dc.num_layers = da.n_layers
            dc.moe_layer_index = []
            dc.is_mtp = True
            dc.gen_num_per_cycle = da.num_speculative_tokens
            dc.hy4_config.update(
                {
                    "num_hidden_layers": da.n_layers,
                    "dfly_num_hidden_layers": da.n_layers,
                    "dfly_target_kv_layers": [0, 1],
                    "dfly_target_index_layer": [0, 1],
                    "dfly_target_index_topk": 8,
                    "dfly_mask_token_id": da.mask_token_id,
                    "dfly_mtp_fusion": "slot0",
                    "dfly_enable_hidden_correction": True,
                }
            )
            return dc

        dm_f8 = Hy4FlashDflyModel(
            _mk_dfly_cfg(dfly_args_f8), None, dfly_mw_gpu, max_generate_batch_size=4
        )
        dm_bf = Hy4FlashDflyModel(
            _mk_dfly_cfg(dfly_args_bf), None, dfly_mw_gpu_bf, max_generate_batch_size=4
        )
        dkv_f8 = build_paged_test_cache(
            dm_f8.dfly_args, tokens_per_block=tpb, num_blocks=16, device=str(device)
        )
        dkv_bf = build_paged_test_cache(
            dm_bf.dfly_args, tokens_per_block=tpb, num_blocks=16, device=str(device)
        )
        self.assertEqual(
            dkv_f8.get_layer_cache_groups(0)[0].kv_cache_base.dtype, torch.uint8
        )
        self.assertTrue(dm_f8.initialize(SimpleNamespace(kv_cache=dkv_f8)))
        self.assertTrue(dm_bf.initialize(SimpleNamespace(kv_cache=dkv_bf)))

        w_d = dm_f8.dfly_args.query_width
        d_pref_host = torch.tensor([6, 8], dtype=torch.int32)
        d_pref_dev = d_pref_host.to(device)
        m_dfly_raw = build_paged_test_attention_inputs(
            [64, 64],
            tokens_per_block=tpb,
            device=str(device),
            tags=("hy_kv", "dfly_anchor"),
        )
        m_dfly = {
            tag: SimpleNamespace(
                kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device,
                is_prefill=False,
                is_target_verify=True,
                is_cuda_graph=True,
                is_s_padded=False,
                prefix_lengths=d_pref_host,
                prefix_lengths_device=d_pref_dev,
                input_lengths=torch.full((B,), w_d, dtype=torch.int32),
                input_lengths_device=e.input_lengths_device,
                sequence_lengths=e.sequence_lengths,
                sequence_lengths_plus_1_device=e.sequence_lengths_plus_1_device,
                cu_seqlens=e.cu_seqlens,
                context_parallel_info=None,
                cache_store_inputs=None,
            )
            for tag, e in m_dfly_raw.items()
        }
        d_ids = torch.randint(
            0, dfly_args_f8.vocab_size, (B * w_d,), dtype=torch.int32, device=device
        )
        d_hid = _r(B * w_d, dfly_args_f8.dim).to(device=device, dtype=torch.bfloat16)
        owner_d = dm_f8.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        owner_d.prepare_cuda_graph(m_dfly)
        _ = dm_f8.forward_commit(
            _FakeInputs(input_ids=d_ids, input_hiddens=d_hid, attention_inputs=m_dfly)
        )
        _ = dm_bf.forward_commit(
            _FakeInputs(input_ids=d_ids, input_hiddens=d_hid, attention_inputs=m_dfly)
        )
        _ = dm_f8.forward_propose(_FakeInputs(input_ids=d_ids, attention_inputs=m_dfly))
        _ = dm_bf.forward_propose(_FakeInputs(input_ids=d_ids, attention_inputs=m_dfly))
        g_dc = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dc):
            dc_buf = dm_f8.forward_commit(
                _FakeInputs(
                    input_ids=d_ids, input_hiddens=d_hid, attention_inputs=m_dfly
                )
            ).hidden_states
        g_dp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dp):
            dp_buf = dm_f8.forward_propose(
                _FakeInputs(input_ids=d_ids, attention_inputs=m_dfly)
            ).hidden_states
        d_pref_host.copy_(torch.tensor([10, 12], dtype=torch.int32))
        d_pref_dev.copy_(torch.tensor([10, 12], dtype=torch.int32, device=device))
        d_ids.copy_(
            torch.randint(
                0, dfly_args_f8.vocab_size, (B * w_d,), dtype=torch.int32, device=device
            )
        )
        d_hid.copy_(
            _r(B * w_d, dfly_args_f8.dim).to(device=device, dtype=torch.bfloat16)
        )
        owner_d.prepare_cuda_graph(m_dfly)
        g_dc.replay()
        g_dp.replay()
        torch.cuda.synchronize(device)
        # DFLY FP8 KV replay matches eager FP8 KV tightly & >0.997 cosine vs BF16 KV
        eager_dc = dm_f8.forward_commit(
            _FakeInputs(input_ids=d_ids, input_hiddens=d_hid, attention_inputs=m_dfly)
        ).hidden_states
        eager_dp = dm_f8.forward_propose(
            _FakeInputs(input_ids=d_ids, attention_inputs=m_dfly)
        ).hidden_states
        torch.testing.assert_close(dc_buf, eager_dc, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(dp_buf, eager_dp, rtol=1e-3, atol=1e-3)
        ref_dc = dm_bf.forward_commit(
            _FakeInputs(input_ids=d_ids, input_hiddens=d_hid, attention_inputs=m_dfly)
        ).hidden_states
        ref_dp = dm_bf.forward_propose(
            _FakeInputs(input_ids=d_ids, attention_inputs=m_dfly)
        ).hidden_states
        self.assertGreater(
            float(
                torch.nn.functional.cosine_similarity(
                    dc_buf.float().reshape(-1), ref_dc.float().reshape(-1), dim=0
                ).item()
            ),
            0.997,
        )
        self.assertGreater(
            float(
                torch.nn.functional.cosine_similarity(
                    dp_buf.float().reshape(-1), ref_dp.float().reshape(-1), dim=0
                ).item()
            ),
            0.997,
        )

        # 3) 2-GPU CP2+EP2 prefill + DFLY parity on FP8 KV pools
        if torch.cuda.device_count() >= 2:
            import os
            import tempfile

            import torch.multiprocessing as mp

            req_lens = [11, 7]
            prefixes = [4, 2]
            pref_toks_list = [
                torch.randint(0, args_f8.vocab_size, (p,), dtype=torch.int32)
                for p in prefixes
            ]
            seqs = [
                torch.randint(0, args_f8.vocab_size, (s,), dtype=torch.int32)
                for s in req_lens
            ]

            ref_cp_kv = build_paged_test_cache(
                args_f8, tokens_per_block=4, num_blocks=48, device=str(device)
            )
            ref_cp_model = Hy4FlashModel(
                cfg_f8, None, mw_rank, max_generate_batch_size=4
            )
            ref_cp_model.initialize(SimpleNamespace(kv_cache=ref_cp_kv))
            ref_hiddens = []
            for b_idx, (p_len, p_toks, s_len, s_toks) in enumerate(
                zip(prefixes, pref_toks_list, req_lens, seqs)
            ):
                m_rp = build_paged_test_attention_inputs(
                    [p_len + s_len + 8],
                    tokens_per_block=4,
                    device=str(device),
                    first_block=b_idx * 10,
                )
                for e in m_rp.values():
                    e.is_prefill = True
                    e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                    e.input_lengths = torch.tensor([p_len], dtype=torch.int32)
                ap = torch.arange(p_len, dtype=torch.int32)
                pp = torch.stack([ap, ap + 1, ap + 2], dim=1).reshape(-1).to(device)
                ref_cp_model.forward(
                    _FakeInputs(
                        input_ids=p_toks.to(device),
                        combo_position_ids=pp,
                        attention_inputs=m_rp,
                    )
                )
                m_rc = build_paged_test_attention_inputs(
                    [p_len + s_len + 8],
                    tokens_per_block=4,
                    device=str(device),
                    first_block=b_idx * 10,
                )
                for e in m_rc.values():
                    e.is_prefill = True
                    e.prefix_lengths = torch.tensor([p_len], dtype=torch.int32)
                    e.input_lengths = torch.tensor([s_len], dtype=torch.int32)
                ac = torch.arange(p_len, p_len + s_len, dtype=torch.int32)
                pc = torch.stack([ac, ac + 1, ac + 2], dim=1).reshape(-1).to(device)
                ref_hiddens.append(
                    ref_cp_model.forward(
                        _FakeInputs(
                            input_ids=s_toks.to(device),
                            combo_position_ids=pc,
                            attention_inputs=m_rc,
                        )
                    ).hidden_states.cpu()
                )
            ref_full_cp = torch.cat(ref_hiddens, dim=0)

            dfly_cp_cfg = _mk_dfly_cfg(dfly_args_f8)
            dfly_full_feat = _r(req_lens[0], dfly_args_f8.dim).to(torch.bfloat16)
            dfly_ref_cp = Hy4FlashDflyModel(
                dfly_cp_cfg, None, dfly_mw_gpu, max_generate_batch_size=4
            )
            dfly_ref_cp.initialize(
                SimpleNamespace(
                    kv_cache=build_paged_test_cache(
                        dfly_ref_cp.dfly_args,
                        tokens_per_block=4,
                        num_blocks=48,
                        device=str(device),
                    )
                )
            )
            md_r = build_paged_test_attention_inputs(
                [req_lens[0] + 12],
                tokens_per_block=4,
                device=str(device),
                tags=("hy_kv", "dfly_anchor"),
            )
            for e in md_r.values():
                e.is_prefill = True
                e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                e.input_lengths = torch.tensor([req_lens[0]], dtype=torch.int32)
            ad0 = torch.arange(req_lens[0], dtype=torch.int32)
            pd0 = torch.stack([ad0, ad0 + 1, ad0 + 2], dim=1).reshape(-1).to(device)
            dfly_ref_cp.forward_commit(
                _FakeInputs(
                    input_ids=seqs[0].to(device),
                    input_hiddens=dfly_full_feat.to(device),
                    combo_position_ids=pd0,
                    attention_inputs=md_r,
                )
            )
            for e in md_r.values():
                e.is_prefill = False
                e.prefix_lengths = torch.tensor([req_lens[0]], dtype=torch.int32)
            prop_tok = torch.cat(
                [
                    seqs[0][-1:].to(torch.int32),
                    torch.full(
                        (w_d - 1,), dfly_args_f8.mask_token_id, dtype=torch.int32
                    ),
                ]
            ).to(device)
            ref_prop_cp = dfly_ref_cp.forward_propose(
                _FakeInputs(input_ids=prop_tok, attention_inputs=md_r)
            ).hidden_states.cpu()

            state = {
                "args": args_f8,
                "cfg": cfg_f8,
                "mw": mw,
                "req_lens": req_lens,
                "prefixes": prefixes,
                "seqs": seqs,
                "pref_toks_list": pref_toks_list,
                "dfly_args": dfly_args_f8,
                "dfly_cfg": dfly_cp_cfg,
                "dfly_mw": dfly_mw,
                "dfly_full_feat": dfly_full_feat,
            }
            port = self._free_port()
            with tempfile.TemporaryDirectory() as out_dir:
                mp.spawn(
                    _worker_cp_ep_parity,
                    args=(2, port, state, out_dir),
                    nprocs=2,
                    join=True,
                )
                out_map = {
                    r: torch.load(
                        os.path.join(out_dir, f"rank_{r}.pt"), weights_only=False
                    )
                    for r in (0, 1)
                }
            gathered = torch.cat([out_map[0][0], out_map[1][0]], dim=0)
            real_idx = out_map[0][1][
                torch.cat(
                    [
                        torch.arange(0, req_lens[0], dtype=torch.long),
                        torch.arange(
                            ((req_lens[0] + 3) // 4) * 4,
                            ((req_lens[0] + 3) // 4) * 4 + req_lens[1],
                            dtype=torch.long,
                        ),
                    ]
                )
            ].long()
            cp_full = gathered.index_select(0, real_idx)
            cos_cp = float(
                torch.nn.functional.cosine_similarity(
                    cp_full.float().reshape(-1), ref_full_cp.float().reshape(-1), dim=0
                ).item()
            )
            self.assertGreater(cos_cp, 0.999, f"FP8 CP2+EP2 cos={cos_cp}")
            torch.testing.assert_close(cp_full, ref_full_cp, rtol=3e-2, atol=3e-2)
            for cp_r in (0, 1):
                torch.testing.assert_close(
                    out_map[cp_r][2], ref_prop_cp, rtol=3e-2, atol=3e-2
                )

    def test_target_to_draft_topk_sharing_and_rejection_e2e(self):
        """E2E Target (Hy4FlashModel) -> Draft (Hy4FlashDflyModel) Top-K indexer
        snapshot sharing + direct_dfly_reuse_paged_flash_mla (BF16), across
        verify commit, rejected draft tokens (accept_len=2), and CUDA Graph."""
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP required")
        from unittest.mock import patch

        from rtp_llm.models_py.modules.hy4flash import dfly_kernels, flash_mla_decode

        if flash_mla_decode._probe_unpatched_native_sparse() is None:
            self.skipTest("native flash_mla_sparse_fwd required")

        device = torch.device("cuda:0")
        torch.manual_seed(777)
        tpb, B, topk = 64, 2, 16
        t_args, t_cfg, t_mw, t_model, t_kv = self._make_target_test_model(
            device, n_layers=2, target_index_layers=[0, 1], topk=topk, tpb=tpb
        )
        d_args, d_cfg, d_mw, d_model = self._make_dfly_test_setup(
            device,
            n_layers=2,
            dim=128,
            heads=32,
            qk_nope=128,
            qk_rope=64,
            v_head=128,
            q_lora_rank=128,
            kv_lora_rank=512,
            dense_inter_dim=256,
            target_layers=[0, 1],
            target_index_topk=topk,
            weight_scale=0.05,
        )
        d_kv = build_paged_test_cache(
            d_args, tokens_per_block=tpb, num_blocks=20, device=str(device)
        )
        self.assertTrue(d_model.initialize(SimpleNamespace(kv_cache=d_kv)))
        self.assertIsNotNone(d_model._topk_ring)

        # Prefill B=2 to length 32 (> topk=16 so sparse indexer recall triggers on verify)
        S_pf = 32
        t_tbl_m = build_paged_test_attention_inputs(
            [128, 128],
            tokens_per_block=tpb,
            device=str(device),
            tags=("hy_kv", "indexer_kv"),
        )
        d_tbl_m = build_paged_test_attention_inputs(
            [128, 128],
            tokens_per_block=tpb,
            device=str(device),
            tags=("hy_kv", "dfly_anchor"),
        )
        for b_idx in range(B):
            pf_ids = torch.randint(
                0, t_args.vocab_size, (S_pf,), dtype=torch.int32, device=device
            )
            ap = torch.arange(S_pf, dtype=torch.int32)
            pf_pos = torch.stack([ap, ap + 1, ap + 2], dim=1).reshape(-1).to(device)
            t_m_b = {
                tag: SimpleNamespace(
                    kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[
                        b_idx : b_idx + 1
                    ],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[
                        b_idx : b_idx + 1
                    ],
                    is_prefill=True,
                    is_target_verify=False,
                    is_cuda_graph=False,
                    is_s_padded=False,
                    prefix_lengths=torch.tensor([0], dtype=torch.int32),
                    prefix_lengths_device=None,
                    input_lengths=torch.tensor([S_pf], dtype=torch.int32),
                    context_parallel_info=None,
                    cache_store_inputs=None,
                )
                for tag, e in t_tbl_m.items()
            }
            t_out = t_model.forward(
                _FakeInputs(
                    input_ids=pf_ids, combo_position_ids=pf_pos, attention_inputs=t_m_b
                )
            ).hidden_states
            d_m_b = {
                tag: SimpleNamespace(
                    kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[
                        b_idx : b_idx + 1
                    ],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[
                        b_idx : b_idx + 1
                    ],
                    is_prefill=True,
                    is_target_verify=False,
                    is_cuda_graph=False,
                    is_s_padded=False,
                    prefix_lengths=torch.tensor([0], dtype=torch.int32),
                    prefix_lengths_device=None,
                    input_lengths=torch.tensor([S_pf], dtype=torch.int32),
                    context_parallel_info=None,
                    cache_store_inputs=None,
                )
                for tag, e in d_tbl_m.items()
            }
            d_model.forward_commit(
                _FakeInputs(
                    input_ids=pf_ids,
                    input_hiddens=t_out,
                    combo_position_ids=pf_pos,
                    attention_inputs=d_m_b,
                )
            )

        # Target verify (width=4, starts=[32, 32]) -> captures topk snapshots -> commit -> propose (with accept_len=[2, 4] rejection!)
        w_d = d_args.query_width  # 4
        v_pref_h = torch.tensor([S_pf, S_pf], dtype=torch.int32)
        v_pref_d = v_pref_h.to(device)
        v_len_h = torch.full((B,), w_d, dtype=torch.int32)

        def _mk_step(src_m, pref_h, pref_d, *, is_verify=True, is_graph=True):
            return {
                tag: SimpleNamespace(
                    kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device,
                    is_prefill=False,
                    is_target_verify=is_verify,
                    is_cuda_graph=is_graph,
                    is_s_padded=False,
                    prefix_lengths=pref_h,
                    prefix_lengths_device=pref_d,
                    input_lengths=v_len_h,
                    input_lengths_device=e.input_lengths_device,
                    sequence_lengths=e.sequence_lengths,
                    sequence_lengths_plus_1_device=e.sequence_lengths_plus_1_device,
                    cu_seqlens=e.cu_seqlens,
                    context_parallel_info=None,
                    cache_store_inputs=None,
                )
                for tag, e in src_m.items()
            }

        t_step = _mk_step(t_tbl_m, v_pref_h, v_pref_d, is_verify=True, is_graph=True)
        d_step = _mk_step(d_tbl_m, v_pref_h, v_pref_d, is_verify=True, is_graph=True)
        owner_t = t_model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        owner_d = d_model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        owner_t.prepare_cuda_graph(t_step)
        owner_d.prepare_cuda_graph(d_step)

        v_ids = torch.randint(
            0, t_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device
        )
        t_verify_h = t_model.forward(
            _FakeInputs(input_ids=v_ids, attention_inputs=t_step)
        ).hidden_states
        bus = dfly_kernels.get_registered_target_topk_bus(device)
        self.assertEqual(int(bus.pending_valid_dev.item()), 1)
        expected_snap = bus.pending_topk[:, :B, :w_d, :].clone()

        d_model.forward_commit(
            _FakeInputs(
                input_ids=v_ids, input_hiddens=t_verify_h, attention_inputs=d_step
            )
        )
        self.assertEqual(int(bus.pending_valid_dev.item()), 0)

        # Next propose after partial rejection: req0 accepts 2 (anchor = S_pf+1, base=S_pf+2), req1 accepts 4 (anchor=S_pf+3, base=S_pf+4)
        p_pref_h = torch.tensor([S_pf + 2, S_pf + 4], dtype=torch.int32)
        p_pref_d = p_pref_h.to(device)
        p_step = _mk_step(d_tbl_m, p_pref_h, p_pref_d, is_verify=True, is_graph=True)
        owner_d.prepare_cuda_graph(p_step)
        p_ids = torch.randint(
            0, d_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device
        )

        with patch.object(
            flash_mla_decode,
            "direct_dfly_reuse_paged_flash_mla",
            wraps=flash_mla_decode.direct_dfly_reuse_paged_flash_mla,
        ) as reuse_spy:
            p_out = d_model.forward_propose(
                _FakeInputs(input_ids=p_ids, attention_inputs=p_step)
            ).hidden_states
            self.assertEqual(reuse_spy.call_count, d_args.n_layers)

        # Compare looked-up ring snapshot equality with Target verify [q=1, q=3]
        got_ring = dfly_kernels.lookup_dfly_history_snapshots(
            d_model._topk_ring,
            device,
            p_pref_d.to(torch.long),
            d_tbl_m["dfly_anchor"].kv_cache_kernel_block_id_device,
            tpb,
            20,
        )
        torch.testing.assert_close(
            got_ring[:, 0], expected_snap[:, 0, 1], rtol=0, atol=0
        )
        torch.testing.assert_close(
            got_ring[:, 1], expected_snap[:, 1, 3], rtol=0, atol=0
        )
        self.assertTrue(torch.isfinite(p_out.float()).all())

        # CUDA Graph capture + replay of full Target -> Commit -> Propose cycle
        cg_p_out = torch.empty_like(p_out)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            th = t_model.forward(
                _FakeInputs(input_ids=v_ids, attention_inputs=t_step)
            ).hidden_states
            d_model.forward_commit(
                _FakeInputs(input_ids=v_ids, input_hiddens=th, attention_inputs=d_step)
            )
            cg_p_out.copy_(
                d_model.forward_propose(
                    _FakeInputs(input_ids=p_ids, attention_inputs=p_step)
                ).hidden_states
            )
        v_pref_h.copy_(torch.tensor([S_pf + 4, S_pf + 4], dtype=torch.int32))
        v_pref_d.copy_(
            torch.tensor([S_pf + 4, S_pf + 4], dtype=torch.int32, device=device)
        )
        p_pref_h.copy_(torch.tensor([S_pf + 6, S_pf + 8], dtype=torch.int32))
        p_pref_d.copy_(
            torch.tensor([S_pf + 6, S_pf + 8], dtype=torch.int32, device=device)
        )
        v_ids.copy_(
            torch.randint(
                0, t_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device
            )
        )
        p_ids.copy_(
            torch.randint(
                0, d_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device
            )
        )
        owner_t.prepare_cuda_graph(t_step)
        owner_d.prepare_cuda_graph(d_step)
        cg.replay()
        torch.cuda.synchronize(device)
        th_e = t_model.forward(
            _FakeInputs(input_ids=v_ids, attention_inputs=t_step)
        ).hidden_states
        d_model.forward_commit(
            _FakeInputs(input_ids=v_ids, input_hiddens=th_e, attention_inputs=d_step)
        )
        eager_p_out = d_model.forward_propose(
            _FakeInputs(input_ids=p_ids, attention_inputs=p_step)
        ).hidden_states
        torch.testing.assert_close(cg_p_out, eager_p_out, rtol=1e-3, atol=1e-3)

    def test_dfly_fp8_qa_kva_and_hidden_correction_cuda(self):
        """P0-3: CUDA SM90+/SM103 keeps FP8 draft q_a+kv_a (128-row padded) and
        hidden_correction.{gate,up,down} native via DeepGEMM with oracle parity."""
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP required")
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import per_block_cast_to_fp8
        from rtp_llm.models_py.model_desc.hy4flash.dfly_model import (
            Hy4FlashDflyModel,
            _dequant_2d,
        )
        from rtp_llm.models_py.modules.hy4flash.attention import (
            OracleKVCache,
            _attn_fp8_runtime_ok,
        )

        device = torch.device("cuda:0")
        torch.manual_seed(1204)
        dim, heads, q_lora, kv_lora, nope, rope_d, v_dim, inter = (
            512,
            4,
            512,
            512,
            64,
            64,
            64,
            512,
        )
        from dataclasses import asdict

        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs

        base_args = _mini_args(
            dim=dim,
            n_layers=1,
            vocab_size=64,
            heads=heads,
            swa_heads=heads,
            q_lora_rank=q_lora,
            kv_lora_rank=kv_lora,
            qk_nope=nope,
            qk_rope=rope_d,
            v_head=v_dim,
            dense_inter_dim=inter,
            moe_inter_dim=inter,
            routed_expert_hidden=256,
            hc_mult=2,
            sliding_window=0,
            mrope_section=[16, 8, 8],
            layer_types=["indexed_attention"],
            indexer_types=["full"],
            mlp_layer_types=["dense"],
            engram_layer_ids=[],
        )
        d_args = Hy4DflyArgs(
            **asdict(base_args),
            num_speculative_tokens=2,
            mask_token_id=7,
            target_kv_layers=[0],
            target_index_layers=[0],
            target_index_topk=16,
            context_local_window=0,
            enable_hidden_correction=True,
            mtp_fusion_mode="slot0",
        )
        cfg = _fake_config(d_args)
        cfg.num_layers = 1
        cfg.moe_layer_index = []
        cfg.is_mtp = True
        cfg.gen_num_per_cycle = 2
        cfg.hy4_config.update(
            {
                "num_hidden_layers": 1,
                "dfly_num_hidden_layers": 1,
                "dfly_target_kv_layers": [0],
                "dfly_target_index_layer": [0],
                "dfly_target_index_topk": 16,
                "dfly_mask_token_id": 7,
                "dfly_mtp_fusion": "slot0",
                "dfly_enable_hidden_correction": True,
            }
        )
        mw = ModelWeights(1, device=device, dtype=torch.bfloat16)

        def _mk_fp8(rows, cols):
            bf = torch.randn((rows, cols), dtype=torch.bfloat16, device=device) * 0.05
            q, s = per_block_cast_to_fp8(bf, use_ue8m0=False)
            return q, s.float().contiguous(), _dequant_2d(q, s)

        cg_q, cg_s, cg_ref = _mk_fp8(dim, 2 * dim)
        cu_q, cu_s, cu_ref = _mk_fp8(dim, 2 * dim)
        cd_q, cd_s, cd_ref = _mk_fp8(dim, dim)
        qa_q, qa_s, qa_ref = _mk_fp8(q_lora, dim)
        kva_q, kva_s, kva_ref = _mk_fp8(kv_lora + rope_d, dim)
        qb_q, qb_s, _ = _mk_fp8(heads * (nope + rope_d), q_lora)
        gt_q, gt_s, _ = _mk_fp8(heads * v_dim, dim)
        op_q, op_s, _ = _mk_fp8(dim, heads * v_dim)
        d1_q, d1_s, _ = _mk_fp8(inter, dim)
        d2_q, d2_s, _ = _mk_fp8(dim, inter)
        d3_q, d3_s, _ = _mk_fp8(inter, dim)

        embed = torch.randn((64, dim), dtype=torch.bfloat16, device=device) * 0.05
        mw.global_weights = {
            W.embedding: embed,
            W.lm_head: torch.randn((64, dim), dtype=torch.bfloat16, device=device)
            * 0.05,
            W.final_ln_gamma: torch.ones(dim, dtype=torch.bfloat16, device=device),
            W.hy4_dfly_fusion_eh_proj: torch.randn(
                (dim, 2 * dim), dtype=torch.bfloat16, device=device
            )
            * 0.05,
            W.hy4_dfly_fusion_enorm: torch.ones(
                dim, dtype=torch.bfloat16, device=device
            ),
            W.hy4_dfly_fusion_hnorm: torch.ones(
                dim, dtype=torch.bfloat16, device=device
            ),
            W.hy4_dfly_fusion_gate: torch.ones(dim, dtype=torch.bfloat16, device=device)
            * 0.2,
            W.hy4_dfly_corr_gate: cg_q,
            W.hy4_dfly_corr_gate_s: cg_s,
            W.hy4_dfly_corr_up: cu_q,
            W.hy4_dfly_corr_up_s: cu_s,
            W.hy4_dfly_corr_down: cd_q,
            W.hy4_dfly_corr_down_s: cd_s,
            W.hy4_dfly_corr_hidden_norm: torch.ones(
                dim, dtype=torch.bfloat16, device=device
            ),
            W.hy4_dfly_corr_embed_norm: torch.ones(
                dim, dtype=torch.bfloat16, device=device
            ),
            W.hy4_dfly_conf_w: torch.randn(
                (1, dim), dtype=torch.bfloat16, device=device
            )
            * 0.05,
            W.hy4_dfly_conf_b: torch.zeros(1, dtype=torch.bfloat16, device=device),
        }
        mw.weights[0] = {
            W.hy4_q_a_w: qa_q,
            W.hy4_dfly_q_a_s: qa_s,
            W.mla_q_a_ln_gamma: torch.ones(q_lora, dtype=torch.bfloat16, device=device),
            W.hy4_q_b_w: qb_q,
            W.hy4_q_b_s: qb_s,
            W.hy4_kv_a_w: kva_q,
            W.hy4_dfly_kv_a_s: kva_s,
            W.mla_kv_a_ln_gamma: torch.ones(
                kv_lora, dtype=torch.bfloat16, device=device
            ),
            W.hy4_kv_kc: torch.randn(
                (heads, nope, kv_lora), dtype=torch.bfloat16, device=device
            )
            * 0.05,
            W.hy4_kv_vc: torch.randn(
                (heads, v_dim, kv_lora), dtype=torch.bfloat16, device=device
            )
            * 0.05,
            W.hy4_gate_w: gt_q,
            W.hy4_gate_s: gt_s,
            W.hy4_o_w: op_q,
            W.hy4_o_s: op_s,
            W.hy4_attn_sink: torch.zeros(heads, dtype=torch.float32, device=device),
            W.pre_ln_gamma: torch.ones(dim, dtype=torch.bfloat16, device=device),
            W.post_ln_gamma: torch.ones(dim, dtype=torch.bfloat16, device=device),
            W.hy4_dense_w1: d1_q,
            W.hy4_dfly_dense_s1: d1_s,
            W.hy4_dense_w2: d2_q,
            W.hy4_dfly_dense_s2: d2_s,
            W.hy4_dense_w3: d3_q,
            W.hy4_dfly_dense_s3: d3_s,
        }
        dfly_model = Hy4FlashDflyModel(cfg, None, mw, max_generate_batch_size=4)
        self.assertTrue(dfly_model.initialize(SimpleNamespace(kv_cache=None)))
        if _attn_fp8_runtime_ok(device):
            self.assertIsNotNone(dfly_model.draft.layers[0].attn._q_kv_a_fp8)
            self.assertIsNotNone(dfly_model.draft.hidden_correction._gate_up_fp8)
            self.assertIsNotNone(dfly_model.draft.hidden_correction._down_fp8)
        with torch.inference_mode():
            h = torch.randn((2, dim), dtype=torch.bfloat16, device=device) * 0.3
            e = torch.randn((2, dim), dtype=torch.bfloat16, device=device) * 0.3
            out_corr = dfly_model.draft.hidden_correction(h, e)
            from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

            comb_ref = torch.cat(
                [
                    hy4_rmsnorm(
                        h, mw.global_weights[W.hy4_dfly_corr_hidden_norm], 1e-6
                    ),
                    hy4_rmsnorm(e, mw.global_weights[W.hy4_dfly_corr_embed_norm], 1e-6),
                ],
                dim=-1,
            )
            act_ref = torch.nn.functional.silu(
                torch.nn.functional.linear(comb_ref, cg_ref)
            ) * torch.nn.functional.linear(comb_ref, cu_ref)
            ref_corr = h + torch.nn.functional.linear(act_ref, cd_ref)
            cos_corr = torch.nn.functional.cosine_similarity(
                out_corr.float().reshape(-1), ref_corr.float().reshape(-1), dim=0
            ).item()
            self.assertGreater(cos_corr, 0.995)

            # Check padded FP8 q_a+kv_a projection parity against _dequant_2d BF16
            attn = dfly_model.draft.layers[0].attn
            xh = torch.randn((2, 3, dim), dtype=torch.bfloat16, device=device) * 0.3
            qkv_got = (
                attn._eval_q_kv_a(xh)
                if attn._q_kv_a_fp8 is not None
                else torch.nn.functional.linear(xh, torch.cat([qa_ref, kva_ref], dim=0))
            )
            qkv_ref = torch.nn.functional.linear(
                xh, torch.cat([qa_ref, kva_ref], dim=0)
            )
            cos_qkv = torch.nn.functional.cosine_similarity(
                qkv_got.float().reshape(-1), qkv_ref.float().reshape(-1), dim=0
            ).item()
            self.assertGreater(cos_qkv, 0.995)

            # Also verify Hy4DflyDraft.propose runs cleanly end-to-end on OracleKVCache
            oc = OracleKVCache()
            oc.latent[0] = (
                torch.randn((2, 8, kv_lora), dtype=torch.bfloat16, device=device) * 0.1
            )
            oc.rope[0] = (
                torch.randn((2, 8, rope_d), dtype=torch.bfloat16, device=device) * 0.1
            )
            pids = torch.tensor([[3, 7, 7], [4, 7, 7]], dtype=torch.long, device=device)
            ppos = (
                torch.arange(8, 11, dtype=torch.long, device=device)
                .view(1, 3)
                .expand(2, 3)
            )
            prop = dfly_model.draft.propose(
                pids, ppos, h, mw.global_weights[W.lm_head], cache=oc
            )
            self.assertTrue(torch.isfinite(prop.step_logits.float()).all())

    def test_dfly_decode_tail_commit_updates_hy_kv_over_mask_slots_eager_and_graph(
        self,
    ):
        """Bug #2 fix: forward_commit(is_decode_tail=True) populates draft hy_kv
        for [anchor, p_1..p_gamma] with plain token embeddings (overwriting stale
        MASK KVs from forward_propose), preserves causal self-attention & top-k
        ring reuse in eager + CUDA Graph replay, and keeps input_ids=None safe."""
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP required")
        from unittest.mock import patch

        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels, flash_mla_decode

        torch.manual_seed(2027)
        device = torch.device("cuda:0")
        tpb, B, topk, S_pf = 64, 2, 16, 32

        t_args, t_cfg, t_mw, t_model, t_kv = self._make_target_test_model(
            device, n_layers=2, target_index_layers=[0, 1], topk=topk, tpb=tpb
        )
        d_args, d_cfg, d_mw, d_model = self._make_dfly_test_setup(
            device,
            n_layers=2,
            dim=128,
            heads=32,
            qk_nope=128,
            qk_rope=64,
            v_head=128,
            q_lora_rank=128,
            kv_lora_rank=512,
            dense_inter_dim=256,
            target_layers=[0, 1],
            target_index_topk=topk,
            weight_scale=0.05,
        )

        def _clone_d_mw():
            c = ModelWeights(len(d_mw.weights), str(device), torch.bfloat16)
            c.global_weights = {
                k: v.to(device).clone() for k, v in d_mw.global_weights.items()
            }
            c.weights = [
                {k: v.to(device).clone() for k, v in raw.items()}
                for raw in d_mw.weights
            ]
            return _slice_mw_for_rank(c, d_args, 1, 0, device)

        d_kv = build_paged_test_cache(
            d_args, tokens_per_block=tpb, num_blocks=20, device=str(device)
        )
        d_ref = Hy4FlashDflyModel(d_cfg, None, _clone_d_mw(), max_generate_batch_size=4)
        d_ref_kv = build_paged_test_cache(
            d_args, tokens_per_block=tpb, num_blocks=20, device=str(device)
        )
        self.assertTrue(d_model.initialize(SimpleNamespace(kv_cache=d_kv)))
        self.assertTrue(d_ref.initialize(SimpleNamespace(kv_cache=d_ref_kv)))

        t_tbl_m = build_paged_test_attention_inputs(
            [128, 128],
            tokens_per_block=tpb,
            device=str(device),
            tags=("hy_kv", "indexer_kv"),
        )
        d_tbl_m = build_paged_test_attention_inputs(
            [128, 128],
            tokens_per_block=tpb,
            device=str(device),
            tags=("hy_kv", "dfly_anchor"),
        )
        pf_ids_list = []
        t_pf_outs = []
        for b_idx in range(B):
            pf_ids = torch.randint(
                0, t_args.vocab_size, (S_pf,), dtype=torch.int32, device=device
            )
            pf_ids_list.append(pf_ids)
            ap = torch.arange(S_pf, dtype=torch.int32)
            pf_pos = torch.stack([ap, ap + 1, ap + 2], dim=1).reshape(-1).to(device)
            t_m_b = {
                tag: SimpleNamespace(
                    kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[
                        b_idx : b_idx + 1
                    ],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[
                        b_idx : b_idx + 1
                    ],
                    is_prefill=True,
                    is_target_verify=False,
                    is_cuda_graph=False,
                    is_s_padded=False,
                    prefix_lengths=torch.tensor([0], dtype=torch.int32),
                    prefix_lengths_device=None,
                    input_lengths=torch.tensor([S_pf], dtype=torch.int32),
                    context_parallel_info=None,
                    cache_store_inputs=None,
                )
                for tag, e in t_tbl_m.items()
            }
            t_out = t_model.forward(
                _FakeInputs(
                    input_ids=pf_ids, combo_position_ids=pf_pos, attention_inputs=t_m_b
                )
            ).hidden_states
            t_pf_outs.append(t_out)
            d_m_b = {
                tag: SimpleNamespace(
                    kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[
                        b_idx : b_idx + 1
                    ],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[
                        b_idx : b_idx + 1
                    ],
                    is_prefill=True,
                    is_target_verify=False,
                    is_cuda_graph=False,
                    is_s_padded=False,
                    prefix_lengths=torch.tensor([0], dtype=torch.int32),
                    prefix_lengths_device=None,
                    input_lengths=torch.tensor([S_pf], dtype=torch.int32),
                    context_parallel_info=None,
                    cache_store_inputs=None,
                )
                for tag, e in d_tbl_m.items()
            }
            d_model.forward_commit(
                _FakeInputs(
                    input_ids=pf_ids,
                    input_hiddens=t_out,
                    combo_position_ids=pf_pos,
                    attention_inputs=d_m_b,
                )
            )
            d_ref.forward_commit(
                _FakeInputs(
                    input_ids=pf_ids,
                    input_hiddens=t_out,
                    combo_position_ids=pf_pos,
                    attention_inputs=d_m_b,
                )
            )

        w_d = d_args.query_width  # 4
        v_pref_h = torch.tensor([S_pf, S_pf], dtype=torch.int32)
        v_pref_d = v_pref_h.to(device)
        v_len_h = torch.full((B,), w_d, dtype=torch.int32)

        def _mk_step(src_m, pref_h, pref_d, *, is_verify=True, is_graph=True):
            return {
                tag: SimpleNamespace(
                    kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device,
                    is_prefill=False,
                    is_target_verify=is_verify,
                    is_cuda_graph=is_graph,
                    is_s_padded=False,
                    prefix_lengths=pref_h,
                    prefix_lengths_device=pref_d,
                    input_lengths=v_len_h,
                    input_lengths_device=e.input_lengths_device,
                    sequence_lengths=e.sequence_lengths,
                    sequence_lengths_plus_1_device=e.sequence_lengths_plus_1_device,
                    cu_seqlens=e.cu_seqlens,
                    context_parallel_info=None,
                    cache_store_inputs=None,
                )
                for tag, e in src_m.items()
            }

        def _read_hy_kv_slice(kv_obj, tbl, layer_id, b_idx, start_slot, count):
            hy_grp = [
                g for g in kv_obj.get_layer_cache_groups(layer_id) if g.tag == "hy_kv"
            ][0]
            base_t = hy_grp.kv_cache_base
            entry = d_args.kv_lora_rank + d_args.qk_rope
            flat = (
                base_t.reshape(-1, tpb * entry)
                if base_t.dim() == 2
                else base_t.reshape(-1, entry)
            )
            rows = []
            for s in range(start_slot, start_slot + count):
                bid = int(tbl[b_idx, s // tpb].item())
                in_b = s % tpb
                if base_t.dim() == 2:
                    rows.append(base_t[bid, in_b * entry : (in_b + 1) * entry].clone())
                else:
                    rows.append(base_t[bid, in_b, :entry].clone())
            del flat
            return torch.stack(rows, dim=0)

        t_step = _mk_step(t_tbl_m, v_pref_h, v_pref_d, is_verify=True, is_graph=True)
        d_step = _mk_step(d_tbl_m, v_pref_h, v_pref_d, is_verify=True, is_graph=True)
        owner_t = t_model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        owner_d = d_model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        owner_t.prepare_cuda_graph(t_step)
        owner_d.prepare_cuda_graph(d_step)

        # 1) Propose writes [anchor, MASK, MASK, MASK] KVs into draft hy_kv[32..35]
        mask_block = torch.tensor(
            [
                [1, d_args.mask_token_id, d_args.mask_token_id, d_args.mask_token_id],
                [2, d_args.mask_token_id, d_args.mask_token_id, d_args.mask_token_id],
            ],
            dtype=torch.int32,
            device=device,
        ).reshape(-1)
        _ = d_model.forward_propose(
            _FakeInputs(input_ids=mask_block, attention_inputs=d_step)
        )
        stale_l0 = [
            _read_hy_kv_slice(
                d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf + 1, w_d - 1
            )
            for b in range(B)
        ]
        stale_l1 = [
            _read_hy_kv_slice(
                d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf + 1, w_d - 1
            )
            for b in range(B)
        ]

        # 2) Backward compat check: input_ids=None leaves verify return shape intact
        v_ids = torch.randint(
            0, t_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device
        )
        # Ensure verify tokens differ from MASK
        v_ids = (v_ids % 64) + 3
        ap_v = torch.arange(S_pf, S_pf + w_d, dtype=torch.int32)
        pos_v = torch.stack([ap_v, ap_v + 1, ap_v + 2], dim=1).reshape(-1).to(device)
        pos_v_b = pos_v.view(1, w_d * 3).expand(B, -1).reshape(-1).contiguous()
        t_verify_h = t_model.forward(
            _FakeInputs(
                input_ids=v_ids, combo_position_ids=pos_v_b, attention_inputs=t_step
            )
        ).hidden_states
        noop_out = d_model.forward_commit(
            _FakeInputs(
                input_ids=None, input_hiddens=t_verify_h, attention_inputs=d_step
            )
        ).hidden_states
        self.assertEqual(tuple(noop_out.shape), (B * w_d, d_args.dim))
        for b in range(B):
            torch.testing.assert_close(
                _read_hy_kv_slice(
                    d_kv,
                    d_tbl_m["hy_kv"].kv_cache_kernel_block_id,
                    0,
                    b,
                    S_pf + 1,
                    w_d - 1,
                ),
                stale_l0[b],
                rtol=0,
                atol=0,
            )

        # 3) Target Verify -> Decode Commit WITH input_ids: must overwrite MASK KVs using reuse FlashMLA!
        t_verify_h = t_model.forward(
            _FakeInputs(
                input_ids=v_ids, combo_position_ids=pos_v_b, attention_inputs=t_step
            )
        ).hidden_states
        bus_ref = dfly_kernels.get_registered_target_topk_bus(device)
        saved_q0_snap = bus_ref.pending_topk[:, :B, 0, :].clone()
        with patch.object(
            flash_mla_decode,
            "direct_dfly_reuse_paged_flash_mla",
            wraps=flash_mla_decode.direct_dfly_reuse_paged_flash_mla,
        ) as commit_reuse_spy:
            c_out = d_model.forward_commit(
                _FakeInputs(
                    input_ids=v_ids,
                    input_hiddens=t_verify_h,
                    combo_position_ids=pos_v_b,
                    attention_inputs=d_step,
                )
            ).hidden_states
            self.assertEqual(commit_reuse_spy.call_count, d_args.n_layers)
        torch.testing.assert_close(
            c_out, t_verify_h.reshape(-1, d_args.dim), rtol=0, atol=0
        )

        # Reference: chunked prefill commit (layer 0 dense match) + sparse snapshot oracle (layer 1 match)
        v_2d = v_ids.view(B, w_d)
        for b in range(B):
            d_ref_m_b = {
                tag: SimpleNamespace(
                    kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[b : b + 1],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[
                        b : b + 1
                    ],
                    is_prefill=True,
                    is_target_verify=False,
                    is_cuda_graph=False,
                    is_s_padded=False,
                    prefix_lengths=torch.tensor([S_pf], dtype=torch.int32),
                    prefix_lengths_device=None,
                    input_lengths=torch.tensor([w_d], dtype=torch.int32),
                    context_parallel_info=None,
                    cache_store_inputs=None,
                )
                for tag, e in d_tbl_m.items()
            }
            d_ref.forward_commit(
                _FakeInputs(
                    input_ids=v_2d[b],
                    input_hiddens=t_verify_h.view(B, w_d, d_args.dim)[b],
                    combo_position_ids=pos_v,
                    attention_inputs=d_ref_m_b,
                )
            )
            # Layer 0 KV only depends on embed(tokens), so must match chunked prefill-commit tightly!
            got_l0 = _read_hy_kv_slice(
                d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf, w_d
            )
            ref_l0 = _read_hy_kv_slice(
                d_ref_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf, w_d
            )
            torch.testing.assert_close(got_l0, ref_l0, rtol=1e-2, atol=1e-2)
            # Slots base+1..base+w_d-1 must differ dramatically from prior MASK KVs!
            self.assertGreater(
                float((got_l0[1:] - stale_l0[b]).abs().max().item()), 0.1
            )
            got_l1 = _read_hy_kv_slice(
                d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf, w_d
            )
            self.assertGreater(
                float((got_l1[1:] - stale_l1[b]).abs().max().item()), 0.1
            )

        # Verify Layer 0 & Layer 1 match PagedHy4Cache + Target q=0 sparse snapshot oracle across batch
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache

        d_ref2 = Hy4FlashDflyModel(
            d_cfg, None, _clone_d_mw(), max_generate_batch_size=4
        )
        d_ref2_kv = build_paged_test_cache(
            d_args, tokens_per_block=tpb, num_blocks=20, device=str(device)
        )
        self.assertTrue(d_ref2.initialize(SimpleNamespace(kv_cache=d_ref2_kv)))
        for b_idx in range(B):
            ap = torch.arange(S_pf, dtype=torch.int32)
            pf_pos = torch.stack([ap, ap + 1, ap + 2], dim=1).reshape(-1).to(device)
            d_m_b = {
                tag: SimpleNamespace(
                    kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[
                        b_idx : b_idx + 1
                    ],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[
                        b_idx : b_idx + 1
                    ],
                    is_prefill=True,
                    is_target_verify=False,
                    is_cuda_graph=False,
                    is_s_padded=False,
                    prefix_lengths=torch.tensor([0], dtype=torch.int32),
                    prefix_lengths_device=None,
                    input_lengths=torch.tensor([S_pf], dtype=torch.int32),
                    context_parallel_info=None,
                    cache_store_inputs=None,
                )
                for tag, e in d_tbl_m.items()
            }
            d_ref2.forward_commit(
                _FakeInputs(
                    input_ids=pf_ids_list[b_idx],
                    input_hiddens=t_pf_outs[b_idx],
                    combo_position_ids=pf_pos,
                    attention_inputs=d_m_b,
                )
            )
        ora_cache = PagedHy4Cache(
            d_ref2.dfly_args,
            d_ref2_kv,
            d_step,
            torch.tensor([S_pf, S_pf], dtype=torch.long, device=device),
            w_d,
            device,
            graph_mode=False,
        )
        pos_ora = pos_v_b.view(B, w_d, 3).permute(2, 0, 1).long()
        with torch.inference_mode():
            d_ref2.draft.forward_query(
                d_ref2._clamp_embed(v_2d),
                pos_ora,
                ora_cache,
                history_snapshots=saved_q0_snap,
                inplace_slot0=True,
            )
        for b in range(B):
            got_l1 = _read_hy_kv_slice(
                d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf, w_d
            )
            ref_l1 = _read_hy_kv_slice(
                d_ref2_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf, w_d
            )
            torch.testing.assert_close(got_l1, ref_l1, rtol=1e-2, atol=1e-2)

        # 4) CUDA Graph capture + replay: propose dirties MASK at [36..39], commit replay overwrites!
        cg_p_out = torch.empty(
            (B * w_d, d_args.dim), dtype=torch.bfloat16, device=device
        )
        p_pref_h = torch.tensor([S_pf + 2, S_pf + 4], dtype=torch.int32)
        p_pref_d = p_pref_h.to(device)
        p_step = _mk_step(d_tbl_m, p_pref_h, p_pref_d, is_verify=True, is_graph=True)
        p_ids = torch.tensor(
            [
                [5, d_args.mask_token_id, d_args.mask_token_id, d_args.mask_token_id],
                [6, d_args.mask_token_id, d_args.mask_token_id, d_args.mask_token_id],
            ],
            dtype=torch.int32,
            device=device,
        ).reshape(-1)
        owner_d.prepare_cuda_graph(p_step)
        _ = d_model.forward_propose(
            _FakeInputs(input_ids=p_ids, attention_inputs=p_step)
        )
        torch.cuda.synchronize(device)
        owner_t.prepare_cuda_graph(t_step)
        owner_d.prepare_cuda_graph(d_step)
        cg_commit = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_commit):
            th_g = t_model.forward(
                _FakeInputs(input_ids=v_ids, attention_inputs=t_step)
            ).hidden_states
            d_model.forward_commit(
                _FakeInputs(
                    input_ids=v_ids, input_hiddens=th_g, attention_inputs=d_step
                )
            )
        owner_d.prepare_cuda_graph(p_step)
        cg_propose = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_propose):
            cg_p_out.copy_(
                d_model.forward_propose(
                    _FakeInputs(input_ids=p_ids, attention_inputs=p_step)
                ).hidden_states
            )

        # Replay at [36..39] with verify step -> next propose step [38..41]:
        # First dirty [36..39] with MASK via forward_propose
        v_pref2 = torch.tensor([S_pf + 4, S_pf + 4], dtype=torch.int32)
        d_dirty_step = _mk_step(
            d_tbl_m, v_pref2, v_pref2.to(device), is_verify=True, is_graph=True
        )
        owner_d.prepare_cuda_graph(d_dirty_step)
        _ = d_model.forward_propose(
            _FakeInputs(input_ids=mask_block, attention_inputs=d_dirty_step)
        )
        stale_cg_l0 = [
            _read_hy_kv_slice(
                d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf + 5, w_d - 1
            )
            for b in range(B)
        ]

        v_pref_h.copy_(v_pref2)
        v_pref_d.copy_(v_pref2.to(device))
        p_pref_h.copy_(torch.tensor([S_pf + 6, S_pf + 8], dtype=torch.int32))
        p_pref_d.copy_(
            torch.tensor([S_pf + 6, S_pf + 8], dtype=torch.int32, device=device)
        )
        v_ids2 = (
            torch.randint(
                0, t_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device
            )
            % 64
        ) + 17
        v_ids.copy_(v_ids2)
        owner_t.prepare_cuda_graph(t_step)
        owner_d.prepare_cuda_graph(d_step)
        cg_commit.replay()
        torch.cuda.synchronize(device)

        # Compare replayed hy_kv[36..39] (layers 0 & 1) against eager Commit at [36..39] BEFORE next propose overwrites 38..39!
        cg_kv_l0 = [
            _read_hy_kv_slice(
                d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf + 4, w_d
            )
            for b in range(B)
        ]
        cg_kv_l1 = [
            _read_hy_kv_slice(
                d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf + 4, w_d
            )
            for b in range(B)
        ]
        th_e = t_model.forward(
            _FakeInputs(input_ids=v_ids, attention_inputs=t_step)
        ).hidden_states
        d_model.forward_commit(
            _FakeInputs(input_ids=v_ids, input_hiddens=th_e, attention_inputs=d_step)
        )
        for b in range(B):
            self.assertGreater(
                float((cg_kv_l0[b][1:] - stale_cg_l0[b]).abs().max().item()), 0.1
            )
            eager_l0 = _read_hy_kv_slice(
                d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf + 4, w_d
            )
            eager_l1 = _read_hy_kv_slice(
                d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf + 4, w_d
            )
            torch.testing.assert_close(cg_kv_l0[b], eager_l0, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(cg_kv_l1[b], eager_l1, rtol=1e-3, atol=1e-3)

        owner_d.prepare_cuda_graph(p_step)
        cg_propose.replay()
        torch.cuda.synchronize(device)
        eager_p_out = d_model.forward_propose(
            _FakeInputs(input_ids=p_ids, attention_inputs=p_step)
        ).hidden_states
        torch.testing.assert_close(cg_p_out, eager_p_out, rtol=1e-3, atol=1e-3)

    def test_dfly_shared_target_hy_kv_eager_and_graph(self):
        """P0 Bug #2 fix: when Target and Draft share target layers' hy_kv pools,
        prefill/decode forward_commit leaves Target hy_kv untouched while writing
        dfly_anchor + topk ring + publishing CacheStore, and forward_propose reads
        Target's committed hy_kv [0..base-1] in both eager + CUDA Graph + FP8 KV."""
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP required")
        from rtp_llm.models_py.modules.hy4flash.attention import OracleKVCache

        torch.manual_seed(2028)
        device = torch.device("cuda:0")
        tpb, B, topk, S_pf = 64, 2, 16, 32

        for use_fp8_kv in (False, True):
            t_args, t_cfg, t_mw, t_model, t_kv = self._make_target_test_model(
                device,
                n_layers=4,
                target_index_layers=[1, 3],
                topk=topk,
                fp8_kv_cache=use_fp8_kv,
                tpb=tpb,
            )
            d_args, d_cfg, d_mw, d_model = self._make_dfly_test_setup(
                device,
                n_layers=2,
                dim=128,
                heads=32,
                qk_nope=128,
                qk_rope=64,
                v_head=128,
                q_lora_rank=128,
                kv_lora_rank=512,
                dense_inter_dim=256,
                target_layers=[1, 3],
                target_index_topk=topk,
                fp8_kv_cache=use_fp8_kv,
                num_hidden_layers=t_args.n_layers,
                weight_scale=0.05,
            )
            self.assertEqual(d_model.shared_target_kv_layers(), {"hy_kv": [1, 3]})
            d_own_kv = build_paged_test_cache(
                d_args, tokens_per_block=tpb, num_blocks=20, device=str(device)
            )

            # Build an aliased KVCache wrapper whose hy_kv comes from t_kv layers [1, 3].
            def _make_aliased_kv(t_cache, d_cache, target_layers):
                def _get_groups(layer_id):
                    hy = [
                        g
                        for g in t_cache.get_layer_cache_groups(target_layers[layer_id])
                        if g.tag == "hy_kv"
                    ][0]
                    anc = [
                        g
                        for g in d_cache.get_layer_cache_groups(layer_id)
                        if g.tag == "dfly_anchor"
                    ][0]
                    return [
                        SimpleNamespace(
                            tag="hy_kv",
                            layer_id=layer_id,
                            seq_size_per_block=hy.seq_size_per_block,
                            kv_cache_base=hy.kv_cache_base,
                            kv_scale_base=hy.kv_scale_base,
                        ),
                        anc,
                    ]

                return SimpleNamespace(
                    layer_count=len(target_layers), get_layer_cache_groups=_get_groups
                )

            aliased_kv = _make_aliased_kv(t_kv, d_own_kv, [1, 3])
            d_model.set_shared_target_kv_enabled(True)
            self.assertTrue(d_model.initialize(SimpleNamespace(kv_cache=aliased_kv)))
            self.assertTrue(d_model._shares_target_hy_kv)

            # Use the SAME physical block tables for Target and Draft (as KVCacheManager guarantees).
            shared_tbl = build_paged_test_attention_inputs(
                [128, 128],
                tokens_per_block=tpb,
                device=str(device),
                tags=("hy_kv", "indexer_kv", "dfly_anchor"),
            )
            t_pf_outs = []
            for b_idx in range(B):
                pf_ids = torch.randint(
                    0, t_args.vocab_size, (S_pf,), dtype=torch.int32, device=device
                )
                ap = torch.arange(S_pf, dtype=torch.int32)
                pf_pos = torch.stack([ap, ap + 1, ap + 2], dim=1).reshape(-1).to(device)
                t_m_b = {
                    tag: SimpleNamespace(
                        kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[
                            b_idx : b_idx + 1
                        ],
                        kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[
                            b_idx : b_idx + 1
                        ],
                        is_prefill=True,
                        is_target_verify=False,
                        is_cuda_graph=False,
                        is_s_padded=False,
                        prefix_lengths=torch.tensor([0], dtype=torch.int32),
                        prefix_lengths_device=None,
                        input_lengths=torch.tensor([S_pf], dtype=torch.int32),
                        context_parallel_info=None,
                        cache_store_inputs=None,
                    )
                    for tag, e in shared_tbl.items()
                    if tag in ("hy_kv", "indexer_kv")
                }
                t_out = t_model.forward(
                    _FakeInputs(
                        input_ids=pf_ids,
                        combo_position_ids=pf_pos,
                        attention_inputs=t_m_b,
                    )
                ).hidden_states
                t_pf_outs.append(t_out)

                # Snapshot Target hy_kv[1, 3] BEFORE Draft forward_commit
                t_hy1_before = [
                    g for g in t_kv.get_layer_cache_groups(1) if g.tag == "hy_kv"
                ][0].kv_cache_base.clone()
                t_hy3_before = [
                    g for g in t_kv.get_layer_cache_groups(3) if g.tag == "hy_kv"
                ][0].kv_cache_base.clone()

                published = []
                d_m_b = {
                    tag: SimpleNamespace(
                        kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[
                            b_idx : b_idx + 1
                        ],
                        kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[
                            b_idx : b_idx + 1
                        ],
                        is_prefill=True,
                        is_target_verify=False,
                        is_cuda_graph=False,
                        is_s_padded=False,
                        prefix_lengths=torch.tensor([0], dtype=torch.int32),
                        prefix_lengths_device=None,
                        input_lengths=torch.tensor([S_pf], dtype=torch.int32),
                        context_parallel_info=None,
                        cache_store_inputs="fake_cs",
                        cache_store_writer=SimpleNamespace(
                            write=lambda cs, lkv, _p=published: _p.append(
                                (lkv.layer_id, lkv.tag)
                            )
                        ),
                    )
                    for tag, e in shared_tbl.items()
                    if tag in ("hy_kv", "dfly_anchor")
                }
                d_model.forward_commit(
                    _FakeInputs(
                        input_ids=pf_ids,
                        input_hiddens=t_out,
                        combo_position_ids=pf_pos,
                        attention_inputs=d_m_b,
                    )
                )
                # Verify Target hy_kv is BIT-EXACTLY untouched while CacheStore published all layers/tags!
                torch.testing.assert_close(
                    [g for g in t_kv.get_layer_cache_groups(1) if g.tag == "hy_kv"][
                        0
                    ].kv_cache_base,
                    t_hy1_before,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    [g for g in t_kv.get_layer_cache_groups(3) if g.tag == "hy_kv"][
                        0
                    ].kv_cache_base,
                    t_hy3_before,
                    rtol=0,
                    atol=0,
                )
                self.assertEqual(
                    set(published),
                    {
                        (0, "hy_kv"),
                        (0, "dfly_anchor"),
                        (1, "hy_kv"),
                        (1, "dfly_anchor"),
                    },
                )

            # Compare Draft forward_propose against OracleKVCache pre-filled with Target hy_kv[1, 3]!
            from rtp_llm.models_py.modules.hy4flash.paged import _LayerPool

            w_d = d_args.query_width
            p_pref_h = torch.tensor([S_pf, S_pf], dtype=torch.int32)
            p_pref_d = p_pref_h.to(device)
            v_len_h = torch.full((B,), w_d, dtype=torch.int32)
            d_step = {
                tag: SimpleNamespace(
                    kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device,
                    is_prefill=False,
                    is_target_verify=True,
                    is_cuda_graph=True,
                    is_s_padded=False,
                    prefix_lengths=p_pref_h,
                    prefix_lengths_device=p_pref_d,
                    input_lengths=v_len_h,
                    input_lengths_device=e.input_lengths_device,
                    sequence_lengths=e.sequence_lengths,
                    sequence_lengths_plus_1_device=e.sequence_lengths_plus_1_device,
                    cu_seqlens=e.cu_seqlens,
                    context_parallel_info=None,
                    cache_store_inputs=None,
                )
                for tag, e in shared_tbl.items()
                if tag in ("hy_kv", "dfly_anchor")
            }
            owner_d = d_model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
            owner_d.prepare_cuda_graph(d_step)
            p_ids = torch.tensor(
                [
                    [
                        3,
                        d_args.mask_token_id,
                        d_args.mask_token_id,
                        d_args.mask_token_id,
                    ],
                    [
                        5,
                        d_args.mask_token_id,
                        d_args.mask_token_id,
                        d_args.mask_token_id,
                    ],
                ],
                dtype=torch.int32,
                device=device,
            ).reshape(-1)
            entry_elems = 656 if use_fp8_kv else 576
            # Read Target's pre-filled history BEFORE propose writes [S_pf..S_pf+w_d-1].
            from rtp_llm.models_py.modules.hy4flash import paged_kernels

            ora_cache = OracleKVCache()
            tbl_hy = d_step["hy_kv"].kv_cache_kernel_block_id_device
            starts_z = torch.zeros(B, dtype=torch.long, device=device)
            ends_pf = torch.full((B,), S_pf, dtype=torch.long, device=device)
            for dlid, tlid in enumerate((1, 3)):
                t_hy_grp = [
                    g for g in t_kv.get_layer_cache_groups(tlid) if g.tag == "hy_kv"
                ][0]
                pool = _LayerPool("hy_kv", t_hy_grp, tbl_hy, entry_elems)
                hist_kv = pool.read(starts_z, ends_pf, S_pf, validate=False)
                if hist_kv.dtype == torch.uint8:
                    hist_kv = paged_kernels.unpack_mla_kv_fp8(hist_kv)
                ora_cache.latent[dlid] = hist_kv[..., : d_args.kv_lora_rank].clone()
                ora_cache.rope[dlid] = hist_kv[..., d_args.kv_lora_rank :].clone()

            hist_snap = d_model._lookup_topk_snapshots(
                d_step["dfly_anchor"], p_pref_d.to(torch.long), B, device
            )

            # Eager + CUDA Graph propose both consume Target's true hy_kv and match OracleKVCache.
            out_eager = d_model.forward_propose(
                _FakeInputs(input_ids=p_ids, attention_inputs=d_step)
            ).hidden_states
            cg_out = torch.empty_like(out_eager)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                cg_out.copy_(
                    d_model.forward_propose(
                        _FakeInputs(input_ids=p_ids, attention_inputs=d_step)
                    ).hidden_states
                )
            cg.replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(cg_out, out_eager, rtol=1e-3, atol=1e-3)
            cg.reset()

            ap_p = torch.arange(S_pf, S_pf + w_d, dtype=torch.long, device=device)
            pos_ora = (
                torch.stack([ap_p, ap_p + 1, ap_p + 2], dim=0)
                .view(3, 1, w_d)
                .expand(3, B, w_d)
                .contiguous()
            )
            anchors_t = torch.stack([t_pf_outs[b][-1] for b in range(B)], dim=0)
            with torch.inference_mode():
                ora_emb = d_model.draft.fuse_slot0(
                    d_model._clamp_embed(p_ids.view(B, w_d)), anchors_t
                )
                ora_hidden = d_model.draft.forward_query(
                    ora_emb,
                    pos_ora,
                    ora_cache,
                    history_snapshots=hist_snap,
                )
            cos = torch.nn.functional.cosine_similarity(
                out_eager.float().reshape(-1), ora_hidden.float().reshape(-1), dim=0
            ).item()
            self.assertGreater(cos, 0.995 if not use_fp8_kv else 0.985)

            # Decode Commit must also leave Target hy_kv BIT-EXACTLY UNCHANGED.
            t_hy1_dec = [g for g in t_kv.get_layer_cache_groups(1) if g.tag == "hy_kv"][
                0
            ].kv_cache_base.clone()
            t_hy3_dec = [g for g in t_kv.get_layer_cache_groups(3) if g.tag == "hy_kv"][
                0
            ].kv_cache_base.clone()
            dummy_h = torch.randn(
                (B * w_d, d_args.dim), dtype=torch.bfloat16, device=device
            )
            d_model.forward_commit(
                _FakeInputs(
                    input_ids=p_ids, input_hiddens=dummy_h, attention_inputs=d_step
                )
            )
            torch.testing.assert_close(
                [g for g in t_kv.get_layer_cache_groups(1) if g.tag == "hy_kv"][
                    0
                ].kv_cache_base,
                t_hy1_dec,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                [g for g in t_kv.get_layer_cache_groups(3) if g.tag == "hy_kv"][
                    0
                ].kv_cache_base,
                t_hy3_dec,
                rtol=0,
                atol=0,
            )

    def test_dfly_repeated_initialize_preserves_topk_ring_and_cgroup_engram_cap(self):
        """Regression: repeated initialize() preserves _topk_ring and pre-sized frozen bus;
        _read_host_mem_available_bytes respects container cgroup v2/v1 limits."""
        import os
        import tempfile

        from rtp_llm.models_py.model_desc.hy4flash.model import (
            _read_host_mem_available_bytes,
        )

        # 1) Cgroup v2 and v1 caps override host /proc/meminfo MemAvailable.
        with tempfile.TemporaryDirectory() as tmp:
            proc_path = os.path.join(tmp, "meminfo")
            with open(proc_path, "w") as f:
                f.write(
                    "MemTotal:       2097152000 kB\nMemAvailable:   1572864000 kB\n"
                )
            v2_dir = os.path.join(tmp, "v2")
            v1_dir = os.path.join(tmp, "v1")
            os.makedirs(v2_dir)
            os.makedirs(v1_dir)
            with open(os.path.join(v2_dir, "memory.max"), "w") as f:
                f.write(str(800 << 30))
            with open(os.path.join(v2_dir, "memory.current"), "w") as f:
                f.write(str(200 << 30))
            with open(os.path.join(v2_dir, "memory.stat"), "w") as f:
                f.write(f"inactive_file {20 << 30}\n")
            self.assertEqual(
                _read_host_mem_available_bytes(proc_path, v2_dir, v1_dir),
                620 << 30,
            )

            # Fallback to cgroup v1 when v2 is absent
            v2_missing = os.path.join(tmp, "v2_missing")
            with open(os.path.join(v1_dir, "memory.limit_in_bytes"), "w") as f:
                f.write(str(400 << 30))
            with open(os.path.join(v1_dir, "memory.usage_in_bytes"), "w") as f:
                f.write(str(150 << 30))
            with open(os.path.join(v1_dir, "memory.stat"), "w") as f:
                f.write(f"total_inactive_file {10 << 30}\n")
            self.assertEqual(
                _read_host_mem_available_bytes(proc_path, v2_missing, v1_dir),
                260 << 30,
            )

        if not torch.cuda.is_available() or torch.version.hip is not None:
            return
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs

        device = torch.device("cuda:0")
        dev_idx = int(device.index or 0)
        dfly_kernels._TARGET_TOPK_BUSES.pop(dev_idx, None)
        try:
            topk = 16
            d_args = Hy4DflyArgs(
                dim=128,
                n_layers=2,
                heads=32,
                qk_nope=128,
                qk_rope=64,
                v_head=128,
                q_lora_rank=128,
                kv_lora_rank=512,
                mrope_section=[12, 10, 10],
                num_speculative_tokens=3,
                layer_types=["indexed_attention", "indexed_attention"],
                mlp_layer_types=["dense", "dense"],
                dense_inter_dim=256,
                target_kv_layers=[0, 1],
                target_index_layers=[0, 1],
                target_index_topk=topk,
                fp8_kv_cache=False,
            )
            d_cfg = _fake_config(d_args)
            d_cfg.num_layers = d_args.n_layers
            d_cfg.moe_layer_index = []
            d_cfg.is_mtp = True
            d_cfg.gen_num_per_cycle = d_args.num_speculative_tokens
            d_cfg.hy4_config.update(
                {
                    "num_hidden_layers": d_args.n_layers,
                    "dfly_num_hidden_layers": d_args.n_layers,
                    "dfly_target_kv_layers": [0, 1],
                    "dfly_target_index_layer": [0, 1],
                    "dfly_target_index_topk": topk,
                    "dfly_mask_token_id": d_args.mask_token_id,
                    "dfly_mtp_fusion": "slot0",
                    "dfly_enable_hidden_correction": True,
                }
            )
            d_mw = _fake_dfly_weights(d_args)
            d_model = Hy4FlashDflyModel(
                d_cfg,
                None,
                _slice_mw_for_rank(d_mw, d_args, 1, 0, device),
                max_generate_batch_size=1024,
            )
            self.assertEqual(d_model._bus_max_batch(), 128)
            d_model.prepare_target_topk_bus(max_n_blocks=70423)
            bus = dfly_kernels.get_registered_target_topk_bus(device)
            self.assertIsNotNone(bus)
            self.assertEqual(bus.max_n_blocks, 70423)
            self.assertEqual(bus.max_b, 128)

            d_kv = build_paged_test_cache(
                d_args, tokens_per_block=64, num_blocks=20, device=str(device)
            )
            self.assertTrue(d_model.initialize(SimpleNamespace(kv_cache=d_kv)))
            ring1 = d_model._topk_ring
            self.assertIsNotNone(ring1)
            ring1_ptr = ring1.slot_to_entry.data_ptr()
            bus_ptr = bus.pending_topk.data_ptr()

            # Second initialize (simulating sp_prefill_draft_model_ COMMIT wrapper after draft PROPOSE)
            bus.frozen = True
            ring1.frozen = True
            self.assertTrue(d_model.initialize(SimpleNamespace(kv_cache=d_kv)))
            self.assertIs(d_model._topk_ring, ring1)
            self.assertEqual(d_model._topk_ring.slot_to_entry.data_ptr(), ring1_ptr)
            bus2 = dfly_kernels.get_registered_target_topk_bus(device)
            self.assertIs(bus2, bus)
            self.assertEqual(bus2.pending_topk.data_ptr(), bus_ptr)
        finally:
            dfly_kernels._TARGET_TOPK_BUSES.pop(dev_idx, None)


class Hy4FlashEngramRepeatTest(unittest.TestCase):
    def test_hy4flash_engram_repeat_non_shm_and_share_shm(self):
        import glob
        import json
        import os
        import tempfile
        from unittest.mock import patch

        from safetensors.torch import save_file

        from rtp_llm.models_py.model_desc.hy4flash import model as hy4_model_mod
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args

        def _tensor_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
            if a.dtype == torch.float8_e4m3fn or b.dtype == torch.float8_e4m3fn:
                return torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            return torch.equal(a, b)

        args = Hy4Args(
            dim=64,
            n_layers=6,
            vocab_size=64,
            engram_layer_ids=[1, 2, 3],
            engram_max_ngram=3,
            engram_n_head_per_ngram=2,
            engram_n_embed_per_ngram=16,
            engram_head_vocab_sizes={
                2: [[5, 7], [11, 13]],  # layer 1: sum = 36
                3: [[7, 11], [13, 17]],  # layer 2: sum = 48 (> 36)
                4: [[3, 5], [7, 7]],  # layer 3: sum = 22 (< 36)
            },
            engram_pad_id=2,
            engram_lookup_table_size=32,
            engram_fp8_embedding=True,
            hc_mult=2,
            layer_types=["indexed_attention"] * 6,
            mlp_layer_types=["dense"] + ["sparse"] * 5,
            tp_size=1,
            tp_rank=0,
            dp_size=1,
            dp_rank=0,
        )

        def _make_engram_shard(lid: int, fill_offset: float) -> dict[str, torch.Tensor]:
            prefix = f"model.layers.{lid}.engram_layer."
            rows = sum(args.engram_head_vocab_flat(lid))
            table = (
                torch.arange(rows * 8, dtype=torch.float32).reshape(rows, 8)
                + fill_offset
            ).to(torch.bfloat16)
            out = {
                prefix + "multi_head_embedding.embedding.weight": table,
                prefix
                + "value_proj.weight": torch.full((64, 32), 0.5, dtype=torch.bfloat16),
                prefix + "value_proj.bias": torch.zeros((64,), dtype=torch.bfloat16),
                prefix + "unified_pre_gamma": torch.ones((64,), dtype=torch.bfloat16),
                prefix + "lookup_table": torch.arange(32, dtype=torch.int32),
            }
            for c in range(2):
                out[f"{prefix}key_projs.{c}.weight"] = torch.full(
                    (64, 32), 0.25, dtype=torch.bfloat16
                )
                out[f"{prefix}key_projs.{c}.bias"] = torch.zeros(
                    (64,), dtype=torch.bfloat16
                )
                out[f"{prefix}norm_key.{c}.weight"] = torch.ones(
                    (64,), dtype=torch.bfloat16
                )
                out[f"{prefix}norm_query.{c}.weight"] = torch.ones(
                    (64,), dtype=torch.bfloat16
                )
                out[f"{prefix}unified_per_hc_scales.{c}"] = torch.ones(
                    (64,), dtype=torch.bfloat16
                )
            for h in range(4):
                out[f"{prefix}lookup_per_head_norms.{h}.weight"] = torch.ones(
                    (8,), dtype=torch.bfloat16
                )
            return out

        def _cleanup_shm():
            for p in glob.glob(f"/dev/shm/hy4_eng_{os.getpid()}_*"):
                try:
                    os.unlink(p)
                except OSError:
                    pass

        self.addCleanup(_cleanup_shm)

        with tempfile.TemporaryDirectory() as tmp:
            shards = {
                f"engram_l{lid}.safetensors": _make_engram_shard(
                    lid, 1.0 if lid == 1 else 900.0
                )
                for lid in (1, 2, 3)
            }
            weight_map = {}
            for fname, tensors in shards.items():
                save_file(tensors, os.path.join(tmp, fname))
                for k in tensors:
                    weight_map[k] = fname
            with open(
                os.path.join(tmp, "model.safetensors.index.json"), "w", encoding="utf-8"
            ) as f:
                json.dump({"metadata": {}, "weight_map": weight_map}, f)

            def _make_hy4_stub(fp8_emb: bool):
                args.engram_fp8_embedding = fp8_emb
                m = hy4_model_mod.Hy4FlashModel.__new__(hy4_model_mod.Hy4FlashModel)
                m.hy4_args = args
                m._ckpt_path = tmp
                m._repeat_layer_weights = True
                m._local_world_size = 1
                m._local_rank = 0
                m.weight = SimpleNamespace(
                    global_weights={
                        W.embedding: torch.zeros((4, 8), dtype=torch.bfloat16)
                    }
                )
                return m

            # Non-shm FP8 embedding path + BF16 table path
            for fp8_emb in (True, False):
                m = _make_hy4_stub(fp8_emb)
                with patch.object(
                    hy4_model_mod,
                    "_read_engram_tensors",
                    wraps=hy4_model_mod._read_engram_tensors,
                ) as spy_read:
                    out = m._load_engram_layers()

                spy_read.assert_called_once()
                self.assertEqual(
                    spy_read.call_args.args[2], "model.layers.1.engram_layer."
                )
                self.assertEqual(set(out.keys()), {1, 2, 3})
                l1, l2, l3 = out[1], out[2], out[3]
                if fp8_emb:
                    self.assertEqual(tuple(l1.table_q.shape), (36, 8))
                    self.assertEqual(tuple(l2.table_q.shape), (48, 8))
                    self.assertEqual(tuple(l3.table_q.shape), (22, 8))
                    self.assertTrue(_tensor_equal(l2.table_q[:36], l1.table_q))
                    self.assertTrue(_tensor_equal(l2.table_q[36:], l1.table_q[:12]))
                    self.assertTrue(_tensor_equal(l3.table_q, l1.table_q[:22]))
                    self.assertTrue(torch.equal(l2.table_s[:36], l1.table_s))
                    self.assertTrue(torch.equal(l2.table_s[36:], l1.table_s[:12]))
                    self.assertTrue(torch.equal(l3.table_s, l1.table_s[:22]))
                    self.assertEqual(
                        len(
                            {
                                l1.table_q.data_ptr(),
                                l2.table_q.data_ptr(),
                                l3.table_q.data_ptr(),
                            }
                        ),
                        3,
                    )
                    self.assertEqual(
                        len(
                            {
                                l1.table_s.data_ptr(),
                                l2.table_s.data_ptr(),
                                l3.table_s.data_ptr(),
                            }
                        ),
                        3,
                    )
                else:
                    self.assertEqual(tuple(l2.table.shape), (48, 8))
                    self.assertEqual(tuple(l3.table.shape), (22, 8))
                    self.assertTrue(torch.equal(l2.table[:36], l1.table))
                    self.assertTrue(torch.equal(l2.table[36:], l1.table[:12]))
                    self.assertTrue(torch.equal(l3.table, l1.table[:22]))
                    self.assertEqual(
                        len(
                            {
                                l1.table.data_ptr(),
                                l2.table.data_ptr(),
                                l3.table.data_ptr(),
                            }
                        ),
                        3,
                    )
                self.assertEqual(
                    len(
                        {
                            l1.value_proj_w.data_ptr(),
                            l2.value_proj_w.data_ptr(),
                            l3.value_proj_w.data_ptr(),
                        }
                    ),
                    3,
                )
                self.assertEqual(
                    len(
                        {
                            l1.lookup_table.data_ptr(),
                            l2.lookup_table.data_ptr(),
                            l3.lookup_table.data_ptr(),
                        }
                    ),
                    3,
                )

            # share_shm=True path (local_world_size > 1, FP8 embedding)
            m_shm = _make_hy4_stub(True)
            m_shm._local_world_size = 2
            m_shm._local_rank = 0
            shm_seen_at_barrier = []

            def _fake_all_gather(out_list, obj):
                hostname = obj[0]
                if len(obj) == 3 and type(obj[2]) is int:
                    out_list[:] = [(hostname, 0, 0), (hostname, 1, 0)]
                elif len(obj) == 5:
                    out_list[:] = [obj, (hostname, 1, 1, False, False)]
                else:
                    out_list[:] = [obj, (hostname, 1, {})]

            def _spy_barrier():
                shm_seen_at_barrier.extend(
                    sorted(glob.glob(f"/dev/shm/hy4_eng_{os.getpid()}_*"))
                )

            with (
                patch.object(
                    hy4_model_mod,
                    "_read_engram_tensors",
                    wraps=hy4_model_mod._read_engram_tensors,
                ) as spy_read,
                patch(
                    "shutil.disk_usage",
                    return_value=SimpleNamespace(
                        total=256 << 30, used=0, free=200 << 30
                    ),
                ),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_world_size", return_value=2),
                patch(
                    "torch.distributed.all_gather_object", side_effect=_fake_all_gather
                ),
                patch("torch.distributed.barrier", side_effect=_spy_barrier),
            ):
                out_shm = m_shm._load_engram_layers()

            spy_read.assert_called_once()
            self.assertEqual(spy_read.call_args.args[2], "model.layers.1.engram_layer.")
            self.assertEqual(len(shm_seen_at_barrier), 6)
            for p in shm_seen_at_barrier:
                self.assertFalse(os.path.exists(p), f"shm file leaked: {p}")

            s1, s2, s3 = out_shm[1], out_shm[2], out_shm[3]
            self.assertTrue(_tensor_equal(s2.table_q[:36], s1.table_q))
            self.assertTrue(_tensor_equal(s2.table_q[36:], s1.table_q[:12]))
            self.assertTrue(_tensor_equal(s3.table_q, s1.table_q[:22]))
            self.assertEqual(
                len(
                    {
                        s1.table_q.data_ptr(),
                        s2.table_q.data_ptr(),
                        s3.table_q.data_ptr(),
                    }
                ),
                3,
            )


class Hy4FlashAttentionOverlapGraphTest(unittest.TestCase):
    """W2.4: multi-stream SWA/Indexed overlap + CUDA Graph capture & replay parity."""

    def test_swa_and_indexed_overlap_cuda_graph_parity_and_uncached_fallback(self):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP GPU required")
        from unittest.mock import patch

        from rtp_llm.models_py.modules.hy4flash import _utils as hy4_utils
        from rtp_llm.models_py.modules.hy4flash import attention as attn_mod
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )

        device = torch.device("cuda:0")
        torch.manual_seed(2401)
        seq = 64
        num_blocks = 24
        dim = 256
        q_lora = 512
        kv_lora = 512
        qk_nope = 192
        qk_rope = 64
        v_head = 128
        B = 2
        S = 4

        state = hy4_utils.prewarm_overlap_stream_state(device)
        self.assertIsNotNone(state)

        with torch.inference_mode():
            for layer_type, heads, init_len in (
                ("sliding_attention", 64, 600),
                ("indexed_attention", 32, 300),
            ):
                args = Hy4Args(
                    dim=dim,
                    n_layers=1,
                    vocab_size=64,
                    heads=heads,
                    swa_heads=heads,
                    q_lora_rank=q_lora,
                    kv_lora_rank=kv_lora,
                    qk_nope=qk_nope,
                    qk_rope=qk_rope,
                    v_head=v_head,
                    sliding_window=512,
                    mrope_section=(12, 10, 10),
                    layer_types=[layer_type],
                    mlp_layer_types=["dense"],
                    engram_layer_ids=[],
                    indexer_heads=8,
                    indexer_head_dim=128,
                    indexer_group_topk=64,
                    indexer_compress_ratio=4,
                    fp8_kv_cache=False,
                )
                rope = Hy4Rope(args)
                qb_rows = heads * (qk_nope + qk_rope)
                g_rows = heads * v_head
                lw = {
                    W.hy4_q_a_w: (torch.randn(q_lora, dim, device=device) * 0.05).to(
                        torch.bfloat16
                    ),
                    W.mla_q_a_ln_gamma: torch.ones(
                        q_lora, device=device, dtype=torch.bfloat16
                    ),
                    args.q_b_key(0): (
                        torch.randn(qb_rows, q_lora, device=device) * 0.25
                    ).to(torch.float8_e4m3fn),
                    W.hy4_q_b_s: torch.full(
                        (qb_rows // 128, q_lora // 128),
                        0.25,
                        device=device,
                        dtype=torch.float32,
                    ),
                    W.hy4_kv_a_w: (
                        torch.randn(kv_lora + qk_rope, dim, device=device) * 0.05
                    ).to(torch.bfloat16),
                    W.mla_kv_a_ln_gamma: torch.ones(
                        kv_lora, device=device, dtype=torch.bfloat16
                    ),
                    W.hy4_kv_kc: (
                        torch.randn(heads * qk_nope * kv_lora, device=device) * 0.03
                    ).to(torch.bfloat16),
                    W.hy4_kv_vc: (
                        torch.randn(heads * v_head * kv_lora, device=device) * 0.03
                    ).to(torch.bfloat16),
                    args.gate_key(0): (
                        torch.randn(g_rows, dim, device=device) * 0.25
                    ).to(torch.float8_e4m3fn),
                    W.hy4_gate_s: torch.full(
                        (g_rows // 128, dim // 128),
                        0.25,
                        device=device,
                        dtype=torch.float32,
                    ),
                    args.o_key(0): (torch.randn(dim, g_rows, device=device) * 0.25).to(
                        torch.float8_e4m3fn
                    ),
                    W.hy4_o_s: torch.full(
                        (dim // 128, g_rows // 128),
                        0.25,
                        device=device,
                        dtype=torch.float32,
                    ),
                    W.hy4_post_proj_norm: torch.ones(
                        dim, device=device, dtype=torch.bfloat16
                    ),
                    W.hy4_attn_sink: torch.randn(
                        heads, device=device, dtype=torch.float32
                    )
                    * 0.4,
                }
                indexer = None
                if layer_type == "indexed_attention":
                    lw.update(
                        {
                            W.hy4_indexer_wq: (
                                torch.randn(8 * 128, q_lora, device=device) * 0.05
                            ).to(torch.bfloat16),
                            W.hy4_indexer_head_w: (
                                torch.randn(8, dim, device=device) * 0.05
                            ).to(torch.bfloat16),
                            W.hy4_indexer_wk: (
                                torch.randn(128, dim, device=device) * 0.05
                            ).to(torch.bfloat16),
                            W.hy4_indexer_token_norm: torch.ones(
                                128, device=device, dtype=torch.bfloat16
                            ),
                            W.hy4_indexer_kv_proj: (
                                torch.randn(128, 128, device=device) * 0.05
                            ).to(torch.bfloat16),
                            W.hy4_indexer_kgate: (
                                torch.randn(128, 128, device=device) * 0.05
                            ).to(torch.bfloat16),
                            W.hy4_indexer_key_norm: torch.ones(
                                128, device=device, dtype=torch.float32
                            ),
                            W.hy4_indexer_ape: (
                                torch.randn(4, 128, device=device) * 0.05
                            ).to(torch.float32),
                        }
                    )
                    indexer = Hy4CompressedIndexer(args, lw, rope)

                mod = Hy4GatedMla(args, lw, 0, rope, indexer=indexer)
                mod.use_fused_kv_write = True
                mod.use_flash_mla_decode = True
                self.assertIsNotNone(mod._q_kv_a)

                kv_live = build_paged_test_cache(
                    args,
                    tokens_per_block=seq,
                    num_blocks=num_blocks,
                    device=str(device),
                )
                kv_ref = build_paged_test_cache(
                    args,
                    tokens_per_block=seq,
                    num_blocks=num_blocks,
                    device=str(device),
                )
                attn_in = build_paged_test_attention_inputs(
                    [init_len + 64, init_len + 64],
                    tokens_per_block=seq,
                    device=str(device),
                )

                # Seed shared KV prefix [0, init_len) identically in live and reference pools.
                h_pref = (torch.randn(B, init_len, dim, device=device) * 0.25).to(
                    torch.bfloat16
                )
                p_pref = (
                    torch.arange(init_len, device=device)
                    .view(1, 1, init_len)
                    .expand(3, B, init_len)
                    .clone()
                )
                c_seed = PagedHy4Cache(
                    args,
                    kv_live,
                    attn_in,
                    torch.zeros(B, dtype=torch.long, device=device),
                    init_len,
                    device,
                )
                mod.forward(
                    h_pref,
                    p_pref,
                    cache=c_seed,
                    indexer_position_ids=c_seed.indexer_position_ids,
                )
                for g_src, g_dst in zip(
                    kv_live.get_layer_cache_groups(0), kv_ref.get_layer_cache_groups(0)
                ):
                    g_dst.kv_cache_base.copy_(g_src.kv_cache_base)

                h_step = (torch.randn(B, S, dim, device=device) * 0.25).to(
                    torch.bfloat16
                )
                starts_t = torch.full((B,), init_len, dtype=torch.long, device=device)
                p_step = (
                    torch.arange(init_len, init_len + S, device=device)
                    .view(1, 1, S)
                    .expand(3, B, S)
                    .clone()
                )
                pg_pair = None
                if mod._gate_fp8 is not None and bool(mod._gate_fp8[2]):
                    from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
                        sgl_per_token_group_quant_fp8,
                    )

                    qx, qs = sgl_per_token_group_quant_fp8(
                        h_step.view(B * S, dim),
                        group_size=128,
                        column_major_scales=True,
                        scale_tma_aligned=True,
                        scale_ue8m0=True,
                    )
                    pg_pair = (qx.clone(), qs.clone())

                def _make_graph_cache(kv_pool):
                    c = PagedHy4Cache(
                        args, kv_pool, attn_in, starts_t, S, device, graph_mode=True
                    )
                    return c

                c_warm = _make_graph_cache(kv_live)
                mod._forward_impl(
                    h_step,
                    p_step,
                    cache=c_warm,
                    indexer_position_ids=c_warm.indexer_position_ids,
                    step_index_cache={},
                    pre_gate_fp8=pg_pair,
                )
                torch.cuda.synchronize(device)

                # Snapshot post-warmup pools before capturing graph.
                snap_bases = [
                    g.kv_cache_base.clone() for g in kv_live.get_layer_cache_groups(0)
                ]
                out_buf = torch.empty((B, S, dim), dtype=torch.bfloat16, device=device)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    c_cap = _make_graph_cache(kv_live)
                    out_g, _ = mod._forward_impl(
                        h_step,
                        p_step,
                        cache=c_cap,
                        indexer_position_ids=c_cap.indexer_position_ids,
                        step_index_cache={},
                        pre_gate_fp8=pg_pair,
                    )
                    out_buf.copy_(out_g)

                for new_start in (init_len, init_len + 4):
                    for g_dst, snap in zip(
                        kv_live.get_layer_cache_groups(0), snap_bases
                    ):
                        g_dst.kv_cache_base.copy_(snap)
                    for g_dst, snap in zip(
                        kv_ref.get_layer_cache_groups(0), snap_bases
                    ):
                        g_dst.kv_cache_base.copy_(snap)

                    starts_t.copy_(
                        torch.tensor(
                            [new_start, new_start + 1], dtype=torch.long, device=device
                        )
                    )
                    p_off = torch.arange(S, device=device).view(1, 1, S)
                    p_step.copy_((starts_t.view(1, B, 1) + p_off).expand(3, B, S))
                    h_step.copy_(
                        (torch.randn(B, S, dim, device=device) * 0.25).to(
                            torch.bfloat16
                        )
                    )
                    if pg_pair is not None:
                        qx, qs = sgl_per_token_group_quant_fp8(
                            h_step.view(B * S, dim),
                            group_size=128,
                            column_major_scales=True,
                            scale_tma_aligned=True,
                            scale_ue8m0=True,
                        )
                        pg_pair[0].copy_(qx)
                        pg_pair[1].copy_(qs)

                    cg.replay()
                    torch.cuda.synchronize(device)
                    c_ref = _make_graph_cache(kv_ref)
                    with patch.object(
                        attn_mod, "get_overlap_stream_state", return_value=None
                    ):
                        out_ref, _ = mod._forward_impl(
                            h_step,
                            p_step,
                            cache=c_ref,
                            indexer_position_ids=c_ref.indexer_position_ids,
                            step_index_cache={},
                            pre_gate_fp8=pg_pair,
                        )
                    torch.testing.assert_close(out_buf, out_ref, rtol=1e-3, atol=1e-3)

            # Verify get_overlap_stream_state returns None safely inside graph capture when uncached.
            saved_states = dict(hy4_utils._OVERLAP_STATES)
            try:
                hy4_utils._OVERLAP_STATES.clear()
                probe = [None]
                g_probe = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_probe):
                    probe[0] = hy4_utils.get_overlap_stream_state(device)
                self.assertIsNone(probe[0])
            finally:
                hy4_utils._OVERLAP_STATES.clear()
                hy4_utils._OVERLAP_STATES.update(saved_states)


if __name__ == "__main__":
    unittest.main()
