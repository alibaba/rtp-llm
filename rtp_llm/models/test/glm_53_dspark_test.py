import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_factory_register import ModelDict
from rtp_llm.model_loader.load_config import LoadMethod
from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.model_loader.model_weight_info import ModelDeployWeightInfo
from rtp_llm.models.glm_53_dspark import (
    Glm53DSpark,
    Glm53DSparkWeight,
    _validate_checkpoint_config,
)
from rtp_llm.ops import HWKernelConfig, ParallelismConfig
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import W
from safetensors.torch import save_file


def checkpoint_config():
    return {
        "architectures": ["DSparkDraftModel"],
        "model_type": "qwen3",
        "hidden_size": 12,
        "intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 2,
        "vocab_size": 32,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 8000000,
        "num_target_layers": 3,
        "target_num_hidden_layers": 78,
        "target_layer_ids": [74, 75, 76],
        "mask_token_id": 31,
        "block_size": 8,
        "attention_mode": "full",
        "use_gated_residual": True,
        "hc_count": 4,
        "hc_lowrank": 3,
        "use_dflash2_conv": True,
        "conv_kernel_size": 2,
        "conv_group_size": 3,
        "markov_head_type": "vanilla",
        "markov_rank": 4,
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "torch_dtype": "bfloat16",
    }


class Glm53DSparkConfigTest(unittest.TestCase):
    def test_factory_rejects_wrong_block_width_and_target_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(json.dumps(checkpoint_config()))
            draft = Glm53DSpark._create_config(directory)
        target = SimpleNamespace(num_layers=78, hidden_size=12)
        sp = SimpleNamespace(gen_num_per_cycle=7)
        with self.assertRaisesRegex(ValueError, "block_size"):
            ModelFactory._setup_dspark_configs(sp, target, draft)
        sp.gen_num_per_cycle = 8
        target.num_layers = 79
        with self.assertRaisesRegex(ValueError, "target layer count"):
            ModelFactory._setup_dspark_configs(sp, target, draft)
        target.num_layers = 78
        ModelFactory._setup_dspark_configs(sp, target, draft)
        self.assertEqual(target.capture_aux_hidden_layer_ids, [74, 75, 76])
        self.assertTrue(sp.sp_dspark_sample_from_anchor)

    def test_confidence_accepts_glm_pair_including_packed_adaptive_and_fractional(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(json.dumps(checkpoint_config()))
            draft = Glm53DSpark._create_config(directory)
        target = SimpleNamespace(model_type="glm_5", num_layers=78, hidden_size=12)
        sp = SimpleNamespace(
            gen_num_per_cycle=8,
            sp_dspark_confidence_mode="observe",
            sp_dspark_verify_mode="dense",
            sp_dspark_verify_budget_mode="fixed",
        )
        ModelFactory._setup_dspark_configs(sp, target, draft)
        self.assertTrue(draft.dspark_confidence_enabled)
        sp.sp_dspark_confidence_mode = "bounded"
        sp.sp_dspark_verify_budget = 4
        ModelFactory._setup_dspark_configs(sp, target, draft)
        sp.sp_dspark_verify_mode = "packed"
        ModelFactory._setup_dspark_configs(sp, target, draft)
        sp.sp_dspark_verify_budget = 2.5
        ModelFactory._setup_dspark_configs(sp, target, draft)
        sp.sp_dspark_verify_budget_mode = "adaptive"
        with self.assertRaisesRegex(ValueError, "integer cold-start budget"):
            ModelFactory._setup_dspark_configs(sp, target, draft)
        sp.sp_dspark_verify_budget = 3
        ModelFactory._setup_dspark_configs(sp, target, draft)

    def test_auto_detection_preserves_deepseek_dspark(self):
        self.assertEqual(
            ModelDict.get_ft_model_type_by_config(checkpoint_config()),
            "glm_53_dspark",
        )
        for deepseek in (
            {"architectures": ["DSparkDraftModel"]},
            {
                "architectures": ["DSparkDraftModel"],
                "model_type": "deepseek_v4",
                "use_gated_residual": True,
                "use_dflash2_conv": True,
            },
        ):
            with self.subTest(config=deepseek):
                # The optimized base does not register a DeepSeek DSpark model.
                # GLM architecture inference must nevertheless not claim it.
                self.assertNotEqual(
                    ModelDict.get_ft_model_type_by_config(deepseek),
                    "glm_53_dspark",
                )

    def test_non_square_attention_and_target_output_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(json.dumps(checkpoint_config()))
            config = Glm53DSpark._create_config(directory)
        self.assertEqual(config.hidden_size, 12)
        self.assertEqual(
            config.attn_config.head_num * config.attn_config.size_per_head, 16
        )
        self.assertEqual(config.dspark_target_layer_ids, [74, 75, 76])
        self.assertTrue(config.dspark_sample_from_anchor)
        self.assertTrue(config.dspark_share_target_lm_head)
        self.assertFalse(config.attn_config.is_causal)
        self.assertEqual(config.attn_config.rope_config.base, 8000000)
        self.assertEqual(config.glm53_dspark_config["block_size"], 8)

    def test_incompatible_variants_are_rejected(self):
        for changes in (
            {"use_gated_residual": False},
            {"fc_norm": True},
            {"attention_bias": True},
            {"dflash_block_size": 4},
            {"target_layer_ids": [76, 75, 74]},
            {"target_layer_ids": [74, 75, 78]},
            {"conv_group_size": 5},
            {"target_hidden_size": 16},
            {"draft_vocab_size": 16},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _validate_checkpoint_config({**checkpoint_config(), **changes})

    def test_dense_draft_allows_target_ep_and_data_parallelism(self):
        config = SimpleNamespace(
            hidden_size=12,
            inter_size=16,
            attn_config=SimpleNamespace(head_num=8),
            quant_config=None,
            quant_algo=SimpleNamespace(isQuant=lambda: False),
            compute_dtype=torch.bfloat16,
        )
        parallelism = SimpleNamespace(
            pp_size=1,
            ep_size=8,
            dp_size=4,
            get_attn_tp_size=lambda: 2,
            get_ffn_tp_size=lambda: 2,
        )
        with mock.patch.object(ModelDeployWeightInfo, "__init__", return_value=None):
            Glm53DSparkWeight(
                model_config=config,
                parallelism_config=parallelism,
                hw_kernel_config=SimpleNamespace(use_swizzleA=False),
            )


class Glm53DSparkWeightTest(unittest.TestCase):
    def setUp(self):
        descriptor = Glm53DSparkWeight.__new__(Glm53DSparkWeight)
        descriptor._num_layers = 2
        descriptor._commit_only_prefill = False
        self.info = descriptor._get_weight_info()

    def test_prefill_commit_only_weights_and_kv_tp_sharding(self):
        descriptor = Glm53DSparkWeight.__new__(Glm53DSparkWeight)
        descriptor._num_layers = 2
        descriptor._commit_only_prefill = True
        info = descriptor._get_weight_info()
        global_names = {weight.name for weight in info.weights}
        self.assertEqual(
            global_names,
            {W.lm_head, W.dspark_fc_w, W.dspark_hidden_norm_gamma},
        )
        for layer in info.layer_weights:
            self.assertEqual(
                {weight.name for weight in layer},
                {"dspark_context_kv_w", W.k_ln_gamma},
            )
        kv_weight = {w.name: w for w in info.layer_weights[0]}["dspark_context_kv_w"]
        k = torch.arange(16 * 12).reshape(16, 12).float() + 100
        v = torch.arange(16 * 12).reshape(16, 12).float() + 500
        x = torch.arange(3 * 12).reshape(3, 12).float()
        merged = kv_weight.process_fun([k, v])
        self.assertEqual(tuple(merged.shape), (12, 32))
        split_fn = kv_weight._get_split_func()
        # Standard CP (effective attn TP=1) keeps full K/V unsharded.
        unsharded = split_fn(merged, head_num_kv=8, size_per_head=2, tp=1, tp_rank=0)
        self.assertTrue(torch.equal(unsharded, merged))
        # Non-CP PREFILL TP=2/8 and CP preserve_tp_layout shard K and V separately.
        for tp in (2, 8):
            local_k = []
            local_v = []
            local_width = (8 // tp) * 2
            for rank in range(tp):
                shard = split_fn(
                    merged, head_num_kv=8, size_per_head=2, tp=tp, tp_rank=rank
                )
                self.assertEqual(tuple(shard.shape), (12, 2 * local_width))
                out_k, out_v = (x @ shard).split([local_width, local_width], dim=-1)
                local_k.append(out_k)
                local_v.append(out_v)
            self.assertTrue(torch.equal(torch.cat(local_k, dim=-1), F.linear(x, k)))
            self.assertTrue(torch.equal(torch.cat(local_v, dim=-1), F.linear(x, v)))

    def test_cp_sharded_commit_target_mapping(self):
        from rtp_llm.models_py.model_desc.glm_53_dspark.model import Glm53DSparkModel

        # owner_tpb=128, kernel_tpb=64 -> bpk=2, cp_size=2
        # owner 0 (k0,k1)->r0 cols 0,1; owner 1 (k2,k3)->r1 cols 0,1; owner 2 (k4,k5)->r0 cols 2,3
        table_r0 = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
        table_r1 = torch.tensor([[5, 6, 0, 0]], dtype=torch.int32)
        req_ids = torch.tensor([0, 0, 0, -1, 0], dtype=torch.int32)
        positions = torch.tensor([5, 130, 330, 10, 400], dtype=torch.int32)
        wr0, wp0 = Glm53DSparkModel._map_cp_sharded_commit_targets(
            req_ids,
            positions,
            table_r0,
            kernel_tokens_per_block=64,
            owner_tokens_per_block=128,
            cp_size=2,
            cp_rank=0,
        )
        wr1, wp1 = Glm53DSparkModel._map_cp_sharded_commit_targets(
            req_ids,
            positions,
            table_r1,
            kernel_tokens_per_block=64,
            owner_tokens_per_block=128,
            cp_size=2,
            cp_rank=1,
        )
        self.assertEqual(wr0.tolist(), [0, -1, 0, -1, -1])
        self.assertEqual(wp0.tolist(), [5, -1, 202, -1, -1])
        self.assertEqual(wr1.tolist(), [-1, 0, -1, -1, -1])
        self.assertEqual(wp1.tolist(), [-1, 2, -1, -1, -1])

    def test_real_final_mixer_and_confidence_bias(self):
        globals_by_name = {weight.name: weight for weight in self.info.weights}
        self.assertNotIn(W.final_ln_gamma, globals_by_name)
        self.assertIn("norm.hc_norm.weight", globals_by_name)
        self.assertIn("confidence_head.proj.bias", globals_by_name)
        self.assertIn(W.dspark_confidence_head, globals_by_name)
        for layer_id, layer in enumerate(self.info.layer_weights):
            names = {weight.name for weight in layer}
            self.assertNotIn(W.pre_ln_gamma, names)
            self.assertNotIn(W.post_ln_gamma, names)
            self.assertIn(f"layers.{layer_id}.attention_conv.base_kernel", names)
        gamma = torch.tensor([-1.0, -0.003, 0.1], dtype=torch.bfloat16)
        norm = globals_by_name["norm.hc_norm.weight"]
        self.assertTrue(torch.equal(norm.process_fun([gamma]), gamma))
        self.assertIs(norm.process_fun([gamma]), gamma)

    def test_non_square_qkv_tp_slices_preserve_projection(self):
        weights = {weight.name: weight for weight in self.info.layer_weights[0]}
        q = torch.arange(16 * 12).reshape(16, 12).float()
        k = torch.arange(4 * 12).reshape(4, 12).float() + 200
        v = torch.arange(4 * 12).reshape(4, 12).float() + 300
        x = torch.arange(3 * 12).reshape(3, 12).float()
        descriptor = weights[W.attn_qkv_w]
        merged = descriptor.process_fun([q, k, v])
        self.assertEqual(tuple(merged.shape), (12, 24))
        local_outputs = []
        for rank in range(2):
            shard = descriptor._get_split_func()(
                merged,
                hidden_size=12,
                head_num=8,
                head_num_kv=2,
                size_per_head=2,
                bits=16,
                tp=2,
                tp_rank=rank,
            )
            local_outputs.append((x @ shard).split([8, 2, 2], dim=-1))
        for part, original in enumerate((q, k, v)):
            gathered = torch.cat([output[part] for output in local_outputs], dim=-1)
            self.assertTrue(torch.equal(gathered, F.linear(x, original)))

    def test_fc_and_dense_transposes_preserve_non_square_linear(self):
        descriptors = {weight.name: weight for weight in self.info.weights}
        descriptors.update(
            {weight.name: weight for weight in self.info.layer_weights[0]}
        )
        for name, shape in (
            (W.dspark_fc_w, (12, 36)),
            (W.attn_o_w, (12, 16)),
            (W.ffn_w1, (16, 12)),
            (W.ffn_w3, (16, 12)),
            (W.ffn_w2, (12, 16)),
        ):
            with self.subTest(name=name):
                weight = torch.arange(shape[0] * shape[1]).reshape(shape).float()
                inputs = torch.arange(shape[1] * 3).reshape(3, shape[1]).float()
                transformed = descriptors[name].process_fun([weight])
                self.assertTrue(
                    torch.equal(inputs @ transformed, F.linear(inputs, weight))
                )


def tiny_checkpoint(config):
    """All checkpoint tensor families, with small non-square projections."""
    tensors = {}
    hidden = config["hidden_size"]
    streams = config["hc_count"]
    lowrank = config["hc_lowrank"]
    intermediate = config["intermediate_size"]
    head_dim = config["head_dim"]
    query_dim = config["num_attention_heads"] * head_dim
    kv_dim = config["num_key_value_heads"] * head_dim

    def add(name, shape):
        values = torch.arange(math.prod(shape)).add(len(tensors) * 17)
        tensors[name] = (
            values.remainder(251).sub(125).float().div(128).reshape(shape)
        ).to(torch.bfloat16)

    def mixer(prefix, inject):
        add(prefix + "hc_norm.weight", (hidden * streams,))
        add(prefix + "input_mix_weight_down.weight", (lowrank, hidden * streams))
        add(prefix + "input_mix_weight_up.weight", (hidden * streams, lowrank))
        if inject:
            add(prefix + "block_inject_weight.weight", (streams, hidden * streams))

    add("embed_tokens.weight", (config["vocab_size"], hidden))
    add("fc.weight", (hidden, hidden * config["num_target_layers"]))
    add("hidden_norm.weight", (hidden,))
    for index in range(config["num_hidden_layers"]):
        prefix = f"layers.{index}."
        for part, size in (("q", query_dim), ("k", kv_dim), ("v", kv_dim)):
            add(prefix + f"self_attn.{part}_proj.weight", (size, hidden))
        add(prefix + "self_attn.o_proj.weight", (hidden, query_dim))
        for part in ("q", "k"):
            add(prefix + f"self_attn.{part}_norm.weight", (head_dim,))
        for part in ("gate", "up"):
            add(prefix + f"mlp.{part}_proj.weight", (intermediate, hidden))
        add(prefix + "mlp.down_proj.weight", (hidden, intermediate))
        for module in ("attn_hyper_connection", "mlp_hyper_connection"):
            mixer(prefix + module + ".", inject=True)
        for module in ("attention_conv", "mlp_conv"):
            kernel_size = config["conv_kernel_size"]
            groups = hidden // config["conv_group_size"]
            add(prefix + module + ".base_kernel", (2, kernel_size, hidden))
            add(
                prefix + module + ".kernel_projection.weight",
                (2 * kernel_size * groups, hidden),
            )
    for part in ("w1", "w2"):
        add(
            f"markov_head.markov_{part}.weight",
            (config["vocab_size"], config["markov_rank"]),
        )
    mixer("norm.", inject=False)
    add("confidence_head.proj.weight", (1, hidden + config["markov_rank"]))
    add("confidence_head.proj.bias", (1,))
    return tensors


class Glm53DSparkLoaderRoundtripTest(unittest.TestCase):
    def _load(self, path, tp, rank, target_head):
        config = Glm53DSpark._create_config(path)
        config.phy2log_path = ""
        config.data_type = "bf16"
        config.enable_fp32_lm_head = False
        parallel = ParallelismConfig()
        parallel.tp_size = parallel.world_size = parallel.local_world_size = tp
        parallel.tp_rank = parallel.world_rank = parallel.local_rank = rank
        parallel.ffn_tp_size, parallel.ffn_tp_rank = tp, rank
        database = CkptDatabase(path)
        try:
            builder = Glm53DSparkWeight(
                model_config=config,
                parallelism_config=parallel,
                hw_kernel_config=HWKernelConfig(),
                kv_cache_config=KVCacheConfig(),
            )
            builder.process_meta_from_ckpt(database.pretrain_file_list)
            self.assertEqual(
                Glm53DSpark.speculative_weight_alias_names(
                    SimpleNamespace(model_config=config), config
                ),
                (W.lm_head,),
            )
            device = SimpleNamespace(
                maybe_rewrite_weight_by_key=lambda _name, tensor, **_kw: tensor
            )
            with (
                mock.patch("rtp_llm.device.get_current_device", return_value=device),
                mock.patch.object(ModelLoader, "force_clean_cuda_memory"),
                mock.patch.object(
                    database, "load_tensor", wraps=database.load_tensor
                ) as reads,
            ):
                loader = ModelLoader(
                    config,
                    builder,
                    None,
                    database,
                    load_method=LoadMethod.SCRATCH,
                    force_cpu_load_weights=True,
                )
                loaded = loader.load_weights(
                    "cpu", global_weight_aliases={W.lm_head: target_head}
                )
            return loaded, {call.args[0] for call in reads.call_args_list}
        finally:
            for file_info in database.pretrain_file_list:
                file_info.close_safetensor_handle()

    def test_all_tensor_families_and_target_head_alias_tp_roundtrip(self):
        config = checkpoint_config()
        checkpoint = tiny_checkpoint(config)
        # The production eight-layer layout contains 10 + 8 * 21 = 178 tensors.
        self.assertEqual(len(checkpoint), 10 + 2 * 21)
        self.assertNotIn("lm_head.weight", checkpoint)
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            root.joinpath("config.json").write_text(json.dumps(config))
            save_file(checkpoint, str(root / "model.safetensors"))
            for tp in (1, 2):
                for rank in range(tp):
                    with self.subTest(tp=tp, rank=rank):
                        head = torch.full(
                            (config["vocab_size"] // tp, config["hidden_size"]),
                            rank + 1,
                            dtype=torch.bfloat16,
                        )
                        loaded, requested = self._load(path, tp, rank, head)
                        self.assertEqual(requested, set(checkpoint))
                        self.assertNotIn("lm_head.weight", requested)
                        self.assertIs(loaded.global_weights[W.lm_head], head)
                        self.assertNotIn(W.final_ln_gamma, loaded.global_weights)
                        self._assert_loaded_tensors(loaded, checkpoint, tp, rank)

    def _assert_loaded_tensors(self, loaded, checkpoint, tp, rank):
        expected_globals = {
            W.embedding: checkpoint["embed_tokens.weight"].chunk(tp, dim=1)[rank],
            W.dspark_fc_w: checkpoint["fc.weight"].T,
            W.dspark_hidden_norm_gamma: checkpoint["hidden_norm.weight"],
            W.dspark_markov_w1: checkpoint["markov_head.markov_w1.weight"],
            W.dspark_markov_w2: checkpoint["markov_head.markov_w2.weight"],
            W.dspark_confidence_head: checkpoint["confidence_head.proj.weight"].float(),
        }
        for name, source in checkpoint.items():
            if name.startswith("norm.") or name == "confidence_head.proj.bias":
                expected_globals[name] = source
        self.assertEqual(
            set(loaded.global_weights), set(expected_globals) | {W.lm_head}
        )
        for name, expected in expected_globals.items():
            torch.testing.assert_close(
                loaded.global_weights[name], expected, atol=0, rtol=0
            )
        for index, layer in enumerate(loaded.weights):
            prefix = f"layers.{index}."
            expected_layer = {
                name: source
                for name, source in checkpoint.items()
                if name.startswith(prefix)
                and not name.startswith((prefix + "self_attn.", prefix + "mlp."))
            }
            expected_layer[W.attn_qkv_w] = torch.cat(
                [
                    checkpoint[prefix + f"self_attn.{part}_proj.weight"]
                    .chunk(tp, dim=0)[rank]
                    .T
                    for part in ("q", "k", "v")
                ],
                dim=1,
            )
            for name, source, split_dim in (
                (W.attn_o_w, "self_attn.o_proj.weight", 0),
                (W.ffn_w1, "mlp.gate_proj.weight", 1),
                (W.ffn_w3, "mlp.up_proj.weight", 1),
                (W.ffn_w2, "mlp.down_proj.weight", 0),
            ):
                expected_layer[name] = checkpoint[prefix + source].T.chunk(
                    tp, dim=split_dim
                )[rank]
            expected_layer[W.q_ln_gamma] = checkpoint[
                prefix + "self_attn.q_norm.weight"
            ]
            expected_layer[W.k_ln_gamma] = checkpoint[
                prefix + "self_attn.k_norm.weight"
            ]
            self.assertEqual(set(layer), set(expected_layer))
            for name, expected in expected_layer.items():
                torch.testing.assert_close(layer[name], expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
