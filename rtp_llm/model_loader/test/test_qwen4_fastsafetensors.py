import json
import os
import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import save_file

from rtp_llm.config.quant_config import ModelOptFp4Config
from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight, MoeConfig, MoeWeight
from rtp_llm.model_loader.fp8_weight import Fp8StorageWeight
from rtp_llm.model_loader.load_config import LoadConfig, LoadMethod
from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo, ModelWeights

try:
    from rtp_llm.model_loader.per_expert_parallel_loader import PerExpertParallelLoader

    HAS_FASTSAFETENSORS = True
except ImportError:
    PerExpertParallelLoader = None
    HAS_FASTSAFETENSORS = False

from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.models.qwen4_exp.moe_nvfp4 import Qwen4Nvfp4MoeWeight
from rtp_llm.models.qwen4_exp.qwen4_exp import Qwen4Exp
from rtp_llm.models.qwen4_exp.qwen4_exp_weight import (
    Qwen4ExpPleNgramWeight,
    Qwen4ExpWeight,
    _PackedExpertWeight,
)
from rtp_llm.ops import HWKernelConfig, KVCacheConfig, ParallelismConfig
from rtp_llm.resident_weights import GLOBAL_SCOPE, RestoredTensor
from rtp_llm.resident_weights.weights import ResidentWeights
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import CkptWeightInfo, W

_REF_DIR = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "qwen4_exp"
    / "test"
    / "reference"
)


def _fake_database(tensor_names, max_file_size):
    return SimpleNamespace(
        is_safetensor=True,
        is_ft_style=False,
        get_pretrain_tensor_names=lambda: list(tensor_names),
        get_max_file_size=lambda: max_file_size,
        has_tensor=lambda name: name in tensor_names,
    )


def _build_qwen4_loader(
    config,
    *,
    tp_size: int,
    ep_size: int,
    dp_size: int,
    free_gib: float,
    max_file_bytes: int,
    stacked_experts: bool,
):
    parallelism = ParallelismConfig()
    parallelism.tp_size = tp_size
    parallelism.ep_size = ep_size
    parallelism.dp_size = dp_size
    parallelism.world_size = tp_size * dp_size
    parallelism.ffn_tp_size = 1 if ep_size > 1 and tp_size == 1 else tp_size
    parallelism.ffn_tp_rank = 0

    weights_info = Qwen4ExpWeight(
        config, parallelism, HWKernelConfig(), KVCacheConfig()
    )
    prefix = "model.language_model."
    meta_keys = [prefix + "layers.0.attn_hyper_connection.hc_norm.weight"]
    if stacked_experts:
        meta_keys.append(prefix + "layers.0.mlp.experts.gate_up_proj")
    weights_info._process_meta({}, meta_keys)
    model_weights_info = weights_info._get_weight_info()

    loader = object.__new__(ModelLoader)
    loader.model_config = config
    loader._load_method = LoadMethod.AUTO
    loader._weights_info = weights_info
    loader._model_weights_info = model_weights_info
    loader._misc_weights_info = []
    loader._global_weight_aliases = {}
    loader._load_config = SimpleNamespace(
        database=_fake_database(meta_keys, max_file_bytes),
        force_cpu_load_weights=False,
        num_layers=config.num_layers,
        layer_range=range(config.num_layers),
        tp_size=tp_size,
        tp_rank=0,
        dp_size=dp_size,
        dp_rank=0,
        ep_size=ep_size,
        ep_rank=0,
        ffn_tp_size=parallelism.ffn_tp_size,
        ffn_tp_rank=0,
        exported_device=SimpleNamespace(
            get_mem_info=lambda: SimpleNamespace(free=free_gib * (1024.0**3))
        ),
    )
    return loader


class Qwen4FastsafetensorsSelectionTest(unittest.TestCase):
    def test_qwen38_48l_bf16_selects_fastsafetensors_under_auto(self):
        cfg = Qwen4Exp.create_config(str(_REF_DIR))
        cfg.mm_model_config.is_multimodal = False
        cfg.init_precision_config(None, "BF16")
        Qwen4Exp._post_build_model_config(cfg)

        loader = _build_qwen4_loader(
            cfg,
            tp_size=8,
            ep_size=8,
            dp_size=1,
            free_gib=140.0,
            max_file_bytes=5 * (1024**3),
            stacked_experts=True,
        )
        self.assertTrue(loader._supports_fastsafetensors_iteration())
        self.assertTrue(loader._is_memory_enough_for_fastsafetensor())

        excluded = loader._build_fastsafetensors_excluded_keys(
            loader._model_weights_info, loader._misc_weights_info
        )
        # 128 BF16 PLE shards per PLE layer are excluded from GPU fastsafetensors I/O.
        self.assertEqual(len(excluded), 128 * len(cfg._qwen4_ple_layer_ids))

        sentinel = object()
        with (
            mock.patch(
                "rtp_llm.model_loader.loader.has_module", return_value=True
            ),
            mock.patch.object(
                loader, "_load_from_fastsafetensor", return_value=sentinel
            ) as fast_mock,
            mock.patch.object(loader, "_load_from_scratch") as scratch_mock,
        ):
            result = loader._load_weight("cuda:0")

        self.assertIs(result, sentinel)
        fast_mock.assert_called_once_with("cuda:0")
        scratch_mock.assert_not_called()

    def test_qwen4_m11_mxfp4_selects_fastsafetensors_under_auto(self):
        raw = json.loads((_REF_DIR / "config.json").read_text())
        raw["quantization_config"] = {
            "quant_method": "mxfp4",
            "ple_quant_scheme": "fp8_pertensor",
        }
        scenarios = [
            # 16L proxy on 8xB300 (140 GiB HBM)
            ("m11_16l_8xb300", 16, 1, 8, 8, 140.0),
            # 60L full model on 32xGB200 (190 GiB HBM)
            ("m11_60l_32xgb200", 60, 1, 32, 32, 190.0),
        ]
        for label, num_layers, tp, ep, dp, free_gib in scenarios:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmpdir:
                cfg_json = json.loads(json.dumps(raw))
                tc = cfg_json["text_config"]
                tc["num_hidden_layers"] = num_layers
                tc["layer_types"] = (tc["layer_types"] * 4)[:num_layers]
                tc["ple_layer_ids"] = [
                    x for x in tc["ple_layer_ids"] if x <= num_layers
                ] or [1]
                (Path(tmpdir) / "config.json").write_text(json.dumps(cfg_json))

                cfg = Qwen4Exp.create_config(tmpdir)
                cfg.mm_model_config.is_multimodal = False
                cfg._qwen4_ple_table_path = "/proc/self/fd/99"
                cfg.init_precision_config(None, "BF16")
                Qwen4Exp._post_build_model_config(cfg)

                loader = _build_qwen4_loader(
                    cfg,
                    tp_size=tp,
                    ep_size=ep,
                    dp_size=dp,
                    free_gib=free_gib,
                    max_file_bytes=5 * (1024**3),
                    stacked_experts=False,
                )
                self.assertTrue(loader._supports_fastsafetensors_iteration())
                self.assertTrue(loader._is_memory_enough_for_fastsafetensor())

                # Verify _PackedExpertWeight and Qwen4ExpPleNgramWeight are present.
                components = [
                    comp
                    for layer in loader._model_weights_info.layer_weights
                    for w in layer
                    for comp in w.get_components()
                ]
                self.assertTrue(
                    any(isinstance(c, _PackedExpertWeight) for c in components)
                )
                self.assertTrue(
                    any(isinstance(c, Qwen4ExpPleNgramWeight) for c in components)
                )

                excluded = loader._build_fastsafetensors_excluded_keys(
                    loader._model_weights_info, loader._misc_weights_info
                )
                # 128 FP8 PLE shards + 1 global weight_scale per PLE layer.
                self.assertEqual(len(excluded), 129 * len(cfg._qwen4_ple_layer_ids))

                sentinel = object()
                with (
                    mock.patch(
                        "rtp_llm.model_loader.loader.has_module", return_value=True
                    ),
                    mock.patch.object(
                        loader, "_load_from_fastsafetensor", return_value=sentinel
                    ) as fast_mock,
                    mock.patch.object(loader, "_load_from_scratch") as scratch_mock,
                ):
                    result = loader._load_weight("cuda:0")

                self.assertIs(result, sentinel)
                fast_mock.assert_called_once_with("cuda:0")
                scratch_mock.assert_not_called()

    def test_fp8_storage_and_nvfp4_descriptors_remain_opted_out(self):
        plain = AtomicWeight(W.embedding, [CkptWeightInfo("embed.weight")])
        fp8_storage = Fp8StorageWeight(plain)
        nvfp4_moe = Qwen4Nvfp4MoeWeight(
            MoeAtomicWeight(
                W.moe_w2,
                [CkptWeightInfo("layers.{i}.experts.{expert_id}.w.weight")],
                config=MoeConfig(expert_num=1),
            ),
            ModelOptFp4Config(bits=4, group_size=16, is_quanted=True),
        )
        for descriptor in (fp8_storage, nvfp4_moe):
            loader = object.__new__(ModelLoader)
            loader._load_method = LoadMethod.AUTO
            loader._model_weights_info = ModelWeightInfo(
                weights=[], layer_weights=[[descriptor]]
            )
            loader._misc_weights_info = []
            self.assertFalse(loader._supports_fastsafetensors_iteration())


@unittest.skipUnless(HAS_FASTSAFETENSORS, "fastsafetensors not installed")
class PackedExpertFastSafetensorsTest(unittest.TestCase):
    def test_packed_expert_fastsafetensors_matches_scratch_and_keeps_only_local_experts(
        self,
    ):
        num_experts = 4
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = "model.language_model.layers.0.mlp.experts."
            weight_map = {}
            # Split each rank's local experts across two safetensors files
            # (file 0: experts 0, 2; file 1: experts 1, 3) so collector tensors
            # must survive batch.fb.close() across batches.
            for file_idx, expert_ids in ((0, (0, 2)), (1, (1, 3))):
                tensors = {}
                filename = f"experts-{file_idx}.safetensors"
                for eid in expert_ids:
                    base = eid * 31
                    tensors[f"{prefix}{eid}.gate_proj.weight"] = (
                        torch.arange(base, base + 12, dtype=torch.int64) % 256
                    ).to(torch.uint8).reshape(3, 4)
                    tensors[f"{prefix}{eid}.up_proj.weight"] = (
                        torch.arange(base + 12, base + 24, dtype=torch.int64) % 256
                    ).to(torch.uint8).reshape(3, 4)
                    tensors[f"{prefix}{eid}.gate_proj.weight_scale"] = (
                        torch.arange(base + 50, base + 56, dtype=torch.int64) % 256
                    ).to(torch.uint8).reshape(3, 2)
                    tensors[f"{prefix}{eid}.up_proj.weight_scale"] = (
                        torch.arange(base + 60, base + 66, dtype=torch.int64) % 256
                    ).to(torch.uint8).reshape(3, 2)
                    tensors[f"{prefix}{eid}.down_proj.weight"] = (
                        torch.arange(base + 70, base + 82, dtype=torch.int64) % 256
                    ).to(torch.uint8).reshape(4, 3)
                    tensors[f"{prefix}{eid}.down_proj.weight_scale"] = (
                        torch.arange(base + 90, base + 98, dtype=torch.int64) % 256
                    ).to(torch.uint8).reshape(4, 2)
                    for key in tensors:
                        weight_map[key] = filename
                save_file(tensors, root / filename)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )

            for ep_rank in (0, 1):
                with self.subTest(ep_rank=ep_rank):
                    phy2log = LoadConfig.create_redundant_expert(
                        layer_num=1,
                        expert_num=num_experts,
                        ep_size=2,
                        num_nodes=1,
                        phy_exp_num=num_experts,
                    )

                    def build_loader():
                        db = CkptDatabase(str(root))
                        weight_info = object.__new__(Qwen4ExpWeight)
                        weight_info.prefix = "model.language_model."
                        weight_info.model_config = SimpleNamespace(
                            _qwen4_mxfp4_source=True
                        )
                        weight_info._quant_config = None
                        experts = weight_info._create_moe_expert_weights(
                            MoeConfig(expert_num=num_experts)
                        )
                        moe = MoeWeight(
                            sub_weights=experts, config=MoeConfig(expert_num=num_experts)
                        )
                        load_config = LoadConfig(
                            database=db,
                            num_layers=1,
                            layer_range=range(1),
                            hidden_size=4,
                            head_num=1,
                            head_num_kv=1,
                            size_per_head=4,
                            use_stack_weight=False,
                            inter_size=3,
                            inter_padding_size=3,
                            moe_inter_padding_size=3,
                            moe_layer_index=[0],
                            moe_n_group=1,
                            expert_num=num_experts,
                            enable_eplb=False,
                            phy_exp_num=num_experts,
                            tp_size=1,
                            tp_rank=0,
                            ep_size=2,
                            ep_rank=ep_rank,
                            dp_size=2,
                            dp_rank=ep_rank,
                            ffn_tp_rank=0,
                            ffn_tp_size=1,
                            lm_head_tp_size=1,
                            lm_head_tp_rank=0,
                            moe_pure_tp_mode=False,
                            align_size=0,
                            moe_align_size=0,
                            num_nodes=1,
                            merge_lora=False,
                            vit_separation=0,
                            compute_dtype=torch.bfloat16,
                            quant_algo=None,
                            bit=16,
                            is_ft_style_weight=False,
                            phy2log=phy2log,
                            exported_device=SimpleNamespace(
                                maybe_rewrite_weight_by_key=lambda k, v, **kw: v,
                                shuffle_moe_weight=lambda w, dt, name: w,
                            ),
                        )
                        loader = object.__new__(ModelLoader)
                        loader._weights_info = weight_info
                        loader._model_weights_info = ModelWeightInfo(
                            weights=[], layer_weights=[[moe]]
                        )
                        loader._misc_weights_info = []
                        loader._global_weight_aliases = {}
                        loader._is_attn_model = False
                        loader._load_config = load_config
                        return loader

                    fast_loader = build_loader()
                    scratch_loader = build_loader()

                    # Verify only rank-local expert keys enter tensor_to_local_weight_map.
                    tensor_map, _ = fast_loader._generate_weight_info()
                    expected_local = {ep_rank * 2, ep_rank * 2 + 1}
                    remote = set(range(num_experts)) - expected_local
                    for eid in expected_local:
                        self.assertIn(f"{prefix}{eid}.gate_proj.weight", tensor_map)
                    for eid in remote:
                        self.assertNotIn(f"{prefix}{eid}.gate_proj.weight", tensor_map)

                    with (
                        mock.patch.dict(os.environ, {"FASTSAFETENSORS_NOGDS": "1"}),
                        mock.patch.object(
                            scratch_loader,
                            "_choose_weight_convert_device",
                            return_value="cpu",
                        ),
                    ):
                        fast_weights = fast_loader._load_from_fastsafetensor("cpu")
                        scratch_weights = scratch_loader._load_from_scratch("cpu")

                    expected_dtypes = {
                        W.moe_w1: torch.int8,
                        W.moe_w2: torch.int8,
                        W.moe_s1: torch.float8_e8m0fnu,
                        W.moe_s2: torch.float8_e8m0fnu,
                    }
                    self.assertEqual(
                        set(fast_weights.weights[0]), set(expected_dtypes)
                    )
                    self.assertEqual(
                        set(scratch_weights.weights[0]), set(expected_dtypes)
                    )
                    for name, expected_dtype in expected_dtypes.items():
                        t_fast = fast_weights.weights[0][name]
                        t_scratch = scratch_weights.weights[0][name]
                        self.assertEqual(t_fast.dtype, expected_dtype)
                        self.assertEqual(t_scratch.dtype, expected_dtype)
                        self.assertEqual(t_fast.shape[0], 2)
                        self.assertEqual(t_fast.shape, t_scratch.shape)
                        self.assertTrue(
                            torch.equal(
                                t_fast.view(torch.uint8), t_scratch.view(torch.uint8)
                            ),
                            f"Byte mismatch for {name} on ep_rank={ep_rank}",
                        )


@unittest.skipUnless(HAS_FASTSAFETENSORS, "fastsafetensors not installed")
class PerExpertParallelLoaderExclusionTest(unittest.TestCase):
    def test_excluded_keys_skip_get_tensor_and_trigger_auto_mem_delete(self):
        loader = object.__new__(PerExpertParallelLoader)
        loader.stacked_key_config = {}
        loader.excluded_keys = frozenset({"ple.shard_0", "ple.shard_1"})
        loader.queue_size = 0
        loader.consumer_processed = None
        loader.print_log = False
        loader.log_prefix = "PG0"
        loader.batch_queue = queue.Queue()

        factory = SimpleNamespace(
            metadata=SimpleNamespace(
                tensors={"dense.weight": object(), "ple.shard_0": object(), "ple.shard_1": object()}
            ),
            free_dev_ptrs=mock.Mock(),
        )
        fb = mock.Mock()
        fb.auto_mem_delete = True
        fb.pg = SimpleNamespace(size=lambda: 2)
        fb.rank_loaders = {0: [factory]}
        fb.instantiated = {0: {0: {}}}
        fb._get_rank_lidx.return_value = (0, 0)

        def fake_get_tensor(key):
            fb.instantiated[0][0][key] = True
            return torch.ones(2)

        fb.get_tensor.side_effect = fake_get_tensor
        batch = SimpleNamespace(
            batch_id=0,
            fb=fb,
            keys=["ple.shard_0", "dense.weight", "ple.shard_1"],
            add_filenames_time=0.0,
            copy_files_time=0.0,
        )
        loader.batch_queue.put(batch)

        yielded = list(loader._consume_single_batch())

        self.assertEqual([k for k, _ in yielded], ["dense.weight"])
        fb.get_tensor.assert_called_once_with("dense.weight")
        factory.free_dev_ptrs.assert_called_once()
        fb.close.assert_called_once()

    def test_multirank_clones_shard_view_but_skips_exact_sized_tensor(self):
        loader = object.__new__(PerExpertParallelLoader)
        loader.stacked_key_config = {}
        loader.excluded_keys = frozenset()
        loader.queue_size = 0
        loader.consumer_processed = None
        loader.print_log = False
        loader.log_prefix = "PG0"
        loader.batch_queue = queue.Queue()

        backing = torch.arange(1024, dtype=torch.bfloat16)
        shard_view = backing[16:48].view(4, 8)
        exact_recv = torch.ones((4, 8), dtype=torch.bfloat16)
        self.assertGreater(
            shard_view.untyped_storage().nbytes(),
            shard_view.numel() * shard_view.element_size(),
        )
        self.assertEqual(
            exact_recv.untyped_storage().nbytes(),
            exact_recv.numel() * exact_recv.element_size(),
        )

        fb = mock.Mock()
        fb.pg = SimpleNamespace(size=lambda: 16)
        tensors_by_key = {
            "shard_view.weight": shard_view,
            "broadcast_recv.weight": exact_recv,
        }
        fb.get_tensor.side_effect = lambda key: tensors_by_key[key]

        batch = SimpleNamespace(
            batch_id=0,
            fb=fb,
            keys=["shard_view.weight", "broadcast_recv.weight"],
            add_filenames_time=0.0,
            copy_files_time=0.0,
        )
        loader.batch_queue.put(batch)

        yielded = dict(loader._consume_single_batch())

        self.assertIsNot(yielded["shard_view.weight"], shard_view)
        self.assertEqual(
            yielded["shard_view.weight"].untyped_storage().nbytes(),
            shard_view.numel() * shard_view.element_size(),
        )
        self.assertTrue(torch.equal(yielded["shard_view.weight"], shard_view))

        self.assertIs(yielded["broadcast_recv.weight"], exact_recv)
        fb.close.assert_called_once()

    def test_database_iterator_skips_all_excluded_files_and_disables_numa(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            save_file(
                {"ple.shard_0": torch.zeros(2, dtype=torch.bfloat16)},
                root / "ple-only.safetensors",
            )
            db = CkptDatabase(str(root))
            with mock.patch("fastsafetensors.ParallelLoader") as pl_cls:
                items = list(
                    db.fastsafetensors_weights_iterator(
                        "cpu", False, excluded_keys={"ple.shard_0"}
                    )
                )
            self.assertEqual(items, [])
            pl_cls.assert_not_called()

            save_file(
                {"dense.weight": torch.ones(2, dtype=torch.bfloat16)},
                root / "dense.safetensors",
            )
            db2 = CkptDatabase(str(root))
            fake_loader = mock.Mock()
            fake_loader.iterate_weights.return_value = iter(
                [("dense.weight", torch.ones(2, dtype=torch.bfloat16))]
            )
            with mock.patch(
                "rtp_llm.model_loader.per_expert_parallel_loader.PerExpertParallelLoader",
                return_value=fake_loader,
            ) as pe_cls:
                items = list(
                    db2.fastsafetensors_weights_iterator(
                        "cpu", False, excluded_keys={"ple.shard_0"}
                    )
                )
            self.assertEqual([k for k, _ in items], ["dense.weight"])
            _, kwargs = pe_cls.call_args
            self.assertEqual(kwargs["set_numa"], False)
            self.assertEqual(
                [Path(p).name for p in kwargs["hf_weights_files"]],
                ["dense.safetensors"],
            )
            self.assertEqual(kwargs["excluded_keys"], frozenset({"ple.shard_0"}))


class ResidentWeightsAndRlCompatibilityTest(unittest.TestCase):
    @unittest.skipUnless(HAS_FASTSAFETENSORS, "fastsafetensors not installed")
    def test_resident_weights_cold_load_and_warm_attach_preserve_ple_and_packed_experts(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = "model.language_model."
            save_file(
                {
                    f"{prefix}layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.full(
                        (2, 2), 7.0, dtype=torch.bfloat16
                    ),
                    f"{prefix}layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight": torch.full(
                        (2, 2), 9.0, dtype=torch.bfloat16
                    ),
                },
                root / "ple.safetensors",
            )
            save_file(
                {
                    f"{prefix}layers.0.mlp.experts.0.down_proj.weight": torch.tensor(
                        [[0x12, 0x34]], dtype=torch.uint8
                    ),
                    f"{prefix}layers.0.mlp.experts.0.down_proj.weight_scale": torch.tensor(
                        [[0x7F, 0x80]], dtype=torch.uint8
                    ),
                    f"{prefix}embed_tokens.weight": torch.ones(
                        (2, 2), dtype=torch.bfloat16
                    ),
                },
                root / "weights.safetensors",
            )
            db = CkptDatabase(str(root))
            embed = AtomicWeight(
                W.embedding, [CkptWeightInfo(f"{prefix}embed_tokens.weight")]
            )
            ple = Qwen4ExpPleNgramWeight(
                W.qwen4_ple_ngram_shards,
                [
                    CkptWeightInfo(
                        f"{prefix}layers.{{i}}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                    )
                    for s in range(2)
                ],
            )
            w2 = _PackedExpertWeight(
                W.moe_w2,
                [
                    CkptWeightInfo(
                        f"{prefix}layers.{{i}}.mlp.experts.{{expert_id}}.down_proj.weight"
                    )
                ],
                config=MoeConfig(expert_num=1),
                data_type=torch.uint8,
            )
            s2 = _PackedExpertWeight(
                W.moe_s2,
                [
                    CkptWeightInfo(
                        f"{prefix}layers.{{i}}.mlp.experts.{{expert_id}}.down_proj.weight_scale"
                    )
                ],
                config=MoeConfig(expert_num=1),
                data_type=torch.uint8,
            )
            weight_info = object.__new__(Qwen4ExpWeight)
            weight_info.model_config = SimpleNamespace(
                _qwen4_mxfp4_source=True,
                vocab_size=2,
            )
            weight_info._quant_config = None
            weight_info.moe_style_ = 0
            weight_info.enable_eplb_ = False
            weight_info.create_dynamic_weights = lambda: []

            loader = object.__new__(ModelLoader)
            loader._task_type = None
            loader._load_method = LoadMethod.FASTSAFETENSORS
            loader._weights_info = weight_info
            loader._model_weights_info = ModelWeightInfo(
                weights=[embed], layer_weights=[[ple, w2, s2]]
            )
            loader._misc_weights_info = []
            loader._global_weight_aliases = {}
            loader._is_attn_model = False
            loader._load_config = LoadConfig(
                database=db,
                num_layers=1,
                layer_range=range(1),
                hidden_size=2,
                head_num=1,
                head_num_kv=1,
                size_per_head=2,
                use_stack_weight=False,
                inter_size=2,
                inter_padding_size=2,
                moe_inter_padding_size=2,
                moe_layer_index=[0],
                moe_n_group=1,
                expert_num=1,
                enable_eplb=False,
                phy_exp_num=1,
                tp_size=1,
                tp_rank=0,
                ep_size=1,
                ep_rank=0,
                dp_size=1,
                dp_rank=0,
                ffn_tp_rank=0,
                ffn_tp_size=1,
                lm_head_tp_size=1,
                lm_head_tp_rank=0,
                moe_pure_tp_mode=False,
                align_size=0,
                moe_align_size=0,
                num_nodes=1,
                merge_lora=False,
                vit_separation=0,
                compute_dtype=torch.bfloat16,
                quant_algo=None,
                bit=16,
                is_ft_style_weight=False,
                phy2log=[[0]],
                exported_device=SimpleNamespace(
                    maybe_rewrite_weight_by_key=lambda k, v, **kw: v,
                    shuffle_moe_weight=lambda w, dt, name: w,
                ),
            )

            # Cold-start ResidentWeights path invokes fastsafetensors load_weights -> move_to_vmm.
            manager = object.__new__(ResidentWeights)
            manager.verify = False
            manager.attach = mock.Mock(return_value=None)
            manager.move_to_vmm = mock.Mock()
            with mock.patch.dict(os.environ, {"FASTSAFETENSORS_NOGDS": "1"}):
                cold_weights = manager.attach_or_load_weights(loader, "cpu", {})

            manager.move_to_vmm.assert_called_once()
            self.assertIs(manager.move_to_vmm.call_args.args[0], cold_weights)
            self.assertEqual(cold_weights.weights[0][W.moe_w2].dtype, torch.int8)
            self.assertEqual(
                cold_weights.weights[0][W.moe_s2].dtype, torch.float8_e8m0fnu
            )
            self.assertEqual(
                cold_weights.weights[0][f"{W.qwen4_ple_ngram_shards}.0"].device.type,
                "cpu",
            )

            # RL static/mutable accounting stays intact with bypassed PLE + packed experts.
            self.assertEqual(
                loader.get_rl_hf_source_names(), (f"{prefix}embed_tokens.weight",)
            )
            frozen_tables, frozen_meta = loader.get_rl_static_target_keys(cold_weights)
            self.assertEqual(
                frozen_tables,
                {
                    (0, f"{W.qwen4_ple_ngram_shards}.0"),
                    (0, f"{W.qwen4_ple_ngram_shards}.1"),
                    (0, W.moe_w2),
                    (0, W.moe_s2),
                },
            )
            self.assertEqual(frozen_meta, set())

            # Warm-attach ResidentWeights path bypasses checkpoint loading via assemble_weights.
            restored = [
                RestoredTensor(
                    GLOBAL_SCOPE, W.embedding, cold_weights.global_weights[W.embedding]
                ),
                RestoredTensor(
                    0,
                    f"{W.qwen4_ple_ngram_shards}.0",
                    cold_weights.weights[0][f"{W.qwen4_ple_ngram_shards}.0"],
                ),
                RestoredTensor(0, W.moe_w2, cold_weights.weights[0][W.moe_w2]),
                RestoredTensor(0, W.moe_s2, cold_weights.weights[0][W.moe_s2]),
            ]
            warm_manager = object.__new__(ResidentWeights)
            warm_manager.verify = False
            warm_manager.attach = mock.Mock(return_value=restored)
            warm_manager.bind = mock.Mock()
            with mock.patch.object(
                loader, "load_weights", side_effect=AssertionError("must not reload")
            ):
                warm_weights = warm_manager.attach_or_load_weights(loader, "cpu", {})

            warm_manager.bind.assert_called_once_with(warm_weights)
            self.assertTrue(
                torch.equal(
                    warm_weights.weights[0][W.moe_s2].view(torch.uint8),
                    cold_weights.weights[0][W.moe_s2].view(torch.uint8),
                )
            )

    def test_auto_fastsafetensors_agrees_across_world_ranks(self):
        loader = object.__new__(ModelLoader)
        loader._load_method = LoadMethod.AUTO
        loader._load_config = SimpleNamespace(
            database=SimpleNamespace(
                is_safetensor=True,
                get_pretrain_tensor_names=lambda: ["a", "b"],
            )
        )
        loader._supports_fastsafetensors_iteration = lambda: True
        loader._choose_weight_convert_device = lambda device: device
        loader._is_memory_enough_for_fastsafetensor = lambda: True
        loader._load_from_fastsafetensor = mock.Mock(return_value="fast")
        loader._load_from_scratch = mock.Mock(return_value="scratch")

        def _peer_rejects(tensor, op=None, group=None):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            tensor.zero_()

        with (
            mock.patch("rtp_llm.model_loader.loader.has_module", return_value=True),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=8),
            mock.patch("torch.distributed.get_backend", return_value="gloo"),
            mock.patch("torch.distributed.all_reduce", side_effect=_peer_rejects) as all_reduce,
        ):
            result = loader._load_weight("cuda:0")

        self.assertEqual(result, "scratch")
        all_reduce.assert_called_once()
        loader._load_from_scratch.assert_called_once_with("cuda:0")
        loader._load_from_fastsafetensor.assert_not_called()

    def test_fastsafetensors_memory_check_scales_eplb_expert_replicas(self):
        gib = 1024**3
        loader = object.__new__(ModelLoader)
        loader._weights_info = SimpleNamespace(
            model_config=SimpleNamespace(
                _extra_weight_bytes=0,
                _replicated_extra_weight_bytes=0,
                quant_algo=None,
                moe_layer_index=[0],
            ),
            _quant_config=None,
        )
        loader._eval_local_model_weight_size_parts = lambda: (2 * gib, 8 * gib)
        loader._model_weights_info = None
        loader._misc_weights_info = ()
        loader._load_config = SimpleNamespace(
            tp_size=1,
            ffn_tp_size=1,
            ep_size=2,
            expert_num=4,
            phy_exp_num=6,
            exported_device=SimpleNamespace(
                get_mem_info=lambda: SimpleNamespace(free=10 * gib)
            ),
            database=SimpleNamespace(get_max_file_size=lambda: int(0.8 * gib)),
        )
        # 4 logical -> 6 physical across EP=2 => 3 slots/rank = 6 GiB expert + 2 GiB dense = 8 GiB.
        # Headroom = 10 - 8 = 2.0 GiB < 3 * 0.8 = 2.4 GiB => must reject fastsafetensors.
        non_expert_mem, expert_mem = loader._eval_local_model_weight_memory()
        self.assertAlmostEqual(non_expert_mem, 2 * gib)
        self.assertAlmostEqual(expert_mem, 6 * gib)
        self.assertFalse(loader._is_memory_enough_for_fastsafetensor())

        # Without redundant experts (phy_exp_num == expert_num == 4): 4 GiB expert + 2 GiB dense = 6 GiB.
        # Headroom = 10 - 6 = 4.0 GiB > 2.4 GiB => admits fastsafetensors.
        loader._load_config.phy_exp_num = 4
        self.assertTrue(loader._is_memory_enough_for_fastsafetensor())


if __name__ == "__main__":
    unittest.main()
