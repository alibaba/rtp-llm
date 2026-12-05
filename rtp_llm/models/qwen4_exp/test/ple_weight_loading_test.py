import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import save_file

from rtp_llm.model_loader.fp8_weight import Fp8StorageWeight
from rtp_llm.model_loader.load_config import LoadMethod
from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo, ModelWeights
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.models.qwen4_exp.qwen4_exp_weight import (
    Qwen4ExpPleNgramWeight,
    Qwen4ExpWeight,
    _shared_ple_table,
)
from rtp_llm.models_py.modules.qwen4_exp.ple.ple import Qwen4ExpNGramEmbedding
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import CkptWeightInfo, W
from rtp_llm.utils.qwen4_ple import stage_qwen4_ple_for_server

_SHARD_COUNT = 128


class _RecordingTensorSource(TensorSource):
    def __init__(self):
        self.requests = []

    def load_tensor(self, name, data_type=torch.float16):
        self.requests.append(name)
        shard_id = int(name.split("shard_")[1].split(".")[0])
        return [torch.full((2, 1), shard_id, dtype=data_type)]

    def has_tensor(self, name):
        return True

    def get_database(self):
        return None


class _HashMetadataTensorSource(TensorSource):
    _VALUES = {
        "layer_multipliers": torch.tensor([23703573157769, 20109073645365]),
        "ngram_heads_offsets": torch.tensor([0, 5]),
        "ngram_heads_vocab_sizes": torch.tensor([5, 7]),
    }

    def load_tensor(self, name, data_type=torch.float16):
        key = next(key for key in self._VALUES if name.endswith(key))
        return [self._VALUES[key].to(data_type)]

    def has_tensor(self, name):
        return True

    def get_database(self):
        return None


def _load_config(tp_size=8, tp_rank=0):
    return SimpleNamespace(
        tp_size=tp_size,
        tp_rank=tp_rank,
        compute_dtype=torch.float32,
        merge_lora=False,
    )


def _ngram_weight(**kwargs):
    return Qwen4ExpPleNgramWeight(
        W.qwen4_ple_ngram_shards,
        [
            CkptWeightInfo(
                f"model.layers.{{i}}.ple.ngram_embedding.shard_{shard_id}.weight"
            )
            for shard_id in range(_SHARD_COUNT)
        ],
        **kwargs,
    )


class Qwen4ExpPleNgramWeightTest(unittest.TestCase):
    def test_fp8_residency_keeps_table_bytes_and_global_scale(self):
        class Fp8Source(_RecordingTensorSource):
            def load_tensor(self, name, data_type=torch.float16):
                if name == "scale":
                    self.requests.append(name)
                    return [torch.tensor([0.25], dtype=data_type)]
                return super().load_tensor(name, data_type)

        loaded = _ngram_weight(
            preserve_fp8=True, scale_weight=CkptWeightInfo("scale")
        ).load(Fp8Source(), 1, "cuda:0", _load_config(8, 3))
        self.assertEqual(loaded[W.qwen4_ple_ngram_scale].item(), 0.25)
        for index in range(48, 64):
            shard = loaded[f"{W.qwen4_ple_ngram_shards}.{index}"]
            self.assertEqual(shard.dtype, torch.float8_e4m3fn)
            self.assertEqual(shard.element_size(), 1)
            self.assertEqual(shard.device.type, "cpu")

    def test_scratch_fp8_scale_preserves_cpu_residency(self):
        loader = object.__new__(ModelLoader)
        weight = _ngram_weight(preserve_fp8=True, scale_weight=CkptWeightInfo("scale"))
        loader._model_weights_info = SimpleNamespace(
            weights=[], layer_weights=[[weight]]
        )
        loader._misc_weights_info = []
        model_weights = mock.Mock()
        scale = torch.tensor([0.25])
        with (
            mock.patch.object(
                loader, "_create_model_weights", return_value=model_weights
            ),
            mock.patch.object(
                loader, "_choose_weight_convert_device", return_value="cpu"
            ),
            mock.patch.object(
                loader,
                "prepare_weights",
                return_value=iter(
                    [
                        (0, W.qwen4_ple_ngram_scale, scale),
                        (0, "auxiliary", torch.ones(1)),
                    ]
                ),
            ),
        ):
            loader._load_from_scratch("meta")
        scale_call, auxiliary_call = model_weights.set_layer_weight.call_args_list
        self.assertIs(scale_call.args[2], scale)
        self.assertEqual(scale_call.args[2].device.type, "cpu")
        self.assertEqual(auxiliary_call.args[2].device.type, "meta")

    def test_fixed_host_table_keeps_fp8_scale_on_cpu(self):
        class Source(_RecordingTensorSource):
            def load_tensor(self, name, data_type=torch.float16):
                if name == "scale":
                    return [torch.tensor([0.25], dtype=data_type)]
                return super().load_tensor(name, data_type)

        loaded = _ngram_weight(
            preserve_fp8=True,
            scale_weight=CkptWeightInfo("scale"),
        ).load(Source(), 1, "meta", _load_config())
        self.assertEqual(loaded[W.qwen4_ple_ngram_scale].device.type, "cpu")
        self.assertEqual(loaded[f"{W.qwen4_ple_ngram_shards}.0"].device.type, "cpu")

    def test_default_offload_never_transfers_table_to_execution_device(self):
        source = _RecordingTensorSource()
        # CUDA deliberately need not exist: touching the requested execution
        # device would fail, including WeightModule's final flattening step.
        loaded = _ngram_weight().load(source, 1, "cuda:0", _load_config(8, 3))

        self.assertEqual(len(source.requests), 16)
        self.assertTrue(all(t.device.type == "cpu" for t in loaded.values()))
        for shard_id in range(48, 64):
            self.assertEqual(
                loaded[f"{W.qwen4_ple_ngram_shards}.{shard_id}"][0, 0].item(),
                shard_id,
            )

    def test_table_residency_cannot_be_disabled(self):
        with self.assertRaisesRegex(TypeError, "residency is fixed to CPU"):
            _ngram_weight(cpu_offload=False)

    def test_update_preserves_cpu_residency(self):
        shards = {f"{W.qwen4_ple_ngram_shards}.0": torch.ones(2, 1)}

        updated = _ngram_weight().update(shards, "cuda:0", _load_config())

        self.assertEqual(updated[next(iter(updated))].device.type, "cpu")

    def test_scratch_cpu_conversion_preserves_only_offloaded_weights(self):
        loader = object.__new__(ModelLoader)
        loader._model_weights_info = SimpleNamespace(
            weights=[], layer_weights=[[_ngram_weight()]]
        )
        loader._misc_weights_info = []
        table_name = f"{W.qwen4_ple_ngram_shards}.0"
        model_weights = mock.Mock()
        with (
            mock.patch.object(
                loader, "_create_model_weights", return_value=model_weights
            ),
            mock.patch.object(
                loader, "_choose_weight_convert_device", return_value="cpu"
            ),
            mock.patch.object(
                loader,
                "prepare_weights",
                return_value=iter(
                    [(0, table_name, torch.ones(2, 1)), (0, "auxiliary", torch.ones(1))]
                ),
            ),
        ):
            loader._load_from_scratch("meta")

        table_call, auxiliary_call = model_weights.set_layer_weight.call_args_list
        self.assertEqual(table_call.args[2].device.type, "cpu")
        self.assertEqual(auxiliary_call.args[2].device.type, "meta")

    def test_exported_checkpoint_preserves_cpu_table_and_device_auxiliary(self):
        loader = object.__new__(ModelLoader)
        loader._model_weights_info = SimpleNamespace(
            weights=[], layer_weights=[[_ngram_weight()]]
        )
        loader._misc_weights_info = []
        loader._global_weight_aliases = {}
        database = mock.Mock()
        loader._load_config = SimpleNamespace(
            database=database,
            num_layers=1,
            layer_range=range(1),
            tp_rank=0,
            dp_rank=0,
            ep_rank=0,
            compute_dtype=torch.float32,
            exported_device=SimpleNamespace(support_dio_load=True),
        )
        database.get_pretrain_tensor_names.return_value = []
        prefix = ModelWeights.layer_weight_prefix(0, 0, 0)
        table_name = f"{W.qwen4_ple_ngram_shards}.0"
        database.load_tensors_by_prefix.return_value = {
            f"{prefix}0.{table_name}": [torch.ones(2, 1)],
            f"{prefix}0.auxiliary": [torch.ones(1)],
        }

        loaded = loader._load_from_ft_style("meta")

        self.assertEqual(loaded.weights[0][table_name].device.type, "cpu")
        self.assertEqual(loaded.weights[0]["auxiliary"].device.type, "meta")
        self.assertEqual(database.load_tensors_by_prefix.call_args.args[1], "cpu")
        self.assertFalse(database.load_tensors_by_prefix.call_args.kwargs["direct_io"])

    def test_fp8_global_scale_matches_lookup_cast_order(self):
        scalar = torch.tensor([0.00019931793212890625], dtype=torch.bfloat16)

        class Source(_RecordingTensorSource):
            def load_tensor(self, name, data_type=torch.float16):
                if name.endswith("weight_scale"):
                    self.requests.append(name)
                    return [scalar.to(data_type)]
                self.requests.append(name)
                shard = int(name.split("shard_")[1].split(".")[0])
                values = torch.tensor([[1.3], [float(shard)]]).to(torch.float8_e4m3fn)
                return [values.to(data_type)]

        source = Source()
        weight = _ngram_weight(
            scale_weight=CkptWeightInfo(
                "model.layers.{i}.ple.ngram_embedding.weight_scale"
            )
        )
        config = _load_config(8, 3)
        config.compute_dtype = torch.bfloat16
        names = weight.get_tensor_names(1, config)
        self.assertIn("model.layers.1.ple.ngram_embedding.weight_scale", names)
        with mock.patch.object(
            torch, "stack", side_effect=AssertionError("no table stack")
        ):
            loaded = weight.load(source, 1, "cuda:0", config)
        self.assertTrue(all(t.device.type == "cpu" for t in loaded.values()))
        self.assertEqual(len(source.requests), 17)
        for shard in range(48, 64):
            expected = (
                torch.tensor([[1.3], [float(shard)]])
                .to(torch.float8_e4m3fn)
                .to(torch.bfloat16)
                * scalar
            )
            self.assertTrue(
                torch.equal(loaded[f"{W.qwen4_ple_ngram_shards}.{shard}"], expected)
            )

    def test_fp8_invalid_global_scale_rejected_before_shard_io(self):
        for scale in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(scale=scale):
                source = mock.Mock(spec=TensorSource)
                source.load_tensor.return_value = [torch.tensor([scale])]
                weight = _ngram_weight(
                    scale_weight=CkptWeightInfo(
                        "model.layers.{i}.ple.ngram_embedding.weight_scale"
                    )
                )
                with self.assertRaisesRegex(ValueError, "finite positive global scale"):
                    weight.load(source, 1, "cpu", _load_config())
                source.load_tensor.assert_called_once_with(
                    "model.layers.1.ple.ngram_embedding.weight_scale", torch.float32
                )

    def test_tensor_names_are_selected_before_loading(self):
        weight = _ngram_weight()

        names = weight.get_tensor_names(layer_id=1, load_config=_load_config(8, 3))

        self.assertEqual(len(names), 16)
        self.assertEqual(
            names,
            {
                f"model.layers.1.ple.ngram_embedding.shard_{i}.weight"
                for i in range(48, 64)
            },
        )

    def test_load_keeps_local_shards_separate_and_never_stacks(self):
        weight = _ngram_weight()
        source = _RecordingTensorSource()

        with mock.patch.object(
            torch, "stack", side_effect=AssertionError("must not stack PLE table")
        ):
            loaded = weight.load(source, 1, "cpu", _load_config(8, 3))

        self.assertEqual(
            source.requests,
            [
                f"model.layers.1.ple.ngram_embedding.shard_{i}.weight"
                for i in range(48, 64)
            ],
        )
        self.assertEqual(
            set(loaded),
            {f"{W.qwen4_ple_ngram_shards}.{i}" for i in range(48, 64)},
        )
        for shard_id in range(48, 64):
            self.assertEqual(
                loaded[f"{W.qwen4_ple_ngram_shards}.{shard_id}"][0, 0].item(),
                shard_id,
            )

    def test_tp_one_cpu_loads_all_shards_without_gpu_staging_or_collective(self):
        source = _RecordingTensorSource()
        with mock.patch.object(torch, "stack", side_effect=AssertionError("no stack")):
            loaded = _ngram_weight().load(source, 1, "cuda:0", _load_config(1, 0))
        self.assertEqual(len(source.requests), 128)
        self.assertEqual(len(loaded), 128)
        self.assertTrue(all(t.device.type == "cpu" for t in loaded.values()))
        embedding = Qwen4ExpNGramEmbedding(
            [loaded[f"{W.qwen4_ple_ngram_shards}.{i}"] for i in range(128)],
            torch.tensor([256]),
            torch.tensor([0]),
            torch.tensor([1, 3]),
            ngram_size=2,
            eos_token_id=0,
            total_shards=128,
            distributed_reduce=False,
        )
        ids = torch.tensor([[0, 127, 128, 255]])
        self.assertTrue(
            torch.equal(embedding.gather(ids), torch.tensor([[0.0, 63.0, 64.0, 127.0]]))
        )

    def test_tp_one_gpu_table_rejected_before_io(self):
        source = _RecordingTensorSource()
        with self.assertRaisesRegex(TypeError, "residency is fixed to CPU"):
            _ngram_weight(cpu_offload=False).load(source, 1, "cpu", _load_config(1, 0))
        self.assertEqual(source.requests, [])

    def test_shard_count_must_be_divisible_by_tp_size(self):
        with self.assertRaisesRegex(ValueError, "not divisible by tp_size=3"):
            _ngram_weight().get_tensor_names(1, _load_config(3, 0))

    def test_ple_ngram_descriptor_uses_fastsafetensors_bypass_with_full_exclusion(self):
        weight = _ngram_weight(
            scale_weight=CkptWeightInfo(
                "model.layers.{i}.ple.ngram_embedding.weight_scale"
            )
        )
        loader = object.__new__(ModelLoader)
        loader._model_weights_info = ModelWeightInfo(
            weights=[], layer_weights=[[weight]]
        )
        loader._misc_weights_info = []

        self.assertTrue(weight.bypass_fastsafetensors_iteration)
        self.assertTrue(loader._supports_fastsafetensors_iteration())
        excluded = loader._build_fastsafetensors_excluded_keys(
            loader._model_weights_info, loader._misc_weights_info
        )
        expected = {
            f"model.layers.0.ple.ngram_embedding.shard_{i}.weight"
            for i in range(_SHARD_COUNT)
        }
        expected.add("model.layers.0.ple.ngram_embedding.weight_scale")
        self.assertEqual(excluded, expected)

    def test_plain_descriptors_remain_fast_iteration_compatible(self):
        loader = object.__new__(ModelLoader)
        loader._model_weights_info = SimpleNamespace(
            weights=[AtomicWeight("plain", [CkptWeightInfo("plain.weight")])],
            layer_weights=[],
        )
        loader._misc_weights_info = []

        self.assertTrue(loader._supports_fastsafetensors_iteration())

    def test_unsupported_descriptor_is_still_rejected_for_explicit_fast_iteration(self):
        loader = object.__new__(ModelLoader)
        loader._load_method = LoadMethod.FASTSAFETENSORS
        loader._model_weights_info = SimpleNamespace(
            weights=[],
            layer_weights=[
                [Fp8StorageWeight(AtomicWeight("plain", [CkptWeightInfo("plain.weight")]))]
            ],
        )
        loader._misc_weights_info = []

        self.assertFalse(loader._supports_fastsafetensors_iteration())
        with self.assertRaisesRegex(ValueError, "use load_method=scratch"):
            loader._load_weight("cpu")

    def test_fastsafetensors_skips_ple_files_and_keys_and_matches_scratch_byte_for_byte(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ple_only_tensors = {}
            weight_map = {}
            for shard_id in range(_SHARD_COUNT - 2):
                key = f"model.layers.0.ple.ngram_embedding.shard_{shard_id}.weight"
                ple_only_tensors[key] = torch.full(
                    (2, 4), float(shard_id), dtype=torch.bfloat16
                )
                weight_map[key] = "ple-only.safetensors"
            save_file(ple_only_tensors, root / "ple-only.safetensors")

            mixed_tensors = {
                "model.layers.0.dense.weight": torch.arange(
                    8, dtype=torch.bfloat16
                ).reshape(2, 4),
            }
            weight_map["model.layers.0.dense.weight"] = "mixed.safetensors"
            for shard_id in range(_SHARD_COUNT - 2, _SHARD_COUNT):
                key = f"model.layers.0.ple.ngram_embedding.shard_{shard_id}.weight"
                mixed_tensors[key] = torch.full(
                    (2, 4), float(shard_id), dtype=torch.bfloat16
                )
                weight_map[key] = "mixed.safetensors"
            save_file(mixed_tensors, root / "mixed.safetensors")
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )

            def build_loader(tp_rank: int):
                db = CkptDatabase(str(root), release_safetensor_handles_per_layer=True)
                dense = AtomicWeight(
                    "dense", [CkptWeightInfo("model.layers.{i}.dense.weight")]
                )
                ple = _ngram_weight()
                loader = object.__new__(ModelLoader)
                loader._model_weights_info = ModelWeightInfo(
                    weights=[], layer_weights=[[dense, ple]]
                )
                loader._misc_weights_info = []
                loader._global_weight_aliases = {}
                loader._is_attn_model = False
                loader._weights_info = SimpleNamespace(_quant_config=None)
                loader._load_config = SimpleNamespace(
                    database=db,
                    num_layers=1,
                    layer_range=range(1),
                    tp_size=8,
                    tp_rank=tp_rank,
                    dp_size=1,
                    dp_rank=0,
                    ep_size=1,
                    ep_rank=0,
                    ffn_tp_size=8,
                    ffn_tp_rank=tp_rank,
                    lm_head_tp_size=8,
                    lm_head_tp_rank=tp_rank,
                    hidden_size=4,
                    head_num=1,
                    head_num_kv=1,
                    size_per_head=4,
                    moe_pure_tp_mode=False,
                    bit=16,
                    merge_lora=False,
                    compute_dtype=torch.bfloat16,
                    use_swizzleA=False,
                    exported_device=SimpleNamespace(
                        maybe_rewrite_weight_by_key=lambda key, value, **kw: value
                    ),
                )
                # Keep AtomicWeight._split simple (unsharded dense weight).
                dense._get_split_func = lambda: (lambda t, **kw: t)
                return loader, db

            # Check rank 7 so its local shard range [112..127] spans BOTH
            # ple-only.safetensors (112..125) and mixed.safetensors (126..127).
            fast_loader, fast_db = build_loader(tp_rank=7)
            scratch_loader, _ = build_loader(tp_rank=7)

            excluded = fast_loader._build_fastsafetensors_excluded_keys(
                fast_loader._model_weights_info
            )
            # Pure-PLE file must be excluded from fastsafetensors file list and max_file_size.
            fast_files = [
                Path(f.file_name).name for f in fast_db._fastsafetensors_files(excluded)
            ]
            self.assertEqual(fast_files, ["mixed.safetensors"])
            self.assertEqual(
                fast_db.get_max_file_size(excluded_keys=excluded),
                (root / "mixed.safetensors").stat().st_size,
            )

            yielded_keys = []
            orig_iter = fast_db.fastsafetensors_weights_iterator

            def spy_iter(*args, **kwargs):
                for k, v in orig_iter(*args, **kwargs):
                    yielded_keys.append(k)
                    yield k, v

            with (
                mock.patch.dict(os.environ, {"FASTSAFETENSORS_NOGDS": "1"}),
                mock.patch.object(
                    fast_db, "fastsafetensors_weights_iterator", side_effect=spy_iter
                ),
                mock.patch.object(
                    scratch_loader, "_choose_weight_convert_device", return_value="cpu"
                ),
            ):
                fast_weights = fast_loader._load_from_fastsafetensor("cpu")
                scratch_weights = scratch_loader._load_from_scratch("cpu")

            # PLE shard keys must NEVER be yielded during fastsafetensors iteration.
            self.assertEqual(yielded_keys, ["model.layers.0.dense.weight"])
            self.assertEqual(
                set(fast_weights.weights[0]), set(scratch_weights.weights[0])
            )
            for name, fast_tensor in fast_weights.weights[0].items():
                scratch_tensor = scratch_weights.weights[0][name]
                self.assertEqual(fast_tensor.device.type, "cpu")
                self.assertEqual(fast_tensor.dtype, scratch_tensor.dtype)
                self.assertTrue(
                    torch.equal(fast_tensor, scratch_tensor),
                    f"Mismatch for {name}",
                )

    @unittest.skipUnless(sys.platform == "linux", "requires Linux memfd")
    def test_fastsafetensors_with_shared_ple_table_matches_scratch_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            quant = {
                "quant_method": "mxfp4",
                "ple_quant_scheme": "fp8_pertensor",
            }
            (root / "config.json").write_text(json.dumps({"quantization_config": quant}))
            weight_map = {}
            for part in range(2):
                tensors = {}
                filename = f"ple-{part}.safetensors"
                for shard in range(part * 64, (part + 1) * 64):
                    key = (
                        "model.language_model.layers.0.ple.ple_embedding."
                        f"ngram_embedding.shard_{shard}.weight"
                    )
                    tensors[key] = torch.full((2, 2), shard, dtype=torch.uint8).view(
                        torch.float8_e4m3fn
                    )
                    weight_map[key] = filename
                save_file(tensors, root / filename)
            scale_key = (
                "model.language_model.layers.0.ple.ple_embedding."
                "ngram_embedding.weight_scale"
            )
            dense_key = "model.language_model.layers.0.dense.weight"
            save_file(
                {
                    dense_key: torch.arange(8, dtype=torch.bfloat16).reshape(2, 4),
                    scale_key: torch.tensor([0.5], dtype=torch.float32),
                },
                root / "dense.safetensors",
            )
            weight_map[dense_key] = "dense.safetensors"
            weight_map[scale_key] = "dense.safetensors"
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )

            model_args = SimpleNamespace(model_type="qwen4_exp", ckpt_path=str(root))
            self.addCleanup(_shared_ple_table.cache_clear)

            with (
                mock.patch("rtp_llm.utils.qwen4_ple._check_staging_memory"),
                stage_qwen4_ple_for_server(
                    model_args, shutdown_requested=lambda: False
                ) as table_path,
            ):
                assert table_path is not None

                def build_loader():
                    db = CkptDatabase(str(root))
                    dense = AtomicWeight("dense", [CkptWeightInfo(dense_key)])
                    dense._get_split_func = lambda: (lambda t, **kw: t)
                    ple = Qwen4ExpPleNgramWeight(
                        W.qwen4_ple_ngram_shards,
                        [
                            CkptWeightInfo(
                                "model.language_model.layers.{i}.ple.ple_embedding."
                                f"ngram_embedding.shard_{shard}.weight"
                            )
                            for shard in range(_SHARD_COUNT)
                        ],
                        scale_weight=CkptWeightInfo(
                            "model.language_model.layers.{i}.ple.ple_embedding."
                            "ngram_embedding.weight_scale"
                        ),
                        preserve_fp8=True,
                        shared_ple_checkpoint=str(root),
                        shared_ple_table_path=table_path,
                    )
                    loader = object.__new__(ModelLoader)
                    loader._model_weights_info = ModelWeightInfo(
                        weights=[], layer_weights=[[dense, ple]]
                    )
                    loader._misc_weights_info = []
                    loader._global_weight_aliases = {}
                    loader._is_attn_model = False
                    loader._weights_info = SimpleNamespace(_quant_config=None)
                    loader._load_config = SimpleNamespace(
                        database=db,
                        num_layers=1,
                        layer_range=range(1),
                        tp_size=1,
                        tp_rank=0,
                        dp_size=1,
                        dp_rank=0,
                        ep_size=1,
                        ep_rank=0,
                        ffn_tp_size=1,
                        ffn_tp_rank=0,
                        lm_head_tp_size=1,
                        lm_head_tp_rank=0,
                        hidden_size=4,
                        head_num=1,
                        head_num_kv=1,
                        size_per_head=4,
                        moe_pure_tp_mode=False,
                        bit=16,
                        merge_lora=False,
                        compute_dtype=torch.bfloat16,
                        use_swizzleA=False,
                        exported_device=SimpleNamespace(
                            maybe_rewrite_weight_by_key=lambda key, value, **kw: value
                        ),
                    )
                    return loader, db

                fast_loader, fast_db = build_loader()
                scratch_loader, _ = build_loader()
                excluded = fast_loader._build_fastsafetensors_excluded_keys(
                    fast_loader._model_weights_info
                )
                self.assertEqual(
                    [
                        Path(f.file_name).name
                        for f in fast_db._fastsafetensors_files(excluded)
                    ],
                    ["dense.safetensors"],
                )

                yielded_keys = []
                orig_iter = fast_db.fastsafetensors_weights_iterator

                def spy_iter(*args, **kwargs):
                    for k, v in orig_iter(*args, **kwargs):
                        yielded_keys.append(k)
                        yield k, v

                with (
                    mock.patch.dict(os.environ, {"FASTSAFETENSORS_NOGDS": "1"}),
                    mock.patch.object(
                        fast_db, "fastsafetensors_weights_iterator", side_effect=spy_iter
                    ),
                    mock.patch.object(
                        scratch_loader,
                        "_choose_weight_convert_device",
                        return_value="cpu",
                    ),
                ):
                    fast_weights = fast_loader._load_from_fastsafetensor("cpu")
                    scratch_weights = scratch_loader._load_from_scratch("cpu")

                # Neither PLE shards nor PLE scale are yielded by fastsafetensors.
                self.assertEqual(yielded_keys, [dense_key])
                self.assertEqual(
                    set(fast_weights.weights[0]), set(scratch_weights.weights[0])
                )
                for shard in range(_SHARD_COUNT):
                    key = f"{W.qwen4_ple_ngram_shards}.{shard}"
                    t_fast = fast_weights.weights[0][key]
                    t_scratch = scratch_weights.weights[0][key]
                    self.assertEqual(t_fast.device.type, "cpu")
                    self.assertEqual(t_fast.dtype, torch.float8_e4m3fn)
                    self.assertTrue(
                        getattr(t_fast.untyped_storage(), "_qwen4_ple_shared", False)
                    )
                    self.assertTrue(
                        torch.equal(t_fast.view(torch.uint8), t_scratch.view(torch.uint8))
                    )
                self.assertEqual(
                    fast_weights.weights[0][W.qwen4_ple_ngram_scale].device.type, "cpu"
                )
                self.assertTrue(
                    torch.equal(
                        fast_weights.weights[0][W.qwen4_ple_ngram_scale],
                        scratch_weights.weights[0][W.qwen4_ple_ngram_scale],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        fast_weights.weights[0]["dense"],
                        scratch_weights.weights[0]["dense"],
                    )
                )


class Qwen4ExpPleWeightGateTest(unittest.TestCase):
    def _weight(self, enabled, **kwargs):
        weight = object.__new__(Qwen4ExpWeight)
        weight.prefix = "model."
        weight.model_config = SimpleNamespace(
            enable_qwen4_ple=enabled,
            _qwen4_ple_layer_ids=[1],
            _qwen4_split_ngram_parts=_SHARD_COUNT,
            **kwargs,
        )
        return weight

    def test_disabled_ple_does_not_request_any_ple_weight(self):
        layer_weights = [[]]

        self._weight(False)._append_ple_weights(layer_weights)

        self.assertEqual(layer_weights, [[]])

    def test_enabled_ple_uses_rank_local_ngram_descriptor(self):
        layer_weights = [[]]

        self._weight(True)._append_ple_weights(layer_weights)

        descriptors = layer_weights[0]
        self.assertEqual(len(descriptors), 10)
        self.assertIsInstance(descriptors[-1], Qwen4ExpPleNgramWeight)
        self.assertEqual(len(descriptors[-1].weights), _SHARD_COUNT)
        self.assertEqual(descriptors[-1].resident_device, "cpu")

    def test_hash_metadata_stays_int64_from_loader_to_hashed_ids(self):
        layer_weights = [[]]
        self._weight(True)._append_ple_weights(layer_weights)
        descriptors = {weight.name: weight for weight in layer_weights[0]}
        source = _HashMetadataTensorSource()
        loaded = {}
        for name in (
            W.qwen4_ple_multipliers,
            W.qwen4_ple_ngram_offsets,
            W.qwen4_ple_ngram_vocab_sizes,
        ):
            loaded.update(
                descriptors[name]._load_raw_tensor(
                    source, layer_id=0, device="cpu", load_config=_load_config()
                )
            )
            self.assertEqual(loaded[name].dtype, torch.int64)

        embedding = Qwen4ExpNGramEmbedding(
            [torch.zeros(12, 1)],
            loaded[W.qwen4_ple_ngram_vocab_sizes],
            loaded[W.qwen4_ple_ngram_offsets],
            loaded[W.qwen4_ple_multipliers],
            ngram_size=2,
            eos_token_id=7,
        )
        hashed = embedding.hashed_ids(torch.tensor([[7, 1, 2]]), seq_len=2)
        self.assertEqual(hashed.dtype, torch.int64)
        self.assertEqual(tuple(hashed.shape), (1, 2, 2))


if __name__ == "__main__":
    unittest.main()
