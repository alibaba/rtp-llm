"""Actual layer-local Engram checkpoint loads (no GPU/UVA emulation)."""

import gc
import json
import mmap
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from rtp_llm.models_py.model_loader import NewModelLoader
from rtp_llm.models_py.modules.dsv41 import engram as runtime_engram
from rtp_llm.models_py.modules.dsv41.engram import Engram
from rtp_llm.models_py.new_models.deepseek_v41.engram import OwnedEngram
from rtp_llm.models_py.new_models.deepseek_v41.engram_source import EngramSource


class EngramSourceTest(unittest.TestCase):
    cfg = dict(
        engram_layer_ids=[1, 14],
        engram_num_embeddings=[8, 12],
        engram_max_ngram_size=2,
        engram_n_heads=1,
        engram_head_dim=32,
        engram_compressed_vocab_size=8,
        engram_pad_token_id=0,
        engram_vocab_size=7,
        hidden_size=32,
        hc_mult=2,
        rms_norm_eps=1e-6,
    )

    def fixture(self, directory, *, bad=None):
        index = {}
        for layer_id, rows in ((1, 8), (14, 12)):
            prefix = f"layers.{layer_id}.engram."
            name = f"layer-{layer_id}.safetensors"
            tensors = {
                "embed.weight": (
                    torch.arange(rows * 32).reshape(rows, 32) % 7 + layer_id
                ).to(torch.float8_e4m3fn),
                "embed.scale": torch.full((rows, 1), 126, dtype=torch.uint8).view(
                    torch.float8_e8m0fnu
                ),
                "wkv.weight": ((torch.arange(96 * 32).reshape(96, 32) % 9) - 4).to(
                    torch.float8_e4m3fn
                ),
                "wkv.scale": torch.full((3, 1), 125, dtype=torch.uint8).view(
                    torch.float8_e8m0fnu
                ),
                "q_weight": torch.full((2, 32), 0.5, dtype=torch.bfloat16),
                "k_weight": torch.full((2, 32), 1.5, dtype=torch.bfloat16),
            }
            if bad is not None:
                bad(tensors)
            save_file({prefix + k: v for k, v in tensors.items()}, directory / name)
            index.update({prefix + k: name for k in tensors})
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index})
        )

    def test_ready_is_reported_only_after_local_engram_tables_bind(self):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast

        from rtp_llm.models_py.new_models.deepseek_v41.language import (
            DeepSeekV41ForCausalLM,
        )

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            vocab = {f"t{i}": i for i in range(8)}
            PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="t0"))
            ).save_pretrained(folder)

            def owner():
                model = DeepSeekV41ForCausalLM.__new__(DeepSeekV41ForCausalLM)
                torch.nn.Module.__init__(model)
                model.v4 = torch.nn.Module()
                model.v4.embed = torch.nn.Embedding(8, 32)
                model.v4.layers = torch.nn.ModuleList(
                    torch.nn.Module() for _ in range(15)
                )
                model._v4_args = SimpleNamespace(v41_config=self.cfg)
                model._owned_source_method = "fastsafetensors"
                model._owned_checkpoint_path = folder
                return model

            name = "rtp_llm.models_py.new_models.deepseek_v41.language"
            model = owner()
            with self.assertLogs(name, level="INFO") as logs:
                model._load_owned_extra_weights()
            self.assertTrue(
                any(
                    line.endswith("DeepSeek V4.1 Engram initialized on layers [1, 14]")
                    for line in logs.output
                )
            )
            self.assertEqual(model._engram_layers, ((1, 0), (14, 1)))
            model._prepare_engram(
                SimpleNamespace(engram_token_windows=torch.tensor([[2, 1]]))
            )
            for layer in (model.v4.layers[1], model.v4.layers[14]):
                self.assertIsInstance(layer.engram, OwnedEngram)
                self.assertIsNotNone(layer.engram.embed_tokens)
                self.assertEqual(layer.engram_hashes.shape, (1, 1))
                self.assertTrue(layer.engram_token_mask.item())
            (root / "layer-14.safetensors").unlink()
            with self.assertNoLogs(name, level="INFO"), self.assertRaises(
                FileNotFoundError
            ):
                owner()._load_owned_extra_weights()

    def load(self, folder, layer, method):
        return OwnedEngram.from_checkpoint(
            self.cfg, layer, folder, "cpu", load_method=method
        )

    def test_native_fills_final_shared_mapping_without_an_owned_table(self):
        specs = {
            "embed.weight": ((8, 32), "F8_E4M3", torch.float8_e4m3fn),
            "embed.scale": ((8, 1), "F8_E8M0", torch.float8_e8m0fnu),
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            scratch = EngramSource(root, 1, specs, "scratch")
            native = EngramSource(root, 1, specs, "fastsafetensors")
            expected = b"".join(
                scratch.load(key).view(torch.uint8).numpy().tobytes() for key in specs
            )
            with (root / "final_shared_pages").open("w+b") as file:
                file.truncate(len(expected))
                with mmap.mmap(file.fileno(), len(expected)) as mapping:
                    with patch.object(
                        torch,
                        "empty",
                        side_effect=AssertionError("extra owned staging buffer"),
                    ):
                        native.fill_shared_table(mapping)
                    self.assertEqual(mapping[:], expected)
                    with self.assertRaisesRegex(ValueError, "requires native FST"):
                        scratch.fill_shared_table(mapping)
                with mmap.mmap(file.fileno(), len(expected) - 1) as short:
                    with self.assertRaisesRegex(ValueError, "staging size"):
                        native.fill_shared_table(short)
                with (root / "layer-1.safetensors").open("ab") as shard:
                    shard.write(b"!")
                with mmap.mmap(file.fileno(), len(expected)) as mapping:
                    with self.assertRaisesRegex(RuntimeError, "changed during loading"):
                        native.fill_shared_table(mapping)

    def test_shared_cache_publishes_only_complete_data_and_skips_warm_writer(self):
        # CPU cache protocol test: stop at attachment (before CUDA registration).
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def local(path):
                return root if str(path) in ("/dev/shm", "/tmp") else Path(path)

            def fail(mapping):
                mapping[0] = 17
                raise OSError("incomplete native read")

            def write(mapping):
                mapping[:] = bytes(range(len(mapping)))

            def attach(writer, before=None):
                runtime_engram._PinnedSharedTable(
                    None,
                    None,
                    "tiny-cache",
                    "cuda:0",
                    table_shape=(2, 32),
                    load_into=writer,
                    before_rebuild=before,
                )

            class ReachedAttach(Exception):
                pass

            with patch.object(
                runtime_engram, "_SHARED_TABLE_DIR", root
            ), patch.object(
                runtime_engram, "_map_shared_table", side_effect=ReachedAttach
            ):
                with self.assertRaisesRegex(OSError, "incomplete native read"):
                    attach(fail)
                self.assertFalse(list(root.glob("*.tmp.*")))
                self.assertFalse([p for p in root.iterdir() if "." not in p.name])
                with self.assertRaises(ReachedAttach):
                    attach(write)
                with self.assertRaises(ReachedAttach):
                    attach(lambda mapping: self.fail("warm cache re-read"))
                (data,) = [p for p in root.iterdir() if "." not in p.name]
                self.assertEqual(data.read_bytes(), bytes(range(66)))
                data.unlink()
                calls = []

                def recover(_):
                    with self.assertRaises(ReachedAttach):
                        attach(write, lambda: calls.append(1))

                with ThreadPoolExecutor(2) as workers:
                    list(workers.map(recover, range(2)))
                self.assertEqual(calls, [1])
                self.assertEqual(data.read_bytes(), bytes(range(66)))

    def test_resident_generation_rejects_replaced_shard_with_same_size_and_mtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            specs = {"embed.weight": ((8, 32), "F8_E4M3", torch.float8_e4m3fn)}
            specs["embed.scale"] = ((8, 1), "F8_E8M0", torch.float8_e8m0fnu)
            def source():
                return EngramSource(root, 1, specs, "scratch")
            initial = source()
            record = initial.resident_identity()
            source().validate_resident_identity(record)
            shard = root / "layer-1.safetensors"
            stamp = shard.stat()
            replacement = root / "replacement"
            replacement.write_bytes(shard.read_bytes())
            os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            replacement.replace(shard)
            self.assertEqual(initial.cache_identity(), source().cache_identity())
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                source().validate_resident_identity(record)

    def test_native_owned_values_equal_main_after_close_and_allocator_churn(self):
        import fastsafetensors.cpp as native

        self.assertTrue(native.__file__.endswith(".so"))
        print("Engram FST:", native.__file__)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.fixture(path)
            for layer in (1, 14):
                expected = Engram.from_checkpoint(self.cfg, layer, folder, "cpu")
                scratch = self.load(folder, layer, "scratch")
                native_layer = self.load(folder, layer, "fastsafetensors")
                NewModelLoader._validate_loaded_weights(native_layer)
                self.assertIsNone(native_layer.wkv.v41_runtime_linear)
                self.assertEqual(len(list(native_layer.parameters())), 6)
                self.assertEqual(
                    native_layer.embed.weight.data_ptr(),
                    native_layer.embed_tokens.weight.data_ptr(),
                )
                for (key, value), (key2, reference) in zip(
                    native_layer.named_parameters(), scratch.named_parameters()
                ):
                    self.assertEqual(key, key2)
                    self.assertEqual(value.dtype, reference.dtype)
                    self.assertTrue(
                        torch.equal(
                            value.view(torch.uint8), reference.view(torch.uint8)
                        )
                    )
        gc.collect()
        churn = [torch.full((96, 32), i, dtype=torch.uint8) for i in range(32)]
        self.assertEqual(len(churn), 32)
        hidden = (torch.arange(3 * 2 * 32).reshape(3, 2, 32) % 13).bfloat16()
        ids = torch.tensor([[0], [7], [-1]])
        mask = torch.tensor([True, True, False])
        torch.testing.assert_close(
            native_layer(hidden, ids, mask), expected(hidden, ids, mask), atol=0, rtol=0
        )

    def test_nonlocal_stage_does_not_open_or_read_other_shard(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.fixture(path)
            (path / "layer-14.safetensors").unlink()
            self.load(folder, 1, "fastsafetensors")
            with self.assertRaises(FileNotFoundError):
                self.load(folder, 14, "fastsafetensors")

    def test_missing_scale_or_incorrect_scale_format_not_silently_used(self):
        for modify in (
            lambda t: t.pop("embed.scale"),
            lambda t: t.update({"embed.scale": t["embed.scale"].float()}),
            lambda t: t.update({"wkv.scale": t["wkv.scale"][:2]}),
        ):
            with tempfile.TemporaryDirectory() as folder:
                self.fixture(Path(folder), bad=modify)
                with self.assertRaises((ValueError, KeyError)):
                    self.load(folder, 1, "fastsafetensors")

    def test_raw_embedding_scale_bytes_match_runtime_for_both_readers(self):
        with tempfile.TemporaryDirectory() as folder:
            def raw(t):
                t["embed.scale"] = torch.tensor([0, 1, 3, 100, 125, 128, 160, 240],
                                                dtype=torch.uint8).reshape(8, 1)
            self.fixture(Path(folder), bad=raw)
            reference = Engram.from_checkpoint(self.cfg, 1, folder, torch.device("cpu"))
            ids = torch.arange(8)
            for method in ("scratch", "fastsafetensors"):
                owner = self.load(folder, 1, method)
                torch.testing.assert_close(owner.embed_tokens(ids, "cpu"),
                                           reference.embed_tokens(ids, "cpu"), rtol=0, atol=0)

    def test_mixed_engram_shard_must_not_enter_collective_gpu_staging(self):
        from rtp_llm.models_py.fst_file_plan import plan_fst_files
        from rtp_llm.models_py.module_base import RtpModule
        from rtp_llm.models_py.new_models.deepseek_v41.owner import OwnedV41Mixin
        class Model(OwnedV41Mixin, RtpModule):
            def __init__(self):
                RtpModule.__init__(self)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "mixed.safetensors"
            save_file({"layers.1.engram.embed.weight": torch.ones(2),
                       "layers.1.attn.wkv.weight": torch.ones(1)}, path)
            fixed = NewModelLoader._fixed_host_key_filter(None, Model())
            self.assertEqual(plan_fst_files([path], root, SimpleNamespace(size=lambda: 1),
                                            lambda key: ".engram." not in key, fixed),
                             ([], [path]))

    def test_must_receive_resolved_loader_no_implicit_fallback(self):
        with self.assertRaisesRegex(ValueError, "resolved"):
            self.load("unused", 1, "auto")

    def test_native_read_drops_source_page_cache_when_enabled(self):
        from rtp_llm.utils.ckpt_file_info import ShardPageCache

        specs = {
            "embed.weight": ((8, 32), "F8_E4M3", torch.float8_e4m3fn),
            "embed.scale": ((8, 1), "F8_E8M0", torch.float8_e8m0fnu),
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            native = EngramSource(root, 1, specs, "fastsafetensors")
            calls = []

            def fake_fadvise(fd, offset, length, advice):
                calls.append((fd, offset, length, advice))

            with patch.object(
                ShardPageCache, "enabled", return_value=True
            ), patch.object(
                os, "posix_fadvise", side_effect=fake_fadvise, create=True
            ), patch.object(
                os, "POSIX_FADV_DONTNEED", 4, create=True
            ), patch.object(
                EngramSource, "_PAGE_CACHE_DROP_BYTES", 64
            ), patch.object(
                EngramSource, "_PAGE_CACHE_ALIGN", 1
            ):
                weight = native.load("embed.weight")
                self.assertEqual(tuple(weight.shape), (8, 32))
            self.assertTrue(calls, "expected periodic POSIX_FADV_DONTNEED calls")
            self.assertTrue(all(advice == 4 for _, _, _, advice in calls))

            # An OSError from posix_fadvise must disable eviction without failing reads.
            with patch.object(
                ShardPageCache, "enabled", return_value=True
            ), patch.object(
                os, "posix_fadvise", side_effect=OSError("EINVAL"), create=True
            ), patch.object(
                os, "POSIX_FADV_DONTNEED", 4, create=True
            ), patch.object(
                EngramSource, "_PAGE_CACHE_DROP_BYTES", 64
            ), patch.object(
                EngramSource, "_PAGE_CACHE_ALIGN", 1
            ):
                weight2 = native.load("embed.weight")
                self.assertTrue(
                    torch.equal(weight.view(torch.uint8), weight2.view(torch.uint8))
                )


if __name__ == "__main__":
    unittest.main()
