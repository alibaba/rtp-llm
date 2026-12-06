import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rtp_llm.multimodal.native_vit import bundles, precompile


class VisionTower:
    def parameters(self):
        return iter([SimpleNamespace(dtype="torch.bfloat16")])


class ImageEmbedding:
    visual = VisionTower()


class NativeVitBundleTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = self.root / "bundle"
        self.bundle.mkdir()
        self.checkpoint = self.root / "checkpoint"
        self.checkpoint.mkdir()
        self.reference = json.loads(bundles.RELEASE_MODEL_CONFIG.read_text())
        self.target = {"arch": "gfx942"}
        for name in bundles.ARTIFACTS:
            (self.bundle / name).write_bytes(name.encode())
        graph = self.bundle / "vit-dynamic.so"
        (self.bundle / "vit-dynamic.inputs.json").write_text(
            json.dumps(
                {
                    "input_layout": "dynamic_spatial_v1",
                    "graph_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
                }
            )
        )
        with patch.object(precompile, "runtime_target", return_value=self.target):
            precompile.write_manifest(self.bundle, bundles.RELEASE_MODEL_CONFIG, "cuda")

        self.manifest_path = self.bundle / "bundle.json"
        self.record = json.loads(self.manifest_path.read_text())
        self.record["embedding_class"] = f"{__name__}.ImageEmbedding"
        self.record["tower_class"] = f"{__name__}.VisionTower"

    def compatible_config(self):
        config = copy.deepcopy(self.reference)
        config["model_type"] = "different_language_model"
        config["text_config"]["num_hidden_layers"] = 1
        config["quantization_config"] = {"quant_method": "different"}
        config["vision_config"].update(
            enable_3d_vit=False, patch_embed_type="conv3d", tpool_mode="mean"
        )
        return config

    def select(self, config, target=None):
        (self.checkpoint / "config.json").write_text(json.dumps(config))
        self.manifest_path.write_text(json.dumps(self.record))
        fake_torch = SimpleNamespace(
            version=SimpleNamespace(hip="rocm"),
            device=lambda _: SimpleNamespace(type="cuda"),
        )
        with (
            patch.dict(sys.modules, {"torch": fake_torch}),
            patch.object(bundles, "BUNDLE_ROOT", self.root),
            patch.object(
                bundles, "runtime_target", return_value=target or self.target
            ),
        ):
            return bundles.select_bundle(
                SimpleNamespace(ckpt_path=self.checkpoint), ImageEmbedding(), "cuda"
            )

    def test_manifest_matches_the_vision_graph(self):
        self.assertIn("vision_graph_sha256", self.record)
        self.assertEqual(self.select(self.compatible_config()), self.bundle)

    def test_legacy_release_manifest_matches_using_its_verified_reference(self):
        del self.record["vision_graph_sha256"]
        self.record["checkpoint_config_sha256"] = bundles.config_digest(
            bundles.RELEASE_MODEL_CONFIG
        )
        self.assertEqual(self.select(self.compatible_config()), self.bundle)

    def test_unrecognized_legacy_bundle_still_requires_an_exact_match(self):
        config = self.compatible_config()
        del self.record["vision_graph_sha256"]
        self.record["checkpoint_config_sha256"] = bundles._config_digest(config)
        self.assertEqual(self.select(config), self.bundle)
        config["text_config"]["num_hidden_layers"] = 2
        self.assertIsNone(self.select(config))

    def test_incompatible_vision_graph_and_runtime_do_not_match(self):
        for field, value in (
            ("out_hidden_size", 4096),
            ("spatial_merge_size", 1),
            ("enable_3d_vit", True),
        ):
            with self.subTest(field=field):
                config = self.compatible_config()
                config["vision_config"][field] = value
                self.assertIsNone(self.select(config))
        config = self.compatible_config()
        config["text_config"]["rms_norm_eps"] = 1e-5
        self.assertIsNone(self.select(config))
        self.assertIsNone(self.select(self.compatible_config(), {"arch": "gfx950"}))

    def test_artifact_integrity_is_verified_for_compatible_checkpoints(self):
        (self.bundle / "vit-dynamic.so").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Corrupt packaged ViT artifact"):
            self.select(self.compatible_config())


if __name__ == "__main__":
    unittest.main()
