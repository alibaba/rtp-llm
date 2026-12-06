"""K3 vision loading, preprocessing, patch batching, and embedding order."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import torch
from PIL import Image

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import ProfilingDebugLoggingConfig, VitConfig
from rtp_llm.model_loader.load_config import LoadMethod
from rtp_llm.model_loader.multimodal_mixin_loader import MultimodalMixinLoader
from rtp_llm.models.kimi_k3.kimi_k3 import KimiK3, KimiK3ModelConfig, KimiK3Mtp
from rtp_llm.multimodal.mm_process_engine import MMProcessEngine
from rtp_llm.multimodal.mm_scheduler import MMSchedulerExecutionError
from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import (
    BaseMultiModalDeployWeightInfo,
    BaseMultiModalMixin,
    BaseVitWeights,
)
from rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_image_processor import (
    KimiK3VisionProcessor,
)
from rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_mixin import KimiK3Mixin
from rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_vit import (
    KimiK3ImageEmbedding,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import MMWorkEstimate
from rtp_llm.utils.base_model_datatypes import MMUrlType
from rtp_llm.utils.model_weight import W

_CONFIG_PATH = Path(__file__).parent / "testdata/kimi_k3/preprocessor_config.json"


def _media_config():
    return json.loads(_CONFIG_PATH.read_text())["media_proc_cfg"]


def _tiny_image_embedding(media_config=None):
    return KimiK3ImageEmbedding(
        SimpleNamespace(
            config={
                "vision_config": {
                    "vt_hidden_size": 8,
                    "qkv_hidden_size": 8,
                    "vt_intermediate_size": 16,
                    "vt_num_attention_heads": 1,
                    "vt_num_hidden_layers": 1,
                    "text_hidden_size": 16,
                    "init_pos_emb_height": 2,
                    "init_pos_emb_width": 2,
                },
                "media_proc_cfg": (
                    _media_config() if media_config is None else media_config
                ),
            }
        )
    )


class _ProbeDatabase:
    source = torch.tensor([1e-8], dtype=torch.bfloat16)

    def load_tensor(self, name, data_type=torch.float16):
        if name != "model.weight":
            raise AssertionError(name)
        return [self.source.to(data_type)]


class _ProbeMixinBehavior:
    def _init_multimodal(self):
        self.mm_part = torch.nn.Linear(1, 1, bias=False)
        self.mm_related_params.vit_weights = BaseVitWeights({"probe": self.mm_part})

    def create_mm_mixin_loader(self):
        weight_info = BaseMultiModalDeployWeightInfo(
            self.vit_config, self.mm_related_params.vit_weights
        )
        return MultimodalMixinLoader(weight_info, _ProbeDatabase())


class _LegacyPrecisionProbe(_ProbeMixinBehavior, BaseMultiModalMixin):
    pass


class _K3PrecisionProbe(_ProbeMixinBehavior, KimiK3Mixin):
    pass


class KimiK3MultimodalTest(unittest.TestCase):

    def test_k3_preserves_bf16_checkpoint_without_changing_other_mixins(self) -> None:
        def load(mixin_class):
            mixin = mixin_class(
                torch.bfloat16,
                "cpu",
                SimpleNamespace(vit_weights=None),
                LoadMethod.AUTO,
                VitConfig(),
                "unused",
            )
            return mixin.mm_part.weight.detach().flatten()

        # BF16 represents this value, while the legacy FP16 staging dtype
        # rounds it to zero. Only the K3 loader should preserve it.
        torch.testing.assert_close(load(_K3PrecisionProbe), _ProbeDatabase.source)
        torch.testing.assert_close(
            load(_LegacyPrecisionProbe),
            torch.zeros(1, dtype=torch.bfloat16),
        )

    def test_checkpoint_geometry_and_pixel_values(self) -> None:
        processor = KimiK3VisionProcessor(_media_config())
        image = Image.new("RGB", (28, 28), (128, 64, 32))
        processed = processor.preprocess({"image": image}, return_tensors="pt")

        self.assertEqual(tuple(processed.pixel_values.shape), (4, 3, 14, 14))
        self.assertEqual(processed.grid_thws.tolist(), [[1, 2, 2]])
        self.assertEqual(processor.media_tokens_calculator({"image": image}), 1)
        expected = torch.tensor([2 * value / 255 - 1 for value in (128, 64, 32)])
        torch.testing.assert_close(processed.pixel_values[0, :, 0, 0], expected)
        self.assertEqual(
            processor.make_image_prompt(28, 28),
            "<|media_begin|>image 28x28<|media_content|><|media_pad|><|media_end|>",
        )

    def test_image_prompt_embeds_text_on_both_sides_of_vision(self) -> None:
        embedding = object.__new__(KimiK3ImageEmbedding)
        embedding.image_processor = KimiK3VisionProcessor(_media_config())
        embedding._word_embedding_weight = torch.arange(
            80, dtype=torch.float32
        ).reshape(20, 4)
        prompt = embedding.image_processor.make_image_prompt(28, 28)
        embedding._tokenizer = SimpleNamespace(
            encode=lambda text: [3, 4, 7, 5] if text == prompt else [7]
        )
        features = torch.tensor([[100.0] * 4, [200.0] * 4])

        result = embedding._assemble_image(Image.new("RGB", (28, 28)), features)
        expected = torch.cat(
            [
                embedding._word_embedding_weight[[3, 4]],
                features,
                embedding._word_embedding_weight[[5]],
            ]
        )
        torch.testing.assert_close(result, expected)

    def test_tiny_moonvit_projects_one_merged_patch(self) -> None:
        torch.manual_seed(1)
        embedding = _tiny_image_embedding()
        embedding.vision_tower.eval()
        embedding.mm_projector.eval()
        image = Image.new("RGB", (28, 28))
        features = embedding.image_embedding([image, image])
        serial = embedding.image_embedding([image])[0]
        self.assertEqual(len(features), 2)
        for one_image in features:
            self.assertEqual(tuple(one_image.shape), (1, 16))
            self.assertTrue(torch.isfinite(one_image).all().item())
            torch.testing.assert_close(one_image, serial)


class KimiK3VitWorkEstimateTest(unittest.TestCase):

    def setUp(self):
        self.embedding = _tiny_image_embedding()

    def test_work_matches_padded_patch_geometry(self):
        for size, patches, tokens, workspace in (
            ((28, 28), 4, 1, 11328),
            ((56, 28), 8, 2, 22656),
            ((448, 224), 512, 128, 1449984),
            ((31, 17), 8, 2, 22656),
        ):
            with self.subTest(size=size):
                work = self.embedding.estimate_work(
                    Image.new("RGB", size), MMUrlType.IMAGE
                )
                self.assertEqual(
                    work,
                    MMWorkEstimate(
                        input_patches=patches,
                        output_tokens=tokens,
                        estimated_workspace_bytes=workspace,
                        max_attention_segment=patches,
                        attention_work=patches**2,
                    ),
                )


class KimiK3VitChunkSchedulingTest(unittest.TestCase):

    def _engine(self, *, media_config=None, max_batch_images=2):
        embedding = _tiny_image_embedding(media_config)
        embedding.vision_tower.eval()
        embedding.mm_projector.eval()
        # Substitute only checkpoint I/O; use real preprocessing, MoonViT,
        # projector, prompt assembly, hashing, engine and scheduler.
        embedding._word_embedding_weight = torch.arange(320).reshape(20, 16).float()
        embedding._tokenizer = SimpleNamespace(
            encode=lambda text: [7] if text == "<|media_pad|>" else [3, 4, 7, 5]
        )
        model_config = ModelConfig()
        model_config.mm_related_params.support_batch = True
        vit_config = VitConfig()
        vit_config.use_local_preprocess = True
        vit_config.disable_access_log = True
        vit_config.mm_cache_item_num = 0
        vit_config.mm_cache_gpu_max_bytes = 0
        vit_config.mm_cache_cpu_max_bytes = 0
        vit_config.mm_hash_key_cache_max_bytes = 0
        vit_config.gpu_batch_wait_ms = 0
        vit_config.gpu_max_batch_size = 2
        vit_config.gpu_max_batch_images = max_batch_images
        engine = MMProcessEngine(
            embedding,
            model_config,
            vit_config,
            ProfilingDebugLoggingConfig(),
            device="cpu",
        )
        self.addCleanup(engine.stop)
        return engine

    @staticmethod
    def _run_images(engine, images):
        with tempfile.TemporaryDirectory() as image_dir:
            urls = []
            for index, image in enumerate(images):
                image_path = Path(image_dir) / f"image_{index}.png"
                image.save(image_path)
                urls.append(str(image_path))
            return engine.mm_embedding_cpp(
                urls,
                [MMUrlType.IMAGE] * len(images),
                [torch.empty(0) for _ in images],
                [[-1, -1, -1, -1, -1, -1, -1, [], 5000] for _ in images],
            )

    def test_multi_image_request_chunks_and_preserves_full_feature_order(self):
        engine = self._engine()
        images = [
            Image.new("RGB", (width, 28), (20 * index, 64, 128))
            for index, width in enumerate((28, 56, 84))
        ]
        forward_grids = []
        hook = engine.mm_part.vision_tower.register_forward_pre_hook(
            lambda module, args: forward_grids.append(args[1].tolist())
        )
        try:
            result = self._run_images(engine, images)
        finally:
            hook.remove()
        self.assertEqual(forward_grids, [[[1, 2, 2], [1, 2, 4]], [[1, 2, 6]]])
        self.assertEqual([feature.shape[0] for feature in result.embeddings], [4, 5, 6])
        expected = [engine.mm_part.embedding(image)[0] for image in images]
        for actual, reference in zip(result.embeddings, expected):
            torch.testing.assert_close(actual, reference)

    def test_failed_chunk_does_not_execute_remaining_images(self):
        engine = self._engine()
        images = [Image.new("RGB", (28 * index, 28)) for index in range(1, 6)]
        forward_grids = []

        def fail_second_forward(module, args):
            forward_grids.append(args[1].tolist())
            if len(forward_grids) == 2:
                raise RuntimeError("K3 test forward failed")

        hook = engine.mm_part.vision_tower.register_forward_pre_hook(
            fail_second_forward
        )
        try:
            with self.assertRaisesRegex(
                MMSchedulerExecutionError, "K3 test forward failed"
            ):
                self._run_images(engine, images)
        finally:
            hook.remove()
        self.assertEqual(
            forward_grids,
            [[[1, 2, 2], [1, 2, 4]], [[1, 2, 6], [1, 2, 8]]],
        )
        # A failed request must not poison later requests or retain its continuation.
        result = self._run_images(engine, [images[0]])
        self.assertEqual(len(result.embeddings), 1)


class KimiK3MtpMediaTokenConfigTest(unittest.TestCase):

    def setUp(self):
        backend = patch.dict("os.environ", {"KIMI_K3_KDA_PREFILL_BACKEND": "rtp"})
        backend.start()
        self.addCleanup(backend.stop)

    @staticmethod
    def _checkpoint_config():
        return {
            "model_type": "kimi_k3",
            "text_config": {
                "model_type": "kimi_linear",
                "num_hidden_layers": 4,
                "num_nextn_predict_layers": 1,
                "hidden_size": 64,
                "vocab_size": 128,
                "max_position_embeddings": 128,
                "intermediate_size": 32,
                "num_attention_heads": 8,
                "q_lora_rank": 32,
                "kv_lora_rank": 32,
                "qk_nope_head_dim": 8,
                "qk_rope_head_dim": 8,
                "v_head_dim": 8,
                "num_experts": 16,
                "num_experts_per_token": 2,
                "moe_intermediate_size": 32,
                "routed_expert_hidden_size": 32,
                "num_shared_experts": 1,
                "hidden_act": "situ",
                "activation_situ_beta": 4.0,
                "activation_situ_linear_beta": 25.0,
                "attn_res_block_size": 4,
                "mla_use_nope": True,
                "mla_use_output_gate": True,
                "linear_attn_config": {
                    "num_heads": 8,
                    "head_dim": 8,
                    "gate_lower_bound": -5.0,
                    "kda_layers": [1, 2, 3],
                    "full_attn_layers": [4, 5],
                },
                "quantization_config": {
                    "format": "mxfp4-pack-quantized",
                    "config_groups": {
                        "group_0": {"weights": {"num_bits": 4, "group_size": 32}}
                    },
                },
            },
        }

    def test_media_token_is_retained_without_configuring_vit(self):
        for media_token_id in (0, 17, 127):
            with self.subTest(media_token_id=media_token_id):
                checkpoint = self._checkpoint_config()
                checkpoint["media_placeholder_token_id"] = media_token_id
                # Draft token restoration needs no vision processor config or files.
                checkpoint["vision_config"] = {"vt_hidden_size": 8}
                config = KimiK3Mtp._from_config_json(checkpoint)

                self.assertEqual(
                    config.mm_related_params.special_token_ids["image_token_index"],
                    media_token_id,
                )
                self.assertEqual(
                    config.k3_runtime_config.media_placeholder_token_id, media_token_id
                )
                self.assertFalse(config.mm_model_config.is_multimodal)
                self.assertNotIn("vision_config", config.mm_related_params.config)
                self.assertTrue(config.is_mtp)


class KimiK3MtpMediaTokenPairingTest(unittest.TestCase):

    def setUp(self):
        backend = patch.dict("os.environ", {"KIMI_K3_KDA_PREFILL_BACKEND": "rtp"})
        backend.start()
        self.addCleanup(backend.stop)

    @staticmethod
    def _pair(target_id=None, draft_id=None, *, runtime_id=None):
        target_config = KimiK3ModelConfig()
        draft = KimiK3Mtp._from_config_json(
            KimiK3MtpMediaTokenConfigTest._checkpoint_config()
        )
        for config, media_id in ((target_config, target_id), (draft, draft_id)):
            config.vocab_size = 128
            config.input_vocab_size = 128
            config.hidden_size = 64
            config.data_type = "bf16"
            config.enable_fp32_lm_head = False
            config.mm_model_config.is_multimodal = False
            if media_id is not None:
                config.mm_related_params.special_token_ids["image_token_index"] = (
                    media_id
                )
        draft.k3_runtime_config = replace(
            draft.k3_runtime_config, media_placeholder_token_id=runtime_id
        )
        target = object.__new__(KimiK3)
        target.model_config = target_config
        target.model_config.mm_model_config.is_multimodal = target_id is not None
        return target, draft

    def test_target_fills_missing_runtime_or_special_media_id_without_enabling_vit(
        self,
    ):
        for media_id in (0, 17):
            for special_id, runtime_id in (
                (None, None),
                (media_id, None),
                (None, media_id),
                (media_id, media_id),
            ):
                with self.subTest(
                    media_id=media_id, special_id=special_id, runtime_id=runtime_id
                ):
                    target, draft = self._pair(
                        media_id, special_id, runtime_id=runtime_id
                    )
                    aliases = KimiK3Mtp.speculative_weight_alias_names(target, draft)
                    self.assertEqual(aliases, (W.embedding, W.lm_head))
                    self.assertEqual(
                        draft.mm_related_params.special_token_ids["image_token_index"],
                        media_id,
                    )
                    self.assertEqual(
                        draft.k3_runtime_config.media_placeholder_token_id, media_id
                    )
                    self.assertFalse(draft.mm_model_config.is_multimodal)

    def test_mismatched_runtime_or_special_id_fails_without_partial_inheritance(self):
        for target_id, other_id in ((0, 17), (17, 0)):
            for special_id, runtime_id in (
                (other_id, None),
                (None, other_id),
                (target_id, other_id),
                (other_id, target_id),
            ):
                with self.subTest(
                    target_id=target_id, special_id=special_id, runtime_id=runtime_id
                ):
                    target, draft = self._pair(
                        target_id, special_id, runtime_id=runtime_id
                    )
                    original_ids = dict(draft.mm_related_params.special_token_ids)
                    original_runtime = draft.k3_runtime_config
                    with self.assertRaisesRegex(ValueError, "media"):
                        KimiK3Mtp.speculative_weight_alias_names(target, draft)
                    self.assertEqual(
                        draft.mm_related_params.special_token_ids, original_ids
                    )
                    self.assertIs(draft.k3_runtime_config, original_runtime)


class KimiK3RopeCpuTest(unittest.TestCase):

    def test_k3_vit_warmup_runs_after_weights_load(self) -> None:
        from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import (
            BaseMultiModalMixin,
        )
        from rtp_llm.multimodal.multimodal_mixins.kimi_k3 import kimi_k3_rope_triton
        from rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_mixin import (
            KimiK3Mixin,
        )

        events = []
        mm_part = object()

        def load_weights(mixin):
            mixin.mm_part = mm_part
            events.append("weights_loaded")

        def warmup(part):
            self.assertIs(part, mm_part)
            events.append("warmup")

        with (
            mock.patch.object(BaseMultiModalMixin, "__init__", load_weights),
            mock.patch.object(
                kimi_k3_rope_triton, "warmup_kimi_k3_vit_rope", side_effect=warmup
            ),
        ):
            KimiK3Mixin()
        self.assertEqual(events, ["weights_loaded", "warmup"])

    def test_after_resize_preserves_palette_and_trns_transparency_fill(self) -> None:
        config = _media_config()
        processor = KimiK3VisionProcessor(config)
        # Palette ("P") PNG with transparency index 0 -> should get chessboard fill
        palette_img = Image.new("P", (28, 28), color=0)
        palette_img.putpalette([0, 0, 0] + [255, 0, 0] * 255)
        palette_img.info["transparency"] = 0
        out_p = processor._image_to_np(palette_img, (28, 28))
        # Chessboard uses light/dark gray squares (not uniform black [0, 0, 0])
        self.assertGreater(int(out_p.max()), 100)
        self.assertGreater(float(out_p.std()), 1.0)

        # RGB + tRNS transparency -> should also be filled with chessboard
        rgb_trns = Image.new("RGB", (28, 28), (0, 0, 0))
        rgb_trns.info["transparency"] = (0, 0, 0)
        out_rgb = processor._image_to_np(rgb_trns, (28, 28))
        self.assertGreater(int(out_rgb.max()), 100)
        self.assertGreater(float(out_rgb.std()), 1.0)

    def test_preload_text_embeddings_retains_compact_table_not_full_vocab(self) -> None:
        import os
        import tempfile

        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_size, hidden_size = 2048, 8
            full_weight = torch.arange(
                vocab_size * hidden_size, dtype=torch.bfloat16
            ).reshape(vocab_size, hidden_size)
            save_file(
                {"language_model.model.embed_tokens.weight": full_weight},
                os.path.join(tmpdir, "model.safetensors"),
            )

            def _fake_encode(text, add_special_tokens=False):
                if text == "<|media_pad|>":
                    return [199]
                if "<|media_pad|>" in text:
                    prefix, suffix = text.split("<|media_pad|>", 1)
                    return (
                        [ord(ch) % 190 for ch in prefix[:8]]
                        + [199]
                        + [ord(ch) % 190 for ch in suffix[:8]]
                    )
                return [ord(ch) % 190 for ch in text[:16]]

            fake_tok = SimpleNamespace(encode=_fake_encode)
            embedding = object.__new__(KimiK3ImageEmbedding)
            embedding._ckpt_path = tmpdir
            embedding.vision_config = SimpleNamespace(text_hidden_size=hidden_size)
            embedding.image_processor = KimiK3VisionProcessor(_media_config())
            embedding._tokenizer = None
            embedding._word_embedding_weight = None
            embedding._text_embedding_cache = None

            with mock.patch(
                "rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_vit.AutoTokenizer.from_pretrained",
                return_value=fake_tok,
            ):
                embedding.preload_text_embeddings()

            # Must not keep the full 2048-row vocab weight resident after preload
            self.assertIsNone(embedding._word_embedding_weight)
            self.assertIsNotNone(embedding._text_embedding_cache)
            self.assertLess(len(embedding._text_embedding_cache), 256)
            # Assembling an image must work without touching disk again
            features = torch.ones((1, hidden_size), dtype=torch.bfloat16)
            assembled = embedding._assemble_image(Image.new("RGB", (28, 28)), features)
            self.assertEqual(assembled.shape[1], hidden_size)

    def test_coerce_image_handles_i16_exif_and_pixel_limit(self) -> None:
        import numpy as np

        from rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_image_processor import (
            MAX_KIMI_K3_IMAGE_PIXELS,
        )

        processor = KimiK3VisionProcessor(_media_config())

        # 16-bit grayscale (I;16 and 32-bit mode "I" > 255) downscale cleanly
        arr16 = np.full((28, 28), 32768, dtype=np.uint16)
        img16 = Image.fromarray(arr16, mode="I;16")
        out16 = processor.preprocess({"type": "image", "image": img16})
        self.assertEqual(out16["pixel_values"].shape[1:], (3, 14, 14))

        arr32 = np.full((28, 28), 32768, dtype=np.int32)
        img32 = Image.fromarray(arr32, mode="I")
        coerced32 = processor._coerce_image({"type": "image", "image": img32})["image"]
        self.assertEqual(coerced32.mode, "L")
        self.assertEqual(int(np.asarray(coerced32)[0, 0]), 128)

        # EXIF orientation=6 rotates 28x56 image into 56x28; orientation=0 is a no-op
        exif = Image.Exif()
        exif[274] = 6
        img_exif = Image.new("RGB", (28, 56), color=(10, 20, 30))
        img_exif.info["exif"] = exif.tobytes()
        coerced = processor._coerce_image({"type": "image", "image": img_exif})["image"]
        self.assertEqual(coerced.size, (56, 28))

        exif_zero = Image.Exif()
        exif_zero[274] = 0
        img_zero = Image.new("RGB", (28, 56), color=(10, 20, 30))
        img_zero.info["exif"] = exif_zero.tobytes()
        coerced_zero = processor._coerce_image({"type": "image", "image": img_zero})[
            "image"
        ]
        self.assertEqual(coerced_zero.size, (28, 56))

        # Pixel cap enforced explicitly even if Pillow's global limit is disabled
        with mock.patch(
            "rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_image_processor.MAX_KIMI_K3_IMAGE_PIXELS",
            100,
        ):
            with self.assertRaisesRegex(ValueError, "exceeds limit"):
                processor._coerce_image(
                    {"type": "image", "image": Image.new("RGB", (20, 20))}
                )
        self.assertGreater(MAX_KIMI_K3_IMAGE_PIXELS, 100)

    def test_image_embedding_microbatches_by_patch_budget(self) -> None:
        cfg = _media_config()
        cfg["in_patch_limit"] = 16
        cfg["patch_limit_on_one_side"] = 8
        processor = KimiK3VisionProcessor(cfg)

        embedding = object.__new__(KimiK3ImageEmbedding)
        embedding.image_processor = processor
        calls = []

        class _FakeVisionTower:
            patch_embed = SimpleNamespace(
                proj=SimpleNamespace(weight=torch.zeros(1, dtype=torch.float32))
            )

            def __call__(self, pixel_values, grid_thws):
                calls.append(len(grid_thws))
                return [
                    torch.ones((int(t * h * w), 8)) for t, h, w in grid_thws.tolist()
                ]

        embedding.vision_tower = _FakeVisionTower()
        embedding.mm_projector = None

        images = [Image.new("RGB", (112, 112)) for _ in range(5)]
        with mock.patch(
            "rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_vit.mm_projector_forward",
            side_effect=lambda _proj, outs: outs,
        ):
            outputs = embedding.image_embedding(images)

        self.assertEqual(len(outputs), 5)
        self.assertEqual(sum(calls), 5)
        self.assertGreater(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
