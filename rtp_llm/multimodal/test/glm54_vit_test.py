import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from rtp_llm.multimodal.mm_embedding_cache import (
    GLM54_VISION_LAYOUT_MAGIC,
    MMHashKeyCache,
)
from rtp_llm.multimodal.mm_work_item import (
    _add_semantic_identity,
    _native_vision_segments,
)
from rtp_llm.multimodal.multimodal_mixin_register import get_model_multimodal_mixin_cls
from rtp_llm.multimodal.multimodal_mixins.glm5_3_flash.glm5_3_flash_mixin import (
    Glm53FlashVitWeight,
)
from rtp_llm.multimodal.multimodal_mixins.glm5_3_flash.glm54_vit import (
    Glm54ImageEmbedding,
    Glm54VitMixin,
    configure_glm54_vit,
)
from rtp_llm.utils.base_model_datatypes import VitParameters


class Glm54VitTest(unittest.TestCase):
    def configure(self, *, output_width=12, limit=None, bias=False):
        config = SimpleNamespace(
            hidden_size=12,
            model_type="glm_5",
            _glm_loop_checkpoint=True,
            mm_model_config=SimpleNamespace(),
            mm_related_params=VitParameters(),
        )
        hf = {
            "vision_config": {
                "model_type": "glm_loop_vision",
                "num_hidden_layers": 1,
                "hidden_size": 16,
                "intermediate_size": 24,
                "num_attention_heads": 2,
                "out_hidden_size": output_width,
                "projection_intermediate_size": 16,
                "rms_norm_eps": 0.002,
                "patch_size": 2,
                "attention_bias": bias,
                "swiglu_limit": limit,
                "rope_parameters": {"rope_type": "axial", "rope_theta": 100.0},
            },
            "image_start_token_id": 25,
            "image_end_token_id": 26,
            "video_start_token_id": 27,
            "video_end_token_id": 28,
        }
        media = {
            "patch_size": 2,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.0] * 3,
            "image_std": [1.0] * 3,
            "min_image_tokens": 1,
            "max_image_tokens": 64,
        }
        with tempfile.TemporaryDirectory() as ckpt:
            (Path(ckpt) / "processor_config.json").write_text(
                json.dumps({"image_processor": media, "video_processor": media}),
                encoding="utf-8",
            )
            configure_glm54_vit(config, hf, ckpt)
        return config

    def test_checkpoint_width_is_required(self):
        with self.assertRaisesRegex(ValueError, "output width"):
            self.configure(output_width=10)

    def test_image_decode_errors_preserve_their_public_cause(self):
        from unittest.mock import patch

        from PIL import Image, ImageFile

        from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
        from rtp_llm.config.py_config_modules import VitConfig
        from rtp_llm.multimodal.mm_error_messages import MMErr
        from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
        from rtp_llm.utils.base_model_datatypes import MMUrlType

        encoder = Glm54ImageEmbedding(self.configure().mm_related_params)
        params = encoder.get_preprocess_params()

        def preprocess(path):
            media = MultimodalInput(
                str(path), MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig()
            )
            return encoder.preprocess_input([media], VitConfig(), **params)

        with tempfile.TemporaryDirectory() as directory:
            invalid = Path(directory) / "private-name.png"
            invalid.write_bytes(b"invalid")
            with self.assertRaises(FtRuntimeException) as raised:
                preprocess(invalid)
            self.assertEqual(
                raised.exception.exception_type, ExceptionType.MM_WRONG_FORMAT_ERROR
            )
            self.assertEqual(
                raised.exception.message, f"{MMErr.IMG_OPEN}: UnidentifiedImageError"
            )

            valid = Path(directory) / "small.bmp"
            Image.new("RGB", (8, 8)).save(valid)
            truncated = Path(directory) / "truncated.bmp"
            truncated.write_bytes(valid.read_bytes()[:-30])
            with patch.object(ImageFile, "LOAD_TRUNCATED_IMAGES", False):
                with self.assertRaises(FtRuntimeException) as raised:
                    preprocess(truncated)
            self.assertEqual(
                raised.exception.exception_type, ExceptionType.MM_WRONG_FORMAT_ERROR
            )
            self.assertEqual(
                raised.exception.message, f"{MMErr.IMG_OPEN}: truncated image data"
            )

            with patch.object(Image, "MAX_IMAGE_PIXELS", 16):
                with self.assertRaises(FtRuntimeException) as raised:
                    preprocess(valid)
            self.assertEqual(
                raised.exception.exception_type,
                ExceptionType.MM_IMAGE_PIXEL_LIMIT_EXCEEDED,
            )
            self.assertIn("64 pixels", raised.exception.message)

    def test_still_image_inspection_keeps_original_bytes_and_model_tensors(self):
        import base64
        import io

        from PIL import Image

        from rtp_llm.config.py_config_modules import VitConfig
        from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
        from rtp_llm.utils.base_model_datatypes import MMUrlType

        source = io.BytesIO()
        Image.new("RGB", (24, 16), (17, 37, 191)).save(source, format="PNG")
        raw = source.getvalue()
        uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        media = MultimodalInput(
            uri, MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig()
        )
        encoder = Glm54ImageEmbedding(self.configure().mm_related_params)
        params = encoder.get_preprocess_params()
        plain = encoder.preprocess_input([media], VitConfig(), **params)
        inspected = encoder.preprocess_input(
            [media], VitConfig(), capture_inspection_sources=True, **params
        )
        self.assertEqual(inspected.inspection_sources, [raw])
        torch.testing.assert_close(inspected.data[0], plain[0], rtol=0, atol=0)
        torch.testing.assert_close(inspected.data[1], plain[1], rtol=0, atol=0)

    def test_image_embedding_matches_native_layout(self):
        config = self.configure()
        encoder = Glm54ImageEmbedding(config.mm_related_params)
        visual = encoder.visual
        self.assertEqual(config.mm_model_config.mm_position_ids_style, 2)
        self.assertEqual(config.mm_model_config.mm_sep_tokens, [[25, 26], [27, 28]])
        self.assertEqual(visual.blocks[0].attn.q_norm.eps, 0.002)
        self.assertEqual(visual.blocks[0].attn.k_norm.eps, 0.002)
        self.assertEqual(visual.merger.post_projection_norm.eps, 0.002)
        torch.testing.assert_close(visual.rotary_inv_freq, torch.tensor([1.0, 0.1]))

        names = Glm53FlashVitWeight({"vit": visual})
        self.assertEqual(names.ckpt_prefix, "model.visual.")
        self.assertIn("blocks.0.attn.qkv.weight", names.weight_names)
        self.assertIn("merger.down_proj.weight", names.weight_names)
        self.assertNotIn("blocks.0.attn.qkv.bias", names.weight_names)
        self.assertNotIn("blocks.0.attn.proj.bias", names.weight_names)
        self.assertNotIn("blocks.0.mlp.up_proj.bias", names.weight_names)

        patches = torch.randn(24, 3 * 2 * 2 * 2)
        grid = torch.tensor([[1, 4, 6]])
        expected = torch.tensor(
            [[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 0], [0, 1, 1], [0, 1, 2]],
            dtype=torch.int32,
        )
        features, coords, extra = encoder.embedding((patches, grid))
        self.assertEqual(features[0].shape, (6, 12))
        self.assertTrue(torch.isfinite(features[0]).all())
        self.assertEqual(extra[0].tolist(), [GLM54_VISION_LAYOUT_MAGIC, 1, 0, 0])
        self.assertEqual(
            _native_vision_segments((features, coords, extra))[0][:2], (2, 3)
        )
        self.assertIs(get_model_multimodal_mixin_cls(config), Glm54VitMixin)
        torch.testing.assert_close(coords[0], expected)

    def test_video_frames_have_independent_grids_and_layout(self):
        encoder = Glm54ImageEmbedding(self.configure().mm_related_params)
        encoder._encode_timestamp = lambda seconds: [100 + int(seconds)]
        output = torch.zeros(12, 12)
        features, coords, extra = encoder._format_embeddings(
            output, (None, torch.tensor([[2, 4, 6]]), [1.0, 2.0])
        )
        segments = _native_vision_segments((features, coords, extra), single_media=True)
        self.assertEqual(
            list(segments),
            [(2, 3, (25,), (26, 101)), (2, 3, (25,), (26, 102))],
        )
        self.assertEqual([feature.shape for feature in features], [(6, 12)] * 2)
        torch.testing.assert_close(coords[0], coords[1])

        hashes = [torch.zeros(6, dtype=torch.int32)] * 2
        actual = _add_semantic_identity((features, coords, extra), features, hashes)
        _, altered_coords, _ = encoder._format_embeddings(
            output, (None, torch.tensor([[2, 6, 4]]), [1.0, 2.0])
        )
        alternate = _add_semantic_identity(
            (features, altered_coords, extra), features, hashes
        )
        self.assertFalse(torch.equal(actual[0], alternate[0]))
        _, _, altered_extra = encoder._format_embeddings(
            output, (None, torch.tensor([[2, 4, 6]]), [1.0, 3.0])
        )
        alternate = _add_semantic_identity(
            (features, coords, altered_extra), features, hashes
        )
        self.assertFalse(torch.equal(actual[0], alternate[0]))

    def test_video_preprocess_uses_checkpoint_fps_and_optional_server_limit(self):
        import base64
        import io

        import av
        from PIL import Image

        from rtp_llm.config.py_config_modules import VitConfig
        from rtp_llm.multimodal.multimodal_mixins.glm5_3_flash.glm5_3_flash_mixin import (
            VideoReader,
        )
        from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
        from rtp_llm.utils.base_model_datatypes import MMUrlType

        if VideoReader is None:
            self.skipTest("decord is unavailable")
        video = io.BytesIO()
        with av.open(video, mode="w", format="mp4") as mux:
            stream = mux.add_stream("mpeg4", rate=4)
            stream.width, stream.height = 32, 24
            stream.pix_fmt = "yuv420p"
            for index in range(8):
                frame = av.VideoFrame.from_image(
                    Image.new("RGB", (32, 24), (index * 25, 5, 200))
                )
                for packet in stream.encode(frame):
                    mux.mux(packet)
            for packet in stream.encode():
                mux.mux(packet)
        data_uri = "data:video/mp4;base64," + base64.b64encode(video.getvalue()).decode(
            "ascii"
        )
        encoder = Glm54ImageEmbedding(self.configure().mm_related_params)
        pixels, grid, timestamps = encoder.preprocess_input(
            [
                MultimodalInput(
                    data_uri,
                    MMUrlType.VIDEO,
                    torch.empty(0),
                    MMPreprocessConfig(fps=100),
                )
            ],
            VitConfig(),
            **encoder.get_preprocess_params(),
        )
        self.assertEqual(timestamps, [0.0, 1.0])
        self.assertEqual(grid.shape, (1, 3))
        self.assertEqual(grid[0, 0].item(), len(timestamps))
        self.assertEqual(pixels.shape[0], grid.prod().item())

    def test_hash_cache_keeps_grids_when_only_hashes_are_read(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        encoder = Glm54ImageEmbedding(self.configure().mm_related_params)
        raw = encoder._format_embeddings(
            torch.zeros(6, 12), (None, torch.tensor([[1, 4, 6]]))
        )
        segments = _native_vision_segments(raw, single_media=True)
        cache = MMHashKeyCache(16384)
        entry = SimpleNamespace(generation="current", greennet_passed=False)
        embedding_cache = Mock()
        embedding_cache._with_current_entry.side_effect = (
            lambda _key, _entry, action, **_kwargs: action()
        )
        embedding_cache.resident_tier.return_value = None
        cache.put_for_entry(
            "media",
            [torch.arange(6, dtype=torch.int32)],
            entry,
            embedding_cache,
            routing_segments=segments,
        )
        hashes, cached_segments = cache.get_with_routing("media", "current")
        self.assertEqual(cached_segments, segments)
        self.assertEqual(hashes[0].tolist(), list(range(6)))
        self.assertEqual(cache.get_with_routing("media", "stale"), (None, ()))
        metadata = cache.metadata(["media"], embedding_cache, binary_hashes=True)
        self.assertEqual(
            metadata["entries"][0]["routing_segments"], [segments[0].to_metadata()]
        )

    def test_disabled_vision_clamp_preserves_swiglu(self):
        for limit in (None, 0.0, -2.0, 1.0):
            with self.subTest(limit=limit):
                config = self.configure(limit=limit, bias=True)
                visual = Glm54ImageEmbedding(config.mm_related_params).visual
                mlp = visual.blocks[0].mlp
                x = torch.full((2, 16), 2.0)
                with torch.no_grad():
                    mlp.gate_proj.weight.fill_(0.125)
                    mlp.up_proj.weight.fill_(0.125)
                    mlp.down_proj.weight.fill_(0.125)
                    mlp.gate_proj.bias.zero_()
                    mlp.up_proj.bias.zero_()
                    mlp.down_proj.bias.zero_()
                gate, up = mlp.gate_proj(x), mlp.up_proj(x)
                if limit is not None and limit > 0:
                    gate = gate.clamp(max=limit)
                    up = up.clamp(-limit, limit)
                torch.testing.assert_close(
                    mlp(x), mlp.down_proj(torch.nn.functional.silu(gate) * up)
                )


if __name__ == "__main__":
    unittest.main()
