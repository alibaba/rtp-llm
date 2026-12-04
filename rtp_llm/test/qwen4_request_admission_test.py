import unittest
from unittest.mock import Mock, patch

from rtp_llm.config.exceptions import FtRuntimeException
from rtp_llm.openai.api_datatype import ChatCompletionRequest
from rtp_llm.openai.renderers.qwen35_renderer import Qwen4Renderer, Qwen35Renderer


class Qwen4RequestAdmissionTest(unittest.TestCase):
    def test_native_tokenizer_renders_image_and_preserves_segment_ids(self):
        class Qwen4Tokenizer:
            pass

        renderer = Qwen4Renderer.__new__(Qwen4Renderer)
        renderer.tokenizer = Mock(config_json={"model_type": "qwen4_exp"})
        renderer.tokenizer.get_real_tokenizer.return_value = Qwen4Tokenizer()
        renderer.tokenizer.apply_chat_template.return_value = [10, 11]
        renderer.tokenizer.decode.return_value = "<|image_pad|>"
        image = {"type": "image_url", "image_url": {"url": "example.png"}}
        request = ChatCompletionRequest(
            model="test", messages=[{"role": "user", "content": [image]}]
        )
        with patch.object(renderer, "resolve_thinking_mode"):
            result = renderer.render_chat(request)
        kwargs = renderer.tokenizer.apply_chat_template.call_args.kwargs
        self.assertNotIn("add_vision_id", kwargs)
        self.assertTrue(kwargs["tokenize"])
        self.assertEqual(result.input_ids, [10, 11])
        self.assertEqual([item.url for item in result.multimodal_inputs], ["example.png"])
        renderer.tokenizer.encode.assert_not_called()

    def test_image_and_video_use_the_shared_renderer(self):
        renderer = Qwen4Renderer.__new__(Qwen4Renderer)
        image = {
            "type": "image_url",
            "image_url": {"url": "https://example.invalid/image.png"},
        }
        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": [image]}],
        )
        expected = object()
        with patch.object(Qwen35Renderer, "render_chat", return_value=expected):
            self.assertIs(renderer.render_chat(request), expected)
        request = ChatCompletionRequest(
            model="test",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": "https://example.invalid/video.mp4"},
                        }
                    ],
                }
            ],
        )
        with patch.object(Qwen35Renderer, "render_chat", return_value=expected):
            self.assertIs(renderer.render_chat(request), expected)

    def test_text_request_keeps_shared_renderer(self):
        renderer = Qwen4Renderer.__new__(Qwen4Renderer)
        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        )
        expected = object()
        with patch.object(Qwen35Renderer, "render_chat", return_value=expected):
            self.assertIs(renderer.render_chat(request), expected)


if __name__ == "__main__":
    unittest.main()
