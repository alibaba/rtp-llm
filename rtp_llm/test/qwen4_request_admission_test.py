import unittest
from unittest.mock import patch

from rtp_llm.config.exceptions import FtRuntimeException
from rtp_llm.openai.api_datatype import ChatCompletionRequest
from rtp_llm.openai.renderers.qwen35_renderer import Qwen4Renderer, Qwen35Renderer


class Qwen4RequestAdmissionTest(unittest.TestCase):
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

    def test_parallel_prompt_encoding_matches_whole_prompt(self):
        from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers
        from tokenizers import pre_tokenizers, processors, trainers

        from rtp_llm.openai.renderers.qwen35_renderer import (
            _QWEN_SPLIT,
            _can_split_prompt,
            _split_prompt,
        )

        backend = Tokenizer(models.BPE())
        backend.normalizer = normalizers.NFC()
        backend.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(_QWEN_SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        backend.post_processor = processors.ByteLevel(trim_offsets=False)
        text = ("单词 café cafe\u0301 <think> I'll go 👩‍💻\r\n甲乙  beta 1.2\n" * 400)
        backend.train_from_iterator([text], trainers.BpeTrainer(
            vocab_size=450, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<think>"], show_progress=False,
        ))
        self.assertTrue(_can_split_prompt(backend))
        for prompt in (text, "无空白边界" * 3000):
            parts = _split_prompt(prompt)
            self.assertEqual("".join(parts), prompt)
            self.assertEqual(
                [t for e in backend.encode_batch_fast(parts) for t in e.ids],
                backend.encode_batch_fast([prompt])[0].ids,
            )
        self.assertGreater(len(_split_prompt(text)), 1)
        backend.add_tokens([AddedToken("two words")])
        self.assertFalse(_can_split_prompt(backend))


if __name__ == "__main__":
    unittest.main()
