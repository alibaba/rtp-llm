import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from rtp_llm.frontend.tokenizer_factory.tokenizers.base_tokenizer import BaseTokenizer


class CompiledEncoderTest(unittest.TestCase):
    def setUp(self):
        native = Tokenizer(models.WordPiece({"[UNK]": 0, "[CLS]": 1, "hello": 2}, unk_token="[UNK]"))
        native.pre_tokenizer = pre_tokenizers.Whitespace()
        native.post_processor = processors.TemplateProcessing(single="[CLS] $A", special_tokens=[("[CLS]", 1)])
        self.tokenizer = BaseTokenizer.__new__(BaseTokenizer)
        self.tokenizer.tokenizer = PreTrainedTokenizerFast(tokenizer_object=native, unk_token="[UNK]", cls_token="[CLS]")

    def test_custom_encode_and_off(self):
        class Custom(PreTrainedTokenizerFast):
            def encode(self, text, **kwargs):
                return [99]

        self.tokenizer.tokenizer = Custom(tokenizer_object=self.tokenizer.tokenizer.backend_tokenizer)
        self.tokenizer.prepare_compiled_encoder()
        self.assertFalse(self.tokenizer.uses_compiled_encoder)
        self.assertEqual(self.tokenizer.encode("hello"), [99])
        self.tokenizer.prepare_compiled_encoder("off")
        self.assertFalse(self.tokenizer.uses_compiled_encoder)

    def test_rejected_probe_uses_original(self):
        for error in (True, False):
            factory = Mock()
            if error:
                factory.from_str.side_effect = ValueError("unsupported")
            else:
                factory.from_str.return_value.compile.return_value.encode.return_value.ids = [12345]
            package = SimpleNamespace(tokenizers=SimpleNamespace(Tokenizer=factory))
            with patch.dict(sys.modules, {"rtp_hf_tokenizers_v1": package}):
                self.tokenizer.prepare_compiled_encoder()
            self.assertFalse(self.tokenizer.uses_compiled_encoder)
            self.assertEqual(self.tokenizer.encode("hello"), [1, 2])

    def test_wordpiece_auto(self):
        try:
            from rtp_hf_tokenizers_v1 import tokenizers
        except ImportError:
            import tokenizers
        if not hasattr(tokenizers.Tokenizer, "compile"):
            self.skipTest("optional Tokenizers v1 is unavailable")

        tok = self.tokenizer
        tok.prepare_compiled_encoder()
        self.assertTrue(tok.uses_compiled_encoder)
        compiled = tok._compiled_encoder
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(tok.encode, ["hello"] * 16)), [[1, 2]] * 16)
        self.assertIs(compiled, tok._compiled_encoder)
        self.assertEqual(tok.encode("hello", add_special_tokens=False), [2])
        self.assertEqual(tok.encode("hello hello", truncation=True, max_length=2), [1, 2])
        tok.add_special_tokens({"pad_token": "<pad>"})
        self.assertTrue(tok.uses_compiled_encoder)
        self.assertEqual(tok.encode("<pad>", add_special_tokens=False), [tok.pad_token_id])
        from rtp_llm.frontend.tokenizer_factory.tokenizers.llava_tokenizer import LlavaTokenizer

        llava = LlavaTokenizer.__new__(LlavaTokenizer)
        llava.tokenizer = tok.tokenizer
        llava.default_image_token = "<image>"
        llava.mm_use_im_start_end = False
        llava.image_token_index = -200
        llava.bos_id = 1
        baseline = llava.encode("hello<image>hello")
        self.assertIn(-200, baseline)
        llava.prepare_compiled_encoder()
        self.assertTrue(llava.uses_compiled_encoder)
        self.assertEqual(llava.encode("hello<image>hello"), baseline)
        tok.prepare_compiled_encoder("off")
        self.assertFalse(tok.uses_compiled_encoder)


if __name__ == "__main__":
    unittest.main()
