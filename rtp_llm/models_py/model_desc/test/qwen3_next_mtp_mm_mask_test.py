"""Regression test: the MTP draft must survive multimodal-expanded input_ids.

MM expansion (cpp/multimodal_processor/MultimodalProcessor.cc) fills image
spans of expanded input_ids with int32 FEATURE HASHES (cache keys), not token
ids, and marks them with text_tokens_mask == 0. The draft forward
(qwen3_next_mtp.py) passes the mask to Embedding so the masked kernel skips
the gather at those positions. Before the fix the unmasked vectorized kernel
gathered embedding_table[hash] with hash >= vocab_size and crashed with a
CUDA illegal memory access (embedding_kernels.cu:199) on every image request.

Three real tests (each fails if its layer of the fix regresses):
1. draft forward passes text_tokens_mask into embed_tokens (Python fix)
2. the embedding kernel with hash ids + mask is finite, zeroes image rows,
   and gathers text rows exactly (kernel contract, CUDA)
3. a mask shorter than the token rows raises (C++ shape guard, CUDA)
"""

import types
import unittest

import torch

from rtp_llm.models_py.model_desc.qwen3_next_mtp import Qwen3NextMTPModel
from rtp_llm.models_py.modules.base.common.embedding import Embedding


class _Sentinel(Exception):
    """Carries the mask argument the draft forward passed to embed_tokens."""

    def __init__(self, mask_arg):
        super().__init__("spy")
        self.mask_arg = mask_arg


class Qwen3NextMtpMmMaskTest(unittest.TestCase):
    VOCAB = 248320
    HIDDEN = 64  # small hidden size; vec path requires hidden % 8 == 0
    TOKENS = 367  # matches a real MM-expanded request length

    def _make_embedding(self):
        weight = torch.zeros(self.VOCAB, self.HIDDEN, dtype=torch.bfloat16)
        # give every row a distinctive magnitude so OOB reads would surface as inf/nan
        weight += (
            torch.arange(self.VOCAB, dtype=torch.bfloat16).unsqueeze(1) / self.VOCAB
        )
        module = Embedding.__new__(Embedding)
        torch.nn.Module.__init__(module)
        module.weight = weight
        # config/parallelism_config are only used for tp_size>1 gather; emulate tp=1
        module.tp_size = 1
        return module

    def _hash_ids_and_mask(self, device="cpu"):
        rng = torch.Generator().manual_seed(11)
        ids = torch.randint(0, self.VOCAB, (self.TOKENS,), generator=rng).to(
            torch.int32
        )
        mask = torch.ones(self.TOKENS, dtype=torch.int32)
        image_span = slice(64, 324)  # an image span in the middle
        mask[image_span] = 0
        # int32 feature-hash-like value, far above vocab (what MultimodalProducer writes)
        ids[image_span] = 1589309654
        return ids.to(device), mask.to(device)

    def test_draft_forward_passes_mask_to_embedding(self):
        """The fix: forward must hand text_tokens_mask to embed_tokens.

        Reverting qwen3_next_mtp.py to embed_tokens(input_ids) (no mask) makes
        the spy see None and this test fail.
        """
        ids, mask = self._hash_ids_and_mask()
        inputs = types.SimpleNamespace(
            input_ids=ids,
            input_hiddens=torch.zeros(1),
            embedding_inputs=types.SimpleNamespace(text_tokens_mask=mask),
        )

        def spy_embed_tokens(input_ids, position_ids, token_type_ids, text_tokens_mask):
            raise _Sentinel(text_tokens_mask)

        stub_self = Qwen3NextMTPModel.__new__(Qwen3NextMTPModel)
        torch.nn.Module.__init__(stub_self)
        stub_self.embed_tokens = spy_embed_tokens
        with self.assertRaises(_Sentinel) as caught:
            Qwen3NextMTPModel.forward(stub_self, inputs)
        self.assertIs(
            caught.exception.mask_arg,
            mask,
            "draft forward must pass inputs.embedding_inputs.text_tokens_mask "
            "as the 4th argument of embed_tokens",
        )

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required for the gather kernel")
    def test_masked_embedding_kernel_survives_hash_ids(self):
        """Kernel contract: hash ids + mask -> finite output, image rows zero.

        Runs the exact crash scenario (hash ids >= vocab at image positions)
        through the real Embedding op; pre-fix, this is a CUDA illegal memory
        access. ids are int32, the serving dtype.
        """
        module = self._make_embedding()
        # plain-tensor attributes are not moved by Module.cuda(); move explicitly
        module.weight = module.weight.cuda()
        ids, mask = self._hash_ids_and_mask("cuda")
        out = module(ids, None, None, mask)
        torch.cuda.synchronize()
        f = out.float()
        self.assertTrue(torch.isfinite(f).all(), "hash ids + mask must not go OOB")
        self.assertTrue(
            (f[64:324] == 0).all(), "masked (image) rows must be exactly zero"
        )
        t0, t366 = int(ids[0]), int(ids[366])
        self.assertTrue(torch.equal(f[0], module.weight[t0].float()))
        self.assertTrue(torch.equal(f[366], module.weight[t366].float()))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required for the guard")
    def test_short_mask_is_rejected_by_shape_guard(self):
        """C++ guard: a mask shorter than the token rows must raise, not OOB."""
        module = self._make_embedding()
        module.weight = module.weight.cuda()
        ids, _ = self._hash_ids_and_mask("cuda")
        short_mask = torch.ones(128, dtype=torch.int32, device="cuda")
        with self.assertRaises(RuntimeError):
            module(ids, None, None, short_mask)


if __name__ == "__main__":
    unittest.main()
