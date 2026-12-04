from types import SimpleNamespace
from unittest import TestCase, mock

import torch.nn as nn

from rtp_llm.models_py.modules.dsv4 import block as block_module
from rtp_llm.models_py.modules.dsv4 import transformer as transformer_module
from rtp_llm.models_py.modules.dsv4.transformer import V4Args, V4Transformer


class DeepSeekV4DSparkCommitOnlyConstructionTest(TestCase):
    def test_transformer_omits_non_commit_modules(self) -> None:
        args = V4Args(n_layers=3, n_mtp_layers=0, commit_only=True)
        weights = SimpleNamespace(global_weights={}, weights=[{}, {}, {}])
        layers = [nn.Identity(), nn.Identity(), nn.Identity()]

        with mock.patch.object(
            transformer_module, "_build_block", side_effect=layers
        ) as build:
            model = V4Transformer(args, weights)

        self.assertEqual(build.call_count, 3)
        self.assertTrue(
            all(call.kwargs["commit_only"] for call in build.call_args_list)
        )
        self.assertIsNone(model.embed)
        self.assertIsNone(model.norm)
        self.assertIsNone(model.head_weight)
        self.assertIsNone(model.head_hc)

    def test_commit_block_constructs_attention_only(self) -> None:
        args = V4Args(n_layers=1, n_mtp_layers=0, commit_only=True)
        with mock.patch.object(
            block_module,
            "CommitOnlyAttentionFP8",
            return_value=nn.Identity(),
        ) as attention, mock.patch.object(block_module, "ChunkedFp8Fp4MoeLayer") as moe:
            block = transformer_module._build_block(
                0, args, layer_weights={}, commit_only=True
            )

        attention.assert_called_once()
        moe.assert_not_called()
        self.assertIsNone(block.ffn)
        self.assertIsNone(block.attn_norm)
        self.assertIsNone(block.ffn_norm)
        self.assertIsNone(block.attn_hc)
        self.assertIsNone(block.ffn_hc)


if __name__ == "__main__":
    import unittest

    unittest.main()
