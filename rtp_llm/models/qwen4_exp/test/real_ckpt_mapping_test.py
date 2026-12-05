"""Verify Qwen3.8-Flash-Next config parsing against the committed reference config.

QWEN4_EXP_REF_DIR can select a different checkpoint directory explicitly.
"""

import os
import unittest
from pathlib import Path

from rtp_llm.models.qwen4_exp.qwen4_exp import Qwen4Exp

_REF_DIR = os.environ.get("QWEN4_EXP_REF_DIR") or str(
    Path(__file__).with_name("reference")
)


class RealCkptMappingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = Qwen4Exp.create_config(_REF_DIR)

    def test_config_parses_the_real_topology(self):
        self.assertEqual(self.config.num_layers, 48)
        self.assertEqual(self.config.hc_mult, 4)
        self.assertEqual(self.config.expert_num, 512)
        self.assertEqual(self.config.attn_config.kv_head_num, 2)
        self.assertEqual(self.config.attn_config.size_per_head, 256)


if __name__ == "__main__":
    unittest.main()
