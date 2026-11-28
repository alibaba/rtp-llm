import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rtp_llm import start_server
from rtp_llm.ops import SpeculativeType


class StartupRealWarmupTest(unittest.TestCase):
    @staticmethod
    def _configs(sp_type, gamma):
        return SimpleNamespace(
            sp_config=SimpleNamespace(
                type=sp_type,
                gen_num_per_cycle=gamma,
            )
        )

    def test_speculative_reserve_matches_engine(self):
        mtp = self._configs(SpeculativeType.MTP, 3)
        dspark = self._configs(SpeculativeType.DSPARK, 3)

        with patch.object(start_server, "is_ascend", return_value=False):
            with patch.dict("os.environ", {"RTP_LLM_STREAM_ASYNC": "0"}, clear=True):
                self.assertEqual(
                    start_server._get_startup_real_warmup_speculative_reserve_step(mtp),
                    4,
                )
                self.assertEqual(
                    start_server._get_startup_real_warmup_speculative_reserve_step(dspark),
                    9,
                )
            # The Ascend-only variable must not alter GPU warmup sizing.
            with patch.dict(
                "os.environ",
                {"RTP_LLM_STREAM_ASYNC": "1", "RTP_LLM_ASCEND_STREAM_ASYNC": "0"},
                clear=True,
            ):
                self.assertEqual(
                    start_server._get_startup_real_warmup_speculative_reserve_step(mtp),
                    7,
                )
                self.assertEqual(
                    start_server._get_startup_real_warmup_speculative_reserve_step(dspark),
                    9,
                )
        self.assertEqual(
            start_server._get_startup_real_warmup_request_token_len(
                token_len=1048576,
                max_len=1048576,
                reserve_step=8,
            ),
            1048568,
        )

    def test_ascend_reserve_ignores_gpu_switch(self):
        mtp = self._configs(SpeculativeType.MTP, 3)
        with patch.object(start_server, "is_ascend", return_value=True):
            with patch.dict(
                "os.environ",
                {"RTP_LLM_STREAM_ASYNC": "1", "RTP_LLM_ASCEND_STREAM_ASYNC": "0"},
                clear=True,
            ):
                self.assertEqual(
                    start_server._get_startup_real_warmup_speculative_reserve_step(mtp),
                    4,
                )
            with patch.dict(
                "os.environ",
                {"RTP_LLM_STREAM_ASYNC": "0", "RTP_LLM_ASCEND_STREAM_ASYNC": "1"},
                clear=True,
            ):
                self.assertEqual(
                    start_server._get_startup_real_warmup_speculative_reserve_step(mtp),
                    7,
                )


if __name__ == "__main__":
    unittest.main()
