import unittest

from rtp_llm.models_py.checkpoint_reader_test_support import requires_native_fst


class Qwen4ExpPleNgramWeightTest(unittest.TestCase):
    def test_real_scratch_preserves_host_scale_and_other_destinations(self):
        from rtp_llm.models_py.new_models.qwen4_exp.ple_residency_test import (
            check_local_ple,
        )

        check_local_ple(self, "scratch")

    @requires_native_fst
    def test_explicit_fst_reads_only_local_ple_and_still_loads_normal_weights(self):
        from rtp_llm.models_py.new_models.qwen4_exp.ple_residency_test import (
            check_local_ple,
        )

        check_local_ple(self, "fastsafetensors")


if __name__ == "__main__":
    unittest.main()
