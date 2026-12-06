"""RTP correctness test for the TP1 Mega HCA attention sublayer."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_weights import (
    DIM,
    HC,
    HCA_COMPRESS_RATIO,
)
from rtp_llm.models_py.modules.dsv4.fp8.test.mega_attention_test_utils import (
    MegaRTPEagerTestBase,
    check_dynamic_graph_replays,
    fill_random_hca_state,
)
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import HCA_KV
from rtp_llm.test.utils.numeric_util import calc_diff


class MegaHCARTPEagerTest(MegaRTPEagerTestBase):
    _MODE = "hca"

    def test_matches_original_rtp_attention_sublayer(self) -> None:
        generator = torch.Generator(device=self.device).manual_seed(2026)
        mega_out = ref_out = mega_meta = ref_meta = None
        for position in range(4):
            hidden = torch.randn(
                (1, 1, HC, DIM),
                generator=generator,
                device=self.device,
                dtype=torch.bfloat16,
            ).mul_(0.05)
            ref_out, ref_meta = self._run_reference_step(
                position, hidden.clone(), self.reference_pools
            )
            mega_out, mega_meta = self._run_mega_step(
                position, hidden.clone(), self.mega_pools
            )
        assert (
            mega_out is not None
            and ref_out is not None
            and mega_meta is not None
            and ref_meta is not None
        )
        self.assertLess(calc_diff(mega_out.float(), ref_out.float()), 1.0e-3)
        self._assert_written_pools_match(
            mega_meta,
            ref_meta,
            self.mega_pools,
            self.reference_pools,
            label="pos 0..3",
            expect_boundary_write=False,
        )

    def test_boundary_compression_writes_hca_kv(self) -> None:
        fill_random_hca_state(self.mega_pools, self.device, seed=1618)
        fill_random_hca_state(self.reference_pools, self.device, seed=1618)
        hidden = torch.randn(
            (1, 1, HC, DIM),
            generator=torch.Generator(device=self.device).manual_seed(314),
            device=self.device,
            dtype=torch.bfloat16,
        ).mul_(0.05)
        boundary = HCA_COMPRESS_RATIO - 1
        ref_out, ref_meta = self._run_reference_step(
            boundary, hidden.clone(), self.reference_pools
        )
        mega_out, mega_meta = self._run_mega_step(
            boundary, hidden.clone(), self.mega_pools
        )
        self.assertLess(calc_diff(mega_out.float(), ref_out.float()), 1.0e-3)
        self.assertTrue(self.mega_pools.tensors[HCA_KV][1].any().item())
        self._assert_written_pools_match(
            mega_meta,
            ref_meta,
            self.mega_pools,
            self.reference_pools,
            label="boundary 127",
            expect_boundary_write=True,
        )

    def test_cuda_graph_capture_and_replay(self) -> None:
        check_dynamic_graph_replays(self)


if __name__ == "__main__":
    unittest.main()
