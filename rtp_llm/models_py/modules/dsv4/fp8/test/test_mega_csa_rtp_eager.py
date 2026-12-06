"""RTP correctness test for the TP1 Mega CSA attention sublayer."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_weights import DIM, HC
from rtp_llm.models_py.modules.dsv4.fp8.test.mega_attention_test_utils import (
    MegaRTPEagerTestBase,
    check_dynamic_graph_replays,
)
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    CSA_KV,
    INDEXER_KV,
    SWA_KV,
)
from rtp_llm.test.utils.numeric_util import calc_diff


class MegaCSARTPEagerTest(MegaRTPEagerTestBase):
    _MODE = "csa"

    @torch.inference_mode()
    def _run_until_boundary(self, hidden_seed: int) -> torch.Tensor:
        generator = torch.Generator(device=self.device).manual_seed(hidden_seed)
        output = None
        for position in range(4):
            hidden = torch.randn(
                (1, 1, HC, DIM),
                generator=generator,
                device=self.device,
                dtype=torch.bfloat16,
            ).mul_(0.05)
            output, _ = self._run_mega_step(position, hidden, self.mega_pools)
        assert output is not None
        return output.clone()

    def test_cuda_graph_capture_and_replay(self) -> None:
        check_dynamic_graph_replays(self)

    def test_eager_compression_boundary_and_slot_reuse(self) -> None:
        first = self._run_until_boundary(hidden_seed=11)
        for tag in (CSA_KV, INDEXER_KV, SWA_KV):
            self.assertTrue(self.mega_pools.tensors[tag][1].any().item())
        first_pools = {
            kind: value.clone() for kind, value in self.mega_pools.tensors.items()
        }
        self.mega_pools.reset()
        second = self._run_until_boundary(hidden_seed=11)
        self.assertTrue(torch.isfinite(second).all().item())
        torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)
        for kind, first_pool in first_pools.items():
            torch.testing.assert_close(
                first_pool, self.mega_pools.tensors[kind], rtol=0.0, atol=0.0
            )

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
        torch.testing.assert_close(
            mega_meta.topk_buffer_compressed,
            ref_meta.topk_buffer_compressed,
            rtol=0.0,
            atol=0.0,
        )
        self._assert_written_pools_match(
            mega_meta,
            ref_meta,
            self.mega_pools,
            self.reference_pools,
            label="CSA pos 0..3",
        )


if __name__ == "__main__":
    unittest.main()
