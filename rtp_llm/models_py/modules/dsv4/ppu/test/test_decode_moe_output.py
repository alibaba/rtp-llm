"""Native BF16 combine storage must preserve the FP32 shared-add boundary."""

import unittest

import torch

from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.triton_kernels.moe.shared_expert import fused_moe_epilogue


@unittest.skipUnless(is_ppu(), "requires a PPU")
class MoeOutputGraphTest(unittest.TestCase):
    @torch.inference_mode()
    def test_native_storage_and_materialized_fp32_have_identical_epilogues(self):
        torch.manual_seed(890432)
        for b in (1, 3, 8, 32, 128):
            for dt in (torch.bfloat16, torch.float32):
                for strided in (False, True):
                    w = 4096
                    sw = w * (2 if strided else 1)
                    routed = torch.empty((b, sw), device="cuda", dtype=torch.bfloat16)[
                        :, :w
                    ]
                    shared = torch.empty((b, sw), device="cuda", dtype=dt)[:, :w]
                    actual = torch.empty_like(routed)
                    run = lambda: fused_moe_epilogue(
                        routed, shared, torch.bfloat16, out=actual
                    )
                    routed.normal_()
                    shared.normal_()
                    stream, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            run()
                    torch.cuda.current_stream().wait_stream(stream)
                    with torch.cuda.graph(graph, stream=stream):
                        run()
                    torch.cuda.current_stream().wait_stream(stream)
                    addr = actual.data_ptr()
                    for step in range(5):
                        routed.normal_().mul_(2.0 ** (step * 4 - 8))
                        shared.copy_(
                            -routed.float() + torch.randn_like(routed.float()) / 128
                        )
                        exp = (routed.float() + shared.float()).bfloat16()
                        mat = fused_moe_epilogue(routed.float(), shared, torch.bfloat16)
                        actual.fill_(float("nan"))
                        graph.replay()
                        self.assertEqual(actual.data_ptr(), addr)
                        torch.testing.assert_close(actual, exp, rtol=0, atol=0)
                        torch.testing.assert_close(actual, mat, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
