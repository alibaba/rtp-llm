import unittest

import torch
from dsv4_test_utils import close

from rtp_llm.models_py.modules.dsv4.transformer import V4Transformer


class MtpHiddenBufferTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_write_mtp_buffers_triton_copy_preserves_storage(self) -> None:
        m = torch.nn.Module()
        for name in ("_mtp_hidden_buffer", "_mtp_last_hidden_buffer"):
            m.register_buffer(
                name,
                torch.full((6, 4096), -9.0, device="cuda", dtype=torch.bfloat16),
                persistent=False,
            )
        m._mtp_hidden_valid_tokens = m._mtp_last_hidden_valid_tokens = 0
        h_ptr, l_ptr = (
            m._mtp_hidden_buffer.data_ptr(),
            m._mtp_last_hidden_buffer.data_ptr(),
        )
        flat = torch.randn(3, 4096, device="cuda", dtype=torch.bfloat16)
        V4Transformer._write_mtp_hidden_buffer(m, flat, is_cuda_graph=False)
        V4Transformer._write_mtp_last_hidden_buffer(m, flat)
        self.assertEqual(
            (m._mtp_hidden_buffer.data_ptr(), m._mtp_last_hidden_buffer.data_ptr()),
            (h_ptr, l_ptr),
        )
        for buf in (m._mtp_hidden_buffer, m._mtp_last_hidden_buffer):
            close(buf[:3], flat, atol=0, rtol=0)
            self.assertTrue(torch.all(buf[3:] == -9.0))


if __name__ == "__main__":
    unittest.main()
