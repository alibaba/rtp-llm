from __future__ import annotations

import unittest

import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_runtime import MegaCSARuntime


class MegaHCARuntimeTest(unittest.TestCase):
    def test_rope_table_caching_refresh_eviction_and_inference(self) -> None:
        runtime = MegaCSARuntime()
        freqs = torch.polar(
            torch.ones(4, 32), torch.arange(128, dtype=torch.float32).view(4, 32)
        )
        c1, s1 = runtime.rope_tables(freqs)
        c2, s2 = runtime.rope_tables(freqs)
        self.assertEqual((c1.data_ptr(), s1.data_ptr()), (c2.data_ptr(), s2.data_ptr()))
        self.assertTrue(c1.is_contiguous() and s1.is_contiguous())
        torch.testing.assert_close(c1, freqs.real)
        torch.testing.assert_close(s1, freqs.imag)

        mut = torch.ones(4, 32, dtype=torch.complex64)
        runtime.rope_tables(mut)
        mut.fill_(1j)
        c, s = runtime.rope_tables(mut)
        torch.testing.assert_close(c, mut.real)
        torch.testing.assert_close(s, mut.imag)

        base = torch.arange(1024, dtype=torch.float32).to(torch.complex64).view(32, 32)
        runtime.rope_tables(base)
        view_t = base.t()
        c, s = runtime.rope_tables(view_t)
        torch.testing.assert_close(c, view_t.real)
        torch.testing.assert_close(s, view_t.imag)

        rt2 = MegaCSARuntime()
        f1 = torch.ones(4, 32, dtype=torch.complex64)
        f2 = torch.full_like(f1, 1j)
        rt2.rope_tables(f1)
        t2 = rt2.rope_tables(f2)
        self.assertEqual(len(rt2._rope_cache), 2)
        del f1
        self.assertEqual(len(rt2._rope_cache), 1)
        self.assertIs(rt2.rope_tables(f2), t2)
        del f2
        self.assertEqual(len(rt2._rope_cache), 0)

        with torch.inference_mode():
            inf = torch.ones(4, 32, dtype=torch.complex64)
            self.assertIs(rt2.rope_tables(inf), rt2.rope_tables(inf))
            inf = torch.full_like(inf, 1j)
            c, s = rt2.rope_tables(inf)
        torch.testing.assert_close(c, inf.real)
        torch.testing.assert_close(s, inf.imag)


if __name__ == "__main__":
    unittest.main()
