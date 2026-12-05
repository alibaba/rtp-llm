"""UT: PrefillWorkspace — union buffer layout, scratch budget, and coalesced cache."""

import inspect
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
from dsv4_test_utils import patch_returns

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace


class PrefillWorkspaceTest(unittest.TestCase):
    def _ws(self, **kw):
        return PrefillWorkspace(torch.device("cpu"), **kw)

    def test_q_alloc_cp_regions_alignment_and_overflow(self) -> None:
        ws0 = self._ws(q_rows=5, q_dim=4, reserve_cp=False, align_bytes=1)
        q = ws0.prefill_q(3)
        self.assertEqual(
            (ws0._union.dtype, ws0._union.numel(), tuple(q.shape), q.dtype),
            (torch.uint8, 40, (3, 4), torch.bfloat16),
        )
        self.assertEqual(
            (
                tuple(ws0.prefill_q(5).shape),
                tuple(ws0.prefill_q(0).shape),
                q.data_ptr(),
            ),
            ((5, 4), (0, 4), ws0.prefill_q(2).data_ptr()),
        )
        self.assertTrue(
            q.data_ptr() == ws0._union.data_ptr()
            and not any(r[0] for r in ws0._reg.values())
        )
        with self.assertRaises(AssertionError):
            ws0.prefill_q(6)
        for fn in (
            ws0.cp_gather_main,
            ws0.cp_restore_main,
            ws0.cp_gather_idx,
            ws0.cp_restore_idx,
        ):
            with self.assertRaisesRegex(AssertionError, "bad region/size"):
                fn(1, 1, torch.float32)

        ws = self._ws(
            q_rows=2,
            q_dim=2,
            reserve_cp=True,
            cp_rows=4,
            main_w=6,
            idx_w=3,
            align_bytes=1,
        )
        gm, rm = ws.cp_gather_main(4, 6, torch.float32), ws.cp_restore_main(
            4, 6, torch.float32
        )
        gi, ri = ws.cp_gather_idx(4, 3, torch.float32), ws.cp_restore_idx(
            4, 3, torch.float32
        )
        self.assertEqual(
            (
                ws._main_bytes,
                ws._reg["gi"][2],
                len({gm.data_ptr(), rm.data_ptr(), gi.data_ptr(), ri.data_ptr()}),
            ),
            (96, 48, 4),
        )
        self.assertEqual(
            (
                ws.cp_gather_main(2, 6, torch.float32).data_ptr(),
                ws.cp_gather_idx(2, 3, torch.float32).data_ptr(),
            ),
            (gm.data_ptr(), gi.data_ptr()),
        )
        self.assertEqual(
            ws._reg,
            {
                "gm": (True, 0, 96),
                "rm": (True, 96, 96),
                "gi": (True, 192, 48),
                "ri": (True, 240, 48),
            },
        )
        ranges = [(off, off + sz) for en, off, sz in ws._reg.values() if en]
        for i, a in enumerate(ranges):
            for b in ranges[i + 1 :]:
                self.assertTrue(a[1] <= b[0] or b[1] <= a[0])
        gb = ws.cp_gather_main(4, 12, torch.bfloat16)
        self.assertEqual(
            (gb.dtype, tuple(gb.shape), gb.data_ptr()),
            (torch.bfloat16, (4, 12), gm.data_ptr()),
        )
        for fn, w in (
            (ws.cp_gather_main, 6),
            (ws.cp_restore_main, 6),
            (ws.cp_gather_idx, 3),
            (ws.cp_restore_idx, 3),
        ):
            with self.assertRaisesRegex(AssertionError, "bad region/size"):
                fn(5, w, torch.float32)

        ws_ni = self._ws(
            q_rows=1,
            q_dim=1,
            reserve_cp=True,
            cp_rows=4,
            main_w=6,
            idx_w=0,
            align_bytes=1,
        )
        self.assertTrue(ws_ni._reg["gm"][0] and not ws_ni._reg["gi"][0])
        with self.assertRaisesRegex(AssertionError, "gi bad region/size"):
            ws_ni.cp_gather_idx(1, 1, torch.float32)
        self.assertEqual(
            self._ws(
                q_rows=5, q_dim=4, reserve_cp=False, align_bytes=64
            )._union.numel(),
            64,
        )
        self.assertEqual(
            self._ws(
                q_rows=8, q_dim=4, reserve_cp=False, align_bytes=64
            )._union.numel(),
            64,
        )
        self.assertEqual(
            self._ws(
                q_rows=2,
                q_dim=2,
                reserve_cp=True,
                cp_rows=4,
                main_w=6,
                idx_w=3,
                align_bytes=256,
            )._union.numel(),
            512,
        )
        self.assertEqual(
            inspect.signature(PrefillWorkspace.__init__)
            .parameters["align_bytes"]
            .default,
            1 << 30,
        )

    def test_grow_only_buffer_api_device_key_capture_and_destroy(self) -> None:
        acq_buf = collective_torch.acquire_grow_only_buffer
        acq_holder = collective_torch.acquire_grow_only_u8_holder
        clr = collective_torch.clear_grow_only_buffers
        norm_key = collective_torch._normalize_buffer_device_key
        destroy_env = collective_torch.destroy_distributed_environment
        saved_state = (
            dict(collective_torch._group_map),
            collective_torch._parallelism_config,
            collective_torch._initialized,
            collective_torch._cpu_tp_broadcaster_base_path,
            collective_torch._canonical_p2p,
        )
        try:
            clr()
            # Multi-dim bf16/fp32/u8 views, reuse on shrink, growth on expand.
            bf = acq_buf(
                "cpu", "ut.bf16", (2, 3, 4), torch.bfloat16, check_capture=False
            )
            self.assertEqual(
                (tuple(bf.shape), bf.dtype, bf.is_contiguous()),
                ((2, 3, 4), torch.bfloat16, True),
            )
            bf_small = acq_buf(
                "cpu", "ut.bf16", (2, 2, 4), torch.bfloat16, check_capture=False
            )
            self.assertEqual(
                (tuple(bf_small.shape), bf_small.data_ptr()), ((2, 2, 4), bf.data_ptr())
            )
            bf_big = acq_buf(
                "cpu", "ut.bf16", (4, 3, 4), torch.bfloat16, check_capture=False
            )
            self.assertEqual(
                (tuple(bf_big.shape), bf_big.dtype, bf_big.is_contiguous()),
                ((4, 3, 4), torch.bfloat16, True),
            )

            fp = acq_buf("cpu", "ut.fp32", (3, 5), torch.float32, check_capture=False)
            fp_small = acq_buf(
                "cpu", "ut.fp32", (2, 5), torch.float32, check_capture=False
            )
            self.assertEqual(
                (tuple(fp.shape), fp.dtype, fp_small.data_ptr()),
                ((3, 5), torch.float32, fp.data_ptr()),
            )
            u2d = acq_buf("cpu", "ut.u8_2d", (3, 4), torch.uint8, check_capture=False)
            self.assertEqual(
                (tuple(u2d.shape), u2d.dtype, u2d.is_contiguous()),
                ((3, 4), torch.uint8, True),
            )

            # numel == 0 and nbytes == 0 bypass cache; negative dim / nbytes raise ValueError.
            clr()
            z_bf = acq_buf(
                "cpu", "ut.zero", (0, 4), torch.bfloat16, check_capture=False
            )
            z_fp = acq_buf(
                "cpu", "ut.zero", (2, 0, 3), torch.float32, check_capture=False
            )
            z_u8, z_h, z_g = acq_holder("cpu", "ut.zero_u8", 0, check_capture=False)
            self.assertEqual(
                (tuple(z_bf.shape), z_bf.dtype, tuple(z_fp.shape)),
                ((0, 4), torch.bfloat16, (2, 0, 3)),
            )
            self.assertTrue(
                z_u8.numel() == 0
                and z_h is None
                and z_g == 0
                and not collective_torch._GROW_ONLY_BUFFERS
            )
            with self.assertRaisesRegex(ValueError, "negative dimension"):
                acq_buf("cpu", "ut.neg", (2, -1), torch.float32, check_capture=False)
            with self.assertRaisesRegex(ValueError, "negative nbytes"):
                acq_holder("cpu", "ut.negb", -1, check_capture=False)
            with self.assertRaisesRegex(ValueError, "negative nbytes"):
                acq_holder("cpu", "ut.negb", -8, check_capture=False)[0]

            # _normalize_buffer_device_key maps bare "cuda" to active "cuda:<cur>".
            with patch.object(torch.cuda, "current_device", return_value=2):
                self.assertEqual(
                    norm_key("cuda"), (torch.device("cuda", 2), ("cuda", 2))
                )
                self.assertEqual(
                    norm_key(torch.device("cuda")),
                    (torch.device("cuda", 2), ("cuda", 2)),
                )
                self.assertEqual(
                    norm_key("cuda:2"), (torch.device("cuda", 2), ("cuda", 2))
                )
                self.assertEqual(norm_key("cpu"), (torch.device("cpu"), ("cpu", None)))

            if torch.cuda.is_available():
                cur_idx = torch.cuda.current_device()
                c1 = acq_buf(
                    "cuda", "ut.dev_alias", (2, 8), torch.float32, check_capture=False
                )
                c2 = acq_buf(
                    f"cuda:{cur_idx}",
                    "ut.dev_alias",
                    (2, 8),
                    torch.float32,
                    check_capture=False,
                )
                self.assertEqual(
                    (c1.data_ptr(), len(collective_torch._GROW_ONLY_BUFFERS)),
                    (c2.data_ptr(), 1),
                )

            # check_capture=True returns ephemeral buffers during CUDA graph capture.
            clr()
            orig_empty = torch.empty

            def _cpu_empty(*size, **kw):
                kw["device"] = torch.device("cpu")
                return orig_empty(*size, **kw)

            with ExitStack() as st:
                st.enter_context(
                    patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=True
                    )
                )
                if not torch.cuda.is_available():
                    st.enter_context(
                        patch.object(torch.cuda, "current_device", return_value=0)
                    )
                    st.enter_context(
                        patch.object(torch, "empty", side_effect=_cpu_empty)
                    )
                cu, ch, cg = acq_holder("cuda", "ut.cap.u8", 64, check_capture=True)
                cb = acq_buf(
                    "cuda", "ut.cap.bf", (2, 8), torch.bfloat16, check_capture=True
                )
                self.assertTrue(
                    cu.numel() == 64
                    and ch is None
                    and cg == -1
                    and cb.shape == (2, 8)
                    and cb.dtype == torch.bfloat16
                    and not collective_torch._GROW_ONLY_BUFFERS
                )
                _, ch_nc, cg_nc = acq_holder(
                    "cuda", "ut.cap.u8", 64, check_capture=False
                )
                self.assertTrue(
                    ch_nc is not None
                    and cg_nc == 1
                    and len(collective_torch._GROW_ONLY_BUFFERS) == 1
                )

            # destroy_distributed_environment() clears grow-only buffer pool.
            clr()
            _, dh, dg = acq_holder("cpu", "ut.destroy", 32, check_capture=False)
            ep_before = collective_torch._GROW_ONLY_CLEAR_EPOCH
            self.assertTrue(
                dh is not None and len(collective_torch._GROW_ONLY_BUFFERS) == 1
            )
            fake_ar = SimpleNamespace(destroy_all_reduce=lambda: None)
            fake_pynccl = SimpleNamespace(destroy=lambda: None)
            with patch_returns(
                torch.distributed, get_rank=0, is_initialized=False
            ), patch(
                "rtp_llm.models_py.utils.arch.is_cuda", return_value=False
            ), patch.object(
                collective_torch, "_get_all_reduce_module", return_value=fake_ar
            ), patch.object(
                collective_torch, "_get_rocm_rccl", return_value=None
            ), patch.dict(
                sys.modules,
                {
                    "librtp_compute_ops": SimpleNamespace(),
                    "rtp_llm.models_py.distributed.pynccl_cp": fake_pynccl,
                },
            ):
                destroy_env()
            self.assertTrue(
                not collective_torch._GROW_ONLY_BUFFERS
                and collective_torch._GROW_ONLY_CLEAR_EPOCH == ep_before + 1
                and dh[0].numel() == 0
                and dh[1] == dg + 1
            )
        finally:
            clr()
            collective_torch._group_map.clear()
            collective_torch._group_map.update(saved_state[0])
            (
                collective_torch._parallelism_config,
                collective_torch._initialized,
                collective_torch._cpu_tp_broadcaster_base_path,
                collective_torch._canonical_p2p,
            ) = saved_state[1:]


if __name__ == "__main__":
    unittest.main()
