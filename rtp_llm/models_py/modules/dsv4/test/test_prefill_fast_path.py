import inspect
import unittest
import weakref
from collections import namedtuple
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import dsv4_test_utils as _u
import torch
import torch.nn as nn

from rtp_llm.models_py.model_desc.deepseek_v4_model import DeepSeekV4Model
from rtp_llm.models_py.model_desc.hidden_state_capture import CaptureContext
from rtp_llm.models_py.modules.dsv4.block import Block
from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8
from rtp_llm.models_py.modules.dsv4.prefill import forward as pf
from rtp_llm.models_py.modules.dsv4.transformer import V4Transformer
from rtp_llm.ops.compute_ops import PyModelOutputs

_NOP = lambda *_a, **_k: None


def _attn_ns(cu=None, cu_d=None, pos=None, il=None, il_d=None, pl=None, pl_d=None):
    return _u.make_attn_inputs(
        cu_seqlens=cu,
        cu_seqlens_device=cu_d,
        combo_position_ids=pos,
        input_lengths=il,
        input_lengths_device=il_d,
        prefix_lengths=pl,
        prefix_lengths_device=pl_d,
    )


_FakePrefillMeta = namedtuple("_FakePrefillMeta", ["workspace"])


class _FakeAttention(AttentionFP8):
    compress_ratio = 0
    _kv_cache = None
    _block_tables_by_type = None
    _cp_ctx = None

    def _build_shared_prefill_meta(self, *_args, **_kwargs):
        return _FakePrefillMeta(workspace=None)

    def _ensure_freqs_cis_bound(self):
        return None

    def _set_prefill_meta_shared(self, meta):
        self._prefill_meta_shared = meta


class _FakeLayer(Block):
    supports_ppu_prefill_fast = False

    def __init__(self, layer_id, calls):
        nn.Module.__init__(self)
        self.layer_id = layer_id
        self.calls = calls
        self.expert_load_calls = []
        object.__setattr__(self, "attn", _FakeAttention.__new__(_FakeAttention))

    def prefill_fast_callable(self):
        return self.forward_prefill_fast

    def forward_prefill_fast(
        self,
        h,
        input_ids,
        positions,
        cu_seqlens,
        expert_load=None,
        kv_cache=None,
        block_tables_by_type=None,
    ):
        self.expert_load_calls.append(expert_load)
        self.calls.append(
            (
                "fast",
                self.layer_id,
                h.clone(),
                input_ids,
                positions,
                cu_seqlens,
                kv_cache,
                block_tables_by_type,
            )
        )
        return h + (self.layer_id + 1)

    def forward(
        self,
        h,
        input_ids,
        positions,
        cu_seqlens,
        expert_load=None,
        kv_cache=None,
        block_tables_by_type=None,
    ):
        self.expert_load_calls.append(expert_load)
        self.calls.append(
            (
                "normal",
                self.layer_id,
                h.clone(),
                input_ids,
                positions,
                cu_seqlens,
                kv_cache,
                block_tables_by_type,
            )
        )
        return h + (self.layer_id + 10)


class _FakeV4:
    set_cp_info = V4Transformer.set_cp_info
    _write_mtp_hidden_buffer = V4Transformer._write_mtp_hidden_buffer

    def __init__(self):
        self.calls = []
        self.fp8_kv_cache = True
        self.hc_mult = 1
        self.capture_aux_hidden_layer_ids = ()
        self.layers = [_FakeLayer(0, self.calls), _FakeLayer(1, self.calls)]
        self._cp_info = None
        self._cp_size = 1
        self._cp_rank = 0
        self._kv_cache_sharded = False
        self._prefill_ws_q_rows = 0
        self._prefill_ws_q_dim = 0
        self._prefill_ws_full_rows = 0
        self._prefill_ws_main_w = 0
        self._prefill_ws_idx_w = 0
        self._dsv4_prefill_fast_layer_calls = None
        self._dsv4_prefill_fast_layer_calls_ready = True
        self._mtp_hidden_buffer = None
        self._mtp_last_hidden_buffer = None
        self._mtp_hidden_valid_tokens = 0
        self.aux_captures = []
        self.norm = lambda h: h + 100

    def _propagate_cp_ctx(self, cp_ctx):
        self.cp_ctx = cp_ctx

    def embed(self, input_ids):
        return torch.stack((input_ids.float(), input_ids.float() + 0.5), dim=-1)

    def _embed(self, input_ids):
        return self.embed(input_ids)

    def _hc_head_reduce(self, h):
        self.calls.append(("head_reduce", h.clone()))
        return h.squeeze(-2)

    def capture_aux_hidden(self, layer_id, hidden):
        self.aux_captures.append((layer_id, hidden.clone()))


class PrefillFastPathTest(unittest.TestCase):
    def _run_forward_prefill_with(self, attn, device="cpu", ids=None):
        ids = _u.i64([3, 4, 5, 6], device) if ids is None else ids
        fl = Mock(
            return_value=PyModelOutputs(torch.zeros(ids.numel(), 2, device=device))
        )
        inp = SimpleNamespace(
            attention_inputs=attn, input_ids=ids, expert_token_counts=None
        )
        with patch.multiple(
            pf,
            set_cp_info=_NOP,
            primary_attention_inputs=lambda *_a: attn,
            build_block_tables_batched=lambda *_a, **_k: {},
            forward_layers=fl,
        ):
            pf.forward_prefill(object(), None, None, inp)
        return fl

    def _forwarded_cu_seqlens(self, fl):
        sig = inspect.signature(pf.forward_layers)
        return sig.bind(*fl.call_args.args, **fl.call_args.kwargs).arguments[
            "cu_seqlens"
        ]

    def _forward_prefill_cu_seqlens(self, attn):
        ids = torch.arange(attn.combo_position_ids.numel(), dtype=torch.long)
        return self._run_forward_prefill_with(attn, ids=ids).call_args.args[4]

    def test_forward_prefill_cu_seqlens_and_capture_forwarding(self):
        v4, host_cu = object(), _u.i32([0, 2])
        ah = _attn_ns(
            host_cu,
            _u.i32([0, 1]),
            _u.i64([0, 1]),
            _u.i32([2]),
            _u.i32([2]),
            _u.i32([0]),
        )
        inp = SimpleNamespace(
            input_ids=_u.i64([3, 4]), attention_inputs=ah, expert_token_counts=None
        )
        fl = Mock(return_value=PyModelOutputs(torch.zeros(2, 2)))
        with patch.multiple(
            pf,
            primary_attention_inputs=lambda *_a: ah,
            set_cp_info=_NOP,
            build_block_tables_batched=_NOP,
            forward_layers=fl,
        ):
            for cc in (None, object()):
                pf.forward_prefill(v4, None, None, inp, capture_context=cc)
                self.assertIs(fl.call_args.kwargs["capture_context"], cc)
                self.assertIs(fl.call_args.args[4], host_cu)

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cu_d, il_d = _u.i32([0, 2, 5, 99], dev), _u.i32([2, 3], dev)
        sel = self._forward_prefill_cu_seqlens(
            _attn_ns(None, cu_d, torch.arange(5), _u.i32([2, 3]), il_d)
        )
        self.assertEqual(sel.device.type, "cpu")
        _u.close(sel, _u.i32([0, 2, 5]))
        e32 = torch.empty(0, dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "requires at least 3"):
            self._forward_prefill_cu_seqlens(
                _attn_ns(e32, _u.i32([0, 2]), torch.arange(5), _u.i32([2, 3]))
            )
        p4 = _u.i64([0, 1, 0, 1])
        rec = self._forwarded_cu_seqlens(
            self._run_forward_prefill_with(
                _attn_ns(e32, _u.i32([0, 2, 4]), p4), device=dev
            )
        )
        self.assertEqual((rec.numel(), rec.device.type), (3, "cpu"))
        _u.close(rec, _u.i32([0, 2, 4]))
        with self.assertRaisesRegex(RuntimeError, "no non-empty input_lengths"):
            self._run_forward_prefill_with(_attn_ns(None, None, p4))

    def test_prefill_capture_output_contract(self):
        from rtp_llm.models_py.modules.dsv4.ppu.prefill import (
            forward as ppu_prefill_forward,
        )

        # One case per distinct boundary, not a backend x MTP x capture product.
        for forward, mtp_mode, capture_mode in (
            (pf, "none", "disabled"),
            (pf, "none", "success"),
            (pf, "none", "missing_layer"),
            (pf, "none", "fatal_final"),
            (ppu_prefill_forward, "fixed", "success"),
            (ppu_prefill_forward, "temporary", "success"),
            (ppu_prefill_forward, "temporary", "disabled"),
            (ppu_prefill_forward, "temporary", "layer_error"),
            (ppu_prefill_forward, "temporary", "fatal_final"),
        ):
            with self.subTest(
                backend=forward.__name__, mtp=mtp_mode, capture=capture_mode
            ):
                v4 = _FakeV4()
                v4._prefill_ws_q_rows = 2
                v4._prefill_ws_q_dim = 4
                v4.hc_mult = 2
                v4._hc_head_reduce = lambda h: h.mean(dim=-2)
                norm = Mock(wraps=v4.norm)
                if forward is ppu_prefill_forward:
                    v4._norm = norm
                else:
                    v4.norm = norm
                v4._mtp_hidden_valid_tokens = 1
                fixed_buffer = (
                    None
                    if mtp_mode == "none"
                    else torch.full((1 if mtp_mode == "temporary" else 4, 4), -7.0)
                )
                v4._mtp_hidden_buffer = fixed_buffer
                input_ids = torch.tensor([3, 4])
                embedded = v4.embed(input_ids)
                canonical = embedded + 121
                attn = _attn_ns(
                    cu=torch.tensor([0, 2], dtype=torch.int32),
                    il=torch.tensor([2], dtype=torch.int32),
                    pl=torch.tensor([7], dtype=torch.int32),
                    pos=torch.tensor([7, 8]),
                )
                inputs = SimpleNamespace(
                    input_ids=input_ids, attention_inputs=attn, expert_token_counts=None
                )
                fatal_error = MemoryError("canonical final failure")
                workspace_refs = []
                workspace_type = forward.PrefillWorkspace
                original_cat = torch.cat
                pack_calls = []

                def make_workspace(device, **kwargs):
                    workspace = workspace_type(device, align_bytes=1, **kwargs)
                    workspace_refs.extend(
                        (weakref.ref(workspace), weakref.ref(workspace._union))
                    )
                    return workspace

                def assert_workspace_alive():
                    self.assertEqual(len(workspace_refs), 2)
                    for ref in workspace_refs:
                        self.assertIsNotNone(ref())
                    for layer in v4.layers:
                        self.assertIsNone(layer.attn._prefill_meta_shared)

                def pack(tensors, dim):
                    assert_workspace_alive()
                    norm.assert_called_once()
                    torch.testing.assert_close(tensors[-1], canonical)
                    pack_calls.append(dim)
                    return original_cat(tensors, dim=dim)

                def canonical_layer(hidden, residual):
                    self.assertIsNone(residual)
                    self.assertEqual(tuple(hidden.shape), (2, 2, 2))
                    if capture_mode == "layer_error":
                        raise ValueError("capture failure")
                    return DeepSeekV4Model._capture_canonical_layer(
                        None, hidden, residual
                    )

                def canonical_final_hook(hidden, residual):
                    assert_workspace_alive()
                    norm.assert_called_once()
                    self.assertIsNone(residual)
                    torch.testing.assert_close(hidden, canonical)
                    if capture_mode == "fatal_final":
                        raise fatal_error
                    return DeepSeekV4Model._capture_canonical_final(
                        None, hidden, residual
                    )

                canonical_final = Mock(wraps=canonical_final_hook)
                capture = CaptureContext.configured(
                    [1, 0, 2] if capture_mode == "missing_layer" else [1, 0],
                    canonical_layer,
                    canonical_final,
                ).for_forward(capture_mode != "disabled")
                # Real forward, metadata cleanup, workspace and CaptureContext;
                # shrink only workspace alignment and observe the real pack call.
                with (
                    patch.object(forward, "PrefillWorkspace", make_workspace),
                    patch.object(torch, "cat", pack),
                    (
                        self.assertRaises(MemoryError)
                        if capture_mode == "fatal_final"
                        else nullcontext()
                    ) as raised,
                ):
                    outputs = forward.forward_prefill(
                        v4, None, None, inputs, capture_context=capture
                    )
                norm.assert_called_once()
                self.assertEqual(pack_calls, [-1] if capture_mode == "success" else [])
                self.assertEqual(len(workspace_refs), 2)
                for ref in workspace_refs:
                    self.assertIsNone(ref())
                self.assertEqual(
                    [(call[0], call[1]) for call in v4.calls],
                    [("normal", 0), ("normal", 1)],
                )
                self.assertEqual(
                    canonical_final.call_count, int(capture_mode != "disabled")
                )
                if capture_mode == "fatal_final":
                    self.assertIs(raised.exception, fatal_error)
                    self.assertIs(v4._mtp_hidden_buffer, fixed_buffer)
                    if mtp_mode == "temporary":
                        self.assertEqual(v4._mtp_hidden_valid_tokens, 1)
                        torch.testing.assert_close(
                            fixed_buffer, torch.full((1, 4), -7.0)
                        )
                    continue
                self.assertIs(type(outputs), PyModelOutputs)
                torch.testing.assert_close(outputs.hidden_states, canonical)
                if capture_mode == "success":
                    torch.testing.assert_close(
                        outputs.captured_hidden_states,
                        torch.cat([embedded + 21, embedded + 10, canonical], dim=-1),
                    )
                    self.assertIsNone(outputs.capture_error)
                else:
                    self.assertIsNone(outputs.captured_hidden_states)
                    if capture_mode == "layer_error":
                        self.assertEqual(
                            outputs.capture_error, "ValueError: capture failure"
                        )
                    elif capture_mode == "missing_layer":
                        self.assertIn(
                            "did not visit configured layers [2]",
                            outputs.capture_error,
                        )
                    else:
                        self.assertIsNone(outputs.capture_error)
                self.assertIs(v4._mtp_hidden_buffer, fixed_buffer)
                if mtp_mode == "temporary":
                    torch.testing.assert_close(
                        outputs.mtp_target_hidden_states,
                        (embedded + 21).repeat(1, 2),
                    )
                    self.assertEqual(v4._mtp_hidden_valid_tokens, 1)
                    torch.testing.assert_close(fixed_buffer, torch.full((1, 4), -7.0))
                else:
                    self.assertIsNone(outputs.mtp_target_hidden_states)
                    if mtp_mode == "fixed":
                        target = DeepSeekV4Model.get_mtp_target_hidden_states(
                            SimpleNamespace(v4=v4), 2
                        )
                        torch.testing.assert_close(target, (embedded + 21).repeat(1, 2))
                        self.assertEqual(v4._mtp_hidden_valid_tokens, 2)
                        torch.testing.assert_close(
                            fixed_buffer[2:], torch.full((2, 4), -7.0)
                        )

    def test_expert_load_views_follow_each_input_in_normal_and_cached_paths(self):
        for fast in (False, True):
            v4 = _FakeV4()
            v4._dsv4_prefill_fast_layer_calls_ready = not fast
            batches = [torch.zeros((2, 4), dtype=torch.int32) for _ in range(2)] + [
                None
            ]
            with (
                self.subTest(fast=fast),
                patch.object(pf, "PrefillWorkspace"),
                patch.object(pf, "build_and_propagate_prefill_meta_fp8"),
                patch.object(pf, "clear_prefill_meta_shared_fp8"),
            ):
                for expert_token_counts in batches:
                    v4.calls.clear()
                    pf.forward_layers(
                        v4,
                        None,
                        torch.tensor([3, 4]),
                        torch.tensor([7, 8]),
                        torch.tensor([0, 2]),
                        None,
                        expert_token_counts=expert_token_counts,
                    )
                    expected_kind = "fast" if fast else "normal"
                    self.assertEqual(
                        [c[0] for c in v4.calls],
                        [expected_kind, expected_kind, "head_reduce"],
                    )
                    for layer_id, layer in enumerate(v4.layers):
                        context = layer.expert_load_calls[-1]
                        if expert_token_counts is None:
                            self.assertIsNone(context)
                        else:
                            self.assertEqual(
                                context.expert_token_counts.data_ptr(),
                                expert_token_counts[layer_id].data_ptr(),
                            )


if __name__ == "__main__":
    unittest.main()
