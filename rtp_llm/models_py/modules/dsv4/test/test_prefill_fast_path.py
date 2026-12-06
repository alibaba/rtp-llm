import inspect
import unittest
import weakref
from collections import namedtuple
from contextlib import nullcontext
from contextvars import Context, copy_context
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn as nn

import rtp_llm.models_py.model_desc.deepseek_v4_model as model_module
import rtp_llm.models_py.modules.dsv4.transformer as transformer_module
from rtp_llm.models_py.model_desc.deepseek_v4_model import DeepSeekV4Model
from rtp_llm.models_py.model_desc.hidden_state_capture import CaptureContext
from rtp_llm.models_py.modules.base.common.embedding import EmbeddingTorch
from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4.block import Block
from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8
from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
    FlashInferSparseMlaWorkspace,
)
from rtp_llm.models_py.modules.dsv4.prefill import forward as prefill_forward
from rtp_llm.models_py.modules.dsv4.transformer import (
    ShardedEmbeddingTorch,
    V4Args,
    V4Transformer,
)
from rtp_llm.models_py.utils import profiler as moe_profiler
from rtp_llm.ops.compute_ops import PyModelOutputs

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


class _RealMetaAttention(AttentionFP8):
    compress_ratio = 0
    rope_head_dim = 2
    window_size = 4
    _cp_ctx = None

    def _build_swa_prefill_meta_varlen(self, **_kwargs):
        return None

    def _ensure_freqs_cis_bound(self):
        return None


class _FakeLayer(Block):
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
        self._mtp_hidden_buffer = None
        self._mtp_last_hidden_buffer = None
        self.capture_aux_hidden_layer_ids: tuple[int, ...] = ()
        self.aux_captures: list[tuple[int, torch.Tensor]] = []
        self.norm = lambda h: h + 100

    def _propagate_cp_ctx(self, cp_ctx):
        self.cp_ctx = cp_ctx

    def embed(self, input_ids):
        return torch.stack((input_ids.float(), input_ids.float() + 0.5), dim=-1)

    def _hc_head_reduce(self, h):
        self.calls.append(("head_reduce", h.clone()))
        return h.squeeze(-2)

    def capture_aux_hidden(self, layer_id, hidden):
        self.aux_captures.append((layer_id, hidden.clone()))


class _PrefillForwardTestBase(unittest.TestCase):
    def _run_forward_prefill_with(self, attn, device="cpu"):
        inputs = SimpleNamespace(
            attention_inputs=attn,
            input_ids=torch.tensor([3, 4, 5, 6], dtype=torch.long, device=device),
            expert_token_counts=None,
        )
        with patch.object(prefill_forward, "set_cp_info"), patch.object(
            prefill_forward, "primary_attention_inputs", return_value=attn
        ), patch.object(
            prefill_forward, "build_block_tables_batched", return_value={}
        ), patch.object(
            prefill_forward,
            "forward_layers",
            return_value=PyModelOutputs(torch.zeros(4, 2, device=device)),
        ) as forward_layers:
            prefill_forward.forward_prefill(
                _FakeV4(),
                None,
                None,
                inputs,
            )
        return forward_layers

    def _forwarded_cu_seqlens(self, forward_layers):
        bound = inspect.signature(prefill_forward.forward_layers).bind(
            *forward_layers.call_args.args, **forward_layers.call_args.kwargs
        )
        return bound.arguments["cu_seqlens"]

    def _forward_prefill_cu_seqlens(self, attn):
        input_ids = torch.arange(attn.combo_position_ids.numel(), dtype=torch.long)
        inputs = SimpleNamespace(
            input_ids=input_ids, attention_inputs=attn, expert_token_counts=None
        )

        with patch.object(
            prefill_forward, "primary_attention_inputs", return_value=attn
        ), patch.object(prefill_forward, "set_cp_info"), patch.object(
            prefill_forward, "build_block_tables_batched", return_value=None
        ), patch.object(
            prefill_forward,
            "forward_layers",
            return_value=PyModelOutputs(torch.zeros(input_ids.numel(), 2)),
        ) as forward_layers:
            prefill_forward.forward_prefill(
                _FakeV4(),
                None,
                None,
                inputs,
            )

        return forward_layers.call_args.args[4]

    def test_last_hidden_by_request_handles_empty_flat_input(self):
        flat = torch.empty((0, 2))
        result = prefill_forward._last_hidden_by_request(flat, torch.tensor([0]), None)
        self.assertEqual(tuple(result.shape), (0, 2))

    def test_cu_seqlens_device_fallback_keeps_cpu_boundaries(self):
        attn = SimpleNamespace(
            cu_seqlens=torch.empty(0, dtype=torch.int32),
            cu_seqlens_device=torch.tensor([0, 2], dtype=torch.int32),
            input_lengths=torch.tensor([2], dtype=torch.int32),
            input_lengths_device=torch.tensor([2], dtype=torch.int32),
            combo_position_ids=torch.tensor([0, 1], dtype=torch.long),
            prefix_lengths=torch.tensor([0], dtype=torch.int32),
            prefix_lengths_device=torch.tensor([0], dtype=torch.int32),
        )
        cu_seqlens = self._forward_prefill_cu_seqlens(attn)
        self.assertEqual(cu_seqlens.device, torch.device("cpu"))
        self.assertEqual(cu_seqlens.tolist(), [0, 2])


class PrefillFastPathTest(_PrefillForwardTestBase):
    def test_prefill_capture_output_contract(self):
        from rtp_llm.models_py.modules.dsv4.ppu.prefill import (
            forward as ppu_prefill_forward,
        )

        # One case per distinct boundary, not a backend x MTP x capture product.
        for forward, mtp_mode, capture_mode in (
            (prefill_forward, "none", "disabled"),
            (prefill_forward, "none", "success"),
            (prefill_forward, "none", "missing_layer"),
            (prefill_forward, "none", "fatal_final"),
            (ppu_prefill_forward, "fixed", "success"),
            (ppu_prefill_forward, "temporary", "success"),
            (ppu_prefill_forward, "temporary", "disabled"),
            (ppu_prefill_forward, "temporary", "layer_error"),
            (ppu_prefill_forward, "temporary", "fatal_final"),
        ):
            with self.subTest(backend=forward.__name__, mtp=mtp_mode, capture=capture_mode):
                v4 = _FakeV4()
                v4._prefill_ws_q_rows = 2
                v4._prefill_ws_q_dim = 4
                v4.hc_mult = 2
                v4._hc_head_reduce = lambda h: h.mean(dim=-2)
                norm = Mock(wraps=v4.norm)
                if forward is ppu_prefill_forward:
                    # These fixture layers have no PPU fast callable.
                    v4._dsv4_prefill_fast_layer_calls = None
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
                attn = SimpleNamespace(
                    cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
                    cu_seqlens_device=None,
                    input_lengths=torch.tensor([2], dtype=torch.int32),
                    input_lengths_device=None,
                    prefix_lengths=torch.tensor([7], dtype=torch.int32),
                    prefix_lengths_device=None,
                    combo_position_ids=torch.tensor([7, 8]),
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
                    return DeepSeekV4Model._capture_canonical_layer(None, hidden, residual)

                def canonical_final_hook(hidden, residual):
                    assert_workspace_alive()
                    norm.assert_called_once()
                    self.assertIsNone(residual)
                    torch.testing.assert_close(hidden, canonical)
                    if capture_mode == "fatal_final":
                        raise fatal_error
                    return DeepSeekV4Model._capture_canonical_final(None, hidden, residual)

                canonical_final = Mock(wraps=canonical_final_hook)
                capture = CaptureContext.configured(
                    [1, 0, 2] if capture_mode == "missing_layer" else [1, 0],
                    canonical_layer,
                    canonical_final,
                ).for_forward(capture_mode != "disabled")
                # Real forward, metadata cleanup, workspace and CaptureContext;
                # shrink only workspace alignment and observe the real pack call.
                with patch.object(
                    forward, "PrefillWorkspace", make_workspace
                ), patch.dict(
                    forward.os.environ, {"DSV4_PREFILL_FAST_PATH": "0"}
                ), patch.object(torch, "cat", pack), (
                    self.assertRaises(MemoryError)
                    if capture_mode == "fatal_final"
                    else nullcontext()
                ) as raised:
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
                        torch.testing.assert_close(fixed_buffer, torch.full((1, 4), -7.0))
                    continue
                self.assertIsInstance(outputs, PyModelOutputs)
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
                            "did not visit configured layers [2]", outputs.capture_error
                        )
                    else:
                        self.assertIsNone(outputs.capture_error)
                self.assertIs(v4._mtp_hidden_buffer, fixed_buffer)
                if mtp_mode == "temporary":
                    torch.testing.assert_close(
                        outputs.mtp_target_hidden_states, (embedded + 21).repeat(1, 2)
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

    def test_capture_ranges_survive_fast_path_suppression(self):
        for ranges_enabled, outer_disabled, fail_capture in (
            (True, False, False),
            (False, False, False),
            (True, True, False),
            (True, False, True),
        ):
            with self.subTest(
                ranges_enabled=ranges_enabled,
                outer_disabled=outer_disabled,
                fail_capture=fail_capture,
            ):
                v4 = _FakeV4()
                hook_gates = []

                def capture_layer(hidden, residual):
                    hook_gates.append(_profiler.record_function_ranges_enabled())
                    if fail_capture:
                        raise RuntimeError("capture failure")
                    return hidden.mean(dim=-2)

                plan = CaptureContext.configured(
                    [1, 0], capture_layer, lambda hidden, residual: hidden
                )
                model = DeepSeekV4Model.__new__(DeepSeekV4Model)
                nn.Module.__init__(model)
                model.v4 = v4
                model._v4_args = SimpleNamespace(stage_plan=None)
                model.kv_cache = object()
                model.parallelism_config = SimpleNamespace()
                model._capture_context = plan
                inputs = SimpleNamespace(
                    input_ids=torch.tensor([3, 4]),
                    attention_inputs=SimpleNamespace(
                        is_prefill=True,
                        cu_seqlens=torch.tensor([0, 2]),
                        cu_seqlens_device=None,
                        input_lengths=torch.tensor([2]),
                        input_lengths_device=None,
                        prefix_lengths=torch.tensor([7]),
                        prefix_lengths_device=None,
                        combo_position_ids=torch.tensor([7, 8]),
                    ),
                    capture_hidden_states=True,
                    expert_token_counts=None,
                )

                def forward_prefill(v4, kv_cache, parallelism, inputs, **kwargs):
                    return prefill_forward.forward_prefill(
                        v4, None, parallelism, inputs, **kwargs
                    )

                with patch.object(
                    _profiler, "_RANGES_ENABLED", ranges_enabled
                ), patch.dict(
                    prefill_forward.os.environ, {"DSV4_PREFILL_FAST_PATH": "1"}
                ), patch.object(
                    prefill_forward, "PrefillWorkspace"
                ), patch.object(
                    prefill_forward, "build_and_propagate_prefill_meta_fp8"
                ), patch.object(
                    prefill_forward, "clear_prefill_meta_shared_fp8"
                ), patch.object(
                    model_module,
                    "primary_attention_inputs",
                    return_value=inputs.attention_inputs,
                ), patch.object(
                    model_module, "forward_prefill", side_effect=forward_prefill
                ), torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU]
                ) as prof:
                    with (
                        _profiler.disable_record_function_ranges()
                        if outer_disabled
                        else nullcontext()
                    ):
                        result = model.forward(inputs)
                    self.assertTrue(moe_profiler.record_function_ranges_enabled())
                events = [
                    e
                    for e in prof.events()
                    if e.name.startswith("hidden_state_capture.")
                ]
                expected_names = []
                if ranges_enabled and not outer_disabled:
                    expected_names = ["hidden_state_capture.layer(layer=0)"]
                    if not fail_capture:
                        expected_names += [
                            "hidden_state_capture.layer(layer=1)",
                            "hidden_state_capture.pack",
                        ]
                self.assertEqual([e.name for e in events], expected_names)
                self.assertTrue(all(not e.is_user_annotation for e in events))
                self.assertTrue(hook_gates)
                self.assertFalse(any(hook_gates))
                embedded = v4.embed(torch.tensor([3, 4]))
                torch.testing.assert_close(result.hidden_states, embedded + 103)
                if fail_capture:
                    self.assertIsNone(result.captured_hidden_states)
                    self.assertEqual(result.capture_error, "RuntimeError: capture failure")
                else:
                    self.assertIsNone(result.capture_error)
                    torch.testing.assert_close(
                        result.captured_hidden_states,
                        torch.cat([embedded + 3, embedded + 1, embedded + 103], dim=-1),
                    )

    def test_expert_load_views_follow_each_input_in_normal_and_cached_paths(self):
        for fast in ("0", "1"):
            v4 = _FakeV4()
            batches = [torch.zeros((2, 4), dtype=torch.int32) for _ in range(2)] + [
                None
            ]
            with self.subTest(fast=fast), patch.dict(
                prefill_forward.os.environ, {"DSV4_PREFILL_FAST_PATH": fast}
            ), patch.object(
                prefill_forward, "PrefillWorkspace"
            ), patch.object(
                prefill_forward, "build_and_propagate_prefill_meta_fp8"
            ), patch.object(
                prefill_forward, "clear_prefill_meta_shared_fp8"
            ):
                for expert_token_counts in batches:
                    prefill_forward.forward_layers(
                        v4,
                        None,
                        torch.tensor([3, 4]),
                        torch.tensor([7, 8]),
                        torch.tensor([0, 2]),
                        None,
                        expert_token_counts=expert_token_counts,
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

    def test_fast_forward_keeps_layer_ranges_with_nested_ranges_disabled(self):
        v4 = _FakeV4()
        with patch.object(_profiler, "_RANGES_ENABLED", True), patch.dict(
            prefill_forward.os.environ, {"DSV4_PREFILL_FAST_PATH": "1"}
        ), patch.object(
            prefill_forward, "PrefillWorkspace"
        ), patch.object(
            prefill_forward, "build_and_propagate_prefill_meta_fp8"
        ), patch.object(
            prefill_forward, "clear_prefill_meta_shared_fp8"
        ), torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            result = prefill_forward.forward_layers(
                v4,
                kv_cache=None,
                input_ids=torch.tensor([3, 4]),
                positions=torch.tensor([7, 8]),
                cu_seqlens=torch.tensor([0, 2]),
                block_tables_by_type=None,
                expert_token_counts=None,
            )

        self.assertEqual(
            [call[0] for call in v4.calls], ["fast", "fast", "head_reduce"]
        )
        torch.testing.assert_close(
            result.hidden_states, torch.tensor([[106.0, 106.5], [107.0, 107.5]])
        )
        layers = [
            event for event in prof.events() if event.name.startswith("forward(layer=")
        ]
        self.assertEqual(
            [event.name for event in layers], ["forward(layer=0)", "forward(layer=1)"]
        )
        self.assertTrue(all(not event.is_user_annotation for event in layers))

    def test_workspace_is_allocated_before_cp_setup_and_embedding(self):
        v4 = _FakeV4()
        events = []
        original_embed = v4.embed

        def make_workspace(*args, **kwargs):
            events.append("workspace")
            return object()

        def propagate_cp(cp_ctx):
            events.append("propagate_cp")

        def embed(input_ids):
            events.append("embed")
            return original_embed(input_ids)

        with patch.object(
            prefill_forward, "PrefillWorkspace", side_effect=make_workspace
        ), patch.object(
            v4, "_propagate_cp_ctx", side_effect=propagate_cp
        ), patch.object(
            v4, "embed", side_effect=embed
        ), patch.object(
            prefill_forward, "build_and_propagate_prefill_meta_fp8"
        ), patch.object(
            prefill_forward, "clear_prefill_meta_shared_fp8"
        ):
            prefill_forward.forward_layers(
                v4,
                kv_cache=None,
                input_ids=torch.tensor([3, 4], dtype=torch.long),
                positions=torch.tensor([7, 8], dtype=torch.long),
                cu_seqlens=torch.tensor([0, 2], dtype=torch.long),
                block_tables_by_type=None,
                expert_token_counts=None,
            )

        self.assertEqual(events, ["workspace", "propagate_cp", "embed"])

    def test_prefill_cu_seqlens_keeps_framework_metadata(self):
        existing = torch.tensor([0, 2, 5], dtype=torch.int32)

        resolved = prefill_forward._resolve_prefill_cu_seqlens(
            existing,
            torch.tensor([9], dtype=torch.int32),
            torch.device("cpu"),
        )

        self.assertIs(resolved, existing)
        self.assertEqual(resolved.dtype, existing.dtype)

    def test_prefill_cu_seqlens_uses_requested_device(self):
        resolved = prefill_forward._resolve_prefill_cu_seqlens(
            torch.tensor([0, 2, 5], dtype=torch.int32),
            None,
            torch.device("meta"),
        )

        self.assertEqual(resolved.device.type, "meta")

    def test_prefill_cu_seqlens_normalizes_existing_int64_metadata(self):
        resolved = prefill_forward._resolve_prefill_cu_seqlens(
            torch.tensor([0, 2, 5], dtype=torch.int64),
            None,
            torch.device("cpu"),
        )

        self.assertEqual(resolved.dtype, torch.int32)
        self.assertTrue(resolved.is_contiguous())
        torch.testing.assert_close(resolved, torch.tensor([0, 2, 5], dtype=torch.int32))

    def test_prefill_cu_seqlens_rejects_missing_or_short_metadata(self):
        for cu_seqlens in (
            None,
            torch.empty(0, dtype=torch.int32),
            torch.tensor([0], dtype=torch.int64),
        ):
            for input_lengths in (None, torch.empty(0, dtype=torch.int32)):
                with self.subTest(
                    cu_seqlens=cu_seqlens, input_lengths=input_lengths
                ), self.assertRaisesRegex(RuntimeError, "no usable cu_seqlens"):
                    prefill_forward._resolve_prefill_cu_seqlens(
                        cu_seqlens, input_lengths=input_lengths
                    )

    def test_prefill_cu_seqlens_rebuilds_placeholders_from_input_lengths(self):
        for cu_seqlens in (
            None,
            torch.empty(0, dtype=torch.int32),
            torch.tensor([0], dtype=torch.int64),
        ):
            for lengths, expected in (([2, 0, 3], [0, 2, 2, 5]), ([0], [0, 0])):
                with self.subTest(cu_seqlens=cu_seqlens, lengths=lengths):
                    input_lengths = torch.tensor(lengths, dtype=torch.int64)
                    resolved = prefill_forward._resolve_prefill_cu_seqlens(
                        cu_seqlens, input_lengths
                    )
                    self.assertEqual(resolved.device, input_lengths.device)
                    self.assertEqual(resolved.dtype, torch.int32)
                    self.assertTrue(resolved.is_contiguous())
                    torch.testing.assert_close(
                        resolved, torch.tensor(expected, dtype=torch.int32)
                    )

    def test_disable_record_function_ranges_is_scoped(self):
        calls = []

        def fake_record_function(name):
            calls.append(name)
            return nullcontext()

        with patch.object(_profiler, "_RANGES_ENABLED", True), patch.object(
            torch.profiler, "record_function", fake_record_function
        ):
            with _profiler.record_function_range("before"):
                pass
            with _profiler.disable_record_function_ranges():
                with _profiler.record_function_range("disabled"):
                    pass
                with moe_profiler.record_function_range("generic_moe_disabled"):
                    pass
                with _profiler.disable_record_function_ranges():
                    with _profiler.record_function_range("nested_disabled"):
                        pass
            with _profiler.record_function_range("after"):
                pass

        self.assertEqual(calls, ["before", "after"])

    def test_shared_record_function_ranges_restore_after_nested_exceptions(self):
        def assert_ranges_enabled(expected):
            self.assertEqual(_profiler.record_function_ranges_enabled(), expected)
            self.assertEqual(moe_profiler.record_function_ranges_enabled(), expected)

        for outer, inner in (
            (_profiler, moe_profiler),
            (moe_profiler, _profiler),
        ):
            with self.subTest(outer=outer.__name__), patch.object(
                _profiler, "_RANGES_ENABLED", True
            ):
                assert_ranges_enabled(True)
                with self.assertRaisesRegex(RuntimeError, "outer failure"):
                    with outer.disable_record_function_ranges():
                        assert_ranges_enabled(False)
                        with self.assertRaisesRegex(RuntimeError, "inner failure"):
                            with inner.disable_record_function_ranges():
                                assert_ranges_enabled(False)
                                raise RuntimeError("inner failure")
                        assert_ranges_enabled(False)
                        with inner.disable_record_function_ranges():
                            assert_ranges_enabled(False)
                        assert_ranges_enabled(False)
                        raise RuntimeError("outer failure")
                assert_ranges_enabled(True)

    def test_shared_record_function_ranges_are_context_local(self):
        def assert_ranges_enabled(expected):
            self.assertEqual(_profiler.record_function_ranges_enabled(), expected)
            self.assertEqual(moe_profiler.record_function_ranges_enabled(), expected)

        def disable_in_isolated_context():
            assert_ranges_enabled(True)
            with self.assertRaisesRegex(RuntimeError, "isolated failure"):
                with moe_profiler.disable_record_function_ranges():
                    assert_ranges_enabled(False)
                    raise RuntimeError("isolated failure")
            assert_ranges_enabled(True)

        def nest_in_inherited_context():
            assert_ranges_enabled(False)
            with _profiler.disable_record_function_ranges():
                assert_ranges_enabled(False)
            assert_ranges_enabled(False)

        with patch.object(_profiler, "_RANGES_ENABLED", True):
            assert_ranges_enabled(True)
            enabled_context = copy_context()
            fresh_context = Context()
            with _profiler.disable_record_function_ranges():
                disabled_context = copy_context()
                assert_ranges_enabled(False)
                for context in (enabled_context, fresh_context):
                    context.run(disable_in_isolated_context)
                    assert_ranges_enabled(False)
                disabled_context.run(nest_in_inherited_context)
                assert_ranges_enabled(False)
            assert_ranges_enabled(True)
            disabled_context.run(nest_in_inherited_context)
            assert_ranges_enabled(True)
            enabled_context.run(assert_ranges_enabled, True)
            fresh_context.run(assert_ranges_enabled, True)

    def test_disabled_record_function_range_uses_reusable_noop_context(self):
        with patch.object(_profiler, "_RANGES_ENABLED", True):
            with _profiler.disable_record_function_ranges():
                ctx1 = _profiler.record_function_range("disabled_1")
                ctx2 = _profiler.record_function_range("disabled_2")

        self.assertIs(ctx1, _profiler._NOOP_RECORD_FUNCTION_RANGE)
        self.assertIs(ctx2, _profiler._NOOP_RECORD_FUNCTION_RANGE)
        with ctx1:
            pass

    def test_fast_path_is_default_on(self):
        class FakeBlock(Block):
            pass

        class FakeAttention(AttentionFP8):
            pass

        class FakeV4:
            fp8_kv_cache = True
            layers = [FakeBlock.__new__(FakeBlock)]

        object.__setattr__(
            FakeV4.layers[0], "attn", FakeAttention.__new__(FakeAttention)
        )

        with patch.dict(prefill_forward.os.environ, {}, clear=True):
            self.assertTrue(
                prefill_forward._prefill_fast_path_enabled(
                    FakeV4(), prepare_hidden_fn=None
                )
            )

    def test_fast_path_layer_calls_are_cached_but_env_gated(self):
        v4 = _FakeV4()

        with patch.dict(prefill_forward.os.environ, {}, clear=True):
            layer_calls = prefill_forward._prefill_fast_path_layer_calls(v4)
            self.assertEqual(len(layer_calls), 2)
            self.assertIs(
                layer_calls, prefill_forward._prefill_fast_path_layer_calls(v4)
            )
            self.assertTrue(
                prefill_forward._prefill_fast_path_enabled(
                    v4, prepare_hidden_fn=None, layer_calls=layer_calls
                )
            )

        with patch.dict(
            prefill_forward.os.environ,
            {"DSV4_PREFILL_FAST_PATH": "0"},
            clear=True,
        ):
            self.assertFalse(
                prefill_forward._prefill_fast_path_enabled(
                    v4, prepare_hidden_fn=None, layer_calls=layer_calls
                )
            )

    def test_fast_path_can_be_disabled(self):
        class FakeBlock(Block):
            pass

        class FakeAttention(AttentionFP8):
            pass

        class FakeV4:
            fp8_kv_cache = True
            layers = [FakeBlock.__new__(FakeBlock)]

        object.__setattr__(
            FakeV4.layers[0], "attn", FakeAttention.__new__(FakeAttention)
        )

        with patch.dict(
            prefill_forward.os.environ,
            {"DSV4_PREFILL_FAST_PATH": "0"},
            clear=True,
        ):
            self.assertFalse(
                prefill_forward._prefill_fast_path_enabled(
                    FakeV4(), prepare_hidden_fn=None
                )
            )

    def test_fast_path_fails_closed_for_unsupported_contexts(self):
        class FakeBlock(Block):
            pass

        class FakeAttention(AttentionFP8):
            pass

        class FakeV4:
            fp8_kv_cache = True
            layers = [FakeBlock.__new__(FakeBlock)]

        object.__setattr__(
            FakeV4.layers[0], "attn", FakeAttention.__new__(FakeAttention)
        )

        with patch.dict(prefill_forward.os.environ, {}, clear=True):
            self.assertFalse(
                prefill_forward._prefill_fast_path_enabled(
                    FakeV4(), prepare_hidden_fn=lambda **_: None
                )
            )

    def test_fast_path_requires_supported_fp8_layers(self):
        class NoLayersV4:
            pass

        with patch.dict(prefill_forward.os.environ, {}, clear=True):
            self.assertFalse(
                prefill_forward._prefill_fast_path_enabled(
                    NoLayersV4(), prepare_hidden_fn=None
                )
            )

        class NonFp8V4:
            fp8_kv_cache = False
            layers = []

        with patch.dict(prefill_forward.os.environ, {}, clear=True):
            self.assertFalse(
                prefill_forward._prefill_fast_path_enabled(
                    NonFp8V4(), prepare_hidden_fn=None
                )
            )

        class FakeV4:
            fp8_kv_cache = True
            layers = [object()]

        with patch.dict(prefill_forward.os.environ, {}, clear=True):
            self.assertFalse(
                prefill_forward._prefill_fast_path_enabled(
                    FakeV4(), prepare_hidden_fn=None
                )
            )

    def test_forward_layers_dispatches_fast_path_by_default(self):
        v4 = _FakeV4()
        input_ids = torch.tensor([3, 4], dtype=torch.long)
        positions = torch.tensor([7, 8], dtype=torch.long)
        cu_seqlens = torch.tensor([0, 2], dtype=torch.long)
        block_tables = {0: torch.tensor([[1]], dtype=torch.int32)}
        attn_inputs = SimpleNamespace(
            input_lengths=torch.tensor([2], dtype=torch.int32),
            prefix_lengths=torch.tensor([7], dtype=torch.int32),
            input_lengths_device=None,
            prefix_lengths_device=None,
        )

        with patch.dict(prefill_forward.os.environ, {}, clear=True), patch.object(
            prefill_forward, "build_and_propagate_prefill_meta_fp8"
        ) as build_meta, patch.object(
            prefill_forward, "clear_prefill_meta_shared_fp8"
        ) as clear_meta:
            out = prefill_forward.forward_layers(
                v4,
                kv_cache=None,
                input_ids=input_ids,
                positions=positions,
                cu_seqlens=cu_seqlens,
                block_tables_by_type=block_tables,
                attn_inputs=attn_inputs,
                expert_token_counts=None,
            )

        self.assertEqual(
            [call[0] for call in v4.calls], ["fast", "fast", "head_reduce"]
        )
        torch.testing.assert_close(v4.calls[0][4], positions)
        torch.testing.assert_close(v4.calls[0][5], cu_seqlens)
        self.assertIs(v4.calls[0][7], block_tables)
        torch.testing.assert_close(
            out.hidden_states,
            torch.tensor([[106.0, 106.5], [107.0, 107.5]]),
        )
        build_meta.assert_called_once()
        clear_meta.assert_called_once_with(v4)

    def test_forward_prefill_passes_capture_context_and_prefers_host_cu_seqlens(
        self,
    ):
        v4 = _FakeV4()
        host_cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)
        attn = SimpleNamespace(
            cu_seqlens=host_cu_seqlens,
            cu_seqlens_device=torch.tensor([0, 1], dtype=torch.int32),
            combo_position_ids=torch.tensor([0, 1], dtype=torch.long),
            input_lengths=torch.tensor([2], dtype=torch.int32),
            input_lengths_device=torch.tensor([2], dtype=torch.int32),
            prefix_lengths=torch.tensor([0], dtype=torch.int32),
        )
        inputs = SimpleNamespace(
            input_ids=torch.tensor([3, 4], dtype=torch.long),
            attention_inputs=attn,
            expert_token_counts=None,
        )

        with patch.object(
            prefill_forward, "primary_attention_inputs", return_value=attn
        ), patch.object(prefill_forward, "set_cp_info"), patch.object(
            prefill_forward, "build_block_tables_batched", return_value=None
        ), patch.object(
            prefill_forward,
            "forward_layers",
            return_value=PyModelOutputs(torch.zeros(2, 2)),
        ) as forward_layers:
            for capture_context in (None, CaptureContext.unsupported()):
                prefill_forward.forward_prefill(
                    v4,
                    None,
                    None,
                    inputs,
                    capture_context=capture_context,
                )
                self.assertIs(
                    forward_layers.call_args.kwargs["capture_context"],
                    capture_context,
                )
                self.assertIs(forward_layers.call_args.args[4], host_cu_seqlens)

    def test_forward_prefill_falls_back_to_device_cu_seqlens(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device_cu_seqlens = torch.tensor([0, 2], dtype=torch.int32, device=device)
        attn = SimpleNamespace(
            cu_seqlens=torch.empty(0, dtype=torch.int32),
            cu_seqlens_device=device_cu_seqlens,
            combo_position_ids=torch.tensor([0, 1], dtype=torch.long),
            input_lengths=torch.tensor([2], dtype=torch.int32),
            input_lengths_device=torch.tensor([2], dtype=torch.int32, device=device),
            prefix_lengths=torch.tensor([0], dtype=torch.int32),
            prefix_lengths_device=torch.tensor([0], dtype=torch.int32, device=device),
        )

        selected = self._forward_prefill_cu_seqlens(attn)

        torch.testing.assert_close(
            selected, device_cu_seqlens.to(device=torch.device("cpu"))
        )
        self.assertEqual(selected.device.type, "cpu")

    def test_forward_prefill_slices_device_cu_seqlens_for_batch(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device_cu_seqlens = torch.tensor(
            [0, 2, 5, 99], dtype=torch.int32, device=device
        )
        attn = SimpleNamespace(
            cu_seqlens=None,
            cu_seqlens_device=device_cu_seqlens,
            combo_position_ids=torch.arange(5, dtype=torch.long),
            input_lengths=torch.tensor([2, 3], dtype=torch.int32),
            input_lengths_device=torch.tensor([2, 3], dtype=torch.int32, device=device),
            prefix_lengths=torch.tensor([0, 0], dtype=torch.int32),
            prefix_lengths_device=torch.tensor(
                [0, 0], dtype=torch.int32, device=device
            ),
        )

        selected = self._forward_prefill_cu_seqlens(attn)

        torch.testing.assert_close(selected, torch.tensor([0, 2, 5], dtype=torch.int32))
        self.assertEqual(selected.device.type, "cpu")

    def test_forward_prefill_rebuilds_missing_cu_seqlens(self):
        lengths = torch.tensor([2, 0, 3], dtype=torch.int32)
        for placeholder in (None, torch.empty(0, dtype=torch.int32), torch.tensor([0])):
            for device_lengths in (None, torch.empty(0, dtype=torch.int32), lengths):
                with self.subTest(
                    placeholder=placeholder, device_lengths=device_lengths
                ):
                    attn = SimpleNamespace(
                        cu_seqlens=placeholder,
                        cu_seqlens_device=placeholder,
                        combo_position_ids=torch.arange(5),
                        input_lengths=(
                            lengths if device_lengths is not lengths else None
                        ),
                        input_lengths_device=device_lengths,
                    )

                    selected = self._forward_prefill_cu_seqlens(attn)

                    torch.testing.assert_close(
                        selected, torch.tensor([0, 2, 2, 5], dtype=torch.int32)
                    )
                    self.assertEqual(selected.device, lengths.device)
                    self.assertTrue(selected.is_contiguous())

    def test_forward_prefill_rejects_short_device_cu_seqlens(self):
        attn = SimpleNamespace(
            cu_seqlens=torch.empty(0, dtype=torch.int32),
            cu_seqlens_device=torch.tensor([0, 2], dtype=torch.int32),
            combo_position_ids=torch.arange(5, dtype=torch.long),
            input_lengths=torch.tensor([2, 3], dtype=torch.int32),
            input_lengths_device=torch.tensor([2, 3], dtype=torch.int32),
        )

        with self.assertRaisesRegex(RuntimeError, "requires at least 3"):
            self._forward_prefill_cu_seqlens(attn)

    def test_forward_layers_hc_mult_one_returns_normalized_hidden(self):
        v4 = _FakeV4()
        v4.fp8_kv_cache = False
        v4.hc_mult = 1
        v4.layers = []
        input_ids = torch.tensor([3, 4], dtype=torch.long)

        with patch.dict(prefill_forward.os.environ, {}, clear=True):
            out = prefill_forward.forward_layers(
                v4,
                kv_cache=None,
                input_ids=input_ids,
                positions=torch.tensor([7, 8], dtype=torch.long),
                cu_seqlens=torch.tensor([0, 2], dtype=torch.long),
                block_tables_by_type=None,
                expert_token_counts=None,
            )

        expected = v4.embed(input_ids)
        torch.testing.assert_close(out.hidden_states, expected + 100)
        self.assertEqual(tuple(out.hidden_states.shape), (2, 2))

    def test_forward_layers_capture_context_final_norm_paths(self):
        input_ids = torch.tensor([3, 4], dtype=torch.long)
        positions = torch.tensor([7, 8], dtype=torch.long)
        cu_seqlens = torch.tensor([0, 2], dtype=torch.long)

        def run(capture_context):
            v4 = _FakeV4()
            v4.fp8_kv_cache = False
            v4.hc_mult = 1
            v4.layers = [_FakeLayer(0, v4.calls)]
            with patch.dict(prefill_forward.os.environ, {}, clear=True), patch.object(
                v4, "norm", wraps=v4.norm
            ) as norm:
                out = prefill_forward.forward_layers(
                    v4,
                    kv_cache=None,
                    input_ids=input_ids,
                    positions=positions,
                    cu_seqlens=cu_seqlens,
                    block_tables_by_type=None,
                    capture_context=capture_context,
                    expert_token_counts=None,
                )
                return out, norm.call_count

        canonical_layer = Mock(
            side_effect=lambda hidden_states, residual: hidden_states.mean(dim=-2)
        )
        canonical_final = Mock(
            side_effect=lambda hidden_states, residual: hidden_states
        )
        empty = CaptureContext.configured((), canonical_layer, canonical_final)
        configured = CaptureContext.configured((0,), canonical_layer, canonical_final)
        self.assertIs(empty.for_forward(True), empty)
        expected = _FakeV4().embed(input_ids) + 10

        for name, context, enabled in (
            ("ordinary", None, False),
            ("unsupported", CaptureContext.unsupported(), False),
            ("empty_disabled", empty.for_forward(False), False),
            ("empty_requested", empty.for_forward(True), False),
            ("configured_disabled", configured.for_forward(False), False),
            ("configured_active", configured.for_forward(True), True),
        ):
            with self.subTest(context=name):
                canonical_layer.reset_mock()
                canonical_final.reset_mock()
                if context is not None:
                    self.assertEqual(context.enabled, enabled)
                out, norm_calls = run(context)
                self.assertEqual(norm_calls, 1)
                self.assertEqual(canonical_layer.call_count, int(enabled))
                self.assertEqual(canonical_final.call_count, int(enabled))
                self.assertIsInstance(out, PyModelOutputs)
                torch.testing.assert_close(out.hidden_states, expected + 100)
                self.assertEqual(tuple(out.hidden_states.shape), (2, 2))
                if enabled:
                    torch.testing.assert_close(
                        out.captured_hidden_states, torch.cat((expected, expected + 100), dim=-1)
                    )
                else:
                    self.assertIsNone(out.captured_hidden_states)
                self.assertIsNone(out.capture_error)

    def test_forward_prefill_keeps_aux_and_output_capture_independent(self):
        class LaneAwareLayer:
            def __init__(self, lane_increments):
                self.lane_increments = torch.tensor(lane_increments).reshape(1, -1, 1)

            def __call__(
                self,
                h,
                input_ids,
                positions,
                cu_seqlens,
                expert_load,
                kv_cache=None,
                block_tables_by_type=None,
            ):
                del input_ids, positions, cu_seqlens, kv_cache, block_tables_by_type
                return h + self.lane_increments.to(h)

        v4 = _FakeV4()
        v4.fp8_kv_cache = False
        v4.hc_mult = 2
        v4.layers = [LaneAwareLayer((1, 3)), LaneAwareLayer((10, 14))]
        v4._hc_head_reduce = lambda h: h.sum(dim=-2)
        v4.capture_aux_hidden_layer_ids = (0,)
        aux_buffer = torch.full((3, 2), float("nan"))
        v4._mtp_hidden_buffer = aux_buffer
        v4.capture_aux_hidden = V4Transformer.capture_aux_hidden.__get__(v4)
        v4._note_aux_hidden_rows = V4Transformer._note_aux_hidden_rows.__get__(v4)
        capture_layer_ids = (1, 0)
        capture_context = CaptureContext.configured(
            capture_layer_ids,
            lambda hidden_states, residual: hidden_states.mean(dim=-2),
            lambda hidden_states, residual: hidden_states,
        )
        input_ids = torch.tensor([3, 4], dtype=torch.long)
        positions = torch.tensor([7, 8], dtype=torch.long)
        cu_seqlens = torch.tensor([0, 2], dtype=torch.long)
        attn_inputs = SimpleNamespace(
            input_lengths=torch.tensor([2], dtype=torch.int32),
            input_lengths_device=None,
            prefix_lengths=torch.tensor([7], dtype=torch.int32),
            cu_seqlens=cu_seqlens,
            cu_seqlens_device=None,
            combo_position_ids=positions,
        )
        inputs = SimpleNamespace(
            input_ids=input_ids, attention_inputs=attn_inputs, expert_token_counts=None
        )

        # Layer 0 overlaps both transports, but only the legacy hook writes
        # the fixed buffer. Final hidden uses the distinct HC-head reduction.
        expected = torch.tensor(
            [
                [17.0, 17.5, 5.0, 5.5, 134.0, 135.0],
                [18.0, 18.5, 6.0, 6.5, 136.0, 137.0],
            ]
        )
        for enabled in (False, True, False):
            with self.subTest(capture=enabled), patch.dict(
                prefill_forward.os.environ, {}, clear=True
            ), patch.object(
                v4, "norm", wraps=v4.norm
            ) as norm:
                out = prefill_forward.forward_prefill(
                    v4,
                    None,
                    None,
                    inputs,
                    capture_context=capture_context.for_forward(enabled),
                )
                norm.assert_called_once()
                torch.testing.assert_close(out.hidden_states, expected[:, -2:])
                self.assertIsNone(out.capture_error)
                if enabled:
                    torch.testing.assert_close(out.captured_hidden_states, expected)
                else:
                    self.assertIsNone(out.captured_hidden_states)
                self.assertIs(v4._mtp_hidden_buffer, aux_buffer)
                torch.testing.assert_close(aux_buffer[:2], expected[:, 2:4])
                self.assertTrue(torch.isnan(aux_buffer[2:]).all())
                self.assertEqual(v4._mtp_hidden_valid_tokens, 2)

    def test_forward_layers_fast_path_preserves_varlen_batch_metadata(self):
        v4 = _FakeV4()
        input_ids = torch.tensor([3, 4, 5, 6], dtype=torch.long)
        positions = torch.tensor([5, 6, 100, 101], dtype=torch.long)
        cu_seqlens = torch.tensor([0, 2, 4], dtype=torch.long)
        block_tables = {0: torch.tensor([[1], [2]], dtype=torch.int32)}
        attn_inputs = SimpleNamespace(
            input_lengths=torch.tensor([2, 2], dtype=torch.int32),
            prefix_lengths=torch.tensor([5, 100], dtype=torch.int32),
            input_lengths_device=None,
            prefix_lengths_device=None,
        )

        with patch.dict(prefill_forward.os.environ, {}, clear=True), patch.object(
            prefill_forward, "build_and_propagate_prefill_meta_fp8"
        ) as build_meta, patch.object(
            prefill_forward, "clear_prefill_meta_shared_fp8"
        ):
            out = prefill_forward.forward_layers(
                v4,
                kv_cache=None,
                input_ids=input_ids,
                positions=positions,
                cu_seqlens=cu_seqlens,
                block_tables_by_type=block_tables,
                attn_inputs=attn_inputs,
                expert_token_counts=None,
            )

        self.assertEqual(
            [call[0] for call in v4.calls], ["fast", "fast", "head_reduce"]
        )
        torch.testing.assert_close(v4.calls[0][4], positions)
        torch.testing.assert_close(v4.calls[0][5], cu_seqlens)
        kwargs = build_meta.call_args.kwargs
        self.assertEqual(kwargs["batch_size"], 2)
        torch.testing.assert_close(
            kwargs["sp_per_req"], torch.tensor([5, 100], dtype=torch.int64)
        )
        torch.testing.assert_close(
            kwargs["req_id_per_token"], torch.tensor([0, 0, 1, 1], dtype=torch.int32)
        )
        torch.testing.assert_close(
            kwargs["input_lengths"], torch.tensor([2, 2], dtype=torch.int32)
        )
        torch.testing.assert_close(
            kwargs["prefix_lengths"], torch.tensor([5, 100], dtype=torch.int32)
        )
        self.assertEqual(kwargs["max_seqlen_q"], 2)
        torch.testing.assert_close(
            out.hidden_states,
            torch.tensor(
                [[106.0, 106.5], [107.0, 107.5], [108.0, 108.5], [109.0, 109.5]]
            ),
        )

    def test_forward_layers_handles_trailing_zero_length_requests(self):
        v4 = _FakeV4()
        input_ids = torch.tensor([3, 4, 5, 6, 7], dtype=torch.long)
        positions = torch.tensor([5, 6, 100, 101, 102], dtype=torch.long)
        cu_seqlens = torch.tensor([0, 2, 5, 5, 5], dtype=torch.int32)
        attn_inputs = SimpleNamespace(
            input_lengths=torch.tensor([2, 3, 0, 0], dtype=torch.int32),
            prefix_lengths=torch.tensor([5, 100, 200, 300], dtype=torch.int32),
            input_lengths_device=None,
            prefix_lengths_device=None,
        )

        with patch.dict(prefill_forward.os.environ, {}, clear=True), patch.object(
            prefill_forward, "build_and_propagate_prefill_meta_fp8"
        ) as build_meta, patch.object(
            prefill_forward, "clear_prefill_meta_shared_fp8"
        ):
            prefill_forward.forward_layers(
                v4,
                kv_cache=None,
                input_ids=input_ids,
                positions=positions,
                cu_seqlens=cu_seqlens,
                block_tables_by_type=None,
                attn_inputs=attn_inputs,
                expert_token_counts=None,
            )

        kwargs = build_meta.call_args.kwargs
        torch.testing.assert_close(
            kwargs["sp_per_req"],
            torch.tensor([5, 100, 200, 300], dtype=torch.int64),
        )
        torch.testing.assert_close(
            kwargs["req_id_per_token"],
            torch.tensor([0, 0, 1, 1, 1], dtype=torch.int32),
        )
        self.assertEqual(kwargs["max_seqlen_q"], 3)

    def test_forward_layers_empty_rank_skips_attention_meta_but_runs_layers(self):
        v4 = _FakeV4()
        input_ids = torch.empty(0, dtype=torch.long)
        positions = torch.empty(0, dtype=torch.long)
        cu_seqlens = torch.tensor([0, 0], dtype=torch.long)
        attn_inputs = SimpleNamespace(
            input_lengths=torch.tensor([0], dtype=torch.int32),
            prefix_lengths=torch.tensor([0], dtype=torch.int32),
            input_lengths_device=None,
            prefix_lengths_device=None,
        )

        with patch.dict(prefill_forward.os.environ, {}, clear=True), patch.object(
            prefill_forward, "build_and_propagate_prefill_meta_fp8"
        ) as build_meta, patch.object(
            prefill_forward, "clear_prefill_meta_shared_fp8"
        ) as clear_meta:
            out = prefill_forward.forward_layers(
                v4,
                kv_cache=None,
                input_ids=input_ids,
                positions=positions,
                cu_seqlens=cu_seqlens,
                block_tables_by_type=None,
                attn_inputs=attn_inputs,
                expert_token_counts=None,
            )

        self.assertEqual(
            [call[0] for call in v4.calls], ["fast", "fast", "head_reduce"]
        )
        self.assertEqual(tuple(out.hidden_states.shape), (0, 2))
        build_meta.assert_not_called()
        clear_meta.assert_called_once_with(v4)

    def test_attention_empty_prefill_does_not_require_broadcast_meta(self):
        attn = _FakeAttention.__new__(_FakeAttention)
        nn.Module.__init__(attn)
        x = torch.empty((0, 8), dtype=torch.bfloat16)

        out = attn.forward(x, torch.empty(0, dtype=torch.long))

        self.assertIs(out, x)

    def test_empty_rank_has_no_last_hidden_rows(self):
        flat = torch.empty((0, 8), dtype=torch.bfloat16)

        out = prefill_forward._last_hidden_by_request(
            flat, torch.tensor([0, 0], dtype=torch.int32), None
        )

        self.assertIs(out, flat)

    def test_zero_length_requests_do_not_reuse_neighbor_hidden_state(self):
        flat = torch.arange(5 * 3, dtype=torch.float32).view(5, 3)
        cu_seqlens = torch.tensor([0, 0, 2, 2, 5, 5], dtype=torch.long)

        out = prefill_forward._last_hidden_by_request(flat, cu_seqlens, None)

        expected = torch.stack(
            (
                torch.zeros(3),
                flat[1],
                torch.zeros(3),
                flat[4],
                torch.zeros(3),
            )
        )
        torch.testing.assert_close(out, expected)

    def test_forward_layers_uses_normal_layer_call_when_fast_path_disabled(self):
        v4 = _FakeV4()
        input_ids = torch.tensor([3, 4], dtype=torch.long)
        positions = torch.tensor([7, 8], dtype=torch.long)
        cu_seqlens = torch.tensor([0, 2], dtype=torch.long)

        with patch.dict(
            prefill_forward.os.environ,
            {"DSV4_PREFILL_FAST_PATH": "0"},
            clear=True,
        ), patch.object(
            prefill_forward, "build_and_propagate_prefill_meta_fp8"
        ), patch.object(
            prefill_forward, "clear_prefill_meta_shared_fp8"
        ):
            out = prefill_forward.forward_layers(
                v4,
                kv_cache=None,
                input_ids=input_ids,
                positions=positions,
                cu_seqlens=cu_seqlens,
                block_tables_by_type=None,
                expert_token_counts=None,
            )

        self.assertEqual(
            [call[0] for call in v4.calls], ["normal", "normal", "head_reduce"]
        )
        torch.testing.assert_close(
            out.hidden_states,
            torch.tensor([[124.0, 124.5], [125.0, 125.5]]),
        )

    def test_forward_prefill_recovers_cu_seqlens_from_device_mirror(self):
        attn = SimpleNamespace(
            cu_seqlens=torch.empty(0, dtype=torch.int32),
            cu_seqlens_device=torch.tensor([0, 2, 4], dtype=torch.int32),
            combo_position_ids=torch.tensor([0, 1, 0, 1], dtype=torch.long),
            input_lengths=None,
            input_lengths_device=None,
        )

        forwarded = self._forwarded_cu_seqlens(self._run_forward_prefill_with(attn))
        self.assertEqual(forwarded.numel(), 3)
        # block.py gates its dense-layout fast path on host residency.
        self.assertEqual(forwarded.device.type, "cpu")
        torch.testing.assert_close(
            forwarded, torch.tensor([0, 2, 4], dtype=torch.int32)
        )

    def test_eager_forward_prefill_preserves_host_mirror_priority(self):
        attn = SimpleNamespace(
            cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32),
            cu_seqlens_device=torch.tensor([0, 1, 4], dtype=torch.int32),
            combo_position_ids=torch.tensor([0, 1, 0, 1], dtype=torch.long),
            input_lengths=None,
            input_lengths_device=None,
        )

        forwarded = self._forwarded_cu_seqlens(self._run_forward_prefill_with(attn))

        self.assertIs(forwarded, attn.cu_seqlens)

    def test_forward_prefill_fails_closed_without_usable_cu_seqlens(self):
        for lengths in (None, torch.empty(0, dtype=torch.int32)):
            with self.subTest(lengths=lengths):
                attn = SimpleNamespace(
                    cu_seqlens=torch.empty(0, dtype=torch.int32),
                    cu_seqlens_device=torch.empty(0, dtype=torch.int32),
                    combo_position_ids=torch.tensor([0, 1, 0, 1], dtype=torch.long),
                    input_lengths=lengths,
                    input_lengths_device=lengths,
                )

                with self.assertRaisesRegex(RuntimeError, "no non-empty input_lengths"):
                    self._run_forward_prefill_with(attn)


class ShardedEmbeddingAndWorkspaceTest(unittest.TestCase):
    """Unit tests covering ShardedEmbeddingTorch and V4Transformer attn_workspace."""

    @staticmethod
    def _minimal_v4_args(*, n_layers: int = 0, dim: int = 8, tp_size: int = 1, commit_only: bool = False) -> V4Args:
        return V4Args(
            vocab_size=16,
            n_layers=n_layers,
            n_mtp_layers=0,
            dim=dim,
            n_heads=2,
            q_lora_rank=4,
            head_dim=4,
            rope_head_dim=4,
            o_groups=2,
            o_lora_rank=4,
            window_size=4,
            compress_ratios=[0] * max(n_layers, 1),
            original_seq_len=16,
            index_n_heads=2,
            index_head_dim=4,
            index_topk=2,
            moe_inter_dim=8,
            n_routed_experts=2,
            n_shared_experts=1,
            n_activated_experts=1,
            hc_mult=1,
            max_batch_size=2,
            max_seq_len=16,
            tp_size=tp_size,
            commit_only=commit_only,
        )

    @staticmethod
    def _minimal_global_weights(vocab: int = 16, dim: int = 8, embed_width: int = 8):
        from rtp_llm.utils.model_weight import W

        return {
            W.embedding: torch.randn(vocab, embed_width, dtype=torch.bfloat16),
            W.final_ln_gamma: torch.ones(dim, dtype=torch.bfloat16),
            W.lm_head: torch.zeros(vocab, dim, dtype=torch.bfloat16),
            W.v4_hc_head_fn: torch.zeros(dim, dtype=torch.float32),
            W.v4_hc_head_base: torch.zeros(dim, 1, dtype=torch.float32),
            W.v4_hc_head_scale: torch.ones(1, dtype=torch.float32),
        }

    # Case (1): replicated embedding uses plain EmbeddingTorch and avoids all_gather
    def test_replicated_embedding_uses_plain_embedding_without_all_gather(self):
        args = self._minimal_v4_args(n_layers=0, dim=8, tp_size=4)
        mw = SimpleNamespace(global_weights=self._minimal_global_weights(dim=8, embed_width=8), weights=[])
        with (
            patch.object(transformer_module, "build_hc_head", return_value=nn.Identity()),
            patch.object(transformer_module, "RMSNorm", return_value=nn.Identity()),
            patch(
                "rtp_llm.models_py.distributed.collective_torch.all_gather",
                side_effect=AssertionError("all_gather must not run for replicated embedding"),
            ),
        ):
            v4 = V4Transformer(args, mw)
            self.assertIs(type(v4.embed), EmbeddingTorch)
            out = v4.embed(input=torch.tensor([[1, 2]], dtype=torch.long))
        self.assertEqual(tuple(out.shape), (1, 2, 8))

    # Case (2): 1-D mock weight bypasses ShardedEmbeddingTorch and honors patched EmbeddingTorch
    def test_non_2d_embedding_honors_patched_embedding_torch(self):
        args = self._minimal_v4_args(n_layers=0, dim=8, tp_size=2)
        gw = self._minimal_global_weights(dim=8, embed_width=8)
        from rtp_llm.utils.model_weight import W

        gw[W.embedding] = torch.ones(1)
        mw = SimpleNamespace(global_weights=gw, weights=[])
        sentinel = object()
        with (
            patch.object(transformer_module, "EmbeddingTorch", return_value=sentinel) as emb_cls,
            patch.object(transformer_module, "build_hc_head", return_value=nn.Identity()),
            patch.object(transformer_module, "RMSNorm", return_value=nn.Identity()),
        ):
            v4 = V4Transformer(args, mw)
        emb_cls.assert_called_once_with(gw[W.embedding])
        self.assertIs(v4.embed, sentinel)

    # Case (3): pure-TP4 all_gather rank-major reassembly (default + SM120 mock)
    def test_sharded_embedding_tp4_reassembles_across_non_sm120_and_sm120(self):
        weight = torch.arange(16 * 2, dtype=torch.float32).view(16, 2)
        emb = ShardedEmbeddingTorch(weight, full_dim=8, expected_tp_size=4)
        input_ids = torch.tensor([[3, 4], [5, 6]], dtype=torch.long)

        def fake_all_gather(local, group):
            self.assertEqual(group.name, "TP")
            return torch.cat([local + 100 * rank for rank in range(4)], dim=0)

        for arch_sm120 in (False, True):
            with (
                self.subTest(sm120=arch_sm120),
                patch("rtp_llm.models_py.utils.arch.is_sm120", return_value=arch_sm120),
                patch(
                    "rtp_llm.models_py.distributed.collective_torch.all_gather",
                    side_effect=fake_all_gather,
                ),
            ):
                out = emb(input_ids)
            expected_local = weight[input_ids]
            expected = torch.cat([expected_local + 100 * r for r in range(4)], dim=-1)
            torch.testing.assert_close(out, expected)

    # Case (4): single-rank divisible shard raises ValueError before collective
    def test_sharded_embedding_rejects_divisible_shard_at_expected_tp1(self):
        weight = torch.zeros(16, 4)
        with patch(
            "rtp_llm.models_py.distributed.collective_torch.all_gather",
            side_effect=AssertionError("must fail in __init__"),
        ):
            with self.assertRaisesRegex(ValueError, "does not match attention TP size 1"):
                ShardedEmbeddingTorch(weight, full_dim=8, expected_tp_size=1)

    # Case (5): non-divisible local_dim, mismatched expected_tp_size, mismatched gather rows
    def test_sharded_embedding_validation_errors(self):
        with self.assertRaisesRegex(ValueError, "incompatible hidden size"):
            ShardedEmbeddingTorch(torch.zeros(16, 3), full_dim=8, expected_tp_size=2)
        with self.assertRaisesRegex(ValueError, "does not match attention TP size"):
            ShardedEmbeddingTorch(torch.zeros(16, 2), full_dim=8, expected_tp_size=2)
        emb = ShardedEmbeddingTorch(torch.zeros(16, 2), full_dim=8, expected_tp_size=4)
        with patch(
            "rtp_llm.models_py.distributed.collective_torch.all_gather",
            return_value=torch.zeros(4, 2),  # expected 4 * 2 = 8 rows for 2 tokens
        ):
            with self.assertRaisesRegex(ValueError, "all_gather row count mismatch"):
                emb(torch.tensor([1, 2], dtype=torch.long))

    # Case (6): real ParallelismConfig TP4/CP4 -> _apply_parallelism_to_v4_args lowers args.tp_size -> 1
    def test_cp4_tp4_parallelism_config_to_v4_transformer_embedding_wiring(self):
        from rtp_llm.ops import CPRotateMethod, ParallelismConfig

        pc = ParallelismConfig()
        pc.tp_size = 4
        pc.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        args = self._minimal_v4_args(n_layers=0, dim=8, tp_size=4)
        model_module._apply_parallelism_to_v4_args(args, pc)

        self.assertEqual(pc.tp_size, 4)
        self.assertEqual(pc.get_attn_tp_size(), 1)
        self.assertEqual(args.tp_size, 1)

        with (
            patch.object(transformer_module, "build_hc_head", return_value=nn.Identity()),
            patch.object(transformer_module, "RMSNorm", return_value=nn.Identity()),
            patch(
                "rtp_llm.models_py.distributed.collective_torch.all_gather",
                side_effect=AssertionError("CP replicated embedding must not all_gather"),
            ),
        ):
            mw_replicated = SimpleNamespace(
                global_weights=self._minimal_global_weights(dim=8, embed_width=8),
                weights=[],
            )
            v4 = V4Transformer(args, mw_replicated)
            self.assertIs(type(v4.embed), EmbeddingTorch)

            mw_partial = SimpleNamespace(
                global_weights=self._minimal_global_weights(dim=8, embed_width=2),
                weights=[],
            )
            with self.assertRaisesRegex(ValueError, "does not match attention TP size 1"):
                V4Transformer(args, mw_partial)

    # Case (7): scalar token ID sharded gather reassembles [full_dim]
    def test_sharded_embedding_scalar_token_id(self):
        weight = torch.arange(16 * 2, dtype=torch.float32).view(16, 2)
        emb = ShardedEmbeddingTorch(weight, full_dim=8, expected_tp_size=4)
        with patch(
            "rtp_llm.models_py.distributed.collective_torch.all_gather",
            side_effect=lambda local, group: torch.cat(
                [local + 10 * r for r in range(4)], dim=0
            ),
        ):
            out = emb(torch.tensor(3, dtype=torch.long))
        expected = torch.cat([weight[3] + 10 * r for r in range(4)], dim=-1)
        self.assertEqual(tuple(out.shape), (8,))
        torch.testing.assert_close(out, expected)

    # Case (8): V4Transformer -> real _build_block -> real Block shares v4._attn_workspace
    def test_v4_transformer_build_block_shares_attn_workspace(self):
        from rtp_llm.utils.model_weight import W

        args = self._minimal_v4_args(n_layers=2, dim=8, tp_size=1, commit_only=True)
        layer_w = {
            W.v4_attn_wkv_w: torch.zeros(1),
            W.v4_attn_wkv_s: torch.zeros(1),
            W.v4_attn_kv_norm: torch.zeros(8),
        }
        mw = SimpleNamespace(
            global_weights=self._minimal_global_weights(dim=8, embed_width=8),
            weights=[dict(layer_w), dict(layer_w)],
        )
        observed_workspaces = []
        real_block_cls = Block

        def spy_block(*b_args, **b_kwargs):
            observed_workspaces.append(
                b_kwargs["attn_workspace"] if "attn_workspace" in b_kwargs else None
            )
            return real_block_cls(*b_args, **b_kwargs)

        with (
            patch.object(transformer_module, "Block", side_effect=spy_block),
            patch(
                "rtp_llm.models_py.modules.dsv4.fp8.attention._v4_fp8_linear",
                side_effect=lambda w, s: nn.Identity(),
            ),
        ):
            v4 = V4Transformer(args, mw)

        self.assertIsInstance(v4._attn_workspace, FlashInferSparseMlaWorkspace)
        self.assertEqual(len(observed_workspaces), 2)
        self.assertIs(observed_workspaces[0], v4._attn_workspace)
        self.assertIs(observed_workspaces[1], v4._attn_workspace)
        for layer in v4.layers:
            self.assertIs(layer.attn._sparse_mla_workspace, v4._attn_workspace)

    def test_v4_transformer_build_block_shares_moe_workspace_and_binds_defrag_traits(
        self,
    ):
        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.workspace import (
            MoeWorkspace,
            workspace_for,
        )
        from rtp_llm.utils.model_weight import W

        args = self._minimal_v4_args(n_layers=2, dim=8, tp_size=1, commit_only=True)
        layer_w = {
            W.v4_attn_wkv_w: torch.zeros(1),
            W.v4_attn_wkv_s: torch.zeros(1),
            W.v4_attn_kv_norm: torch.zeros(8),
        }
        mw = SimpleNamespace(
            global_weights=self._minimal_global_weights(dim=8, embed_width=8),
            weights=[dict(layer_w), dict(layer_w)],
        )
        observed_moe_workspaces = []
        real_block_cls = Block

        def spy_block(*b_args, **b_kwargs):
            observed_moe_workspaces.append(
                b_kwargs["moe_workspace"] if "moe_workspace" in b_kwargs else None
            )
            blk = real_block_cls(*b_args, **b_kwargs)
            blk.defrag_on_large_prefill = (
                "layer_id" in b_kwargs and b_kwargs["layer_id"] == 1
            )
            return blk

        with (
            patch.object(transformer_module, "Block", side_effect=spy_block),
            patch(
                "rtp_llm.models_py.modules.dsv4.fp8.attention._v4_fp8_linear",
                side_effect=lambda w, s: nn.Identity(),
            ),
        ):
            v4 = V4Transformer(args, mw)

        self.assertIsInstance(v4._moe_workspace, MoeWorkspace)
        self.assertEqual(len(observed_moe_workspaces), 2)
        self.assertIs(observed_moe_workspaces[0], v4._moe_workspace)
        self.assertIs(observed_moe_workspaces[1], v4._moe_workspace)
        sm120_0 = workspace_for(SimpleNamespace(moe_workspace=observed_moe_workspaces[0]))
        sm120_1 = workspace_for(SimpleNamespace(moe_workspace=observed_moe_workspaces[1]))
        self.assertIsInstance(sm120_0, MoeWorkspace)
        self.assertIs(sm120_0, sm120_1)
        self.assertTrue(v4._defrag_before_large_prefill)

        def spy_block_no_defrag(*b_args, **b_kwargs):
            blk = real_block_cls(*b_args, **b_kwargs)
            blk.defrag_on_large_prefill = False
            return blk

        with (
            patch.object(transformer_module, "Block", side_effect=spy_block_no_defrag),
            patch(
                "rtp_llm.models_py.modules.dsv4.fp8.attention._v4_fp8_linear",
                side_effect=lambda w, s: nn.Identity(),
            ),
        ):
            v4_no_defrag = V4Transformer(args, mw)
        self.assertFalse(v4_no_defrag._defrag_before_large_prefill)


if __name__ == "__main__":
    unittest.main()
