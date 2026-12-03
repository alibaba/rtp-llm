"""CPU-only tests for RL weight updates, QSA freezing, and VMM lifecycle."""

import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.model_loader import rl_vmm
from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.model_loader.rl_weight_update import RlWeightUpdate
from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.utils.model_weight import W


class _DummyWeight:
    def __init__(self, name: str, resident_device=None):
        self.name = name
        self.resident_device = resident_device


class _FakeLoader:
    def __init__(self, static_table_keys, static_meta_keys, emit_items):
        self._static_table_keys = set(static_table_keys)
        self._static_meta_keys = set(static_meta_keys)
        self._emit_items = emit_items

    def get_rl_static_target_keys(self, weights):
        return set(self._static_table_keys), set(self._static_meta_keys)

    def prepare_weights_from_tensors(
        self,
        named_tensors,
        device,
        *,
        max_buffer_bytes,
        borrow_singleton_sources=True,
        frozen_source_names=(),
    ):
        received = dict(named_tensors)
        for layer, target_name, source_name in self._emit_items:
            yield layer, target_name, received[source_name]


class _FakeCudaDriver:
    CUresult = SimpleNamespace(
        CUDA_SUCCESS=0, CUDA_ERROR_OUT_OF_MEMORY=2, CUDA_ERROR_INVALID_VALUE=1
    )
    CUmemAllocationType = SimpleNamespace(CU_MEM_ALLOCATION_TYPE_PINNED=1)
    CUmemLocationType = SimpleNamespace(CU_MEM_LOCATION_TYPE_DEVICE=2)
    CUmemAllocationHandleType = SimpleNamespace(
        CU_MEM_HANDLE_TYPE_NONE=0,
        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR=4,
    )
    CUmemAccess_flags = SimpleNamespace(
        CU_MEM_ACCESS_FLAGS_PROT_READ=1,
        CU_MEM_ACCESS_FLAGS_PROT_READWRITE=3,
    )

    class CUmemAllocationProp:
        def __init__(self):
            self.location = SimpleNamespace()

    class CUmemAccessDesc:
        def __init__(self):
            self.location = SimpleNamespace()

    def __init__(self):
        self.calls = []
        self.next_handle = 1
        self.next_ptr = 0x100000
        self.fail_set_access = False
        self.fail_release = False
        self.fail_on: dict[str, int] = {}

    def _status(self, op: str, flag: bool = False) -> int:
        if op in self.fail_on:
            return self.fail_on.pop(op)
        return 1 if flag else 0

    def cuInit(self, flags):
        self.calls.append(("init", flags))
        return (self._status("cuInit"),)

    def cuMemCreate(self, size, prop, flags):
        handle = self.next_handle
        self.next_handle += 1
        self.calls.append(
            (
                "create",
                size,
                handle,
                prop.type,
                prop.location.id,
                prop.requestedHandleTypes,
            )
        )
        return (self._status("cuMemCreate"), handle)

    def cuMemAddressReserve(self, size, alignment, addr, flags):
        ptr = self.next_ptr
        self.next_ptr += size
        self.calls.append(("reserve", ptr, size))
        return (self._status("cuMemAddressReserve"), ptr)

    def cuMemMap(self, ptr, size, offset, handle, flags):
        self.calls.append(("map", ptr, size, handle))
        return (self._status("cuMemMap"),)

    def cuMemSetAccess(self, ptr, size, descs, count):
        self.calls.append(("access", ptr, size, descs[0].flags))
        return (self._status("cuMemSetAccess", self.fail_set_access),)

    def cuMemUnmap(self, ptr, size):
        self.calls.append(("unmap", ptr, size))
        return (self._status("cuMemUnmap"),)

    def cuMemRelease(self, handle):
        self.calls.append(("release", handle))
        return (self._status("cuMemRelease", self.fail_release),)

    def cuMemAddressFree(self, ptr, size):
        self.calls.append(("free_address", ptr, size))
        return (self._status("cuMemAddressFree"),)


class _FakeQsaComponent:
    def __init__(self, name, source_name):
        self.name = name
        self.source_name = source_name

    def get_tensor_names(self, layer_id, load_config):
        return [self.source_name]


class _FakeQsaModule:
    def __init__(self, components):
        self.components = components

    def get_components(self):
        return self.components


class _FakeStreamWeight:
    def __init__(self, name, source_name):
        self.name = name
        self.source_name = source_name

    def get_tensor_names(self, layer_id, load_config):
        return [self.source_name]

    def load(self, collector, layer_id, device, load_config):
        return {self.name: collector.tensors[self.source_name]}


class _FakeTensorCollector:
    def __init__(self, names, database, *, stacked_experts=None):
        self.names = set(names)
        self.tensors = {}

    def store_tensor(self, name, tensor):
        self.tensors[name] = tensor
        return self.names <= self.tensors.keys()

    def clear(self):
        self.tensors.clear()


def _fake_qsa_loader(layer_ids=(3, 7), *, missing_target=None):
    target_names = (
        W.qwen4_indexer_qk_proj_w,
        W.qwen4_indexer_q_ln_gamma,
        W.qwen4_indexer_k_ln_gamma,
    )
    layer_weights = {}
    source_names = {}
    for layer_id in layer_ids:
        components = []
        for target in target_names:
            if (layer_id, target) == missing_target:
                continue
            source = f"model.layers.{layer_id}.indexer.{target.rsplit('.', 2)[-2]}"
            source_names[layer_id, target] = source
            components.append(_FakeQsaComponent(target, source))
        layer_weights[layer_id] = [_FakeQsaModule(components)]
    from rtp_llm.models.qwen4_exp.qwen4_exp_weight import Qwen4ExpWeight

    loader = ModelLoader.__new__(ModelLoader)
    loader.model_config = SimpleNamespace(model_type="qwen4_exp")
    loader._weights_info = object.__new__(Qwen4ExpWeight)
    loader._load_config = SimpleNamespace(
        layer_range=list(layer_ids), database=object()
    )
    loader._model_weights_info = SimpleNamespace(layer_weights=layer_weights)
    return loader, source_names, target_names


class RlWeightUpdateUnitTest(unittest.TestCase):
    def test_converted_weight_lifetime_does_not_depend_on_cyclic_gc(self):
        weight = AtomicWeight("nested", [])
        weight._load_raw_tensor = lambda *_: torch.ones(1)
        weight._split = lambda tensor, _: tensor
        weight._postprocess = lambda tensor, *_: {"nested": {"leaf": tensor}}
        config = SimpleNamespace(merge_lora=False)
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            for convert in (
                lambda: weight.load(None, None, "cpu", config),
                lambda: weight.update(torch.ones(1), "cpu", config),
            ):
                outputs = convert()
                tensor_ref = weakref.ref(outputs["leaf"])
                del outputs
                self.assertIsNone(tensor_ref())
        finally:
            if was_enabled:
                gc.enable()

    def test_frozen_ple_and_int64_metadata_excluded_while_ple_dense_kept(self):
        ple_shard = _DummyWeight(W.qwen4_ple_ngram_shards, resident_device="cpu")
        hash_mult = _DummyWeight(W.qwen4_ple_multipliers)
        hash_mod = _DummyWeight(W.qwen4_ple_ngram_offsets)
        hash_tok = _DummyWeight(W.qwen4_ple_ngram_vocab_sizes)
        cpu_only = _DummyWeight("custom_cpu_static", resident_device="cpu")
        ple_dense = _DummyWeight("ple_key_proj")

        self.assertTrue(ModelLoader._is_rl_static_component(ple_shard))
        self.assertTrue(ModelLoader._is_rl_static_component(hash_mult))
        self.assertTrue(ModelLoader._is_rl_static_component(hash_mod))
        self.assertTrue(ModelLoader._is_rl_static_component(hash_tok))
        self.assertTrue(ModelLoader._is_rl_static_component(cpu_only))
        self.assertFalse(ModelLoader._is_rl_static_component(ple_dense))

    def test_bf16_hc_paused_inplace_unlock_live_refusal_and_tail_check(self):
        from rtp_llm.model_loader.model_weight_info import register_paused_inplace_view

        # Simulate qwen4_exp merged HC buffer: [16, 8] BF16,
        # active rows [0..3], zero-padded tail [4..15].
        merged = torch.zeros((16, 8), dtype=torch.bfloat16)
        mix_down = merged[0:2]
        inject = merged[2:4]

        class _HcUnit:
            def __init__(self, merged_down_inject, mix_down, inject):
                self.merged_down_inject = merged_down_inject
                self.mix_down = mix_down
                self.inject = inject

        unit = _HcUnit(merged, mix_down, inject)
        for view in (mix_down, inject):
            view._rtp_requires_restart_for_update = True

        mw = ModelWeights(num_layers=1, device="cpu", dtype=torch.bfloat16)
        mw.set_layer_weight(0, "hc.mix_down", mix_down)
        mw.set_layer_weight(0, "hc.inject", inject)
        mw.bind_rl_refit_registry()
        register_paused_inplace_view(
            mw.weights[0],
            "hc.mix_down",
            owner=unit,
            view_reader=lambda u: u.mix_down,
            parent_reader=lambda u: u.merged_down_inject,
            tail_start=4,
        )
        register_paused_inplace_view(
            mw.weights[0],
            "hc.inject",
            owner=unit,
            view_reader=lambda u: u.inject,
            parent_reader=lambda u: u.merged_down_inject,
            tail_start=4,
        )
        # Static INT64 metadata + CPU PLE shard must stay untouched.
        meta_tensor = torch.tensor([11, 22, 33], dtype=torch.int64)
        ple_shard = torch.zeros((4, 8), dtype=torch.bfloat16)
        mw.set_layer_weight(0, W.qwen4_ple_multipliers, meta_tensor)
        mw.set_layer_weight(0, f"{W.qwen4_ple_ngram_shards}.0", ple_shard)

        new_mix = torch.full((2, 8), 3.0, dtype=torch.bfloat16)
        new_inject = torch.full((2, 8), 5.0, dtype=torch.bfloat16)

        # Live update (default allow_paused_inplace=False) MUST still refuse.
        with self.assertRaisesRegex(PermissionError, "requires a service restart"):
            mw.update_layer_weight(0, "hc.mix_down", new_mix)

        # Full paused RlWeightUpdate transaction succeeds in-place and preserves pointers + zero tail.
        loader = _FakeLoader(
            static_table_keys={(0, f"{W.qwen4_ple_ngram_shards}.0")},
            static_meta_keys={(0, W.qwen4_ple_multipliers)},
            emit_items=[
                (0, "hc.mix_down", "model.layers.0.hc.down"),
                (0, "hc.inject", "model.layers.0.hc.inject"),
            ],
        )
        before_mix_ptr = mix_down.data_ptr()
        before_inj_ptr = inject.data_ptr()
        tx = RlWeightUpdate(
            loader=loader,
            weights=mw,
            device="cpu",
            source_shapes={
                "model.layers.0.hc.down": (2, 8),
                "model.layers.0.hc.inject": (2, 8),
            },
            max_buffer_bytes=1024 * 1024,
            source_dtypes={
                "model.layers.0.hc.down": torch.bfloat16,
                "model.layers.0.hc.inject": torch.bfloat16,
            },
        )
        tx.push("model.layers.0.hc.down", new_mix)
        tx.push("model.layers.0.hc.inject", new_inject)
        receipt = tx.finish()
        self.assertEqual(receipt["hf_sources"], 2)
        self.assertEqual(receipt["internal_tensors"], 2)
        self.assertEqual(receipt["static_table_tensors"], 1)
        self.assertEqual(receipt["static_meta_tensors"], 1)
        self.assertEqual(mix_down.data_ptr(), before_mix_ptr)
        self.assertEqual(inject.data_ptr(), before_inj_ptr)
        self.assertTrue(torch.equal(merged[0:2], new_mix))
        self.assertTrue(torch.equal(merged[2:4], new_inject))
        self.assertTrue(
            torch.equal(merged[4:], torch.zeros((12, 8), dtype=torch.bfloat16))
        )

        # Corrupting the zero-padded tail before commit MUST fail transaction validation.
        tx2 = RlWeightUpdate(
            loader=loader,
            weights=mw,
            device="cpu",
            source_shapes={
                "model.layers.0.hc.down": (2, 8),
                "model.layers.0.hc.inject": (2, 8),
            },
            max_buffer_bytes=1024 * 1024,
        )
        tx2.push("model.layers.0.hc.down", new_mix)
        merged[4, 0] = 1.0
        tx2.push("model.layers.0.hc.inject", new_inject)
        with self.assertRaisesRegex(
            RuntimeError, "trailing padding rows became non-zero"
        ):
            tx2.finish()

    def test_restart_only_target_without_paused_allow_flag_rejected_pre_write(self):
        t = torch.zeros((2, 8), dtype=torch.bfloat16)
        t._rtp_requires_restart_for_update = True
        mw = ModelWeights(num_layers=1, device="cpu", dtype=torch.bfloat16)
        mw.set_layer_weight(0, "fp8_repacked", t)
        loader = _FakeLoader(set(), set(), [(0, "fp8_repacked", "src.w")])
        with self.assertRaisesRegex(PermissionError, "requires a service restart"):
            RlWeightUpdate(
                loader=loader,
                weights=mw,
                device="cpu",
                source_shapes={"src.w": (2, 8)},
                max_buffer_bytes=1024,
            )


class RlVmmWeightContractTest(unittest.TestCase):
    def test_seal_after_initialize_runs_once_and_ignores_failed_init(self):
        class _GenericModel:
            def __init__(self):
                self.outcomes = [False, True, True]
                self.init_calls = 0

            def initialize(self, init_resource):
                self.init_calls += 1
                return self.outcomes.pop(0)

        manager = object.__new__(rl_vmm.RlVmmWeightManager)
        manager._sealed = False
        finish_calls = []

        def _fake_finish(weights, py_model):
            manager._sealed = True
            finish_calls.append((weights, py_model))
            return {"inventory_sha256": "startup"}

        manager.finish_after_initialize = _fake_finish
        model = _GenericModel()
        weights = object()
        recorded = []
        manager.seal_after_initialize(model, weights, recorded.append)

        # Failed initialize() must not seal or record startup inventory.
        self.assertFalse(model.initialize(None))
        self.assertEqual(finish_calls, [])
        self.assertEqual(recorded, [])

        # First successful initialize() seals once.
        self.assertTrue(model.initialize(None))
        self.assertEqual(finish_calls, [(weights, model)])
        self.assertEqual(recorded, [{"inventory_sha256": "startup"}])

        # Second initialize() (e.g. graph capture re-entry) is idempotent.
        self.assertTrue(model.initialize(None))
        self.assertEqual(model.init_calls, 3)
        self.assertEqual(len(finish_calls), 1)
        self.assertEqual(len(recorded), 1)

    def test_vmm_manager_keeps_only_a_weak_model_reference(self):
        class _Model:
            pass

        manager = object.__new__(rl_vmm.RlVmmWeightManager)
        model = _Model()
        model_ref = weakref.ref(model)
        manager.bind_model(model)

        del model
        gc.collect()
        self.assertIsNone(model_ref())

    def test_vmm_sleep_remaps_same_va_and_is_idempotent(self):
        from rtp_llm.resident_weights import vmm as rw_vmm

        driver = _FakeCudaDriver()
        with patch.object(rw_vmm, "_driver", return_value=driver):
            allocation = rw_vmm.VmmAllocation.create(4096, 0, shareable=False)
            original_ptr = allocation.ptr
            self.assertFalse(allocation.remap())
            self.assertEqual(allocation.unmap_for_sleep(), 4096)
            self.assertFalse(allocation.mapped)
            self.assertEqual(allocation.unmap_for_sleep(), 0)
            self.assertTrue(allocation.remap())
            self.assertEqual(allocation.ptr, original_ptr)
            self.assertTrue(allocation.mapped)
            self.assertFalse(allocation.remap())
            allocation.close()

        calls = [call[0] for call in driver.calls]
        self.assertEqual(
            calls,
            [
                "create",
                "reserve",
                "map",
                "access",
                "unmap",
                "release",
                "create",
                "map",
                "access",
                "unmap",
                "release",
                "free_address",
            ],
        )
        map_calls = [call for call in driver.calls if call[0] == "map"]
        self.assertEqual([call[1] for call in map_calls], [original_ptr, original_ptr])
        access_calls = [call for call in driver.calls if call[0] == "access"]
        self.assertEqual(
            [call[3] for call in access_calls],
            [driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE] * 2,
        )
        create_calls = [call for call in driver.calls if call[0] == "create"]
        self.assertEqual(
            [(call[3], call[4], call[5]) for call in create_calls],
            [
                (
                    driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED,
                    0,
                    driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE,
                )
            ]
            * 2,
        )

    def test_vmm_partial_unmap_failure_preserves_state_and_allows_retry(self):
        from rtp_llm.resident_weights import vmm as rw_vmm

        driver = _FakeCudaDriver()
        with patch.object(rw_vmm, "_driver", return_value=driver):
            allocation = rw_vmm.VmmAllocation.create(4096, 0, shareable=False)
            driver.fail_release = True
            with self.assertRaisesRegex(RuntimeError, "cuMemRelease sleep failed"):
                allocation.unmap_for_sleep()
            # Unmap already succeeded: _mapped is False, handle still held.
            self.assertFalse(allocation.mapped)
            self.assertIsNotNone(allocation.handle)
            # Retry must NOT call cuMemUnmap again, and must release the residual handle.
            driver.fail_release = False
            self.assertEqual(allocation.unmap_for_sleep(), 4096)
            self.assertIsNone(allocation.handle)
            allocation.close()

        calls = [call[0] for call in driver.calls]
        self.assertEqual(calls.count("unmap"), 1)
        self.assertEqual(calls.count("release"), 2)
        self.assertEqual(calls.count("free_address"), 1)

    def test_vmm_failed_access_rolls_back_handle_and_allows_retry(self):
        from rtp_llm.resident_weights import vmm as rw_vmm

        driver = _FakeCudaDriver()
        with patch.object(rw_vmm, "_driver", return_value=driver):
            allocation = rw_vmm.VmmAllocation.create(8192, 0, shareable=False)
            original_ptr = allocation.ptr
            allocation.unmap_for_sleep()
            driver.fail_set_access = True
            with self.assertRaisesRegex(RuntimeError, "cuMemSetAccess failed"):
                allocation.remap()
            self.assertFalse(allocation.mapped)
            self.assertIsNone(allocation.handle)
            self.assertEqual(allocation.ptr, original_ptr)
            driver.fail_set_access = False
            self.assertTrue(allocation.remap())
            allocation.close()

        rollback = [call[0] for call in driver.calls]
        self.assertIn("unmap", rollback)
        self.assertEqual(rollback.count("release"), 3)
        self.assertEqual(rollback.count("reserve"), 1)

    def test_qsa_freeze_requires_complete_local_layer_triplets(self):
        loader, source_names, target_names = _fake_qsa_loader()
        frozen_sources = frozenset(
            src for (layer_id, _), src in source_names.items() if layer_id == 3
        )
        required_sources = set(source_names.values()) | {"model.embed_tokens.weight"}
        expected = required_sources - set(frozen_sources)

        resolved_sources, resolved_targets = loader.resolve_rl_source_omissions(
            required_sources, expected
        )
        self.assertEqual(resolved_sources, frozen_sources)
        self.assertEqual(resolved_targets, {(3, name) for name in target_names})
        self.assertEqual(
            loader.get_rl_non_vmm_target_keys(),
            {(layer_id, name) for layer_id in (3, 7) for name in target_names},
        )
        with self.assertRaisesRegex(ValueError, "must be omitted whole"):
            loader.resolve_rl_source_omissions(
                required_sources, expected | {next(iter(frozen_sources))}
            )
        with self.assertRaisesRegex(ValueError, "unsupported missing sources"):
            loader.resolve_rl_source_omissions(
                required_sources, expected - {"model.embed_tokens.weight"}
            )
        with self.assertRaisesRegex(ValueError, "unknown sources"):
            loader.resolve_rl_source_omissions(
                required_sources, expected | {"unexpected.source"}
            )
        with self.assertRaisesRegex(ValueError, "contains duplicates"):
            loader.resolve_rl_source_omissions(
                required_sources, list(expected) + [next(iter(expected))]
            )

    def test_qsa_freeze_skips_only_omitted_sources_from_stream(self):
        loader, source_names, _target_names = _fake_qsa_loader()
        load_config = loader._load_config
        load_config.is_ft_style_weight = False
        load_config.merge_lora = False
        all_groups = []
        for (layer_id, target), source in source_names.items():
            all_groups.append(
                ModelLoader.WeightInfo(
                    _FakeStreamWeight(target, source), layer_id, None
                )
            )
        shared_source = "model.embed_tokens.weight"
        all_groups.append(
            ModelLoader.WeightInfo(
                _FakeStreamWeight("embedding", shared_source), None, None
            )
        )
        frozen_sources = frozenset(
            src for (layer_id, _), src in source_names.items() if layer_id == 3
        )
        received_names = set(source_names.values()) - set(frozen_sources) | {
            shared_source
        }
        named_tensors = [(name, torch.ones(1)) for name in sorted(received_names)]

        with patch.object(
            loader, "_rl_mutable_groups", return_value=(all_groups, [])
        ), patch.object(
            loader,
            "_get_rl_group_source_names",
            side_effect=lambda group: {group.weight.source_name},
        ), patch(
            "rtp_llm.model_loader.loader.TensorCollector", _FakeTensorCollector
        ):
            converted = list(
                loader.prepare_weights_from_tensors(
                    named_tensors,
                    "cpu",
                    max_buffer_bytes=1024,
                    frozen_source_names=frozen_sources,
                )
            )

        converted_targets = {(layer_id, name) for layer_id, name, _ in converted}
        expected_targets = {
            (layer_id, target)
            for (layer_id, target), source in source_names.items()
            if source not in frozen_sources
        } | {(None, "embedding")}
        self.assertEqual(converted_targets, expected_targets)

    def test_bf16_mega_moe_retires_w13_keeps_w2_and_streams_refit_inplace(self):
        import os
        import sys
        import types

        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.bf16_mega_moe import (
            Bf16MegaMoeExecutor,
        )
        from rtp_llm.server.server_args.server_args import setup_args

        # Verify actual DP8 BF16 MegaMoE recipe CLI flags parse cleanly for BI=0 and BI=1.
        for bi_val in ("0", "1"):
            with patch.dict(os.environ, {"RTP_BATCH_INVARIANT": bi_val}):
                parsed = setup_args(
                    [
                        "--moe_strategy",
                        "bf16_mega_moe",
                        "--worker_info_port_num",
                        "12",
                    ]
                )
            self.assertEqual(parsed.moe_config.moe_strategy, "bf16_mega_moe")
            self.assertEqual(parsed.server_config.worker_info_port_num, 12)
            self.assertEqual(parsed.py_hw_kernel_config.batch_invariant, bi_val == "1")

        # Fake DeepGEMM: interleaves L1 (flips rows on dim=-2), returns L2 unchanged.
        fake_dg = types.ModuleType("deep_gemm")

        def _fake_transform(l1, l2):
            return torch.flip(l1, dims=(-2,)).contiguous(), l2

        fake_dg.transform_weights_for_mega_moe = _fake_transform

        mw = ModelWeights(1, "cpu", torch.bfloat16)
        raw_w1 = torch.arange(16, dtype=torch.bfloat16).reshape(1, 4, 4)
        raw_w2 = torch.arange(8, dtype=torch.bfloat16).reshape(1, 4, 2)
        mw.set_layer_weight(0, W.moe_w1, raw_w1)
        mw.set_layer_weight(0, W.moe_w2, raw_w2)
        mw.bind_rl_refit_registry()

        executor = object.__new__(Bf16MegaMoeExecutor)
        executor.cfg = SimpleNamespace(
            layer_id=0,
            n_local_experts=1,
            dim=4,
            moe_inter_dim=2,
            moe_w1_layout="gate_up",
        )
        with patch.dict(sys.modules, {"deep_gemm": fake_dg}):
            executor._transform_routed_weights(mw.weights[0], fake_dg, inter=2)

        # W.moe_w1 must be popped (zero duplicate W13 copy); W.moe_w2 stays in dict.
        self.assertNotIn(W.moe_w1, mw.weights[0])
        self.assertIn(W.moe_w2, mw.weights[0])
        self.assertIs(executor._mega_l2_w, mw.weights[0][W.moe_w2])
        self.assertTrue(
            torch.equal(executor._mega_l1_w, torch.flip(raw_w1, dims=(-2,)))
        )
        l1_ptr = executor._mega_l1_w.data_ptr()
        l2_ptr = executor._mega_l2_w.data_ptr()

        # Test streaming Refit in BOTH arrival orders (W1->W2 and W2->W1).
        for order_idx, order in enumerate(
            [
                [("layer0.w1", W.moe_w1), ("layer0.w2", W.moe_w2)],
                [("layer0.w2", W.moe_w2), ("layer0.w1", W.moe_w1)],
            ]
        ):
            new_w1 = torch.full((1, 4, 4), float(order_idx + 3), dtype=torch.bfloat16)
            new_w1[0, 0, :] = float(order_idx + 10)
            new_w2 = torch.full((1, 4, 2), float(order_idx + 7), dtype=torch.bfloat16)
            loader = _FakeLoader(
                set(),
                set(),
                [(0, target, src) for src, target in order],
            )
            with patch.dict(sys.modules, {"deep_gemm": fake_dg}):
                txn = RlWeightUpdate(
                    loader,
                    mw,
                    "cpu",
                    {"layer0.w1": (1, 4, 4), "layer0.w2": (1, 4, 2)},
                    max_buffer_bytes=4096,
                )
                for src, _ in order:
                    txn.push(src, new_w1 if src == "layer0.w1" else new_w2)
                result = txn.finish()

            self.assertEqual(result["transformed_refit_targets"], 1)
            self.assertEqual(executor._mega_l1_w.data_ptr(), l1_ptr)
            self.assertEqual(executor._mega_l2_w.data_ptr(), l2_ptr)
            self.assertTrue(
                torch.equal(executor._mega_l1_w, torch.flip(new_w1, dims=(-2,)))
            )
            self.assertTrue(torch.equal(executor._mega_l2_w, new_w2))

        # Accidental rebinding of _mega_l1_w must be caught before refit starts.
        saved_l1 = executor._mega_l1_w
        executor._mega_l1_w = saved_l1.clone()
        with self.assertRaisesRegex(RuntimeError, "lost live storage/layout identity"):
            mw.get_refit_registry().resolve_all()
        executor._mega_l1_w = saved_l1

        # Registry holds only a weak owner ref (no reference cycle); GC'd owner fails closed.
        exec_ref = weakref.ref(executor)
        del executor
        gc.collect()
        self.assertIsNone(exec_ref())
        with self.assertRaisesRegex(RuntimeError, "garbage-collected before refit"):
            mw.get_refit_registry().resolve_all()

    def test_vmm_generic_compute_readers_and_refit_targets_verification(self):
        import types

        manager = object.__new__(rl_vmm.RlVmmWeightManager)
        manager._loader = _FakeLoader(set(), set(), [])
        manager._loader.get_rl_non_vmm_target_keys = lambda: set()
        manager._compute_readers = {}
        manager._init_storage_refs = {}
        manager._allocations = []
        manager._allocation_owner_refs = {}
        manager._sealed = True

        mw = ModelWeights(1, "cpu", torch.bfloat16)
        mw.bind_rl_refit_registry()
        l1 = torch.zeros((2, 2), dtype=torch.bfloat16)

        class _Owner:
            def __init__(self, mega_l1_w):
                self._mega_l1_w = mega_l1_w

        owner = _Owner(l1)
        mw.get_refit_registry().register(
            0,
            W.moe_w1,
            owner=owner,
            reader=lambda o: o._mega_l1_w,
            writer=lambda o, v: o._mega_l1_w.copy_(v),
        )
        manager.register_compute_reader(
            0, "bf16.mega_moe.l1_w", owner=owner, reader=lambda o: o._mega_l1_w
        )

        fake_alloc = types.SimpleNamespace(ptr=0x10000, size_bytes=4096, mapped=True)
        fake_binding = rl_vmm._StorageBinding(fake_alloc, 0, 8, "weights")

        with patch.object(manager, "allocation_of", return_value=fake_binding):
            records = manager._collect_live_records(mw, require_mapped=True)
        self.assertEqual(
            set(records),
            {
                "reader:layer.0.bf16.mega_moe.l1_w",
                f"refit:0:{W.moe_w1}",
            },
        )

        fake_alloc.mapped = False
        with patch.object(manager, "allocation_of", return_value=fake_binding):
            with self.assertRaisesRegex(RuntimeError, "unmapped"):
                manager._collect_live_records(mw, require_mapped=True)

        with patch.object(manager, "allocation_of", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "not VMM-backed"):
                manager._collect_live_records(mw, require_mapped=True)

    def test_single_file_safetensors_manifest_and_source_dtypes(self):
        import tempfile
        from pathlib import Path

        from safetensors.torch import save_file

        from rtp_llm.model_loader.weight_manager import WeightManager
        from rtp_llm.rl.topology import (
            checkpoint_source_dtypes,
            checkpoint_source_names,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir)
            tensors = {
                "model.embed_tokens.weight": torch.zeros((4, 8), dtype=torch.bfloat16),
                "model.layers.0.hc.norm.weight": torch.ones((8,), dtype=torch.float32),
            }
            save_file(tensors, str(ckpt / "model.safetensors"))

            names = checkpoint_source_names(ckpt)
            self.assertEqual(names, set(tensors))
            dtypes = checkpoint_source_dtypes(ckpt, set(tensors))
            self.assertEqual(
                dtypes,
                {
                    "model.embed_tokens.weight": "BF16",
                    "model.layers.0.hc.norm.weight": "F32",
                },
            )

            wm = object.__new__(WeightManager)
            wm._weights_loader = SimpleNamespace(
                model_config=SimpleNamespace(ckpt_path=str(ckpt)),
                get_rl_hf_source_names=lambda: sorted(tensors),
            )
            shapes, parsed_dtypes = wm._load_rl_source_manifest()
            self.assertEqual(
                shapes,
                {
                    "model.embed_tokens.weight": (4, 8),
                    "model.layers.0.hc.norm.weight": (8,),
                },
            )
            self.assertEqual(
                parsed_dtypes,
                {
                    "model.embed_tokens.weight": torch.bfloat16,
                    "model.layers.0.hc.norm.weight": torch.float32,
                },
            )

    def test_rl_mutual_exclusion_with_resident_weights_and_backend_restart(self):
        from rtp_llm import start_server
        from rtp_llm.config.py_config_modules import PyEnvConfigs
        from rtp_llm.ops import RoleType

        def _cfg(*, rw_mode="none", restart_limit=0):
            cfg = PyEnvConfigs()
            cfg.role_config.role_type = RoleType.PDFUSION
            cfg.load_config.resident_weights_config.mode = rw_mode
            cfg.server_config.engine_restart_limit = restart_limit
            cfg.profiling_debug_logging_config.debug_load_server = False
            cfg.kv_cache_config.enable_rl_vmm_sleep = False
            cfg.runtime_config.rl_mode = True
            return cfg

        with patch.object(start_server, "init_controller"), patch.object(
            start_server, "_sync_server_shutdown_timeout"
        ), patch.object(start_server, "ProcessManager"):
            with self.assertRaisesRegex(ValueError, "resident_weights_mode"):
                start_server.start_server(_cfg(rw_mode="dev"))
            with self.assertRaisesRegex(ValueError, "in-place backend restart"):
                start_server.start_server(_cfg(restart_limit=2))

    def test_resident_weights_cold_record_and_attach_replay_for_gdn_hc_and_megamoe(
        self,
    ):
        import sys
        import types

        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.bf16_mega_moe import (
            Bf16MegaMoeExecutor,
        )
        from rtp_llm.resident_weights import (
            WeightDict,
            resident_init_scalar,
            resident_init_tensors,
        )

        test_case = self

        class _FakeResidentManager:
            def __init__(self, *, replay_state=None):
                self._replay = replay_state
                self.recorded_tensors = {}
                self.recorded_transforms = {}
                self.recorded_scalars = {}
                self.consumed = set()

            def init_tensors(
                self,
                weight_dict,
                scope,
                transform_key,
                output_names,
                consumed_names,
                builder,
            ):
                if self._replay is not None:
                    self._replay["transforms"].pop((scope, transform_key))
                    return tuple(
                        self._replay["tensors"].pop((scope, n)) for n in output_names
                    )
                out = builder()
                assert out is not None
                out = tuple(out)
                self.recorded_transforms[(scope, transform_key)] = True
                self.consumed.update((scope, n) for n in consumed_names)
                for n, t in zip(output_names, out):
                    self.recorded_tensors[(scope, n)] = t
                return out

            def init_scalar(self, scope, scalar_key, builder):
                if self._replay is not None:
                    return self._replay["scalars"].pop((scope, scalar_key))
                val = builder()
                # Strict JSON scalar compatibility.
                test_case.assertIsInstance(val, (bool, int, float, str, type(None)))
                self.recorded_scalars[(scope, scalar_key)] = val
                return val

            def should_consume(self, weight_dict, scope, consumed_names):
                if self._replay is not None:
                    return False
                self.consumed.update((scope, n) for n in consumed_names)
                return True

        transform_calls = {"dg": 0}

        def _counting_transform(w1, w2):
            transform_calls["dg"] += 1
            return (torch.flip(w1, dims=(-2,)).contiguous(), w2)

        fake_dg = types.SimpleNamespace(
            transform_weights_for_mega_moe=_counting_transform
        )

        def _run_layer_init(layer_dict):
            enabled = bool(
                resident_init_scalar(
                    layer_dict,
                    "gdn.in_proj_fused.enabled",
                    lambda: layer_dict.get(W.linear_attn_qkvz_s) is None,
                )
            )
            qkvz_sz = int(
                resident_init_scalar(
                    layer_dict,
                    "gdn.in_proj_fused.qkvz_size",
                    lambda: int(layer_dict[W.linear_attn_qkvz_w].shape[1]),
                )
            )
            ba_sz = int(
                resident_init_scalar(
                    layer_dict,
                    "gdn.in_proj_fused.ba_size",
                    lambda: int(layer_dict[W.linear_attn_ba_w].shape[1]),
                )
            )
            (fused_gdn,) = resident_init_tensors(
                layer_dict,
                transform_key="gdn.in_proj_fused:rocm=0",
                output_names=("gdn.in_proj_fused.weight",),
                consumed_names=(W.linear_attn_qkvz_w, W.linear_attn_ba_w),
                builder=lambda: (
                    torch.cat(
                        [
                            layer_dict.pop(W.linear_attn_qkvz_w),
                            layer_dict.pop(W.linear_attn_ba_w),
                        ],
                        dim=1,
                    ).contiguous(),
                ),
            )
            layer_dict[W.linear_attn_qkvz_w] = fused_gdn[:, :qkvz_sz]
            layer_dict[W.linear_attn_ba_w] = fused_gdn[:, qkvz_sz : qkvz_sz + ba_sz]

            hc_merged = {}
            for unit_name, down_k, inj_k in (
                (
                    "attn_hyper_connection",
                    W.qwen4_hc_attn_mix_down,
                    W.qwen4_hc_attn_inject,
                ),
                (
                    "mlp_hyper_connection",
                    W.qwen4_hc_mlp_mix_down,
                    W.qwen4_hc_mlp_inject,
                ),
            ):
                tk = f"qwen4.hc.{unit_name}.merged_down_inject"
                (merged,) = resident_init_tensors(
                    layer_dict,
                    transform_key=tk,
                    output_names=(tk,),
                    consumed_names=(down_k, inj_k),
                    builder=lambda dk=down_k, ik=inj_k: (
                        torch.cat([layer_dict[dk], layer_dict[ik]], dim=0).contiguous(),
                    ),
                )
                r = int(layer_dict[down_k].shape[0])
                layer_dict[down_k] = merged[:r]
                layer_dict[inj_k] = merged[r:]
                hc_merged[unit_name] = merged

            executor = object.__new__(Bf16MegaMoeExecutor)
            executor.cfg = SimpleNamespace(
                layer_id=0,
                n_local_experts=1,
                dim=4,
                moe_inter_dim=2,
                moe_w1_layout="gate_up",
            )
            with patch.dict(sys.modules, {"deep_gemm": fake_dg}):
                executor._transform_routed_weights(layer_dict, fake_dg, inter=2)
            return enabled, qkvz_sz, ba_sz, fused_gdn, hc_merged, executor

        cold_mgr = _FakeResidentManager()
        cold_dict = WeightDict(
            0,
            {
                W.linear_attn_qkvz_w: torch.randn((4, 6), dtype=torch.bfloat16),
                W.linear_attn_ba_w: torch.randn((4, 2), dtype=torch.bfloat16),
                W.qwen4_hc_attn_mix_down: torch.randn((4, 8), dtype=torch.bfloat16),
                W.qwen4_hc_attn_inject: torch.randn((4, 8), dtype=torch.bfloat16),
                W.qwen4_hc_mlp_mix_down: torch.randn((4, 8), dtype=torch.bfloat16),
                W.qwen4_hc_mlp_inject: torch.randn((4, 8), dtype=torch.bfloat16),
                W.moe_w1: torch.randn((1, 4, 4), dtype=torch.bfloat16),
                W.moe_w2: torch.randn((1, 4, 2), dtype=torch.bfloat16),
            },
        )
        cold_dict.bind(cold_mgr)
        cold_out = _run_layer_init(cold_dict)
        self.assertEqual(transform_calls["dg"], 1)
        self.assertNotIn(W.moe_w1, cold_dict)
        self.assertIn(W.moe_w2, cold_dict)

        replay_state = {
            "transforms": dict(cold_mgr.recorded_transforms),
            "tensors": dict(cold_mgr.recorded_tensors),
            "scalars": dict(cold_mgr.recorded_scalars),
        }
        replay_mgr = _FakeResidentManager(replay_state=replay_state)
        replay_dict = WeightDict(0, dict(cold_dict))
        replay_dict.bind(replay_mgr)
        replay_out = _run_layer_init(replay_dict)

        self.assertEqual(transform_calls["dg"], 1)
        self.assertEqual(replay_state["transforms"], {})
        self.assertEqual(replay_state["tensors"], {})
        self.assertEqual(replay_state["scalars"], {})
        self.assertEqual(replay_out[:3], cold_out[:3])
        self.assertIs(replay_out[3], cold_out[3])
        self.assertIs(replay_out[5]._mega_l1_w, cold_out[5]._mega_l1_w)
        self.assertIs(replay_out[5]._mega_l2_w, cold_out[5]._mega_l2_w)

    def test_vmm_reap_synchronizes_cuda_before_closing_retired_allocation(self):
        from rtp_llm.model_loader.rl_vmm import RlVmmWeightManager

        dev = torch.device("cuda", 0)
        with patch("rtp_llm.model_loader.rl_vmm.is_available", return_value=True):
            mgr = RlVmmWeightManager(dev)
        events = []

        class _FakeAlloc:
            size_bytes = 4096

            def close(self):
                events.append("close")

        alloc = _FakeAlloc()
        mgr._allocations.append(alloc)
        mgr._allocation_owner_refs[alloc] = [lambda: None]
        mgr._allocation_tags[alloc] = "weights"

        with patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.synchronize",
            side_effect=lambda d: events.append(("sync", d)),
        ):
            count, nbytes = mgr._reap_unowned_allocations()

        self.assertEqual(count, 1)
        self.assertEqual(nbytes, 4096)
        self.assertEqual(events, [("sync", dev), "close"])

    def test_vmm_driver_errors_carry_the_cuda_code_for_oom_retry(self):
        """The OOM retry keys on the CUresult, so a text match must not qualify.

        rl_vmm retries a failed cuMemCreate once after reclaiming cached blocks. Deciding
        that from the message text would also retry unrelated RuntimeErrors that happen to
        mention the string, so _check raises a typed error and is_out_of_memory reads the code.
        """
        from rtp_llm.resident_weights import vmm as rw_vmm

        drv = _FakeCudaDriver()
        with patch.object(rw_vmm, "_driver", return_value=drv):
            # _check turns a driver failure into VmmDriverError carrying the raw CUresult.
            with self.assertRaises(rw_vmm.VmmDriverError) as caught:
                rw_vmm._check((drv.CUresult.CUDA_ERROR_OUT_OF_MEMORY,), "cuMemCreate")
            self.assertEqual(caught.exception.error, drv.CUresult.CUDA_ERROR_OUT_OF_MEMORY)
            self.assertIsInstance(caught.exception, RuntimeError)  # existing handlers still catch
            self.assertTrue(rw_vmm.is_out_of_memory(caught.exception))

            # A different driver code does not qualify.
            self.assertFalse(
                rw_vmm.is_out_of_memory(
                    rw_vmm.VmmDriverError("cuMemCreate", drv.CUresult.CUDA_ERROR_INVALID_VALUE)
                )
            )
            # Neither does an untyped error whose message merely contains the text.
            self.assertFalse(
                rw_vmm.is_out_of_memory(RuntimeError("cuMemCreate failed: OUT_OF_MEMORY"))
            )
            # A successful call still returns its payload unchanged.
            self.assertEqual(rw_vmm._check((drv.CUresult.CUDA_SUCCESS, 7), "cuMemCreate"), 7)

    def test_vmm_allocation_partial_driver_failures_preserve_live_state(self):
        from rtp_llm.resident_weights import vmm

        drv = _FakeCudaDriver()
        with patch.object(vmm, "_driver", return_value=drv):
            # Case 1: remap fails in cuMemSetAccess AND rollback cuMemUnmap fails -> mapping & handle stay tracked.
            alloc = vmm.VmmAllocation.create(4096, 0, shareable=False)
            self.assertTrue(alloc.mapped)
            alloc.unmap_for_sleep()
            self.assertFalse(alloc.mapped)
            drv.fail_on["cuMemSetAccess"] = 999
            drv.fail_on["cuMemUnmap"] = 998
            with self.assertRaises(RuntimeError):
                alloc.remap()
            self.assertTrue(alloc._mapped)
            self.assertFalse(alloc._access_ready)
            self.assertFalse(alloc.mapped)
            self.assertIsNotNone(alloc.handle)
            alloc.close()
            self.assertTrue(alloc._closed)
            self.assertIsNone(alloc.handle)
            self.assertIsNone(alloc.ptr)

            # Case 2: alias unmap succeeds, alias address free fails -> retry close skips second unmap.
            drv.calls.clear()
            alloc2 = vmm.VmmAllocation.create(4096, 0, shareable=True)
            alloc2.writable_alias_ptr()
            drv.calls.clear()
            drv.fail_on["cuMemAddressFree"] = 997
            with self.assertRaises(RuntimeError):
                alloc2.close()
            self.assertFalse(alloc2._writable_alias_mapped)
            self.assertIsNotNone(alloc2._writable_alias_ptr)
            self.assertFalse(alloc2._closed)
            drv.calls.clear()
            alloc2.close()
            # Only primary unmap (NOT alias unmap!) should run on retry.
            ops = [c[0] for c in drv.calls]
            self.assertEqual(ops.count("unmap"), 1)
            self.assertEqual(ops.count("free_address"), 2)
            self.assertTrue(alloc2._closed)

            # Case 3: __init__ fails in cuMemSetAccess AND rollback cuMemUnmap fails -> handle & mapping stay tracked.
            alloc3 = object.__new__(vmm.VmmAllocation)
            drv.fail_on["cuMemSetAccess"] = 996
            drv.fail_on["cuMemUnmap"] = 995
            with self.assertRaises(RuntimeError):
                alloc3.__init__(777, 4096, 0, writable=True, shareable=False)
            self.assertFalse(alloc3._closed)
            self.assertTrue(alloc3._mapped)
            self.assertFalse(alloc3._access_ready)
            self.assertEqual(alloc3.handle, 777)
            self.assertIsNotNone(alloc3.ptr)
            alloc3.close()
            self.assertTrue(alloc3._closed)
            self.assertIsNone(alloc3.handle)
            self.assertIsNone(alloc3.ptr)

            # Case 4: alias creation fails in cuMemSetAccess AND rollback cuMemUnmap fails -> retry cleans up cleanly.
            alloc4 = vmm.VmmAllocation.create(4096, 0, shareable=True)
            drv.fail_on["cuMemSetAccess"] = 994
            drv.fail_on["cuMemUnmap"] = 993
            with self.assertRaises(RuntimeError):
                alloc4.writable_alias_ptr()
            self.assertTrue(alloc4._writable_alias_mapped)
            self.assertFalse(alloc4._writable_alias_access_ready)
            self.assertIsNotNone(alloc4._writable_alias_ptr)
            # Subsequent retry tears down the broken alias and maps a fresh ready alias.
            alias_ptr = alloc4.writable_alias_ptr()
            self.assertEqual(alias_ptr, alloc4._writable_alias_ptr)
            self.assertTrue(alloc4._writable_alias_mapped)
            self.assertTrue(alloc4._writable_alias_access_ready)
            alloc4.close()
            self.assertTrue(alloc4._closed)

    def test_weight_manager_delegates_model_specific_refit_eligibility(self):
        from rtp_llm.model_loader.loader import ModelLoader
        from rtp_llm.model_loader.weight_manager import WeightManager
        from rtp_llm.models.qwen4_exp.qwen4_exp_weight import Qwen4ExpWeight

        for flag in (
            "_qwen4_full_fp8_nvfp4",
            "_qwen4_nvfp4_source",
            "_qwen4_fp8_source",
        ):
            w = object.__new__(Qwen4ExpWeight)
            w.model_config = SimpleNamespace(**{flag: True})
            real_loader = object.__new__(ModelLoader)
            real_loader._weights_info = w
            real_loader._model_weights_info = SimpleNamespace()
            real_loader.model_config = SimpleNamespace(
                enable_fp32_lm_head=False,
                quant_algo=SimpleNamespace(isQuant=lambda: False),
            )
            real_loader.get_load_config = lambda: SimpleNamespace(
                compute_dtype=torch.bfloat16
            )
            wm = object.__new__(WeightManager)
            wm._weights_loader = real_loader
            wm._non_owned_global_weights = {}
            wm._weights = SimpleNamespace(get_global_weight_or_none=lambda _name: None)
            with self.assertRaisesRegex(ValueError, "rejects quantized"):
                wm._validate_rl_model_contract()

        w_bf16 = object.__new__(Qwen4ExpWeight)
        w_bf16.model_config = SimpleNamespace()
        real_loader_ok = object.__new__(ModelLoader)
        real_loader_ok._weights_info = w_bf16
        real_loader_ok._model_weights_info = SimpleNamespace()
        real_loader_ok.model_config = SimpleNamespace(
            enable_fp32_lm_head=False,
            quant_algo=SimpleNamespace(isQuant=lambda: False),
        )
        real_loader_ok.get_load_config = lambda: SimpleNamespace(
            compute_dtype=torch.bfloat16
        )
        wm_ok = object.__new__(WeightManager)
        wm_ok._weights_loader = real_loader_ok
        wm_ok._non_owned_global_weights = {}
        wm_ok._weights = SimpleNamespace(get_global_weight_or_none=lambda _name: None)
        wm_ok._validate_rl_model_contract()

        # Native MXFP4 refits its BF16 non-routed weights; its routed experts are
        # static. Online MXFP8 dense storage stays rejected.
        w_mxfp4 = object.__new__(Qwen4ExpWeight)
        w_mxfp4.model_config = SimpleNamespace(_qwen4_mxfp4_source=True)
        for online_mxfp8, accepted in ((False, True), (True, False)):
            loader = object.__new__(ModelLoader)
            loader._weights_info = w_mxfp4
            loader._model_weights_info = SimpleNamespace()
            loader.model_config = SimpleNamespace(
                enable_fp32_lm_head=False,
                online_mxfp8=online_mxfp8,
                quant_algo=SimpleNamespace(isQuant=lambda: False),
            )
            loader.get_load_config = lambda: SimpleNamespace(
                compute_dtype=torch.bfloat16
            )
            wm = object.__new__(WeightManager)
            wm._weights_loader = loader
            wm._non_owned_global_weights = {}
            wm._weights = SimpleNamespace(get_global_weight_or_none=lambda _name: None)
            if accepted:
                wm._validate_rl_model_contract()
            else:
                with self.assertRaisesRegex(ValueError, "MXFP8"):
                    wm._validate_rl_model_contract()

    def test_mxfp4_routed_experts_are_static_and_excluded_from_refit_sources(self):
        from rtp_llm.model_loader.loader import ModelLoader
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models.qwen4_exp.qwen4_exp_weight import Qwen4ExpWeight
        from rtp_llm.model_loader.ffn_weight import MoeConfig

        info = Qwen4ExpWeight.__new__(Qwen4ExpWeight)
        info.prefix = "model.language_model."
        info.model_config = SimpleNamespace(_qwen4_mxfp4_source=True)
        experts = info._create_moe_expert_weights(MoeConfig(expert_num=1))
        self.assertEqual(
            {w.name for w in experts}, {W.moe_w1, W.moe_s1, W.moe_w2, W.moe_s2}
        )
        for weight in experts:
            self.assertTrue(ModelLoader._is_rl_static_component(weight))
            # Still-present frozen experts are table keys, never metadata snapshots.
            self.assertEqual(
                info.rl_expand_static_target_keys(weight.name, {weight.name: 1}),
                ({weight.name}, set()),
            )
            # Once the MegaMoE executor has popped them there is nothing to track.
            self.assertEqual(
                info.rl_expand_static_target_keys(weight.name, {}), (set(), set())
            )
        for name in (W.moe_gate, W.ffn_w13, W.qwen4_indexer_qk_proj_w):
            self.assertFalse(ModelLoader._is_rl_static_component(_DummyWeight(name)))

        mutable = [
            _DummyWeight(name)
            for name in (W.moe_gate, W.ffn_w13, W.qwen4_indexer_qk_proj_w)
        ]
        groups = [
            ModelLoader.WeightInfo(weight=w, layer_id=0, collector=SimpleNamespace(clear=lambda: None))
            for w in experts + mutable
        ]
        loader = object.__new__(ModelLoader)
        loader._weights_info = info
        with patch.object(
            ModelLoader, "_generate_weight_info", lambda self: ({}, groups)
        ), patch.object(
            ModelLoader,
            "_get_rl_group_source_names",
            lambda self, group: {f"hf.{group.weight.name}"},
        ):
            self.assertEqual(
                set(loader.get_rl_hf_source_names()),
                {f"hf.{w.name}" for w in mutable},
            )
            weights = ModelWeights(num_layers=1, device="cpu", dtype=torch.bfloat16)
            weights.weights[0][W.moe_w1] = torch.zeros(1, dtype=torch.int8)
            weights.weights[0][W.moe_gate] = torch.zeros(1, dtype=torch.bfloat16)
            table, meta = loader.get_rl_static_target_keys(weights)
            self.assertEqual(table, {(0, W.moe_w1)})
            self.assertEqual(meta, set())

    def test_bf16_mega_moe_executor_launch_calls_bf16_mega_moe(self):
        import sys
        import types

        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.bf16_mega_moe import (
            Bf16MegaMoeExecutor,
        )

        called = {}

        def _bf16_mega_moe(*args, **kwargs):
            called["args"] = args
            called["kwargs"] = kwargs

        def _fp8_fp4_mega_moe(*_args, **_kwargs):
            raise AssertionError("Bf16MegaMoeExecutor must not call fp8_fp4_mega_moe")

        fake_dg = types.SimpleNamespace(
            bf16_mega_moe=_bf16_mega_moe,
            fp8_fp4_mega_moe=_fp8_fp4_mega_moe,
        )
        ex = object.__new__(Bf16MegaMoeExecutor)
        ex.cfg = SimpleNamespace(layer_id=3, swiglu_limit=7.0)
        ex._mega_l1_w = torch.zeros((1,), dtype=torch.bfloat16)
        ex._mega_l2_w = torch.zeros((1,), dtype=torch.bfloat16)
        ex._mega_buf = object()
        y = torch.zeros((2, 4), dtype=torch.bfloat16)

        with patch.dict(sys.modules, {"deep_gemm": fake_dg}), patch(
            "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.bf16_mega_moe.sync_cuda_graph_warmup_ranks"
        ) as sync_mock:
            ex._launch(y, 2, y.device)

        sync_mock.assert_called_once()
        self.assertEqual(called["args"][0].data_ptr(), y.data_ptr())
        self.assertIs(called["args"][1], ex._mega_l1_w)
        self.assertIs(called["args"][2], ex._mega_l2_w)
        self.assertIs(called["args"][3], ex._mega_buf)
        self.assertEqual(called["kwargs"]["activation"], "swiglu")
        self.assertEqual(called["kwargs"]["activation_clamp"], 7.0)
        self.assertTrue(called["kwargs"]["fast_math"])


if __name__ == "__main__":
    unittest.main()
