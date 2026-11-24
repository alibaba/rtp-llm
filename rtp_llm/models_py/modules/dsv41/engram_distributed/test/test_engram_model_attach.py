# SPDX-License-Identifier: Apache-2.0
"""CPU control-flow tests. Factories are fakes; no CUDA/engine claim is made."""
import unittest
from types import SimpleNamespace
from unittest import mock

from rtp_llm.models_py.modules.dsv41.engram_distributed import runtime as attach
from rtp_llm.models_py.modules.dsv41.engram_distributed.config import (
    EngramOptions,
    ShardConfig,
    StoragePolicy,
)


class RuntimeOwnershipTest(unittest.TestCase):
    def test_package_and_retained_resources_belong_to_one_runtime(self):
        first, second = attach.EngramRuntime(), attach.EngramRuntime()
        package, storage = {"staged": True}, object()
        policy = StoragePolicy.from_environ({"RTP_ENGRAM_STORAGE": "host_shared"})
        options = EngramOptions(policy, ShardConfig(2), "eager")
        first.install(package, options)
        first.retain(storage)
        first.retain(storage)
        self.assertEqual(first.prepared(), (package, options))
        self.assertIsNone(second.prepared())
        self.assertEqual(first._storages, [storage])
        self.assertEqual(second._storages, [])
        with self.assertRaisesRegex(attach.BootstrapError, "PACKAGE_ALREADY_STAGED"):
            first.install({"staged": False}, options)


class Storage:
    def __init__(self, trace, *, close_error=False):
        self.trace = trace
        self.close_error = close_error
        self.pins = 0

    def _pin_graph(self):
        self.trace.append("pin")
        self.pins += 1

    def info(self):
        return dict(
            generation="00000000-0000-0000-0000-000000000001",
            device=1,
            shard_count=2,
            physical_bytes=8192,
            allocation_count=8,
            mapping_count=2,
            graph_pins=self.pins,
            allocations={"private-allocation": "secret-capability"},
        )

    def _unpin_graph(self):
        self.trace.append("unpin")
        self.pins -= 1

    def close(self):
        if self.pins:
            raise RuntimeError("pinned storage")
        self.trace.append("close")
        if self.close_error:
            raise RuntimeError("injected close failure")


class Layer:
    def __init__(self, layer_id, trace, *, release_error=False):
        self.layer_id = layer_id
        self.trace = trace
        self.release_error = release_error

    def release_external_views(self):
        self.trace.append(("release", self.layer_id))
        if self.release_error:
            raise RuntimeError("injected view release failure")


class ModelAttachTest(unittest.TestCase):
    def setUp(self):
        self.trace = []
        self.retained = []
        self.layout = SimpleNamespace(layer_ids=(0, 2))
        self.hash_state = object()
        self.storage = Storage(self.trace)
        self.model = SimpleNamespace(
            _v4_args=SimpleNamespace(
                v41_config={"checkpoint_path": "/small/checkpoint"}
            ),
            v4=SimpleNamespace(
                embed=SimpleNamespace(weight=SimpleNamespace(device="cuda:1")),
                layers=[SimpleNamespace(engram=None) for _ in range(3)],
            ),
            py_hw_kernel_config=SimpleNamespace(enable_cuda_graph=False),
        )
        self.package = {"staged": True}
        self.runtime = attach.EngramRuntime()
        self.use_package = True
        self.env = {}
        self.kwargs = dict(
            layout_factory=self.make_layout,
            hash_factory=self.make_hash,
            layer_factory=self.make_layer,
            attach_factory=self.attach_storage,
            retain=self.retained.append,
            environ=self.env,
        )

    def make_layout(self, config):
        self.trace.append("layout")
        self.assertIs(config, self.model._v4_args.v41_config)
        return self.layout

    def make_hash(self, layout, path, *, device):
        self.trace.append("hash")
        self.assertIs(layout, self.layout)
        self.assertEqual((path, device), ("/small/checkpoint", "cuda:1"))
        return self.hash_state

    def attach_storage(self, package, *, layout, hash_state, device, options):
        self.trace.append("attach")
        self.attached_options = options
        self.assertEqual((package, device), (self.package, "cuda:1"))
        self.assertIs(layout, self.layout)
        self.assertIs(hash_state, self.hash_state)
        return self.storage

    def make_layer(self, config, layer_id, path, device, **kwargs):
        self.trace.append(("layer", layer_id))
        # The first constructed module is not visible while the second loads.
        self.assertTrue(all(layer.engram is None for layer in self.model.v4.layers))
        self.assertEqual(kwargs, {"external_storage": self.storage})
        return Layer(layer_id, self.trace)

    def run_init(self, **overrides):
        kwargs = {**self.kwargs, **overrides}
        if self.use_package and self.runtime.prepared() is None:
            env = kwargs["environ"]
            policy = StoragePolicy.from_environ(
                {"RTP_ENGRAM_STORAGE": "host_shared", **env}
            )
            self.runtime.install(
                self.package,
                EngramOptions(
                    policy,
                    ShardConfig.from_environ(env, inferred_count=2),
                    env.get(attach.EXTERNAL_GRAPH_MODE_ENV, policy.default_graph_mode),
                ),
            )
        return attach.EngramModelAttachment.bind(self.model, self.runtime, **kwargs)

    def test_resolved_shard_count_reaches_attachment(self):
        policy = StoragePolicy.from_environ({"RTP_ENGRAM_STORAGE": "host_shared"})
        options = EngramOptions(policy, ShardConfig(3), "eager")
        self.runtime.install(self.package, options)
        self.run_init(environ={"ENGRAM_SHARD_COUNT": "2"})
        self.assertIs(self.attached_options, options)

    def test_local_tables_rotate_loading_but_preserve_hash_indices(self):
        self.use_package = False
        order = []

        def local_layer(config, layer_id, path, device, **kwargs):
            self.assertEqual(kwargs, {})
            order.append(layer_id)
            return Layer(layer_id, self.trace)

        with mock.patch(
            "torch.distributed.is_initialized", return_value=True
        ), mock.patch("torch.distributed.get_rank", return_value=1):
            state = self.run_init(layer_factory=local_layer)
        self.assertEqual(order, [2, 0])
        self.assertEqual(state.layer_indices, ((0, 0), (2, 1)))
        for layer_id, _, module in state.layers:
            self.assertIs(self.model.v4.layers[layer_id].engram, module)

    def test_sharded_scales_keep_collective_layer_order_on_rank_one(self):
        self.use_package = False
        group = object()
        order = []

        def load(config, layer_id, path, device, *, scale_group):
            self.assertIs(scale_group, group)
            order.append(layer_id)
            return Layer(layer_id, self.trace)

        with mock.patch(
            "torch.distributed.is_initialized", return_value=True
        ), mock.patch("torch.distributed.get_rank", return_value=1):
            state = self.run_init(layer_factory=load, scale_group=group)
        self.assertEqual(order, [0, 2])
        self.assertEqual(state.layer_indices, ((0, 0), (2, 1)))

    def test_p_without_staged_package_cannot_silently_load_local_tables(self):
        self.use_package = False
        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "REQUIRES_EXCHANGE"
        ):
            self.run_init(
                environ={"RTP_ENGRAM_STORAGE": "host_shared", "ENGRAM_SHARD_COUNT": "3"}
            )
        self.assertEqual(self.trace, ["layout"])

    def test_all_layers_bind_one_storage_after_hash_and_attach(self):
        state = self.run_init(retain=None)
        self.assertEqual(
            self.trace, ["layout", "hash", "attach", ("layer", 0), ("layer", 2), "pin"]
        )
        self.assertEqual(state.phase, "READY")
        self.assertTrue(state.external)
        self.assertIs(state.storage, self.storage)
        self.assertIs(self.model._engram_attachment.storage, self.storage)
        self.assertIs(self.model._engram_attachment.hash_state, self.hash_state)
        self.assertEqual(self.model._engram_attachment.layer_indices, ((0, 0), (2, 1)))
        self.assertEqual(self.runtime._storages, [self.storage])
        self.assertIs(self.model.v4.layers[0].engram, state.layers[0][2])
        self.assertIs(self.model.v4.layers[2].engram, state.layers[1][2])

    def test_model_ready_event_requires_publication_and_graph_retention(self):
        self.model.py_hw_kernel_config.enable_cuda_graph = True
        original_emit = attach._LOGGER.log

        def check_published(*args, **kwargs):
            state = self.model._engram_attachment
            self.assertEqual(state.phase, "READY")
            self.assertTrue(state.graph_pin_held and state.process_retained)
            self.assertEqual(self.storage.pins, 1)
            self.assertEqual(self.retained, [self.storage])
            self.assertIs(self.model._engram_attachment.storage, self.storage)
            self.assertTrue(
                all(
                    self.model.v4.layers[lid].engram is layer
                    for lid, _, layer in state.layers
                )
            )
            original_emit(*args, **kwargs)

        with self.assertLogs(attach._LOGGER, level="INFO") as logged:
            with mock.patch.object(
                attach._LOGGER, "log", side_effect=check_published
            ) as emit:
                self.run_init(environ=self.graph_env())
                self.run_init()
                self.model._engram_attachment.require_ready(
                    self.model, is_cuda_graph=True
                )
                emit.assert_called_once()
        event = logged.output[0]
        for field in (
            "event=model_ready phase=model_binding state=READY",
            "device=1",
            "shard_count=2",
            "physical_bytes=8192",
            "allocation_count=8",
            "mapping_count=2",
            "graph_pins=1",
            "graph_mode=process_lifetime",
            "process_retained=True",
            "layer_count=2",
            "duration_ms=",
        ):
            self.assertIn(field, event)
        self.assertNotIn("private-allocation", event)
        self.assertNotIn("secret-capability", event)

    def test_model_failed_event_reports_stage_after_rollback_without_error_text(self):
        error = RuntimeError("secret-capability /private/checkpoint")

        def fail_second(config, layer_id, path, device, **kwargs):
            if layer_id == 2:
                raise error
            return self.make_layer(config, layer_id, path, device, **kwargs)

        with self.assertLogs(attach._LOGGER, level="ERROR") as logged:
            with self.assertRaises(RuntimeError) as caught:
                self.run_init(environ=self.graph_env(), layer_factory=fail_second)
        self.assertIs(caught.exception, error)
        self.assertEqual(self.trace[-2:], [("release", 0), "close"])
        self.assertEqual(len(logged.output), 1)
        event = logged.output[0]
        self.assertIn("event=model_failed phase=layer_construction state=FAILED", event)
        self.assertIn("error_class=RuntimeError", event)
        self.assertNotIn("secret-capability", event)
        self.assertNotIn("/private", event)

    def test_diagnostic_failures_do_not_change_model_publication(self):
        with mock.patch.object(
            self.storage, "info", side_effect=RuntimeError("snapshot failed")
        ):
            with mock.patch.object(
                attach._LOGGER, "log", side_effect=RuntimeError("logger failed")
            ):
                state = self.run_init(environ=self.graph_env())
        self.assertEqual(state.phase, "READY")
        self.assertTrue(state.graph_pin_held and state.process_retained)

    def test_logger_failure_does_not_replace_model_error_or_rollback(self):
        error = RuntimeError("original layer failure")
        with mock.patch.object(
            attach._LOGGER, "log", side_effect=RuntimeError("logger failed")
        ):
            with self.assertRaises(RuntimeError) as caught:
                self.run_init(layer_factory=mock.Mock(side_effect=error))
        self.assertIs(caught.exception, error)
        self.assertEqual(self.model._engram_attachment.phase, "FAILED")
        self.assertEqual(self.trace[-1], "close")

    def test_invalid_graph_mode_is_not_logged_verbatim(self):
        with self.assertLogs(attach._LOGGER, level="ERROR") as logged:
            with self.assertRaisesRegex(
                attach.EngramModelInitializationError, "INVALID_EXTERNAL"
            ):
                self.run_init(environ={attach.EXTERNAL_GRAPH_MODE_ENV: "secret\npath"})
        self.assertIn("graph_mode=invalid", logged.output[0])
        self.assertNotIn("secret", logged.output[0])

    def test_successful_reinitialize_ignores_changed_launch_environment(self):
        state = self.run_init()
        old_trace = list(self.trace)
        self.assertIs(self.run_init(), state)
        self.assertEqual(self.trace, old_trace)
        self.assertEqual(self.retained, [self.storage])

    def test_legacy_has_no_external_keyword_or_retention(self):
        self.use_package = False

        def legacy(config, layer_id, path, device, **kwargs):
            self.assertEqual(kwargs, {})
            return Layer(layer_id, self.trace)

        state = self.run_init(environ={}, layer_factory=legacy)
        self.assertFalse(state.external)
        self.assertIsNone(state.storage)
        self.assertNotIn("attach", self.trace)
        self.assertEqual(self.retained, [])

    def test_no_layer_model_skips_bundle_graph_and_hash(self):
        self.layout.layer_ids = ()
        self.model.py_hw_kernel_config.enable_cuda_graph = True
        state = self.run_init(environ={})
        self.assertEqual(state.phase, "EMPTY")
        self.assertFalse(state.external)
        self.assertEqual(self.trace, ["layout"])
        self.assertIs(self.run_init(), state)

    def test_external_graph_config_rejected_before_hash_or_import(self):
        self.model.py_hw_kernel_config.enable_cuda_graph = True
        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "GRAPH_UNSUPPORTED"
        ):
            self.run_init(environ={attach.EXTERNAL_GRAPH_MODE_ENV: "eager"})
        self.assertEqual(self.trace, ["layout"])

    def test_cohort_enabled_without_exchange_does_not_silently_load_locally(self):
        self.use_package = False
        with self.assertRaisesRegex(
            attach.EngramModelInitializationError,
            "DISTRIBUTED_ENGRAM_REQUIRES_EXCHANGE",
        ):
            self.run_init(
                environ={
                    "RTP_ENGRAM_STORAGE": "host_shared",
                    "RTP_ENGRAM_COHORT": "10.0.0.1,10.0.0.2",
                }
            )

    def graph_env(self):
        return {
            **self.env,
            attach.EXTERNAL_GRAPH_MODE_ENV: attach.PROCESS_LIFETIME_GRAPH,
        }

    def test_decode_graph_opt_in_pins_once_before_ready_and_is_process_retained(self):
        self.model.py_hw_kernel_config.enable_cuda_graph = True
        state = self.run_init(environ=self.graph_env())
        self.assertEqual(state.phase, "READY")
        self.assertEqual(self.storage.pins, 1)
        self.assertTrue(state.graph_pin_held and state.process_retained)
        self.assertEqual(self.retained, [self.storage])
        self.assertIs(self.run_init(environ={}), state)
        self.assertEqual(self.storage.pins, 1)
        self.model._engram_attachment.require_ready(self.model, is_cuda_graph=True)
        self.model._engram_attachment.require_ready(
            self.model, capture_check=lambda: self.fail("decode does not poll CUDA")
        )
        with self.assertRaisesRegex(RuntimeError, "pinned"):
            self.storage.close()
        self.assertNotIn("close", self.trace)

    def test_graph_mode_is_explicit_and_cannot_be_enabled_after_initialization(self):
        self.run_init(environ={attach.EXTERNAL_GRAPH_MODE_ENV: "eager"})
        self.run_init(environ=self.graph_env())
        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "GRAPH_UNSUPPORTED"
        ):
            self.model._engram_attachment.require_ready(self.model, is_cuda_graph=True)
        self.assertEqual(self.storage.pins, 0)

    def test_invalid_graph_mode_fails_before_import(self):
        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "INVALID_EXTERNAL_ENGRAM_GRAPH_MODE"
        ):
            self.run_init(environ={**self.env, attach.EXTERNAL_GRAPH_MODE_ENV: "1"})
        self.assertEqual(self.trace, ["layout"])

    def test_opt_in_only_accepts_decode_graph_but_keeps_prefill_eager(self):
        self.run_init(environ=self.graph_env())
        self.model._engram_attachment.require_ready(
            self.model, is_prefill=True, capture_check=lambda: False
        )
        for fields in (
            dict(is_cuda_graph=True, is_prefill=True),
            dict(is_prefill=True, capture_check=lambda: True),
            dict(is_cuda_graph=True, is_target_verify=True),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(
                attach.EngramModelInitializationError, "DECODE_GRAPH_ONLY"
            ):
                self.model._engram_attachment.require_ready(self.model, **fields)

    def test_decode_role_graph_warmup_may_carry_prefill_or_verify_batch(self):
        # The decode graph warms up on a prefill-shaped batch and on the
        # speculative target-verify batch; both belong to the decode role.
        self.run_init(environ=self.graph_env())
        self.model._is_decode_role = True
        self.model._engram_attachment.require_ready(
            self.model, is_cuda_graph=True, is_prefill=True
        )
        self.model._engram_attachment.require_ready(
            self.model, is_cuda_graph=True, is_target_verify=True
        )
        self.model._is_decode_role = False
        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "DECODE_GRAPH_ONLY"
        ):
            self.model._engram_attachment.require_ready(
                self.model, is_cuda_graph=True, is_target_verify=True
            )

    def test_graph_layer_construction_failure_never_pins_or_publishes(self):
        def fail_second(config, layer_id, path, device, **kwargs):
            if layer_id == 2:
                raise RuntimeError("second layer failed")
            return self.make_layer(config, layer_id, path, device, **kwargs)

        with self.assertRaisesRegex(RuntimeError, "second layer failed"):
            self.run_init(environ=self.graph_env(), layer_factory=fail_second)
        self.assertNotIn("pin", self.trace)
        self.assertEqual(self.trace[-2:], [("release", 0), "close"])
        self.assertTrue(all(layer.engram is None for layer in self.model.v4.layers))
        self.assertEqual(self.retained, [])

    def test_graph_pin_failure_leaves_no_ready_binding(self):
        def fail_pin():
            raise RuntimeError("injected pin failure")

        self.storage._pin_graph = fail_pin
        with self.assertRaisesRegex(RuntimeError, "pin failure"):
            self.run_init(environ=self.graph_env())
        self.assertEqual(self.model._engram_attachment.phase, "FAILED")
        self.assertEqual(self.storage.pins, 0)
        self.assertEqual(self.trace[-3:], [("release", 2), ("release", 0), "close"])
        self.assertEqual(self.retained, [])

    def test_graph_retention_failure_unpins_before_pre_ready_close(self):
        def fail_retain(storage):
            self.assertEqual(storage.pins, 1)
            self.assertEqual(self.model._engram_attachment.phase, "INITIALIZING")
            raise RuntimeError("injected retention failure")

        with self.assertRaisesRegex(RuntimeError, "retention failure"):
            self.run_init(environ=self.graph_env(), retain=fail_retain)
        self.assertEqual(self.storage.pins, 0)
        self.assertEqual(
            self.trace[-4:], ["unpin", ("release", 2), ("release", 0), "close"]
        )
        self.assertTrue(all(layer.engram is None for layer in self.model.v4.layers))

    def test_failed_graph_rollback_retains_resource_without_unmapping(self):
        def fail_unpin():
            raise RuntimeError("injected unpin failure")

        self.storage._unpin_graph = fail_unpin

        def fail_retain(storage):
            if self.model._engram_attachment.phase == "INITIALIZING":
                raise RuntimeError("injected retention failure")
            self.retained.append(storage)

        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "CLEANUP_INCOMPLETE"
        ):
            self.run_init(environ=self.graph_env(), retain=fail_retain)
        self.assertEqual(self.storage.pins, 1)
        self.assertNotIn("close", self.trace)
        self.assertEqual(self.retained, [self.storage])

    def test_missing_lifetime_anchor_rejects_capture_without_releasing_pin(self):
        state = self.run_init(environ=self.graph_env())
        state.process_retained = False
        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "LIFETIME_UNPINNED"
        ):
            self.model._engram_attachment.require_ready(self.model, is_cuda_graph=True)
        self.assertEqual(self.storage.pins, 1)
        self.assertNotIn("close", self.trace)

    def test_ready_binding_cannot_be_replaced_before_capture_or_reinitialized(self):
        state = self.run_init(environ=self.graph_env())
        self.model.v4.layers[0].engram = object()
        for call in (
            lambda: self.model._engram_attachment.require_ready(
                self.model, is_cuda_graph=True
            ),
            self.run_init,
        ):
            with self.assertRaisesRegex(
                attach.EngramModelInitializationError, "BINDING_CHANGED"
            ):
                call()
        self.assertEqual(state.phase, "READY")
        self.assertEqual(self.storage.pins, 1)
        self.assertNotIn("close", self.trace)

    def test_ready_forward_does_not_walk_layers_or_query_cuda(self):
        state = self.run_init()
        with mock.patch.object(self.model.v4, "layers", None):
            state.require_ready(
                self.model, capture_check=lambda: self.fail("unexpected CUDA query")
            )

    def test_hash_failure_does_not_import_or_publish(self):
        def bad_hash(*args, **kwargs):
            raise ValueError("tokenizer hash ABI mismatch")

        with self.assertRaisesRegex(ValueError, "tokenizer hash"):
            self.run_init(hash_factory=bad_hash)
        self.assertEqual(self.trace, ["layout"])
        self.assertIsNone(self.model._engram_attachment.hash_state)
        self.assertEqual(self.model._engram_attachment.layer_indices, ())

    def test_failed_attach_does_not_load_private_tables(self):
        def bad_attach(*args, **kwargs):
            raise ValueError("generation mismatch")

        with self.assertRaisesRegex(ValueError, "generation mismatch"):
            self.run_init(attach_factory=bad_attach)
        self.assertEqual(self.trace, ["layout", "hash"])
        self.assertEqual(self.retained, [])

    def test_layer_failure_releases_views_before_close_without_publishing(self):
        def bad_layer(config, layer_id, path, device, **kwargs):
            if layer_id == 2:
                raise ValueError("missing projection")
            return self.make_layer(config, layer_id, path, device, **kwargs)

        with self.assertRaisesRegex(ValueError, "missing projection"):
            self.run_init(layer_factory=bad_layer)
        self.assertEqual(self.trace[-2:], [("release", 0), "close"])
        self.assertTrue(all(layer.engram is None for layer in self.model.v4.layers))
        self.assertIsNone(self.model._engram_attachment.hash_state)
        self.assertEqual(self.model._engram_attachment.layer_indices, ())
        self.assertEqual(self.retained, [])
        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "NOT_RETRYABLE"
        ):
            self.run_init()

    def test_cleanup_failure_retains_mapping_and_reports_resource(self):
        self.storage.close_error = True

        def bad_layer(*args, **kwargs):
            raise ValueError("projection failure")

        with self.assertRaises(attach.EngramModelInitializationError) as raised:
            self.run_init(layer_factory=bad_layer, retain=None)
        self.assertEqual(raised.exception.code, "ENGRAM_CLEANUP_INCOMPLETE")
        self.assertIs(raised.exception.resource, self.model._engram_attachment)
        self.assertIn(self.storage, raised.exception.resource.failed_resources)
        self.assertEqual(self.runtime._storages, [self.storage])
        self.assertEqual(raised.exception.resource.phase, "FAILED")

    def test_attach_cleanup_pending_resource_is_not_lost(self):
        self.storage.close_error = True

        def bad_attach(*args, **kwargs):
            error = RuntimeError("native import cleanup pending")
            error.resource = self.storage
            raise error

        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "CLEANUP_INCOMPLETE"
        ):
            self.run_init(attach_factory=bad_attach)
        self.assertEqual(self.retained, [self.storage])

    def test_publication_failure_rolls_back_every_layer(self):
        class RejectNewModule:
            def __init__(self):
                self._engram = None

            @property
            def engram(self):
                return self._engram

            @engram.setter
            def engram(self, value):
                if value is not None:
                    raise ValueError("injected publication failure")
                self._engram = value

        self.model.v4.layers[2] = RejectNewModule()
        with self.assertRaisesRegex(ValueError, "publication failure"):
            self.run_init()
        self.assertTrue(all(layer.engram is None for layer in self.model.v4.layers))
        self.assertEqual(self.trace[-3:], [("release", 2), ("release", 0), "close"])
        self.assertEqual(self.model._engram_attachment.layer_indices, ())
        self.assertEqual(self.retained, [])

    def test_lifetime_anchor_failure_rolls_back_before_forward(self):
        def fail_retain(resource):
            raise RuntimeError("injected retention failure")

        with self.assertRaisesRegex(RuntimeError, "retention failure"):
            self.run_init(retain=fail_retain)
        self.assertTrue(all(layer.engram is None for layer in self.model.v4.layers))
        self.assertEqual(self.trace[-3:], [("release", 2), ("release", 0), "close"])
        self.assertIsNone(self.model._engram_attachment.hash_state)

    def test_reentrant_initialization_fails_without_second_import(self):
        def reenter(*args, **kwargs):
            return self.run_init()

        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "NOT_RETRYABLE"
        ):
            self.run_init(hash_factory=reenter)
        self.assertEqual(self.trace, ["layout"])
        self.assertEqual(self.model._engram_attachment.phase, "FAILED")

    def test_view_release_failure_keeps_module_and_mapping(self):
        failed_layer = Layer(0, self.trace, release_error=True)

        def bad_layer(config, layer_id, path, device, **kwargs):
            if layer_id == 2:
                raise ValueError("projection failure")
            self.assertEqual(layer_id, failed_layer.layer_id)
            return failed_layer

        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "CLEANUP_INCOMPLETE"
        ):
            self.run_init(layer_factory=bad_layer)
        resources = self.model._engram_attachment.failed_resources
        self.assertIn(failed_layer, resources)
        self.assertIn(self.storage, resources)
        self.assertEqual(self.retained, [self.storage])

    def test_eager_graph_api_rejected_and_normal_eager_allowed(self):
        self.run_init(environ={attach.EXTERNAL_GRAPH_MODE_ENV: "eager"})
        self.model._engram_attachment.require_ready(
            self.model, capture_check=lambda: False
        )
        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "GRAPH_UNSUPPORTED"
        ):
            self.model._engram_attachment.require_ready(self.model, is_cuda_graph=True)
        with self.assertRaisesRegex(
            attach.EngramModelInitializationError, "GRAPH_UNSUPPORTED"
        ):
            self.model._engram_attachment.require_ready(
                self.model, capture_check=lambda: True
            )

    def test_legacy_guard_does_not_query_cuda_capture(self):
        self.model._engram_attachment = attach.EngramModelAttachment(phase="READY")
        self.model._engram_attachment.require_ready(
            self.model,
            is_cuda_graph=True,
            capture_check=lambda: self.fail("legacy mode must not query CUDA"),
        )

    def test_failed_external_model_cannot_forward(self):
        self.model._engram_attachment = attach.EngramModelAttachment(
            phase="FAILED", external=True
        )
        with self.assertRaisesRegex(attach.EngramModelInitializationError, "NOT_READY"):
            self.model._engram_attachment.require_ready(self.model)

    def test_legacy_success_cannot_be_switched_in_process(self):
        self.use_package = False

        def legacy(*args, **kwargs):
            return Layer(args[1], self.trace)

        state = self.run_init(environ={}, layer_factory=legacy)
        self.assertIs(self.run_init(), state)
        self.assertFalse(state.external)
        self.assertNotIn("attach", self.trace)


if __name__ == "__main__":
    unittest.main()
