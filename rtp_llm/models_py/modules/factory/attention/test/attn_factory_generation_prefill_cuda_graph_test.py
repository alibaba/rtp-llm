import types
import unittest
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.modules.factory.attention import attn_factory
from rtp_llm.models_py.modules.factory.attention.accuracy.recording_wrapper import (
    RecordingWrapper,
)
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import (
    FMHAImplBase,
    MlaImplBase,
    get_mtp_attention_capabilities,
)


class _StubAttentionImpl:
    accepts_fmha_config = False
    graph_safe = False

    @classmethod
    def support(cls, _attn_configs, _attn_inputs):
        return True

    @classmethod
    def support_parallelism_config(cls, _parallelism_config):
        return True

    @classmethod
    def is_sparse(cls):
        return False

    def __init__(self, *_args, **_kwargs):
        pass

    def support_cuda_graph(self):
        return True

    def supports_generation_prefill_cuda_graph(self):
        return self.graph_safe


class _UnsafeAttentionImpl(_StubAttentionImpl):
    pass


class _SafeAttentionImpl(_StubAttentionImpl):
    graph_safe = True


class _NoCudaGraphAttentionImpl(_SafeAttentionImpl):
    def support_cuda_graph(self):
        return False


class _ConstructorFailureAttentionImpl(_SafeAttentionImpl):
    def __init__(self, *_args, **_kwargs):
        raise RuntimeError("injected attention constructor failure")


class _GenerationOnlyAttentionImpl(_SafeAttentionImpl):
    cuda_graph_selection_modes = frozenset(
        {attn_factory.CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH}
    )


class _NoPrefillCpAttentionImpl(_SafeAttentionImpl):
    support_parallelism_config = classmethod(
        FMHAImplBase.support_parallelism_config.__func__
    )

    @classmethod
    def support_prefill_cp(cls):
        return False

    def __init__(self, _configs, _inputs, parallelism_config):
        self.parallelism_config = parallelism_config


class AttentionFactoryGenerationPrefillCudaGraphTest(unittest.TestCase):

    def setUp(self):
        self.attn_configs = types.SimpleNamespace(
            rope_config=types.SimpleNamespace(style=None),
            need_rope_kv_cache=False,
        )
        self.attn_inputs = types.SimpleNamespace(is_prefill=True)

    def _select(self, implementations, mode=None, is_cuda_graph=True):
        with patch.object(attn_factory, "PREFILL_MHA_IMPS", implementations):
            return attn_factory.get_fmha_impl(
                self.attn_configs,
                None,
                self.attn_inputs,
                is_cuda_graph=is_cuda_graph,
                cuda_graph_selection_mode=mode,
            )

    def _select_decode(self, implementations):
        self.attn_inputs.is_prefill = False
        with patch.object(attn_factory, "DECODE_MHA_IMPS", implementations):
            return attn_factory.get_fmha_impl(
                self.attn_configs,
                None,
                self.attn_inputs,
                is_cuda_graph=True,
            )

    def test_generation_prefill_graph_selects_declared_safe_backend(self):
        selected = self._select(
            [_SafeAttentionImpl],
            attn_factory.CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH,
        )
        self.assertIsInstance(selected, _SafeAttentionImpl)

    def test_generation_prefill_graph_rejects_semantic_backend_instead_of_skipping_it(
        self,
    ):
        with self.assertRaises(
            attn_factory.GenerationPrefillCudaGraphUnsupportedBackend
        ):
            self._select(
                [_UnsafeAttentionImpl, _SafeAttentionImpl],
                attn_factory.CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH,
            )

    def test_generation_prefill_graph_rejects_when_no_backend_matches(self):
        for implementations in ([], [_NoCudaGraphAttentionImpl]):
            with (
                self.subTest(implementations=implementations),
                self.assertRaises(
                    attn_factory.GenerationPrefillCudaGraphUnsupportedBackend
                ),
            ):
                self._select(
                    implementations,
                    attn_factory.CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH,
                )

    def test_generation_prefill_graph_does_not_fallback_after_constructor_failure(
        self,
    ):
        with self.assertRaisesRegex(
            RuntimeError, "injected attention constructor failure"
        ):
            self._select(
                [_ConstructorFailureAttentionImpl, _SafeAttentionImpl],
                attn_factory.CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH,
            )

    def test_role_specific_backend_is_filtered_before_decode_selection(self):
        selected = self._select_decode(
            [_GenerationOnlyAttentionImpl, _SafeAttentionImpl]
        )
        self.assertIsInstance(selected, _SafeAttentionImpl)

    def test_default_modes_keep_existing_routing(self):
        self.assertIsInstance(
            self._select([_UnsafeAttentionImpl], mode=None, is_cuda_graph=False),
            _UnsafeAttentionImpl,
        )
        with self.assertRaises(ValueError):
            self._select([_SafeAttentionImpl], mode="invalid_graph_mode")
        self.assertIsInstance(
            self._select(
                [_ConstructorFailureAttentionImpl, _SafeAttentionImpl],
                mode=None,
                is_cuda_graph=False,
            ),
            _SafeAttentionImpl,
        )

    def test_decode_graph_skips_backend_without_graph_support(self):
        selected = self._select_decode([_NoCudaGraphAttentionImpl, _SafeAttentionImpl])
        self.assertIsInstance(selected, _SafeAttentionImpl)

    def test_decode_graph_fails_when_no_backend_supports_graph(self):
        with self.assertRaisesRegex(Exception, "can not find mha type"):
            self._select_decode([_NoCudaGraphAttentionImpl])


class AttentionFactoryGenerationPrefillMlaCudaGraphTest(
    AttentionFactoryGenerationPrefillCudaGraphTest
):
    def setUp(self):
        super().setUp()
        self.attn_configs.indexer_topk = 0
        self.attn_configs.is_sparse = False
        self.attn_inputs.cu_kv_seqlens_device = torch.tensor([0, 1])
        self.weight = types.SimpleNamespace(
            weights={}, get_global_weight_or_none=lambda _name: None
        )

    def _select(self, implementations, mode=None, is_cuda_graph=True):
        with patch.object(attn_factory, "PREFILL_MLA_IMPS", implementations):
            return attn_factory.get_mla_impl(
                self.attn_configs,
                self.weight,
                self.attn_inputs,
                is_cuda_graph=is_cuda_graph,
                cuda_graph_selection_mode=mode,
            )

    def _select_decode(self, implementations):
        self.attn_inputs.is_prefill = False
        with patch.object(attn_factory, "DECODE_MLA_IMPS", implementations):
            return attn_factory.get_mla_impl(
                self.attn_configs, self.weight, self.attn_inputs, is_cuda_graph=True
            )

    def test_decode_graph_fails_when_no_backend_supports_graph(self):
        with self.assertRaisesRegex(Exception, "can not find mla type"):
            self._select_decode([_NoCudaGraphAttentionImpl])

    def test_default_modes_keep_existing_routing(self):
        # Unlike MHA, MLA construction errors are not swallowed in eager mode.
        self.assertIsInstance(
            self._select([_UnsafeAttentionImpl], mode=None, is_cuda_graph=False),
            _UnsafeAttentionImpl,
        )
        with self.assertRaises(ValueError):
            self._select([_SafeAttentionImpl], mode="invalid_graph_mode")

    def test_prefill_checks_short_sequence_once_and_skips_the_check_under_cp(self):
        class Sparse(_StubAttentionImpl):
            @classmethod
            def is_sparse(cls):
                return True

        self.attn_configs.indexer_topk = 4
        self.attn_configs.is_sparse = True
        for cp, expected in ((False, _SafeAttentionImpl), (True, Sparse)):
            with self.subTest(cp=cp):
                lengths = types.SimpleNamespace(max=Mock(return_value=torch.tensor(4)))
                self.attn_inputs.cu_kv_seqlens_device = lengths
                parallelism = types.SimpleNamespace(
                    prefill_cp_config=types.SimpleNamespace(is_enabled=lambda: cp)
                )
                with patch.object(
                    attn_factory, "PREFILL_MLA_IMPS", [Sparse, _SafeAttentionImpl]
                ):
                    selected = attn_factory.get_mla_impl(
                        self.attn_configs,
                        self.weight,
                        self.attn_inputs,
                        parallelism_config=parallelism,
                    )
                self.assertIsInstance(selected, expected)
                self.assertEqual(lengths.max.call_count, 0 if cp else 1)


class SparseMlaPromptPrefillRoutingTest(unittest.TestCase):
    def test_prompt_seeding_keeps_cp_prefill_backend(self):
        self._check_route(cp_enabled=True, verify=False, extend=False)

    def test_decode_verify_and_extend_keep_decode_backend(self):
        for verify, extend in ((True, False), (False, True)):
            with self.subTest(verify=verify, extend=extend):
                self._check_route(cp_enabled=False, verify=verify, extend=extend)

    def _check_route(self, cp_enabled, verify, extend):
        class CpSparseImpl(_StubAttentionImpl):
            @classmethod
            def is_sparse(cls):
                return True

            @classmethod
            def support_parallelism_config(cls, parallelism):
                return parallelism.prefill_cp_config.is_enabled()

        class DecodeSparseImpl(CpSparseImpl):
            @classmethod
            def support_parallelism_config(cls, parallelism):
                return not parallelism.prefill_cp_config.is_enabled()

        inputs = types.SimpleNamespace(
            is_prefill=True,
            is_target_verify=verify,
            is_draft_extend=extend,
            sequence_lengths=torch.empty(0, dtype=torch.int32),
            cu_kv_seqlens_device=torch.tensor([0, 1024]),
        )
        configs = types.SimpleNamespace(is_sparse=True, indexer_topk=8)
        parallelism = types.SimpleNamespace(
            prefill_cp_config=types.SimpleNamespace(is_enabled=lambda: cp_enabled)
        )
        weight = types.SimpleNamespace(
            weights={}, get_global_weight_or_none=lambda _name: None
        )
        with patch.object(
            attn_factory, "PREFILL_MLA_IMPS", [CpSparseImpl]
        ), patch.object(attn_factory, "DECODE_MLA_IMPS", [DecodeSparseImpl]):
            impl = attn_factory.get_mla_impl(
                configs, weight, inputs, parallelism_config=parallelism
            )
        self.assertIs(
            type(impl), DecodeSparseImpl if verify or extend else CpSparseImpl
        )


class AttnFactoryRegistryDispatchTest(unittest.TestCase):
    """Every registry entry must accept the dispatcher's positional call.

    ``AttnImplFactory.get_fmha_impl`` invokes the selected registry function
    with nine positional arguments: (attn_configs, weight, attn_inputs,
    fmha_config, quant_config, is_cuda_graph, max_seq_len, parallelism_config,
    cuda_graph_selection_mode). A family that lags behind that signature only
    fails when it is actually routed to -- the qwen4 sparse-GQA path hit
    "takes from 3 to 8 positional arguments but 9 were given" in the MTP smoke.
    """

    def test_model_backend_registration_is_explicit_and_cannot_replace_an_owner(self):
        factory = attn_factory.AttnImplFactory
        with patch.object(
            factory, "FMHA_IMPL_REGISTRY", dict(factory.FMHA_IMPL_REGISTRY)
        ):
            backend = lambda *args, **kwargs: None
            factory.register_fmha_impl("test_model_backend", backend)
            factory.register_fmha_impl("test_model_backend", backend)
            self.assertIs(factory.get_fmha_impl_method("test_model_backend"), backend)
            with self.assertRaisesRegex(ValueError, "already registered"):
                factory.register_fmha_impl("test_model_backend", lambda: None)
            factory.FMHA_IMPL_REGISTRY.pop("sparse_gqa", None)
            with self.assertRaisesRegex(ValueError, "Unsupported attention type"):
                factory.get_fmha_impl_method("sparse_gqa")

    def test_target_verify_capture_reads_selected_backend_contract(self):
        factory = attn_factory.AttnImplFactory
        positions = torch.tensor([0, 7])
        inner = MlaImplBase.__new__(MlaImplBase)
        inner.mtp_positions = positions
        inner.requires_uniform_verify_lengths = True
        wrapper = RecordingWrapper(inner, None, None)
        self.assertIs(get_mtp_attention_capabilities(wrapper).mtp_positions, positions)
        model = Mock()
        model.getAttentionConfigs.return_value = types.SimpleNamespace(
            use_mla=False, is_sparse=False
        )
        with patch.dict(
            factory.FMHA_IMPL_REGISTRY, {"mha": Mock(return_value=wrapper)}
        ):
            for capture, target in ((True, True), (False, True), (True, False)):
                with self.subTest(capture=capture, target=target):
                    inputs = types.SimpleNamespace(
                        is_target_verify=target, requires_uniform_verify_lengths=False
                    )
                    actual = factory.get_fmha_impl(
                        model, Mock(), None, inputs, is_cuda_graph=capture
                    )
                    self.assertIs(actual, wrapper)
                    self.assertEqual(
                        inputs.requires_uniform_verify_lengths, capture and target
                    )

    def test_opaque_backend_preserves_target_verify_constraint(self):
        factory = attn_factory.AttnImplFactory
        model = Mock()
        model.getAttentionConfigs.return_value = types.SimpleNamespace(
            use_mla=False, is_sparse=False
        )
        inputs = types.SimpleNamespace(
            is_target_verify=True, requires_uniform_verify_lengths=True
        )
        for backend in (object(), RecordingWrapper(object(), None, None)):
            with patch.dict(
                factory.FMHA_IMPL_REGISTRY, {"mha": Mock(return_value=backend)}
            ):
                actual = factory.get_fmha_impl(
                    model, Mock(), None, inputs, is_cuda_graph=True
                )
                self.assertIs(actual, backend)
                self.assertTrue(inputs.requires_uniform_verify_lengths)

    def test_registry_functions_accept_the_dispatcher_call(self):
        import inspect

        dispatcher_args = (None,) * 9
        self.assertTrue(attn_factory.AttnImplFactory.FMHA_IMPL_REGISTRY)
        for name, fn in attn_factory.AttnImplFactory.FMHA_IMPL_REGISTRY.items():
            try:
                inspect.signature(fn).bind(*dispatcher_args)
            except TypeError as error:
                self.fail(
                    f"registry entry {name!r} ({fn.__name__}) cannot bind the "
                    f"dispatcher's 9 positional arguments: {error}"
                )


class AttentionFactoryPrefillCpDecodeTest(unittest.TestCase):
    def _select(self, is_prefill):
        config = types.SimpleNamespace(
            prefill_cp_config=types.SimpleNamespace(is_enabled=lambda: True)
        )
        configs = types.SimpleNamespace(
            rope_config=types.SimpleNamespace(style=None),
            need_rope_kv_cache=False,
        )
        inputs = types.SimpleNamespace(is_prefill=is_prefill)
        registry = "PREFILL_MHA_IMPS" if is_prefill else "DECODE_MHA_IMPS"
        with patch.object(attn_factory, registry, [_NoPrefillCpAttentionImpl]):
            selected = attn_factory.get_fmha_impl(
                configs, None, inputs, parallelism_config=config
            )
        return selected, config

    def test_decode_with_prefill_cp_keeps_regular_tp_backend(self):
        selected, config = self._select(is_prefill=False)
        self.assertIsInstance(selected, _NoPrefillCpAttentionImpl)
        self.assertIs(selected.parallelism_config, config)
        self.assertTrue(config.prefill_cp_config.is_enabled())

    def test_prefill_cp_still_rejects_backend_without_cp_support(self):
        with self.assertRaisesRegex(Exception, "can not find mha type"):
            self._select(is_prefill=True)


if __name__ == "__main__":
    unittest.main()
