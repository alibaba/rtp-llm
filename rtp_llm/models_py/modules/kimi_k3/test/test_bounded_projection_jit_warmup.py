"""CPU planning/dispatch checks; these do not claim GPU compilation coverage."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "bounded_projection_jit_warmup.py").exists() else HERE.parent
PREFIX = "rtp_llm.models_py.modules."
BF16, FP8, SPLITS = "torch.bfloat16", "torch.float8_e4m3fn", (128, 64, 128)
DEPENDENCIES = dict(
    dense=PREFIX + "dsv41.dsv4_kernel_jit_warmup",
    switch="rtp_llm.utils.warmup",
    f16=PREFIX + "factory.linear.impl.cuda.f16_linear",
    factory=PREFIX + "factory.linear.factory",
    weights="rtp_llm.utils.model_weight",
    plan=PREFIX + "factory.attention.mla_prefill_plan",
    kda=PREFIX + "factory.attention.cuda_kda_impl",
    fla="fla.modules.l2norm",
    mla=PREFIX + "kimi_k3.mla_jit_warmup",
    dsa=PREFIX + "kimi_k3.dsa_jit_warmup",
    replay="rtp_llm.models_py.triton_kernels.linear_replay",
    directed=PREFIX + "kimi_k3.bounded_projection_jit_warmup",
    row_scale="rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale",
)
WEIGHT_KEYS = NS(mla_kv_b_w="kv_up", mla_kv_b_s="kv_scale")


def load_source(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)
    return module


def load_startup_warmup(replay):
    with dependencies(
        torch=metadata_torch(),
        switch=NS(model_warm_up_enabled=lambda: True),
        replay=NS(linear_serial_replay=None),
    ):
        startup = load_source(ROOT / "kernel_jit_warmup.py")
    startup._warmup_replay = replay
    return startup


def dependencies(**items):
    return mock.patch.dict(
        sys.modules,
        {
            (DEPENDENCIES[key] if key in DEPENDENCIES else key): value
            for key, value in items.items()
        },
    )


class Tensor:
    def __init__(self, shape, strides=None, dtype=FP8, device="cuda:0"):
        self.shape, self._stride = shape, strides or (shape[1], 1)
        self.dtype = dtype
        self.device = NS(type=device.split(":")[0], name=device)

    def stride(self, dim=None):
        return self._stride if dim is None else self._stride[dim]


class CudaFp8GEMMLinear:
    is_fp8_gemm_linear = True
    is_f16_linear = False
    dynamic_input_scale = False
    scale_ue8m0 = False
    is_fp8_natural = False

    def __init__(self, weight=None, scales=None, supported=True):
        self.weight = self.raw_weight = weight or Tensor((128, 512))
        self.weight_scales = scales or Tensor((128, 1), (1, 128), "torch.int32")
        self.N, self.K = self.weight.shape
        self.scale_ue8m0, self._flashinfer_linear = True, None
        self.supported, self.rows, self.packed, self.probes = supported, [], [], []

    def __call__(self, hidden):
        self.rows.append(hidden.shape[0])

    def supports_skip_head_mid(self, hidden, splits):
        self.probes.append((hidden.shape, splits))
        return self.supported

    def forward_skip_head_mid(self, hidden, splits):
        self.packed.append((hidden.shape[0], splits))


class CudaF16Linear(CudaFp8GEMMLinear):
    is_f16_linear = True
    is_fp8_gemm_linear = False

    def __init__(self, weight, supported=True):
        view = Tensor(
            weight.shape, (1, weight.shape[0]), weight.dtype, weight.device.name
        )
        super().__init__(view, supported=supported)
        self.raw_weight = weight


class Model(NS):

    def __init__(
        self,
        page=128,
        cache_dtype=BF16,
        prefill_kv_workspace_budget_bytes=6 * 1024**3,
        **config
    ):
        cache = NS(seq_size_per_block=page, kv_cache_base=NS(dtype=cache_dtype))
        super().__init__(
            _max_moe_tokens=65536,
            prefill_kv_workspace_budget_bytes=prefill_kv_workspace_budget_bytes,
            parallelism_config=NS(tp_size=8),
            config=NS(
                max_seq_len=1048576,
                gen_num_per_cycle=4,
                attn_config=NS(nope_head_dim=128, rope_head_dim=64, v_head_dim=128),
            ),
            kv_cache=NS(get_layer_cache_groups=lambda _: [cache]),
            layers=[],
            weight=NS(weights=[]),
        )
        self.config.__dict__.update(config)


class KimiK3KDA:
    def __init__(self, heads):
        self.prefill = NS(local_num_k_heads=heads, head_k_dim=128)
        self.prefill.conv_weights = Tensor((128, 4), dtype=BF16)


def metadata_torch(free=1 << 50):
    torch = mock.MagicMock(bfloat16=BF16, float32="torch.float32")
    torch.inference_mode.return_value = lambda function: function
    allocate = lambda shape, **_: NS(shape=shape)
    torch.zeros.side_effect = torch.empty.side_effect = allocate
    torch.empty_like.side_effect = lambda tensor: allocate(tensor.shape)
    torch.cuda.is_available.return_value = True
    torch.cuda.is_current_stream_capturing.return_value = False
    torch.cuda.mem_get_info.return_value = (free, 1 << 50)
    torch.cuda.get_device_capability.return_value = (10, 3)
    return torch


class BoundedProjectionWarmupTest(unittest.TestCase):
    def setUp(self):
        self.warmup = load_source(ROOT / "bounded_projection_jit_warmup.py")
        self.run_warmup = self.warmup.warmup_kimi_k3_projection_jit

    def test_collection_preserves_outer_wrappers_lazy_weights_and_scale_layouts(self):
        first, other = CudaFp8GEMMLinear(), CudaFp8GEMMLinear()
        other.weight_scales._stride = (1, 256)
        cpu = CudaFp8GEMMLinear(Tensor((128, 512), device="cpu"))
        outer = [
            ("a", first),
            ("nested", NS(weight=first.weight)),
            ("b", CudaFp8GEMMLinear()),
            ("c", other),
            ("cpu", cpu),
        ]
        collected = self.warmup._fp8_projections(NS(named_modules=lambda: outer))
        self.assertEqual([name for name, _ in collected], ["a", "c"])
        raw = Tensor((512, 3072), dtype=BF16)
        quantized = Tensor((3072, 512))
        scales = [
            Tensor((3072, 1), (1, stride), "torch.int32") for stride in (3072, 6144)
        ]
        quant = object()

        def create(weights, key, scale, bias, config):
            self.assertIsNone(bias)
            self.assertIs(config, quant)
            return CudaFp8GEMMLinear(weights[key], weights[scale])

        model = Model(attention_projection_quant_config=quant)
        model.weight.weights = [{"kv_up": raw}] * 2 + [
            {"kv_up": quantized, "kv_scale": scale}
            for scale in (scales[0], scales[0], scales[1])
        ]
        attention = type("KimiK3MLA", (), {})()
        model.layers = [NS(index=i, attention=attention) for i in range(5)]
        with dependencies(
            f16=NS(CudaF16Linear=CudaF16Linear),
            factory=NS(LinearFactory=NS(create_linear_from_weights=create)),
            weights=NS(W=WEIGHT_KEYS),
        ):
            specs = list(self.warmup._kv_up_projections(model))
        self.assertEqual(len(specs), 3)
        self.assertIs(specs[0][1].raw_weight, raw)
        self.assertEqual(specs[0][2], SPLITS)
        self.assertIs(specs[1][1].weight, quantized)
        self.assertIs(specs[1][1].weight_scales, scales[0])
        self.assertIs(specs[2][1].weight_scales, scales[1])

    def _prepare(
        self, budget_bytes, dtype, seq, batch, fp8=False, supported=True, free=1 << 50
    ):
        weight = Tensor((3072 if fp8 else 1024, 512), dtype=FP8 if fp8 else BF16)
        linear = CudaFp8GEMMLinear if fp8 else CudaF16Linear
        projection = linear(weight, supported=supported)
        model = Model(
            cache_dtype=dtype,
            max_seq_len=seq,
            prefill_kv_workspace_budget_bytes=budget_bytes,
        )
        sample = mock.Mock(side_effect=lambda maximum, *_, **__: (1, maximum))

        bf16 = mock.Mock(wraps=self.warmup._warmup_bf16)
        plan = load_source(ROOT.parent / "factory/attention/mla_prefill_plan.py")
        dense = NS(
            _get_deep_gemm_num_sms=lambda *_: 152,
            _release_cuda_cache=lambda *_: None,
            _run_deepgemm_warmup_launches_serialized=lambda _, run: run(),
        )
        with dependencies(
            torch=metadata_torch(free),
            plan=plan,
            dense=dense,
            switch=NS(model_warm_up_enabled=lambda: True),
        ), mock.patch.multiple(
            self.warmup,
            _fp8_projections=lambda _: (),
            _kv_up_projections=lambda _: [(0, projection, SPLITS)],
            _fla_l2norm_specs=lambda *_: (),
            _sample_m_values=sample,
            _warmup_bf16=bf16,
        ):
            self.run_warmup(
                model, NS(is_decode_role=False, max_context_batch_size=batch)
            )
        if fp8:
            self.assertEqual(projection.probes, [])
        else:
            self.assertEqual(projection.probes[0], ((1, 512), SPLITS))
        self.assertEqual(bf16.called, not fp8 and supported)
        samples = [1, sample.call_args.args[0]] if sample.called else []
        packed = [(row, SPLITS) for row in samples] if not fp8 and supported else []
        outer = samples if fp8 else []
        self.assertEqual((projection.rows, projection.packed), (outer, packed))
        return samples[-1] if samples else None

    def test_scheduler_budget_precision_and_backend_bounds(self):
        model = Model()
        for decode, expected in ((False, 65536), (True, 80)):
            model._max_moe_tokens = expected
            self.assertEqual(
                self.warmup._projection_rows(model, NS(is_decode_role=decode)), expected
            )
        # Budget bytes, cache dtype, sequence, batch, FP8, skip support, max M.
        cases = {
            "fp8_fallback": (6 * 1024**3, FP8, 1048576, 1, True, False, 441505),
            "cache_precision": (1024**3, FP8, 1000000, 2, False, True, 220752),
            "request_clamp": (1024**3, BF16, 1000, 3, False, True, 3007),
        }
        for case, (*args, expected) in cases.items():
            with self.subTest(case=case):
                self.assertEqual(self._prepare(*args), expected)
        self.assertIsNone(
            self._prepare(6 * 1024**3, BF16, 1000000, 2, supported=False, free=0)
        )
        with self.assertRaisesRegex(RuntimeError, "needs at least"):
            self._prepare(6 * 1024**3, FP8, 1048576, 1, True, False, free=0)

    def test_bf16_budget_covers_expanded_and_compressed_inputs(self):
        budget = 1024**3
        # 4 heads * (128 + 64 + 128) * 2 = 2560 expanded bytes/token;
        # latent + RoPE retain (512 + 64) * 2 = 1152 bytes/token.
        bytes_per_token = 4 * sum(SPLITS) * 2 + (512 + SPLITS[1]) * 2
        rows = self._prepare(budget, BF16, 1000000, 2)
        self.assertEqual(rows, 289262)
        self.assertLessEqual(rows * bytes_per_token, budget)
        self.assertGreater((rows + 1) * bytes_per_token, budget)

    def test_fp8_warmup_rejects_zero_workspace_budget(self):
        with self.assertRaisesRegex(ValueError, "MLA expanded KV budget .* positive"):
            self._prepare(0, FP8, 500, 2)

    def test_fla_buckets_cover_padded_projection_rows(self):
        for heads, page, rows, maximum in (
            ((12,), 4096, 65536, 12),
            ((96,), 128, 65536, 96),
            ((12, 16), 4096, 65536, 16),
            ((12,), None, 65536, 12),
            ((12,), 128, 65537, 13),
            ((12,), 128, 5461, 2),
        ):
            model = Model(page=page)
            if page is None:
                model.kv_cache = None
            model._max_moe_tokens = (rows + 7) // 8 * 8
            model.layers = [
                NS(index=i, attention=KimiK3KDA(count)) for i, count in enumerate(heads)
            ]
            # Planning must not import the old backend checkpoint constant.
            with self.subTest(heads=heads, page=page, rows=rows), dependencies(
                kda=None
            ):
                max_rows = self.warmup._projection_rows(model, NS(is_decode_role=False))
                specs = list(self.warmup._fla_l2norm_specs(model, max_rows))
                self.assertEqual(
                    [buckets for _, buckets in specs], [tuple(range(1, maximum + 1))]
                )

    def test_fla_device_bounds_and_ineligible_layers(self):
        model = Model()
        first, second, other = KimiK3KDA(12), KimiK3KDA(16), KimiK3KDA(8)
        other.prefill.conv_weights = Tensor((128, 4), device="cuda:1")
        wrong_dim, cpu = KimiK3KDA(96), KimiK3KDA(96)
        wrong_dim.prefill.head_k_dim = 64
        cpu.prefill.conv_weights = Tensor((128, 4), device="cpu")
        model.layers = [
            NS(index=i, attention=attention)
            for i, attention in enumerate(
                (first, second, other, wrong_dim, cpu, KimiK3KDA(0), NS())
            )
        ]
        with dependencies(kda=None):
            specs = list(self.warmup._fla_l2norm_specs(model, 65536))
            self.assertEqual(
                [(device.name, buckets) for device, buckets in specs],
                [
                    ("cuda:0", tuple(range(1, 17))),
                    ("cuda:1", tuple(range(1, 9))),
                ],
            )
            self.assertEqual(list(self.warmup._fla_l2norm_specs(model, 0)), [])

    def test_disabled_or_no_cuda_does_no_dependency_work(self):
        torch = NS(cuda=NS(is_available=lambda: False))
        for enabled in (False, True):
            with self.subTest(enabled=enabled), dependencies(
                switch=NS(model_warm_up_enabled=lambda: enabled),
                torch=torch if enabled else None,
                dense=None,
                fla=None,
            ):
                self.run_warmup(object(), object())

    def test_directed_failure_prevents_successful_startup(self):
        def fail(*_):
            raise RuntimeError("directed compile failed")

        noop = lambda *_: None
        with dependencies(
            mla=NS(warmup_kimi_k3_mla_jit=noop),
            directed=NS(warmup_kimi_k3_projection_jit=fail),
        ):
            startup = load_startup_warmup(noop)
            with self.assertRaisesRegex(RuntimeError, "directed compile failed"):
                startup.warmup_kimi_k3_kernel_jit(object(), object())

    def test_plain_k3_warmup_does_not_import_dsa_dependencies(self):
        projection, mla, replay = mock.Mock(), mock.Mock(), mock.Mock()
        with dependencies(
            mla=NS(warmup_kimi_k3_mla_jit=mla),
            directed=NS(warmup_kimi_k3_projection_jit=projection),
            dsa=None,
        ):
            startup = load_startup_warmup(replay)
            model, resource = NS(dsa_workspace=None), object()
            startup.warmup_kimi_k3_kernel_jit(model, resource)
        for stage in (projection, mla):
            stage.assert_called_once_with(model, resource)
        replay.assert_called_once_with(model)

    def test_packed_decode_loads_row_scale_gemm_even_without_optional_warmup(self):
        startup = load_startup_warmup(mock.Mock())
        startup.model_warm_up_enabled = lambda: False
        device = object()
        for is_decode, exchange, expected in (
            (True, NS(direct=None), 1),
            (True, None, 0),
            (False, NS(direct=None), 0),
        ):
            with self.subTest(is_decode=is_decode, exchange=exchange):
                prepare = mock.Mock()
                layer = NS(
                    attention=NS(
                        _decode_nvfp4_ag=exchange,
                        input=NS(weight=NS(device=device)),
                    )
                )
                with dependencies(row_scale=NS(prepare_row_scale_gemm=prepare)):
                    startup.warmup_kimi_k3_kernel_jit(
                        NS(layers=[layer, layer]), NS(is_decode_role=is_decode)
                    )
                self.assertEqual(prepare.call_args_list, [mock.call(device)] * expected)

    def test_dsa_compile_failure_prevents_successful_startup(self):
        projection, mla, replay = mock.Mock(), mock.Mock(), mock.Mock()
        dsa = mock.Mock(side_effect=RuntimeError("DSA compile failed"))
        with dependencies(
            mla=NS(warmup_kimi_k3_mla_jit=mla),
            directed=NS(warmup_kimi_k3_projection_jit=projection),
            dsa=NS(warmup_kimi_k31_dsa_jit=dsa),
        ):
            startup = load_startup_warmup(replay)
            model, resource = NS(dsa_workspace=object()), object()
            with self.assertRaisesRegex(RuntimeError, "DSA compile failed"):
                startup.warmup_kimi_k3_kernel_jit(model, resource)
        for stage in (projection, mla, dsa):
            stage.assert_called_once_with(model, resource)
        replay.assert_not_called()


class MlaWorkspaceBudgetTest(unittest.TestCase):
    def test_bf16_cache_budget_covers_unpacked_fp8_projection(self):
        plan = load_source(ROOT.parent / "factory/attention/mla_prefill_plan.py")
        for heads, expected in ((1, 512 + 576), (12, 12 * 448 * 2)):
            with self.subTest(heads=heads):
                expanded = plan.expanded_kv_bytes_per_token(
                    heads,
                    *SPLITS,
                    fp8=False,
                    packed=False,
                    fp8_projection_input_dim=512,
                )
                self.assertEqual(expanded, expected)
                workspace = plan.Bf16MlaWorkspaceBudget(0, 8, 512, 64)
                required = workspace.minimum_bytes(17, 64, expanded)
                workspace = plan.Bf16MlaWorkspaceBudget(
                    required, 8, 512, 64, packed_projection=False
                )
                chunked, capacity = workspace.plan_capacity(
                    (17,), (1024,), 64, expanded
                )
                self.assertTrue(chunked)
                self.assertEqual(capacity, 64)

                rows = workspace.full_projection_capacity(expanded) + 1
                with self.assertRaisesRegex(ValueError, "cannot fit current-query"):
                    workspace.plan_capacity((rows,), (1024,), 64, expanded)

    def test_fp8_prefix_slices_cover_unpacked_projection_storage(self):
        plan = load_source(ROOT.parent / "factory/attention/mla_prefill_plan.py")
        heads, page = 12, 128
        bytes_per_token = plan.expanded_kv_bytes_per_token(heads, *SPLITS, fp8=True)
        self.assertEqual(bytes_per_token, heads * (256 * 2 + 192 * 2 + 320))
        # Two pages of packed KV fit, but the unpacked projection needs one
        # page per slice because its V view retains the original BF16 keys.
        budget_bytes = 2 * page * heads * 320 * 3
        options = dict(
            page_tokens=page,
            bytes_per_token=bytes_per_token,
            budget_gib=budget_bytes / 1024**3,
        )
        prefix = plan.plan_prefix_chunks((1,), (2 * page,), **options)
        self.assertEqual([part.length for part in prefix.slices], [page, page])
        self.assertLessEqual(
            prefix.max_expanded_kv_tokens * bytes_per_token, budget_bytes
        )

        cold = plan.plan_prefix_chunks((2 * page,), (0,), **options)
        self.assertFalse(cold.chunked)

    def test_minimum_budget_covers_cold_queries_and_one_prefix_page(self):
        plan = load_source(ROOT.parent / "factory/attention/mla_prefill_plan.py")
        for tp in (2, 8, 16):
            for page in (64, 128):
                for rows in (1, 129, 1000000):
                    with self.subTest(tp=tp, page=page, rows=rows):
                        expanded = 96 // tp * 320 * 2
                        workspace = plan.Bf16MlaWorkspaceBudget(0, tp, 512, 64, rows)
                        required = workspace.minimum_bytes(rows, page, expanded)
                        for prefix in (0, page * 4096):
                            workspace = plan.Bf16MlaWorkspaceBudget(
                                required, tp, 512, 64, rows
                            )
                            workspace.plan_capacity((rows,), (prefix,), page, expanded)
                        below = plan.Bf16MlaWorkspaceBudget(
                            required - 1, tp, 512, 64, rows
                        )
                        prefix = (
                            0
                            if rows > below.full_projection_capacity(expanded)
                            else page * 4096
                        )
                        with self.assertRaises(ValueError):
                            below.plan_capacity((rows,), (prefix,), page, expanded)


if __name__ == "__main__":
    unittest.main()
