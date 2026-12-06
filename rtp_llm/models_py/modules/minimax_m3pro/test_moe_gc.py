"""Run the M3 Pro operator comparison with torchrun on four or eight SM100/103 GPUs."""

import gc
import os
import sys
import unittest
import weakref
from contextlib import contextmanager, nullcontext
from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

from rtp_llm.models_py.modules.minimax_m3pro import moe
from rtp_llm.ops import RoleType
from rtp_llm.utils.model_weight import W


def _checkpoint(experts, shared):
    hidden, inter = 7168, 5120

    def payload(shape):
        return torch.randint(-128, 128, shape, dtype=torch.int8, device="cuda")

    def scales(shape):
        return torch.randint(43, 63, shape, dtype=torch.uint8, device="cuda").view(
            torch.float8_e4m3fn
        )

    def fp32(shape):
        return torch.ones(shape, dtype=torch.float32, device="cuda")

    result = {
        W.moe_w1: payload((experts, inter * 2, hidden // 2)),
        W.moe_w2: payload((experts, hidden, inter // 2)),
        W.moe_s1: scales((experts, inter * 2, hidden // 16)),
        W.moe_s2: scales((experts, hidden, inter // 16)),
        W.moe_w1_s2: fp32((experts, 2)) * torch.tensor([96, 64], device="cuda"),
        W.moe_w2_s2: fp32((experts,)) * 80,
        W.moe_w1_i_s: fp32((experts, 2)),
        W.moe_w2_i_s: fp32((experts,)),
    }
    if shared:
        for w, s, rows, cols in (
            (moe.DENSE_GATE_WEIGHT, moe.DENSE_GATE_SCALE, inter, hidden),
            (moe.DENSE_UP_WEIGHT, moe.DENSE_UP_SCALE, inter, hidden),
            (moe.DENSE_DOWN_WEIGHT, moe.DENSE_DOWN_SCALE, hidden, inter),
        ):
            result[w] = torch.randint(
                -4, 5, (rows, cols), dtype=torch.int8, device="cuda"
            ).to(torch.float8_e4m3fn)
            result[s] = torch.randint(
                118, 123, (rows, cols // 32), dtype=torch.uint8, device="cuda"
            )
    return result


class M3ProGCRoutingTest(unittest.TestCase):
    def test_prefill_router_keeps_the_loader_weight_update_alias(self):
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import (
            CudaF16Linear,
        )

        def initialize_gate(layer, config, parallelism, weights):
            torch.nn.Module.__init__(layer)
            layer.parallelism_config = parallelism
            layer.gate = CudaF16Linear(weights[W.moe_gate])

        for role in (RoleType.PREFILL, RoleType.DECODE):
            with self.subTest(role=role):
                weights = {W.moe_gate: torch.arange(12, dtype=torch.float32).reshape(4, 3)}
                original = weights[W.moe_gate]
                with patch.object(moe.GenericMoeLayer, "__init__", initialize_gate):
                    layer = moe.M3ProMoeLayer(None, SimpleNamespace(role_type=role), weights)
                self.assertIs(weights[W.moe_gate], original)
                self.assertEqual(layer.gate.gate.weight.data_ptr(), original.data_ptr())
                replacement = torch.arange(12, dtype=torch.float32).reshape(4, 3) + 1
                weights[W.moe_gate].copy_(replacement)
                x = torch.ones(1, 4)
                torch.testing.assert_close(layer.gate(x), x @ replacement)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_prefill_router_logits_are_stable_across_batch_shapes(self):
        if torch.cuda.get_device_capability() != (10, 3):
            self.skipTest("requires SM103")
        generator = torch.Generator(device="cuda").manual_seed(6749)
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import (
            CudaF16Linear,
        )

        weight = torch.empty(7168, 384, device="cuda", dtype=torch.float32)
        with torch.no_grad():
            weight.uniform_(-0.01, 0.01, generator=generator)
            gate = moe.M3ProRouterGate(CudaF16Linear(weight), is_prefill=True)
            rows = torch.randn(844, 7168, device="cuda", generator=generator)
            reference = gate(rows)
            self.assertEqual(gate(rows[:0]).shape, (0, 384))
            for size in (1, 63, 64, 65, 127, 128, 129, 844, 1688, 3376):
                with self.subTest(rows=size):
                    repeat = (size + len(rows) - 1) // len(rows)
                    batch = rows.repeat(repeat, 1)[:size]
                    expected = reference.repeat(repeat, 1)[:size]
                    torch.testing.assert_close(gate(batch), expected, rtol=0, atol=0)
            strided = torch.empty((len(rows), rows.shape[1] + 16), device="cuda")[:, 16:]
            strided.copy_(rows)
            torch.testing.assert_close(gate(strided), reference, rtol=0, atol=0)

    def test_visual_overflow_wait_uses_only_metadata_stream(self):
        main_stream, metadata_stream = object(), object()
        current = main_stream
        device_count, host_count = Mock(), Mock()
        event, work, group = Mock(), Mock(), object()

        @contextmanager
        def on_stream(stream):
            nonlocal current
            previous = current
            current = stream
            try:
                yield
            finally:
                current = previous

        def check_stream(*args, **kwargs):
            self.assertIs(current, metadata_stream)

        device_count.fill_.side_effect = check_stream
        host_count.copy_.side_effect = check_stream
        event.record.side_effect = check_stream
        work.wait.side_effect = check_stream

        def reduce(*args, **kwargs):
            check_stream()
            return work

        with (
            patch.object(torch.cuda, "Stream", return_value=metadata_stream),
            patch.object(torch.cuda, "Event", return_value=event),
            patch.object(torch.cuda, "stream", side_effect=on_stream),
            patch.object(torch, "empty", side_effect=(device_count, host_count)) as allocate,
            patch.object(dist, "all_reduce", side_effect=reduce) as all_reduce,
        ):
            reduction = moe._VisualOverflowReduction("cuda")
            for local, maximum in ((0, 0), (0, 1025), (7, 11)):
                with self.subTest(local=local, maximum=maximum):
                    host_count.item.return_value = maximum
                    event.reset_mock()
                    work.reset_mock()
                    agreement = reduction.start(local, group)
                    self.assertIs(current, main_stream)
                    work.wait.assert_not_called()
                    event.synchronize.assert_not_called()
                    self.assertEqual(reduction.finish(agreement), maximum)
                    device_count.fill_.assert_called_with(local)
                    all_reduce.assert_called_with(
                        device_count, op=dist.ReduceOp.MAX, group=group, async_op=True
                    )
                    host_count.copy_.assert_called_with(device_count, non_blocking=True)
                    event.record.assert_called_once_with(metadata_stream)
                    event.synchronize.assert_called_once_with()
                    self.assertIs(current, main_stream)
            self.assertEqual(allocate.call_count, 2)
            self.assertTrue(allocate.call_args.kwargs["pin_memory"])
            self.assertEqual(allocate.call_args.kwargs["device"], "cpu")

    def test_dedicated_decode_warmup(self):
        from rtp_llm.models.minimax_m3pro_config import validate_m3pro_gc_warmup

        for strategy in ("gc_moe", "gc_moe_se"):
            scheduler = SimpleNamespace(batch_decode_scheduler_warmup_type=1)
            runtime = SimpleNamespace(
                warm_up=True,
                use_batch_decode_scheduler=True,
                batch_decode_scheduler_config=scheduler,
            )
            ffn = SimpleNamespace(enable_ffn_disaggregate=False)
            parallelism = SimpleNamespace(
                role_type=RoleType.DECODE, ffn_disaggregate_config=ffn
            )
            moe_config = SimpleNamespace(moe_strategy=strategy)
            engine = SimpleNamespace(
                runtime_config=runtime,
                moe_config=moe_config,
                parallelism_config=parallelism,
            )
            mm = SimpleNamespace(is_multimodal=False)
            model = SimpleNamespace(mm_model_config=mm)
            with self.subTest(strategy=strategy), self.assertRaisesRegex(
                ValueError, "--batch_decode_scheduler_warmup_type=0"
            ):
                validate_m3pro_gc_warmup(engine, model)
            for role in (RoleType.PDFUSION, RoleType.PREFILL):
                with self.subTest(strategy=strategy, role=role), patch.object(
                    parallelism, "role_type", role
                ), self.assertRaisesRegex(ValueError, "dedicated decode"):
                    validate_m3pro_gc_warmup(engine, model)
            for obj, field, value in (
                (scheduler, "batch_decode_scheduler_warmup_type", 0),
                (runtime, "warm_up", False),
                (runtime, "use_batch_decode_scheduler", False),
                (ffn, "enable_ffn_disaggregate", True),
                (mm, "is_multimodal", True),
                (moe_config, "moe_strategy", "mega_moe"),
            ):
                with self.subTest(
                    strategy=strategy, field=field, value=value
                ), patch.object(obj, field, value):
                    validate_m3pro_gc_warmup(engine, model)

    def test_workspace_shared_only_within_model(self):
        from rtp_llm.models_py.modules.minimax_m3pro import moe_gc

        cfg = SimpleNamespace(
            n_routed_experts=4, max_tokens_per_rank=8, n_activated_experts=2, dim=16
        )
        first_buffer, second_buffer = Mock(), Mock()
        api = Mock()
        api.get_symm_buffer_for_gc_moe_nvfp4.side_effect = (first_buffer, second_buffer)

        def make_layer(pool):
            layer = SimpleNamespace(
                cfg=cfg, includes_shared_expert=False, _workspaces=pool
            )
            moe_gc.M3ProGCExecutor._setup_runtime(layer, 32, torch.device("cpu"), 2)
            return layer

        with patch.object(
            moe_gc, "_get_validated_world_ep_group", return_value=object()
        ), patch.object(moe_gc, "_gc_api", return_value=api):
            first = make_layer({})
            sibling = make_layer(first._workspaces)
            other_model = make_layer({})
            self.assertIs(first.buffer, sibling.buffer)
            self.assertIs(first.outputs, sibling.outputs)
            self.assertIsNot(first.buffer, other_model.buffer)
            self.assertIsNot(first.output, other_model.output)
            del first
            first_buffer.destroy.assert_not_called()
            del sibling
            gc.collect()
            first_buffer.destroy.assert_called_once_with()
            second_buffer.destroy.assert_not_called()
            del other_model
            gc.collect()
            second_buffer.destroy.assert_called_once_with()

    def test_config_selects_one_backend_per_worker(self):
        from rtp_llm.models_py.modules.minimax_m3pro import moe_gc

        for strategy, owner, name in (
            ("auto", moe, "M3ProNVFP4MegaSEExecutor"),
            ("mega_moe", moe, "M3ProNVFP4MegaExecutor"),
            ("mega_moe_se", moe, "M3ProNVFP4MegaSEExecutor"),
            ("gc_moe", moe_gc, "M3ProGCExecutor"),
            ("gc_moe_se", moe_gc, "M3ProGCSEExecutor"),
        ):
            for role in (RoleType.DECODE, RoleType.PREFILL, RoleType.PDFUSION):
                with self.subTest(strategy=strategy, role=role), patch.object(
                    owner, name
                ) as factory:
                    cfg = SimpleNamespace(
                        parallelism_config=SimpleNamespace(role_type=role),
                        moe_strategy=strategy,
                        decode_max_tokens_per_rank=40,
                        prefill_max_tokens_per_rank=1000,
                        expert_num=384,
                        tp_size=1,
                    )

                    def create():
                        return moe.M3ProMoeLayer._fused_moe_from_adapter(
                            SimpleNamespace(_gc_workspaces={}), cfg, {}
                        )

                    if owner is moe_gc and role != RoleType.DECODE:
                        with self.assertRaisesRegex(ValueError, "dedicated decode"):
                            create()
                        factory.assert_not_called()
                    else:
                        self.assertIs(create().fused_experts, factory.return_value)
                        factory.assert_called_once()


@unittest.skipUnless(
    int(os.environ.get("WORLD_SIZE", 1)) in (4, 8), "requires four or eight EP ranks"
)
class M3ProGCDistributedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            raise unittest.SkipTest("requires SM100/103")
        dist.init_process_group(
            "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
        )

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()

    def test_visual_overflow_reduction_preserves_exact_global_max(self):
        rank = dist.get_rank()
        group = dist.group.WORLD
        device = torch.device("cuda", torch.cuda.current_device())
        reduction = moe._VisualOverflowReduction(device)
        primary = torch.zeros((256,), device=device)
        cases = ((0, 0), (1025 if rank == 1 else 0, 1025), (rank, dist.get_world_size() - 1))
        for local, maximum in cases:
            agreement = reduction.start(local, group)
            primary.add_(1)
            self.assertEqual(reduction.finish(agreement), maximum)
        torch.testing.assert_close(primary, torch.full_like(primary, 3))

    @torch.inference_mode()
    def compare_strategy(self, shared):
        world, rank = dist.get_world_size(), dist.get_rank()
        torch.manual_seed(42 + rank)
        cfg = SimpleNamespace(
            moe_strategy="gc_moe_se" if shared else "gc_moe",
            parallelism_config=SimpleNamespace(role_type=RoleType.DECODE),
            decode_max_tokens_per_rank=40,
            prefill_max_tokens_per_rank=41,
            ep_size=world,
            ep_rank=rank,
            tp_size=1,
            dp_size=world,
            tp_rank=0,
            dp_rank=rank,
            world_size=world,
            expert_num=384,
            n_routed_experts=384,
            n_local_experts=384 // world,
            local_expert_start=rank * (384 // world),
            dim=7168,
            moe_inter_dim=5120,
            n_activated_experts=4,
            n_shared_experts=1,
            has_shared_expert_gate=False,
            model_config=SimpleNamespace(swiglu_alpha=1.702),
            swiglu_limit=7.0,
        )
        checkpoint = _checkpoint(cfg.n_local_experts, shared)
        layer = SimpleNamespace(_gc_workspaces={})
        mega_cfg = copy(cfg)
        mega_cfg.moe_strategy = "mega_moe_se" if shared else "mega_moe"
        mega = moe.M3ProMoeLayer._create_fused_moe(layer, mega_cfg, checkpoint.copy())
        fused = moe.M3ProMoeLayer._create_fused_moe(layer, cfg, checkpoint)
        del layer, checkpoint
        self.assertEqual(fused.includes_shared_expert, shared)
        decode = fused.fused_experts
        self.assertIsNot(mega.fused_experts.buffer, decode.buffer)
        # Start at the production routing entry, including GroupTopKOp, dispatch
        # and the handoff to the expert executor. The checkpoint gate is upstream.
        routed_layer = moe.M3ProMoeLayer.__new__(moe.M3ProMoeLayer)
        torch.nn.Module.__init__(routed_layer)
        routed_layer.top_k = cfg.n_activated_experts
        routed_layer.config = SimpleNamespace(
            has_moe_norm=True,
            moe_n_group=1,
            moe_topk_group=1,
            expert_num=cfg.expert_num,
            routed_scaling_factor=1.0,
            swiglu_alpha=cfg.model_config.swiglu_alpha,
            swiglu_limit=cfg.swiglu_limit,
        )
        routed_layer.correction_bias = torch.randn(cfg.expert_num, device="cuda")
        routed_layer.fake_balance_expert = None
        routed_layer.use_unified_tp_allreduce = False
        routed_layer.shared_expert = None
        buffer_ref = weakref.ref(decode.buffer)
        weight_refs = [
            weakref.ref(tensor)
            for projection in (
                *decode.l1_weights,
                *decode.l2_weights,
                *decode._shared_weights.values(),
            )
            for tensor in projection
        ]
        del decode
        for rows in (1, 35, 0 if rank == 0 else 4):
            x = torch.randn((rows, cfg.dim), dtype=torch.bfloat16, device="cuda")
            logits = torch.randn((rows, cfg.expert_num), device="cuda")

            def forward(experts):
                routed_layer.fused_moe = experts
                return routed_layer._forward_with_router_logits(x, logits)

            def legacy_gc_output():
                # Same GC weights, output and routing, with the original staging implementation.
                with patch.object(
                    type(fused.fused_experts),
                    "_stage_inputs",
                    moe._M3ProNVFP4Executor._stage_inputs,
                ):
                    return forward(fused).clone()

            def compare(actual, expected):
                if rows:
                    a, b = actual.float().flatten(), expected.float().flatten()
                    error = float((a - b).norm() / b.norm())
                    cosine = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
                    self.assertLessEqual(error, 0.045)
                    self.assertGreaterEqual(cosine, 0.999)

            reference = forward(mega)
            expected_gc = legacy_gc_output()
            out = forward(fused)
            self.assertTrue(
                torch.equal(expected_gc.view(torch.int16), out.view(torch.int16))
            )
            compare(out, reference)
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = forward(fused)
            for _ in range(2):
                x.normal_()
                logits.normal_()
                reference = forward(mega)
                eager = legacy_gc_output()
                out.fill_(float("nan"))
                graph.replay()
                self.assertTrue(
                    torch.equal(eager.view(torch.int16), out.view(torch.int16))
                )
                compare(out, reference)
            if rows == 35:
                session = (
                    torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CUDA]
                    )
                    if rank == 0
                    else nullcontext()
                )
                with session as trace:
                    graph.replay()
                    torch.cuda.synchronize()
                if rank == 0:
                    kernels = sorted(
                        (
                            e
                            for e in trace.events()
                            if e.device_type == torch.autograd.DeviceType.CUDA
                        ),
                        key=lambda e: e.time_range.start,
                    )
                    names = [e.name for e in kernels]
                    last_router = next(
                        i
                        for i, name in enumerate(names)
                        if "group_idx_and_topk_idx_kernel" in name
                    )
                    first_gc = next(
                        i
                        for i, e in enumerate(kernels)
                        if "nvfp4_nvfp4_gc_moe" in e.name
                    )
                    self.assertEqual(
                        names[last_router + 1 : first_gc], ["_fused_pack_kernel"]
                    )
            del graph
        from gc_moe.runtime.nvfp4_gc_moe import get_context

        self.assertTrue(get_context(num_ranks=world).primary_ctx_roles)
        del routed_layer, fused
        gc.collect()
        self.assertIsNone(buffer_ref())
        self.assertTrue(all(ref() is None for ref in weight_refs))

    def test_gc_moe(self):
        self.compare_strategy(False)

    def test_gc_moe_se(self):
        self.compare_strategy(True)


if __name__ == "__main__":
    gpu_count = int(os.environ.get("GPU_COUNT", 1))
    if gpu_count > 1 and "WORLD_SIZE" not in os.environ:
        from torch.distributed.run import main as torchrun

        torchrun(
            [
                "--standalone",
                "--nproc-per-node",
                str(gpu_count),
                "--run-path",
                os.path.abspath(__file__),
                *sys.argv[1:],
            ]
        )
    else:
        unittest.main()
