"""CPU-only unit tests for static redundant EPLB across loader, factory, MoE, and RL Refit."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from rtp_llm.config.model_config import ModelConfig, build_model_config
from rtp_llm.eplb.runtime import (
    _MAP_IDS_BLOCK_SIZE,
    EplbLayer,
    _eplb_map_ids_kernel,
)
from rtp_llm.server.server_args.server_args import setup_args
from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight, MoeConfig as WeightMoeConfig
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.model_loader.model_weight_info import (
    ModelWeightInfo,
    ModelWeights,
    register_refit_target,
)
from rtp_llm.model_loader.rl_weight_update import RlWeightUpdate
from rtp_llm.models.qwen4_exp.qwen4_exp_weight import _PackedExpertWeight
from rtp_llm.models_py.model_desc import generic_moe, qwen3_next
from rtp_llm.models_py.model_desc.qwen4_exp import _RoutedExpertsBatch, _RouteRecordingTopk
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    CombineForwardPayload,
    ExpertForwardPayload,
    ExpertGatePayload,
    FusedMoe,
    FusedMoeDataRouter,
    FusedMoeExpertExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.strategy_base import (
    ConditionChecker,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.type import (
    ExecutorType,
    RouterType,
)
from rtp_llm.models_py.modules.factory.fused_moe.factory import FusedMoeFactory
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.bf16_mega_moe import (
    Bf16MegaMoeExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe import (
    MegaMoeExecutor,
    _mega_intermediate_size,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe_se import (
    MegaMoeSEExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.strategy.fp8_fp4 import (
    CudaGroupedFp4Strategy,
    CudaLocalLoopStrategy,
    CudaMegaMoeSEStrategy,
    CudaMegaMoeStrategy,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.strategy.no_quant import (
    CudaBf16MegaMoeStrategy,
)
from rtp_llm.ops import HybridAttentionType, MoeConfig, ParallelismConfig
from rtp_llm.utils.database import BaseDatabase
from rtp_llm.utils.model_weight import CkptWeightInfo, W, stack_, stack_moe_w1


def _build_log2phy_tables(
    phy2log_layer: list[int], num_logical: int
) -> tuple[torch.Tensor, torch.Tensor]:
    redundant = len(phy2log_layer) - num_logical
    logical_count = torch.zeros((num_logical,), dtype=torch.int32)
    log2phy = torch.full((num_logical, redundant + 1), -1, dtype=torch.int32)
    for phy_id, log_id in enumerate(phy2log_layer):
        cnt = int(logical_count[log_id].item())
        log2phy[log_id, cnt] = phy_id
        logical_count[log_id] += 1
    return log2phy, logical_count


class _NoSyncTensor(torch.Tensor):
    """Tensor wrapper that raises if host-sync methods are invoked."""

    def item(self, *args, **kwargs):
        raise AssertionError("map_ids must not call .item()")

    def tolist(self, *args, **kwargs):
        raise AssertionError("map_ids must not call .tolist()")

    def cpu(self, *args, **kwargs):
        raise AssertionError("map_ids must not call .cpu()")


class _DummyRouter(FusedMoeDataRouter):
    def __init__(self, config, quant_config, *, gate_pack: bool = True):
        super().__init__(config, quant_config)
        self._gate_pack = gate_pack
        self.prepared_topk_ids = None

    @classmethod
    def router_type(cls) -> RouterType:
        return RouterType.FUSED_EXECUTOR

    @classmethod
    def check_conditions(cls, checker, config) -> None:
        pass

    @property
    def supports_gate_pack(self) -> bool:
        return self._gate_pack

    def prepare(self, a1, a1_scale, a2_scale, topk_weights, topk_ids):
        self.prepared_topk_ids = topk_ids.clone()
        return ExpertForwardPayload(
            expert_x=a1,
            expert_x_origin_dtype=a1.dtype,
            expert_topk_ids=topk_ids,
            expert_topk_weights=topk_weights,
        )

    def finalize(
        self,
        payload,
        topk_weights,
        topk_ids,
        apply_router_weight_on_input,
        extra_finalize_args,
    ):
        return payload.fused_expert_output


class _DummyExecutor(FusedMoeExpertExecutor):
    def __init__(self, config, quant_config, weights, *, gate_pack: bool = True):
        super().__init__(config, quant_config, weights)
        self._gate_pack = gate_pack
        self._w1 = weights[W.moe_w1]
        self._w2 = weights[W.moe_w2]
        self.executed_topk_ids = None

    @classmethod
    def executor_type(cls) -> ExecutorType:
        return ExecutorType.FP8_FP4

    @property
    def supports_gate_pack(self) -> bool:
        return self._gate_pack

    def get_eplb_weights(self) -> tuple[torch.Tensor, ...]:
        return (self._w1, self._w2)

    def execute(
        self,
        payload,
        activation,
        expert_map,
        a2_scale,
        apply_router_weight_on_input,
        extra_expert_args,
    ):
        self.executed_topk_ids = payload.expert_topk_ids.clone()
        return CombineForwardPayload(fused_expert_output=payload.expert_x.clone())


class _DummyDatabase(BaseDatabase):
    def get_pretrain_tensor_names(self):
        return []

    def load_tensor(self, name, data_type=torch.float16):
        raise NotImplementedError

    def has_tensor(self, name):
        return False

    def get_tensor_shape(self, name):
        raise NotImplementedError


class _IdentityExportedDevice:
    def shuffle_moe_weight(self, tensor, compute_dtype, name):
        return tensor

    def maybe_rewrite_weight_by_key(self, name, tensor, use_swizzle_a=False):
        return tensor


class Phy2LogValidationTest(unittest.TestCase):
    def _load_from_json(
        self, payload, *, layer_num=2, expert_num=8, phy_exp_num=8, ep_size=2
    ):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fp:
            json.dump(payload, fp)
            path = fp.name
        return LoadConfig.create_redundant_expert(
            layer_num=layer_num,
            expert_num=expert_num,
            phy_exp_num=phy_exp_num,
            ep_size=ep_size,
            num_nodes=1,
            phy2log_path=path,
        )

    def test_valid_s0_permutation(self):
        mapping = [
            [7, 6, 5, 4, 3, 2, 1, 0],
            [1, 0, 3, 2, 5, 4, 7, 6],
        ]
        loaded = self._load_from_json(mapping, layer_num=2, expert_num=8, phy_exp_num=8)
        self.assertEqual(loaded, mapping)

    def test_valid_s1_and_s2_redundant(self):
        s1 = [
            [0, 1, 2, 3, 0, 4, 5, 6, 7, 0],
            [0, 1, 2, 3, 3, 4, 5, 6, 7, 4],
        ]
        self.assertEqual(
            self._load_from_json(s1, layer_num=2, expert_num=8, phy_exp_num=10), s1
        )
        s2 = [
            [0, 1, 2, 3, 0, 1, 4, 5, 6, 7, 0, 1],
            [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 2, 3],
        ]
        self.assertEqual(
            self._load_from_json(s2, layer_num=2, expert_num=8, phy_exp_num=12), s2
        )

    def test_rejects_missing_logical_expert(self):
        bad = [
            [0, 1, 2, 3, 4, 5, 6, 0, 0, 1],  # logical expert 7 missing
            [0, 1, 2, 3, 4, 5, 6, 7, 0, 1],
        ]
        with self.assertRaisesRegex(Exception, "covers 7 logical experts"):
            self._load_from_json(bad, layer_num=2, expert_num=8, phy_exp_num=10)

    def test_rejects_wrong_length_on_later_layer(self):
        bad = [
            [0, 1, 2, 3, 4, 5, 6, 7, 0, 1],
            [0, 1, 2, 3, 4, 5, 6, 7],  # layer 1 wrong length
        ]
        with self.assertRaisesRegex(Exception, r"phy2log\[1\] len 8 != phy_exp_num 10"):
            self._load_from_json(bad, layer_num=2, expert_num=8, phy_exp_num=10)

    def test_rejects_out_of_range_and_bool_ids(self):
        for bad_id in (-1, 8, True):
            bad = [
                [0, 1, 2, 3, 4, 5, 6, bad_id],
                [0, 1, 2, 3, 4, 5, 6, 7],
            ]
            with self.subTest(bad_id=bad_id):
                with self.assertRaisesRegex(Exception, "out of range"):
                    self._load_from_json(bad, layer_num=2, expert_num=8, phy_exp_num=8)

    def test_phy2log_path_cli_and_env_parsing(self):
        # 1) Explicit CLI --phy2log_path parses into ModelArgs and propagates to ModelConfig
        clean_env = {k: v for k, v in os.environ.items() if k != "PHY2LOG_PATH"}
        with patch.dict(os.environ, clean_env, clear=True):
            cfg = setup_args(
                [
                    "--phy2log_path",
                    "/tmp/static_eplb_phy2log.json",
                    "--redundant_expert",
                    "16",
                    "--act_type",
                    "bf16",
                    "--task_type",
                    "LANGUAGE_MODEL",
                ]
            )
            self.assertEqual(cfg.model_args.phy2log_path, "/tmp/static_eplb_phy2log.json")
            self.assertEqual(cfg.eplb_config.redundant_expert, 16)

            model_config = ModelConfig()
            build_model_config(
                model_config=model_config,
                model_args=cfg.model_args,
                kv_cache_config=cfg.kv_cache_config,
                profiling_debug_logging_config=cfg.profiling_debug_logging_config,
                embedding_config=cfg.embedding_config,
                quantization_config=cfg.quantization_config,
            )
            self.assertEqual(model_config.phy2log_path, "/tmp/static_eplb_phy2log.json")

            # 2) Default is empty string when neither CLI nor env var is provided
            cfg_default = setup_args([])
            self.assertEqual(cfg_default.model_args.phy2log_path, "")

        # 3) PHY2LOG_PATH env var fallback and CLI precedence
        with patch.dict(os.environ, {"PHY2LOG_PATH": "/tmp/env_phy2log.json"}):
            cfg_env = setup_args([])
            self.assertEqual(cfg_env.model_args.phy2log_path, "/tmp/env_phy2log.json")

            cfg_override = setup_args(["--phy2log_path", "/tmp/cli_phy2log.json"])
            self.assertEqual(cfg_override.model_args.phy2log_path, "/tmp/cli_phy2log.json")


class EplbLayerMapIdsTest(unittest.TestCase):
    def test_map_ids_valid_spread_preserves_shape_dtype_and_minus_one(self):
        # 8 logical experts, 12 physical slots across EP=2 (6 per rank).
        # Logical 0 has 3 replicas (slots 0, 6, 11); logical 1 has 3 replicas (slots 1, 5, 10).
        phy2log = [0, 1, 2, 3, 4, 1, 0, 5, 6, 7, 1, 0]
        log2phy, logical_count = _build_log2phy_tables(phy2log, num_logical=8)
        w1 = torch.zeros((6, 4, 4), dtype=torch.bfloat16)
        w2 = torch.zeros((6, 4, 4), dtype=torch.bfloat16)

        layer = EplbLayer(
            layer_id=0,
            logical_to_physical=log2phy,
            logical_count=logical_count,
            weights=(w1, w2),
            ep_rank=0,
            replica_offset=0,
        )

        # 1) Valid physical targets + even spread across replicas for hot expert 0
        for dtype in (torch.int32, torch.int64):
            ids = torch.zeros((300, 4), dtype=dtype)
            ids[:, 1] = 1
            ids[:, 2] = torch.arange(300, dtype=dtype) % 8
            ids[:, 3] = -1
            mapped = layer.map_ids(ids)
            self.assertEqual(mapped.shape, ids.shape)
            self.assertEqual(mapped.dtype, dtype)
            self.assertEqual(mapped.device, ids.device)
            self.assertTrue(torch.equal(mapped[:, 3], torch.full((300,), -1, dtype=dtype)))

            valid_mask = ids >= 0
            recovered = layer.physical_to_logical[mapped[valid_mask].long()].to(dtype)
            self.assertTrue(torch.equal(recovered, ids[valid_mask]))

            # Logical 0 has 3 replicas -> 300 tokens must split exactly 100/100/100
            # since gcd(23333, 3) == 1.
            col0_counts = torch.bincount(mapped[:, 0].long(), minlength=12)
            self.assertEqual(col0_counts[0].item(), 100)
            self.assertEqual(col0_counts[6].item(), 100)
            self.assertEqual(col0_counts[11].item(), 100)

        # 2) Different replica_offset shifts the selected replica
        layer_rank1 = EplbLayer(
            layer_id=0,
            logical_to_physical=log2phy,
            logical_count=logical_count,
            weights=(w1, w2),
            ep_rank=1,
            replica_offset=1,
        )
        single = torch.tensor([[0, 1]], dtype=torch.int64)
        self.assertNotEqual(
            layer.map_ids(single)[0, 0].item(),
            layer_rank1.map_ids(single)[0, 0].item(),
        )

    def test_map_ids_empty_batch_and_zero_host_sync(self):
        phy2log = [0, 1, 2, 3, 0, 4, 5, 6, 7, 1]
        log2phy, logical_count = _build_log2phy_tables(phy2log, num_logical=8)
        w = torch.zeros((5, 4), dtype=torch.bfloat16)
        layer = EplbLayer(0, log2phy, logical_count, (w,), ep_rank=0, replica_offset=0)

        empty = torch.empty((0, 4), dtype=torch.int64)
        mapped_empty = layer.map_ids(empty)
        self.assertEqual(mapped_empty.shape, (0, 4))
        self.assertEqual(mapped_empty.dtype, torch.int64)

        # Wrap routing tensors so any .item()/.tolist()/.cpu() raises AssertionError.
        layer.logical_to_physical = log2phy.as_subclass(_NoSyncTensor)
        layer.logical_count = logical_count.as_subclass(_NoSyncTensor)
        ids = torch.tensor([[0, 1, 7, -1], [0, 2, 3, 4]], dtype=torch.int64).as_subclass(
            _NoSyncTensor
        )
        mapped = layer.map_ids(ids)
        self.assertEqual(mapped.shape, (2, 4))

    def test_eplb_layer_rejects_negative_layer_id(self):
        log2phy, logical_count = _build_log2phy_tables([0, 1, 2, 3], num_logical=4)
        with self.assertRaisesRegex(ValueError, "nonnegative layer ID"):
            EplbLayer(-1, log2phy, logical_count, (torch.zeros((2, 4)),))

    def test_map_ids_triton_kernel_parity_and_invariants(self):
        if _eplb_map_ids_kernel is None:
            self.skipTest("triton is not installed")
        if os.environ.get("TRITON_INTERPRET") != "1":
            env = dict(os.environ)
            env["TRITON_INTERPRET"] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "rtp_llm.eplb.test.test_static_eplb.EplbLayerMapIdsTest.test_map_ids_triton_kernel_parity_and_invariants",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"TRITON_INTERPRET=1 subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            return

        gen = torch.Generator().manual_seed(20261205)
        num_logical = 8
        # max_replicas = redundant + 1 in {1, 2, 3, 5}
        phy2log_cases = {
            1: [7, 6, 5, 4, 3, 2, 1, 0],
            2: [0, 1, 2, 3, 4, 5, 6, 7, 0],
            3: [0, 1, 2, 3, 4, 5, 6, 7, 0, 0],
            5: [0, 1, 2, 3, 0, 1, 4, 5, 6, 7, 0, 0],
        }
        for max_replicas, phy2log in phy2log_cases.items():
            log2phy, logical_count = _build_log2phy_tables(phy2log, num_logical=num_logical)
            self.assertEqual(log2phy.size(1), max_replicas)
            w = torch.zeros((len(phy2log), 4), dtype=torch.bfloat16)

            for replica_offset in (0, 1, 7, -1):
                layer = EplbLayer(
                    layer_id=0,
                    logical_to_physical=log2phy,
                    logical_count=logical_count,
                    weights=(w,),
                    ep_rank=0,
                    replica_offset=replica_offset,
                )
                for dtype in (torch.int32, torch.int64):
                    for T in (0, 1, 32, 1024):
                        ids = torch.randint(
                            -1, num_logical, (T, 8), generator=gen, dtype=dtype
                        )
                        if T > 0:
                            ids[0, :] = -1
                        ref = layer._map_ids_torch(ids)
                        got = layer._map_ids_triton(ids)
                        self.assertEqual(got.shape, ids.shape)
                        self.assertEqual(got.dtype, dtype)
                        self.assertTrue(
                            torch.equal(got, ref),
                            msg=(
                                f"parity mismatch max_replicas={max_replicas} "
                                f"offset={replica_offset} dtype={dtype} T={T}"
                            ),
                        )

        # Non-contiguous 2D slice, 3D input, int64 routing tables, and large pos > INT32_MAX/23333
        log2phy, logical_count = _build_log2phy_tables(phy2log_cases[5], num_logical=num_logical)
        w = torch.zeros((len(phy2log_cases[5]), 4), dtype=torch.bfloat16)
        layer_i64_tables = EplbLayer(
            0, log2phy.long(), logical_count.long(), (w,), ep_rank=0, replica_offset=5
        )
        base = torch.randint(-1, num_logical, (37, 16), generator=gen, dtype=torch.int32)
        non_contig = base[:, ::2]
        self.assertFalse(non_contig.is_contiguous())
        self.assertTrue(
            torch.equal(
                layer_i64_tables._map_ids_triton(non_contig),
                layer_i64_tables._map_ids_torch(non_contig),
            )
        )
        ids_3d = torch.randint(-1, num_logical, (3, 19, 4), generator=gen, dtype=torch.int64)
        self.assertTrue(
            torch.equal(
                layer_i64_tables._map_ids_triton(ids_3d),
                layer_i64_tables._map_ids_torch(ids_3d),
            )
        )
        # 1D length 100_000 -> pos * 23333 crosses INT32_MAX (2,147,483,647)
        ids_large_1d = torch.randint(-1, num_logical, (100000,), generator=gen, dtype=torch.int32)
        self.assertTrue(
            torch.equal(
                layer_i64_tables._map_ids_triton(ids_large_1d),
                layer_i64_tables._map_ids_torch(ids_large_1d),
            )
        )

        # Exact upper-boundary OOB protection: lid == num_logical - 1 is valid;
        # lid == num_logical and lid > num_logical map safely to -1 in both Triton and PyTorch.
        for dtype in (torch.int32, torch.int64):
            oob_ids = torch.tensor(
                [[-2, -1, 0, num_logical - 1], [num_logical, num_logical + 1, num_logical + 99, 1]],
                dtype=dtype,
            )
            triton_oob = layer_i64_tables._map_ids_triton(oob_ids)
            torch_oob = layer_i64_tables._map_ids_torch(oob_ids)
            self.assertEqual(triton_oob.dtype, dtype)
            self.assertTrue(torch.equal(triton_oob, torch_oob))
            self.assertEqual(triton_oob[0, 0].item(), -1)
            self.assertEqual(triton_oob[0, 1].item(), -1)
            self.assertGreaterEqual(triton_oob[0, 3].item(), 0)
            self.assertEqual(triton_oob[1, 0].item(), -1)
            self.assertEqual(triton_oob[1, 1].item(), -1)
            self.assertEqual(triton_oob[1, 2].item(), -1)
            self.assertGreaterEqual(triton_oob[1, 3].item(), 0)

        # Empty T=0 and zero-K must not launch Triton kernel at all
        layer = EplbLayer(0, log2phy, logical_count, (w,), ep_rank=0, replica_offset=0)
        with patch("rtp_llm.eplb.runtime._eplb_map_ids_kernel") as mock_kernel:
            for shape in ((0, 8), (8, 0), (0,)):
                empty = torch.empty(shape, dtype=torch.int32)
                out = layer._map_ids_triton(empty)
                self.assertEqual(out.shape, shape)
                self.assertEqual(out.dtype, torch.int32)
            mock_kernel.__getitem__.assert_not_called()

        # Zero host sync: _NoSyncTensor raises if .item()/.tolist()/.cpu() is touched
        layer.logical_to_physical = log2phy.as_subclass(_NoSyncTensor)
        layer.logical_count = logical_count.as_subclass(_NoSyncTensor)
        ids_nosync = torch.tensor(
            [[0, 1, 7, -1], [0, 2, 3, 4]], dtype=torch.int64
        ).as_subclass(_NoSyncTensor)
        got_nosync = layer._map_ids_triton(ids_nosync)
        self.assertEqual(got_nosync.shape, (2, 4))
        self.assertTrue(
            torch.equal(
                got_nosync,
                EplbLayer(0, log2phy, logical_count, (w,), ep_rank=0, replica_offset=0)._map_ids_torch(
                    torch.tensor([[0, 1, 7, -1], [0, 2, 3, 4]], dtype=torch.int64)
                ),
            )
        )

    def test_map_ids_triton_kernel_compiles_sm100_sm103_and_cuda_dispatch(self):
        if _eplb_map_ids_kernel is None:
            self.skipTest("triton is not installed")
        if os.environ.get("TRITON_INTERPRET") == "1":
            env = dict(os.environ)
            env["TRITON_INTERPRET"] = "0"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "rtp_llm.eplb.test.test_static_eplb.EplbLayerMapIdsTest.test_map_ids_triton_kernel_compiles_sm100_sm103_and_cuda_dispatch",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"SM100/SM103 compile subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            return

        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        # All dynamic shape/stride/offset scalars must be non-specialized so one binary
        # serves every batch size T, max_replicas, and replica_offset across CUDA Graph capture.
        self.assertEqual(
            set(_eplb_map_ids_kernel.do_not_specialize),
            {
                "numel",
                "num_logical",
                "token_stride",
                "replica_offset",
                "stride_log2phy_e",
                "stride_log2phy_r",
                "stride_cnt",
            },
        )
        self.assertEqual(
            set(_eplb_map_ids_kernel.do_not_specialize_on_alignment),
            {"ids_ptr", "log2phy_ptr", "cnt_ptr", "out_ptr"},
        )

        for arch in (100, 103):
            for id_ty in ("*i32", "*i64"):
                compiled = triton.compile(
                    ASTSource(
                        _eplb_map_ids_kernel,
                        dict(
                            ids_ptr=id_ty,
                            log2phy_ptr="*i32",
                            cnt_ptr="*i32",
                            out_ptr=id_ty,
                            numel="i32",
                            num_logical="i32",
                            token_stride="i32",
                            replica_offset="i32",
                            stride_log2phy_e="i32",
                            stride_log2phy_r="i32",
                            stride_cnt="i32",
                        ),
                        constexprs=dict(BLOCK_SIZE=_MAP_IDS_BLOCK_SIZE),
                    ),
                    target=GPUTarget("cuda", arch, 32),
                    options={"num_warps": 4},
                )
                self.assertTrue(
                    compiled.asm["cubin"],
                    msg=f"Empty cubin for SM{arch} {id_ty}",
                )
                self.assertEqual(compiled.metadata.shared, 0)

        # Verify dispatch policy: CPU uses _map_ids_torch; CUDA uses _map_ids_triton
        log2phy, logical_count = _build_log2phy_tables([0, 1, 2, 3], num_logical=4)
        layer = EplbLayer(0, log2phy, logical_count, (torch.zeros((2, 4)),))
        cpu_ids = torch.tensor([[0, 1]], dtype=torch.int32)
        with (
            patch.object(layer, "_map_ids_triton") as mock_triton,
            patch.object(layer, "_map_ids_torch", wraps=layer._map_ids_torch) as mock_torch,
        ):
            layer.map_ids(cpu_ids)
            mock_triton.assert_not_called()
            mock_torch.assert_called_once()

        fake_cuda_ids = SimpleNamespace(
            numel=lambda: 2, is_cuda=True, dtype=torch.int32
        )
        layer.logical_to_physical = SimpleNamespace(is_cuda=True)
        layer.logical_count = SimpleNamespace(is_cuda=True)
        with (
            patch.object(layer, "_map_ids_triton", return_value="triton_out") as mock_triton,
            patch.object(layer, "_map_ids_torch") as mock_torch,
        ):
            res = layer.map_ids(fake_cuda_ids)
            self.assertEqual(res, "triton_out")
            mock_triton.assert_called_once_with(fake_cuda_ids)
            mock_torch.assert_not_called()


class FusedMoeAndR3RouteCaptureTest(unittest.TestCase):
    def _make_config(self, *, expert_num=8, redundant=2, ep_size=2, ep_rank=0, layer_id=3):
        mc = ModelConfig()
        mc.expert_num = expert_num
        mc.moe_k = 2
        mc.hidden_size = 16
        mc.inter_size = 32
        mc.moe_inter_size = 32
        mc.eplb_config.redundant_expert = redundant
        pc = ParallelismConfig()
        pc.ep_size = ep_size
        pc.ep_rank = ep_rank
        pc.tp_size = 1
        pc.world_size = ep_size
        pc.world_rank = ep_rank
        cfg = MoEConfigAdapter(model_config=mc, parallelism_config=pc, moe_config=MoeConfig())
        cfg.layer_id = layer_id
        return cfg

    def test_factory_eplb_wiring_gate_pack_gating_and_r3_capture_order(self):
        # Non-identity permutation with redundant slots: logical 0 -> {0, 5}, logical 1 -> {4, 9}
        phy2log = [0, 2, 3, 4, 1, 0, 5, 6, 7, 1]
        log2phy, logical_count = _build_log2phy_tables(phy2log, num_logical=8)
        cfg = self._make_config(expert_num=8, redundant=2, ep_size=2, ep_rank=0, layer_id=2)
        weights = {
            W.moe_w1: torch.zeros((5, 8, 8), dtype=torch.bfloat16),
            W.moe_w2: torch.zeros((5, 8, 4), dtype=torch.bfloat16),
            W.log2phy: log2phy,
            W.logic_expert_cnt: logical_count,
        }

        class _FakeStrategy:
            strategy_name = "dummy_mega"

            def create_router(self, c):
                return _DummyRouter(c, FusedMoEQuantConfig(), gate_pack=True)

            def create_executor(self, c, w):
                return _DummyExecutor(c, FusedMoEQuantConfig(), w, gate_pack=True)

        registry = MagicMock()
        registry.get_strategy.return_value = _FakeStrategy()
        prev_registry = FusedMoeFactory._registry
        try:
            FusedMoeFactory.set_registry(registry)
            fused_moe = FusedMoeFactory().create_fused_moe(cfg, weights)
        finally:
            FusedMoeFactory._registry = prev_registry

        self.assertIsNotNone(fused_moe.eplb_layer)
        self.assertEqual(fused_moe.expert_num, 10)
        self.assertFalse(fused_moe.supports_gate_pack)
        with self.assertRaisesRegex(RuntimeError, "does not support fused gate packing"):
            fused_moe.forward_gate_pack(
                torch.zeros((2, 16), dtype=torch.bfloat16),
                ExpertGatePayload(
                    scores=torch.zeros((2, 8), dtype=torch.bfloat16),
                    topk=2,
                    score_func="softmax",
                    route_scale=1.0,
                ),
            )

        # Simulate R3 _RouteRecordingTopk capturing BEFORE FusedMoe.forward maps to physical IDs.
        workspace = torch.full((4, 3, 2), -1, dtype=torch.int16)
        batch = _RoutedExpertsBatch(workspace)
        batch.begin(4)
        logical_topk = torch.tensor([[0, 1], [0, 7], [1, 2], [0, 3]], dtype=torch.int64)
        topk_weights = torch.full((4, 2), 0.5, dtype=torch.float32)

        def _fake_router(logits, ids, w):
            ids.copy_(logical_topk)
            w.copy_(topk_weights)

        recorder = _RouteRecordingTopk(_fake_router, batch, layer=2)
        captured_ids = torch.empty((4, 2), dtype=torch.int64)
        captured_w = torch.empty((4, 2), dtype=torch.float32)
        recorder(torch.zeros((4, 8)), captured_ids, captured_w)

        hidden = torch.randn((4, 16), dtype=torch.bfloat16)
        fused_moe(hidden, captured_w, captured_ids)

        # R3 workspace MUST hold exact logical IDs.
        self.assertTrue(torch.equal(batch.rows[:, 2].long(), logical_topk))
        # Router and executor MUST receive physical IDs mapped by EplbLayer.
        expected_phy = fused_moe.eplb_layer.map_ids(logical_topk)
        self.assertTrue(torch.equal(fused_moe.router.prepared_topk_ids, expected_phy))
        self.assertTrue(torch.equal(fused_moe.fused_experts.executed_topk_ids, expected_phy))
        self.assertFalse(torch.equal(expected_phy, logical_topk))

    def test_factory_rejects_partial_eplb_weights(self):
        log2phy, _ = _build_log2phy_tables([0, 1, 2, 3], num_logical=4)
        cfg = self._make_config(expert_num=4, redundant=0, ep_size=2, ep_rank=0, layer_id=0)
        prev_registry = FusedMoeFactory._registry
        try:
            FusedMoeFactory.set_registry(MagicMock())
            with self.assertRaisesRegex(ValueError, "both log2phy and logic_expert_cnt"):
                FusedMoeFactory().create_fused_moe(cfg, {W.log2phy: log2phy})
        finally:
            FusedMoeFactory._registry = prev_registry


class StrategyAndExecutorEplbContractTest(unittest.TestCase):
    def test_strategy_conditions_for_redundant_experts(self):
        # BF16 MegaMoE accepts redundant experts
        bf16_cfg = SimpleNamespace(
            moe_strategy="bf16_mega_moe",
            has_redundant_experts=True,
            ep_size=8,
            world_size=8,
            quant_config=None,
            model_config=SimpleNamespace(quant_config=None),
        )
        checker = ConditionChecker("CudaBf16MegaMoeStrategy")
        with patch(
            "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe._mega_moe_available",
            return_value=True,
        ):
            CudaBf16MegaMoeStrategy.check_conditions(checker, bf16_cfg)
        self.assertTrue(checker.all_passed())

        # MXFP4 MegaMoE & MegaMoE-SE accept redundant experts
        for strat_cls, name in (
            (CudaMegaMoeStrategy, "mega_moe"),
            (CudaMegaMoeSEStrategy, "mega_moe_se"),
        ):
            cfg = SimpleNamespace(
                moe_strategy=name,
                moe_quant_method="FP8_FP4",
                ep_size=8,
                has_redundant_experts=True,
                n_shared_experts=1,
                has_shared_expert_gate=False,
            )
            c = ConditionChecker(name)
            strat_cls.check_conditions(c, cfg)
            self.assertTrue(c.all_passed(), msg=name)

        # Non-EP FP8/FP4 strategies still reject redundant experts
        for strat_cls, name in (
            (CudaGroupedFp4Strategy, "grouped_fp4"),
            (CudaLocalLoopStrategy, "local_loop"),
        ):
            cfg = SimpleNamespace(
                moe_strategy=name,
                moe_quant_method="FP8_FP4",
                ep_size=1,
                has_redundant_experts=True,
            )
            c = ConditionChecker(name)
            strat_cls.check_conditions(c, cfg)
            self.assertFalse(c.all_passed(), msg=name)

    def test_mega_moe_executors_use_physical_expert_num_and_expose_eplb_weights(self):
        cfg = SimpleNamespace(
            ep_size=8,
            ep_rank=7,
            n_routed_experts=64,
            physical_expert_num=72,
            n_local_experts=9,
            local_expert_start=63,
            n_activated_experts=4,
            dim=256,
            moe_inter_dim=640,
            max_tokens_per_rank=16,
            warmup_include_capacity=False,
            route_scale=1.0,
            swiglu_limit=0.0,
            layer_id=0,
        )

        # _mega_intermediate_size passes physical_expert_num (not n_routed_experts)
        with patch(
            "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe._native_mega_intermediate_supported",
            return_value=True,
        ) as supported:
            self.assertEqual(_mega_intermediate_size(cfg), 640)
            self.assertEqual(supported.call_args.args[1], 72)

        # MegaMoeExecutor.get_eplb_weights & Bf16MegaMoeExecutor.get_eplb_weights
        mega = MegaMoeExecutor.__new__(MegaMoeExecutor)
        torch.nn.Module.__init__(mega)
        mega.cfg = cfg
        mega._mega_l1_w = torch.zeros((9, 8, 8), dtype=torch.int8)
        mega._mega_l1_sf = torch.zeros((9, 8, 2), dtype=torch.int32)
        mega._mega_l2_w = torch.zeros((9, 8, 4), dtype=torch.int8)
        mega._mega_l2_sf = torch.zeros((9, 8, 1), dtype=torch.int32)
        self.assertEqual(len(mega.get_eplb_weights()), 4)

        bf16 = Bf16MegaMoeExecutor.__new__(Bf16MegaMoeExecutor)
        torch.nn.Module.__init__(bf16)
        bf16.cfg = cfg
        bf16._mega_l1_w = torch.zeros((9, 8, 8), dtype=torch.bfloat16)
        bf16._mega_l1_sf = None
        bf16._mega_l2_w = torch.zeros((9, 8, 4), dtype=torch.bfloat16)
        bf16._mega_l2_sf = None
        self.assertEqual(bf16.get_eplb_weights(), (bf16._mega_l1_w, bf16._mega_l2_w))

        # _resolve_jit_warmup_token_counts passes physical_expert_num
        seen_block_m_experts = []
        fake_dg = SimpleNamespace(
            get_block_m_for_mega_moe=lambda ep, num_exp, *rest: (
                seen_block_m_experts.append(num_exp) or 64
            )
        )
        with patch(
            "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe.generate_mega_moe_jit_token_counts",
            side_effect=lambda **kw: (kw["block_m_resolver"](4), [kw["num_experts"]])[1],
        ):
            res = mega._resolve_jit_warmup_token_counts(num_sms=132, deep_gemm=fake_dg)
        self.assertEqual(res, [72])
        self.assertEqual(seen_block_m_experts, [72])

        # MegaMoeSEExecutor.warmup_jit skips gate-pack warmup when physical != logical
        # (and does not crash on logits.scatter_ with rank 7 local_ids >= 64).
        se = MegaMoeSEExecutor.__new__(MegaMoeSEExecutor)
        torch.nn.Module.__init__(se)
        se.cfg = cfg
        se.uses_shared_expert_gates = True
        se._mega_group = None
        se._mega_l1_w = torch.zeros((9, 8, 8), dtype=torch.int8)
        se._input_packer = SimpleNamespace(name="fused")
        se.forward = MagicMock()
        se.forward_gate_pack = MagicMock()
        with (
            patch(
                "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe_se.mega_moe_se_jit_warmup_enabled",
                return_value=True,
            ),
            patch(
                "rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.shared_inputs.ensure_shared_gate_capacity",
                return_value=torch.ones(16, dtype=torch.float32),
            ),
            patch("torch.distributed.barrier"),
            patch("torch.cuda.synchronize"),
        ):
            se.warmup_jit([4])
        se.forward.assert_called_once()
        se.forward_gate_pack.assert_not_called()


class GenericMoeAndDecoderLayerWiringTest(unittest.TestCase):
    def _base_configs(self):
        mc = ModelConfig()
        mc.expert_num = 8
        mc.moe_k = 2
        mc.hidden_size = 16
        mc.inter_size = 32
        mc.moe_inter_size = 32
        mc.moe_style = 1
        mc.num_layers = 8
        mc.moe_layer_index = list(range(8))
        mc.hybrid_attention_config.hybrid_attention_types = [
            HybridAttentionType.NONE
        ] * 8
        pc = ParallelismConfig()
        pc.ep_size = 2
        pc.ep_rank = 0
        pc.tp_size = 1
        pc.world_size = 2
        return mc, pc

    def test_generic_moe_layer_propagates_layer_id_and_rejects_fake_balance_with_eplb(self):
        mc, pc = self._base_configs()
        captured_adapter = {}

        def _capture(adapter, weights):
            captured_adapter["adapter"] = adapter
            return SimpleNamespace(
                router=SimpleNamespace(tp_collective_size=1, supports_skip_tp_allreduce=False),
                fused_experts=SimpleNamespace(uses_shared_expert_gates=False),
                includes_shared_expert=False,
            )

        fake_linear_factory = SimpleNamespace(
            create_linear_from_weights=lambda *a, **kw: torch.nn.Identity()
        )
        with (
            patch.object(generic_moe, "SelectTopk", return_value=torch.nn.Identity()),
            patch.object(
                generic_moe,
                "FusedMoeFactory",
                return_value=SimpleNamespace(create_fused_moe=_capture),
            ),
        ):
            generic_moe.GenericMoeLayer(
                mc,
                pc,
                {W.moe_gate: torch.zeros((8, 16))},
                MoeConfig(),
                linear_factory=fake_linear_factory,
                layer_id=7,
            )
        self.assertEqual(captured_adapter["adapter"].layer_id, 7)

        # Contradictory fake_balance_expert + W.log2phy must raise ValueError
        bad_moe_cfg = MoeConfig()
        bad_moe_cfg.fake_balance_expert = True
        with patch.object(generic_moe, "SelectTopk", return_value=torch.nn.Identity()):
            with self.assertRaisesRegex(
                ValueError, "fake_balance_expert cannot be combined with EPLB"
            ):
                generic_moe.GenericMoeLayer(
                    mc,
                    pc,
                    {
                        W.moe_gate: torch.zeros((8, 16)),
                        W.log2phy: torch.zeros((8, 1), dtype=torch.int32),
                    },
                    bad_moe_cfg,
                    linear_factory=fake_linear_factory,
                    layer_id=7,
                )

    def test_qwen3_next_decoder_layer_passes_layer_id_to_moe_layer(self):
        mc, pc = self._base_configs()
        seen_kwargs = {}

        def _capture_moe(*args, **kwargs):
            seen_kwargs.update(kwargs)
            return torch.nn.Identity()

        with (
            patch.object(
                qwen3_next, "Qwen3NextAttention", return_value=torch.nn.Identity()
            ),
            patch.object(
                qwen3_next.Qwen3NextDecoderLayer,
                "_moe_layer_cls",
                side_effect=_capture_moe,
            ),
            patch.object(qwen3_next.Qwen3NextDecoderLayer, "_build_residual_modules"),
        ):
            qwen3_next.Qwen3NextDecoderLayer(mc, pc, {}, 5, MoeConfig())
        self.assertEqual(seen_kwargs.get("layer_id"), 5)


class LoaderAndRefitEplbTest(unittest.TestCase):
    def _make_stub_loader(
        self,
        *,
        expert_num: int,
        phy_exp_num: int,
        ep_size: int,
        ep_rank: int,
        phy2log: list[list[int]],
        phy2log_path: str = "",
        enable_eplb: bool = False,
        layer_weights=None,
    ) -> ModelLoader:
        loader = ModelLoader.__new__(ModelLoader)
        loader.model_config = SimpleNamespace(
            phy2log_path=phy2log_path,
            num_layers=len(phy2log),
            expert_num=expert_num,
        )
        loader._weights_info = SimpleNamespace(
            moe_style_=1,
            enable_eplb_=enable_eplb,
            moe_layer_index_=list(range(len(phy2log))),
            rl_expand_static_target_keys=lambda wname, entries: (set(), set()),
        )
        loader._model_weights_info = ModelWeightInfo(
            weights=[],
            layer_weights=layer_weights if layer_weights is not None else [[] for _ in phy2log],
        )
        loader._misc_weights_info = []
        loader._is_attn_model = False
        loader._load_config = LoadConfig(
            database=_DummyDatabase(),
            num_layers=len(phy2log),
            hidden_size=8,
            head_num=2,
            head_num_kv=2,
            size_per_head=4,
            moe_pure_tp_mode=False,
            align_size=0,
            moe_align_size=0,
            moe_layer_index=list(range(len(phy2log))),
            moe_n_group=1,
            expert_num=expert_num,
            enable_eplb=enable_eplb,
            phy_exp_num=phy_exp_num,
            tp_size=1,
            tp_rank=0,
            ep_size=ep_size,
            ep_rank=ep_rank,
            dp_size=ep_size,
            dp_rank=ep_rank,
            lm_head_tp_size=1,
            lm_head_tp_rank=0,
            ffn_tp_size=1,
            ffn_tp_rank=0,
            num_nodes=1,
            layer_range=range(len(phy2log)),
            compute_dtype=torch.bfloat16,
            exported_device=_IdentityExportedDevice(),
            phy2log=phy2log,
        )
        return loader

    def test_init_eplb_weight_for_redundant_and_s0_phy2log_path(self):
        # 1) redundant_expert > 0 without phy2log_path
        phy2log_s1 = [[0, 1, 2, 0, 3, 4, 5, 0]]
        loader_s1 = self._make_stub_loader(
            expert_num=6, phy_exp_num=8, ep_size=2, ep_rank=0, phy2log=phy2log_s1
        )
        mw_s1 = ModelWeights(num_layers=1, device="cpu", dtype=torch.bfloat16)
        loader_s1._init_eplb_weight(mw_s1, "cpu")
        self.assertIn(W.log2phy, mw_s1.weights[0])
        self.assertIn(W.logic_expert_cnt, mw_s1.weights[0])
        self.assertEqual(mw_s1.weights[0][W.log2phy].shape, (6, 3))
        self.assertEqual(mw_s1.weights[0][W.logic_expert_cnt][0].item(), 3)

        # 2) redundant_expert == 0 WITH phy2log_path (s=0 static permutation)
        phy2log_s0 = [[5, 4, 3, 2, 1, 0]]
        loader_s0 = self._make_stub_loader(
            expert_num=6,
            phy_exp_num=6,
            ep_size=2,
            ep_rank=0,
            phy2log=phy2log_s0,
            phy2log_path="/tmp/static_s0.json",
        )
        mw_s0 = ModelWeights(num_layers=1, device="cpu", dtype=torch.bfloat16)
        loader_s0._init_eplb_weight(mw_s0, "cpu")
        self.assertIn(W.log2phy, mw_s0.weights[0])
        self.assertEqual(mw_s0.weights[0][W.log2phy].shape, (6, 1))
        self.assertEqual(mw_s0.weights[0][W.log2phy][5, 0].item(), 0)
        self.assertEqual(mw_s0.weights[0][W.log2phy][0, 0].item(), 5)

        # 3) redundant_expert == 0 WITHOUT phy2log_path and enable_eplb=False -> skip
        loader_none = self._make_stub_loader(
            expert_num=6, phy_exp_num=6, ep_size=2, ep_rank=0, phy2log=phy2log_s0
        )
        mw_none = ModelWeights(num_layers=1, device="cpu", dtype=torch.bfloat16)
        loader_none._init_eplb_weight(mw_none, "cpu")
        self.assertNotIn(W.log2phy, mw_none.weights[0])

    def test_rl_static_target_keys_and_multi_replica_bf16_mega_moe_refit(self):
        # 4 logical experts, 6 physical slots across EP=2 (3 per rank).
        # Rank 0 owns physical slots [0, 1, 2] -> logical experts [0, 1, 0] (duplicate on same rank!)
        # Rank 1 owns physical slots [3, 4, 5] -> logical experts [2, 3, 0] (cross-rank replica of 0!)
        phy2log = [[0, 1, 0, 2, 3, 0]]
        inter = 4
        hidden = 8

        # Stacked HF checkpoint weights (same layout as Qwen38 48L BF16):
        # w13 stacked [E, 2*inter, hidden], w2 stacked [E, hidden, inter]
        moe_cfg = WeightMoeConfig(expert_num=4)
        w1_desc = MoeAtomicWeight(
            W.moe_w1,
            [CkptWeightInfo("model.layers.{i}.mlp.experts.gate_up_proj")],
            process_fun=stack_,
            data_type=torch.bfloat16,
            config=moe_cfg,
            stacked_ckpt_keys=True,
        )
        w2_desc = MoeAtomicWeight(
            W.moe_w2,
            [CkptWeightInfo("model.layers.{i}.mlp.experts.down_proj")],
            process_fun=stack_,
            data_type=torch.bfloat16,
            config=moe_cfg,
            stacked_ckpt_keys=True,
        )

        # Deterministic fake DeepGEMM transform: flips gate/up halves on w13, returns w2 unchanged.
        def _fake_transform(w13, w2):
            half = w13.size(-2) // 2
            interleaved = torch.cat((w13[:, half:, :], w13[:, :half, :]), dim=-2).contiguous()
            return interleaved, w2

        fake_dg = SimpleNamespace(transform_weights_for_mega_moe=_fake_transform)

        # New HF weights pushed during RL Refit: each logical expert e has distinct value (e + 1) * 10
        new_hf_w13 = torch.stack(
            [
                torch.cat(
                    (
                        torch.full((inter, hidden), float((e + 1) * 10 + 1), dtype=torch.bfloat16),
                        torch.full((inter, hidden), float((e + 1) * 10 + 2), dtype=torch.bfloat16),
                    ),
                    dim=0,
                )
                for e in range(4)
            ],
            dim=0,
        )
        new_hf_w2 = torch.stack(
            [
                torch.full((hidden, inter), float((e + 1) * 100), dtype=torch.bfloat16)
                for e in range(4)
            ],
            dim=0,
        )

        for ep_rank, expected_logicals in ((0, [0, 1, 0]), (1, [2, 3, 0])):
            with self.subTest(ep_rank=ep_rank):
                loader = self._make_stub_loader(
                    expert_num=4,
                    phy_exp_num=6,
                    ep_size=2,
                    ep_rank=ep_rank,
                    phy2log=phy2log,
                    layer_weights=[[w1_desc, w2_desc]],
                )
                mw = ModelWeights(num_layers=1, device="cpu", dtype=torch.bfloat16)
                mw.bind_rl_refit_registry()
                loader._init_eplb_weight(mw, "cpu")
                # Initial zero resident weights for this rank's 3 physical slots
                mw.weights[0][W.moe_w2] = torch.zeros(
                    (3, hidden, inter), dtype=torch.bfloat16
                )
                executor = Bf16MegaMoeExecutor.__new__(Bf16MegaMoeExecutor)
                torch.nn.Module.__init__(executor)
                executor.cfg = SimpleNamespace(
                    layer_id=0,
                    moe_inter_dim=inter,
                    moe_w1_layout="gate_up",
                )
                executor._mega_l1_w = torch.zeros(
                    (3, 2 * inter, hidden), dtype=torch.bfloat16
                )
                executor._mega_l2_w = mw.weights[0][W.moe_w2]
                register_refit_target(
                    mw.weights[0],
                    W.moe_w1,
                    owner=executor,
                    reader=lambda owner: owner._mega_l1_w,
                    writer=Bf16MegaMoeExecutor._refit_l1,
                )

                # Verify get_rl_static_target_keys classifies log2phy/logic_expert_cnt as frozen_meta_keys
                frozen_tables, frozen_meta = loader.get_rl_static_target_keys(mw)
                self.assertEqual(frozen_tables, set())
                self.assertIn((0, W.log2phy), frozen_meta)
                self.assertIn((0, W.logic_expert_cnt), frozen_meta)

                l1_ptr_before = executor._mega_l1_w.data_ptr()
                w2_ptr_before = mw.weights[0][W.moe_w2].data_ptr()
                log2phy_ptr_before = mw.weights[0][W.log2phy].data_ptr()
                cnt_ptr_before = mw.weights[0][W.logic_expert_cnt].data_ptr()

                with patch.dict(sys.modules, {"deep_gemm": fake_dg}):
                    tx = RlWeightUpdate(
                        loader=loader,
                        weights=mw,
                        device="cpu",
                        source_shapes={
                            "model.layers.0.mlp.experts.gate_up_proj": tuple(new_hf_w13.shape),
                            "model.layers.0.mlp.experts.down_proj": tuple(new_hf_w2.shape),
                        },
                        max_buffer_bytes=64 << 20,
                    )
                    tx.push("model.layers.0.mlp.experts.gate_up_proj", new_hf_w13)
                    tx.push("model.layers.0.mlp.experts.down_proj", new_hf_w2)
                    summary = tx.finish()

                self.assertEqual(summary["static_meta_tensors"], 2)
                self.assertEqual(summary["transformed_refit_targets"], 1)
                self.assertEqual(executor._mega_l1_w.data_ptr(), l1_ptr_before)
                self.assertEqual(mw.weights[0][W.moe_w2].data_ptr(), w2_ptr_before)
                self.assertEqual(mw.weights[0][W.log2phy].data_ptr(), log2phy_ptr_before)
                self.assertEqual(mw.weights[0][W.logic_expert_cnt].data_ptr(), cnt_ptr_before)

                # Every physical slot (including all replicas of logical expert 0!) got the updated weight.
                for slot, logical_id in enumerate(expected_logicals):
                    expected_l1, _ = _fake_transform(
                        new_hf_w13[logical_id : logical_id + 1],
                        new_hf_w2[logical_id : logical_id + 1],
                    )
                    self.assertTrue(
                        torch.equal(executor._mega_l1_w[slot], expected_l1[0]),
                        msg=f"ep_rank={ep_rank} slot={slot} logical={logical_id} L1 mismatch",
                    )
                    self.assertTrue(
                        torch.equal(mw.weights[0][W.moe_w2][slot], new_hf_w2[logical_id]),
                        msg=f"ep_rank={ep_rank} slot={slot} logical={logical_id} W2 mismatch",
                    )

    def test_mxfp4_packed_expert_weight_loads_replicated_slots_by_phy2log(self):
        # 4 logical MXFP4 experts -> 6 physical slots across EP=2 (3 per rank).
        # Logical expert 0 is replicated on rank 0 (slots 0 and 2) and rank 1 (slot 5).
        phy2log = [[0, 1, 0, 2, 3, 0]]
        moe_cfg = WeightMoeConfig(expert_num=4)
        w1_desc = _PackedExpertWeight(
            W.moe_w1,
            [
                CkptWeightInfo("model.layers.{i}.mlp.experts.{expert_id}.gate_proj.weight"),
                CkptWeightInfo("model.layers.{i}.mlp.experts.{expert_id}.up_proj.weight"),
            ],
            process_fun=stack_moe_w1,
            config=moe_cfg,
            data_type=torch.uint8,
        )
        s2_desc = _PackedExpertWeight(
            W.moe_s2,
            [CkptWeightInfo("model.layers.{i}.mlp.experts.{expert_id}.down_proj.weight_scale")],
            process_fun=stack_,
            config=moe_cfg,
            data_type=torch.uint8,
        )

        # Distinct byte payload per logical expert
        raw_tensors = {}
        for e in range(4):
            raw_tensors[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = torch.full(
                (2, 4), 10 + e, dtype=torch.uint8
            )
            raw_tensors[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = torch.full(
                (2, 4), 20 + e, dtype=torch.uint8
            )
            raw_tensors[f"model.layers.0.mlp.experts.{e}.down_proj.weight_scale"] = torch.full(
                (4, 1), 100 + e, dtype=torch.uint8
            )

        class _DictSource:
            def has_tensor(self, name):
                return name in raw_tensors

            def load_tensor(self, name, data_type=torch.uint8):
                return [raw_tensors[name].to(data_type)]

        for ep_rank, expected_logicals in ((0, [0, 1, 0]), (1, [2, 3, 0])):
            with self.subTest(ep_rank=ep_rank):
                loader = self._make_stub_loader(
                    expert_num=4,
                    phy_exp_num=6,
                    ep_size=2,
                    ep_rank=ep_rank,
                    phy2log=phy2log,
                )
                w1_out = w1_desc.load(_DictSource(), 0, "cpu", loader._load_config)[W.moe_w1]
                s2_out = s2_desc.load(_DictSource(), 0, "cpu", loader._load_config)[W.moe_s2]
                self.assertEqual(w1_out.shape, (3, 4, 4))
                self.assertEqual(w1_out.dtype, torch.int8)
                self.assertEqual(s2_out.shape, (3, 4, 1))
                self.assertEqual(s2_out.dtype, torch.float8_e8m0fnu)
                for slot, logical_id in enumerate(expected_logicals):
                    self.assertTrue(
                        torch.equal(
                            w1_out[slot, :2].view(torch.uint8),
                            raw_tensors[f"model.layers.0.mlp.experts.{logical_id}.gate_proj.weight"],
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            w1_out[slot, 2:].view(torch.uint8),
                            raw_tensors[f"model.layers.0.mlp.experts.{logical_id}.up_proj.weight"],
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            s2_out[slot].view(torch.uint8),
                            raw_tensors[f"model.layers.0.mlp.experts.{logical_id}.down_proj.weight_scale"],
                        )
                    )


if __name__ == "__main__":
    unittest.main()
