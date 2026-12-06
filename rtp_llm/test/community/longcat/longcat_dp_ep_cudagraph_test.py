"""2-GPU DP+EP CUDA-Graph asymmetric-batch replay unit test for LongCat-2.5.

Exercises ``LongCatDpEpFusedMoe`` (both BF16 Triton and FP8_PER_BLOCK DeepGEMM
paths) and ``FusedOverEmbedding`` (GPU-sharded ``Group.STAGE``) under
simultaneous asymmetric CUDA Graph replay across ranks (e.g. rank 0 replays
``bs=2`` -> 8 tokens while rank 1 replays ``bs=1`` -> 4 tokens or empty 0 tokens)
and verifies numerical equivalence against unsharded eager reference.
"""

import os
import socket
import time
import types
import unittest
from typing import Dict
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    init_distributed_environment,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
    _transform_scale_ue8m0,
    per_block_cast_to_fp8,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.longcat import FusedOverEmbedding, LongCatDpEpFusedMoe
from rtp_llm.models_py.modules.longcat.over_embedding import build_oe_hash_tables
from rtp_llm.ops import MoeConfig, NcclCommConfig, ParallelismConfig
from rtp_llm.utils.model_weight import W


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_parallel_cfg(rank: int, world_size: int) -> ParallelismConfig:
    cfg = ParallelismConfig()
    cfg.tp_size = 1
    cfg.tp_rank = 0
    cfg.dp_size = world_size
    cfg.dp_rank = rank
    cfg.ep_size = world_size
    cfg.ep_rank = rank
    cfg.world_size = world_size
    cfg.world_rank = rank
    cfg.local_rank = rank
    cfg.local_world_size = world_size
    return cfg


def _make_model_cfg(
    hidden_size: int = 512, n_experts: int = 8, oe: bool = False
) -> ModelConfig:
    cfg = ModelConfig()
    cfg.model_type = "longcat_2_5"
    cfg.hidden_size = hidden_size
    cfg.vocab_size = 256
    cfg.moe_k = 4
    cfg.expert_num = n_experts
    cfg.moe_inter_size = 256
    cfg.activation_type = "SiGLU"
    cfg.routed_scaling_factor = 1.0
    cfg.longcat_extra_config = {
        "enable_over_embedding": oe,
        "oe_vocab_size_ratio": 1.0,
        "oe_neighbor_num": 5,
        "oe_split_num": 4,
        "oe_embed_dim": 64,
        "oe_ignore_tokens": [],
        "eos_token_id": 2,
    }
    return cfg


def _worker(rank: int, world_size: int, port: int, err_q: mp.Queue) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        p_cfg = _make_parallel_cfg(rank, world_size)
        nccl_cfg = NcclCommConfig()
        nccl_cfg.nccl_ip = "127.0.0.1"
        init_distributed_environment(p_cfg, nccl_cfg, port, backend="nccl", timeout=60)

        # ---- 1) BF16 LongCatDpEpFusedMoe asymmetric CUDA Graph test ----
        g = torch.Generator(device="cpu").manual_seed(42)
        hidden = 512
        inter = 256
        n_experts = 8
        e_local = n_experts // world_size
        top_k = 4
        w1_full = (
            (torch.randn(n_experts, 2 * inter, hidden, generator=g) * 0.05)
            .to(torch.bfloat16)
            .to(device)
        )
        w2_full = (
            (torch.randn(n_experts, hidden, inter, generator=g) * 0.05)
            .to(torch.bfloat16)
            .to(device)
        )
        w_part = {
            W.moe_w1: w1_full[rank * e_local : (rank + 1) * e_local].contiguous(),
            W.moe_w2: w2_full[rank * e_local : (rank + 1) * e_local].contiguous(),
        }
        m_cfg = _make_model_cfg(hidden, n_experts)
        moe_cfg = MoeConfig()
        moe_cfg.use_all_gather = True
        moe_cfg.use_deepep_low_latency = False
        moe_cfg.moe_strategy = "no_quant_pure_dp"
        adapter = MoEConfigAdapter(
            model_config=m_cfg,
            parallelism_config=p_cfg,
            moe_config=moe_cfg,
            quant_config=None,
            enable_cuda_graph=True,
        )
        dp_ep_bf16 = LongCatDpEpFusedMoe(adapter, w_part).to(device)
        dp_ep_bf16._dp_capture_pad_tokens = 8

        # Build deterministic inputs for T=8 and T=4 and T=0
        g_in = torch.Generator(device="cpu").manual_seed(100 + rank)
        x_8 = (
            (torch.randn(8, hidden, generator=g_in) * 0.2).to(torch.bfloat16).to(device)
        )
        w_8 = torch.rand(8, top_k, generator=g_in, dtype=torch.float32).to(device)
        ids_8 = torch.randint(
            0, n_experts, (8, top_k), generator=g_in, dtype=torch.int32
        ).to(device)

        x_4 = x_8[:4].clone()
        w_4 = w_8[:4].clone()
        ids_4 = ids_8[:4].clone()

        x_0 = torch.empty((0, hidden), dtype=torch.bfloat16, device=device)
        w_0 = torch.empty((0, top_k), dtype=torch.float32, device=device)
        ids_0 = torch.empty((0, top_k), dtype=torch.int32, device=device)

        # Unsharded single-rank reference outputs on each input
        p_single = _make_parallel_cfg(0, 1)
        m_single = _make_model_cfg(hidden, n_experts)
        ad_single = MoEConfigAdapter(
            model_config=m_single,
            parallelism_config=p_single,
            moe_config=MoeConfig(),
            quant_config=None,
            enable_cuda_graph=False,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
            ExpertForwardPayload,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
            FusedMoEQuantConfig,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.triton_fused_executor import (
            TritonFusedMoeExecutor,
        )

        ref_exec = TritonFusedMoeExecutor(
            ad_single, FusedMoEQuantConfig(), {W.moe_w1: w1_full, W.moe_w2: w2_full}
        )
        ref_8 = ref_exec.execute(
            ExpertForwardPayload(
                expert_x=x_8,
                expert_x_origin_dtype=torch.bfloat16,
                expert_topk_ids=ids_8,
                expert_topk_weights=w_8,
            ),
            "SiGLU",
            None,
            None,
            False,
            None,
        ).fused_expert_output
        ref_4 = ref_exec.execute(
            ExpertForwardPayload(
                expert_x=x_4,
                expert_x_origin_dtype=torch.bfloat16,
                expert_topk_ids=ids_4,
                expert_topk_weights=w_4,
            ),
            "SiGLU",
            None,
            None,
            False,
            None,
        ).fused_expert_output

        # Warmup + capture graphs for buckets T=8, T=4, T=0
        torch.cuda.synchronize()
        dist.barrier()
        buckets = {8: (x_8, w_8, ids_8), 4: (x_4, w_4, ids_4), 0: (x_0, w_0, ids_0)}
        graphs: Dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        os.environ["RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD"] = "1"
        try:
            for cap_t in (8, 4, 0):
                tx, tw, tids = buckets[cap_t]
                _ = dp_ep_bf16(tx, tw, tids)
                torch.cuda.synchronize()
                g_rec = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_rec):
                    out_buf = dp_ep_bf16(tx, tw, tids)
                graphs[cap_t] = (g_rec, out_buf)
        finally:
            os.environ.pop("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD", None)

        torch.cuda.synchronize()
        dist.barrier()

        # ASYMMETRIC REPLAY 1: rank 0 runs T=8 while rank 1 runs T=4!
        my_t = 8 if rank == 0 else 4
        graphs[my_t][0].replay()
        torch.cuda.synchronize()
        got = graphs[my_t][1]
        exp = ref_8 if rank == 0 else ref_4
        max_abs = float((got - exp).abs().max().item())
        cos = float(
            torch.nn.functional.cosine_similarity(
                got.float().reshape(1, -1), exp.float().reshape(1, -1)
            ).item()
        )
        assert (
            max_abs < 5e-2 and cos > 0.999
        ), f"BF16 asym replay 8v4 rank={rank}: {max_abs=}, {cos=}"

        # ASYMMETRIC REPLAY 2: rank 0 runs T=4 while rank 1 runs T=0!
        my_t2 = 4 if rank == 0 else 0
        graphs[my_t2][0].replay()
        torch.cuda.synchronize()
        if rank == 0:
            max_abs2 = float((graphs[4][1] - ref_4).abs().max().item())
            assert max_abs2 < 5e-2, f"BF16 asym replay 4v0 rank=0: {max_abs2=}"
        else:
            assert graphs[0][1].shape == (0, hidden)

        # ---- 2) FusedOverEmbedding GPU-shard asymmetric CUDA Graph test ----
        g_oe = torch.Generator(device="cpu").manual_seed(777)
        vocab = 256
        oe_dim = 64
        n_grams = 16
        tok_emb = (torch.randn(vocab, hidden, generator=g_oe) * 0.05).to(torch.bfloat16)
        oe_mods, _, _ = build_oe_hash_tables(
            vocab_size=vocab,
            oe_vocab_size_ratio=1.0,
            oe_n=5,
            oe_k=4,
            merged_offsets=True,
            device=torch.device("cpu"),
        )
        oe_tables = [
            (torch.randn(int(oe_mods[j].item()), oe_dim, generator=g_oe) * 0.05).to(
                torch.bfloat16
            )
            for j in range(n_grams)
        ]
        oe_projs = [
            (torch.randn(hidden, oe_dim, generator=g_oe) * 0.05).to(torch.bfloat16)
            for _ in range(n_grams)
        ]
        oe_merged_all = torch.cat(oe_tables, dim=0).to(device)
        oe_proj_stacked = (
            torch.stack([p.t() for p in oe_projs], dim=0).contiguous().to(device)
        )

        m_oe_ref = _make_model_cfg(hidden, n_experts, oe=True)
        oe_ref = FusedOverEmbedding(
            m_oe_ref,
            _make_parallel_cfg(0, 1),
            {
                W.embedding: tok_emb.to(device),
                W.lc_oe_embed_merged: oe_merged_all.clone(),
                W.lc_oe_proj_stacked: oe_proj_stacked,
            },
            oe_quant_mode="none",
            oe_gpu_shard=False,
        ).to(device)

        m_oe_sh = _make_model_cfg(hidden, n_experts, oe=True)
        oe_sh = FusedOverEmbedding(
            m_oe_sh,
            p_cfg,
            {
                W.embedding: tok_emb.to(device),
                W.lc_oe_embed_merged: oe_merged_all,
                W.lc_oe_proj_stacked: oe_proj_stacked,
            },
            shard_group=Group.STAGE,
            oe_quant_mode="none",
            oe_gpu_shard=True,
        ).to(device)
        oe_sh._dp_capture_pad_tokens = 8

        ids_oe_8 = torch.randint(10, vocab, (8,), generator=g_in, dtype=torch.int32).to(
            device
        )
        ids_oe_4 = ids_oe_8[:4].clone()
        ids_oe_0 = torch.empty((0,), dtype=torch.int32, device=device)
        oe_ref_8 = oe_ref(ids_oe_8)
        oe_ref_4 = oe_ref(ids_oe_4)

        oe_graphs: Dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        os.environ["RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD"] = "1"
        try:
            for cap_t, t_ids in ((8, ids_oe_8), (4, ids_oe_4), (0, ids_oe_0)):
                _ = oe_sh(t_ids)
                torch.cuda.synchronize()
                og = torch.cuda.CUDAGraph()
                with torch.cuda.graph(og):
                    ob = oe_sh(t_ids)
                oe_graphs[cap_t] = (og, ob)
        finally:
            os.environ.pop("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD", None)

        torch.cuda.synchronize()
        dist.barrier()

        my_oe_t = 8 if rank == 0 else 4
        oe_graphs[my_oe_t][0].replay()
        torch.cuda.synchronize()
        ogot = oe_graphs[my_oe_t][1]
        oexp = oe_ref_8 if rank == 0 else oe_ref_4
        omax = float((ogot - oexp).abs().max().item())
        ocos = float(
            torch.nn.functional.cosine_similarity(
                ogot.float().reshape(1, -1), oexp.float().reshape(1, -1)
            ).item()
        )
        assert (
            omax < 1e-2 and ocos > 0.9999
        ), f"OE sharded asym replay rank={rank}: {omax=}, {ocos=}"

        # Rank 0 replays 4 vs Rank 1 replays 0
        oe_graphs[4 if rank == 0 else 0][0].replay()
        torch.cuda.synchronize()
        if rank == 0:
            omax2 = float((oe_graphs[4][1] - oe_ref_4).abs().max().item())
            assert omax2 < 1e-2, f"OE sharded 4v0 rank=0: {omax2=}"
        else:
            assert oe_graphs[0][1].shape == (0, hidden)

        # ---- 3) FP8_PER_BLOCK (DeepGemmHybridExecutor) DP+EP asymmetric CUDA Graph + large prefill ----
        use_ue8m0 = is_deep_gemm_e8m0_used()

        def _quant_3d(w_3d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ws, ss = [], []
            for e_idx in range(int(w_3d.shape[0])):
                we, se = per_block_cast_to_fp8(w_3d[e_idx], use_ue8m0=use_ue8m0)
                ws.append(we)
                ss.append(se)
            w_fp8 = torch.stack(ws, dim=0).contiguous()
            s_t = torch.stack(ss, dim=0).contiguous()
            if use_ue8m0:
                s_t = _transform_scale_ue8m0(s_t, mn=int(w_3d.shape[-2]))
            return w_fp8, s_t

        w1_fp8_part, s1_part = _quant_3d(
            w1_full[rank * e_local : (rank + 1) * e_local].contiguous()
        )
        w2_fp8_part, s2_part = _quant_3d(
            w2_full[rank * e_local : (rank + 1) * e_local].contiguous()
        )
        m_cfg_fp8 = _make_model_cfg(hidden, n_experts)
        m_cfg_fp8.quant_config = Fp8BlockWiseQuantConfig()
        moe_cfg_fp8 = MoeConfig()
        moe_cfg_fp8.use_all_gather = True
        moe_cfg_fp8.moe_strategy = "fp8_per_block_pure_dp"
        adapter_fp8 = MoEConfigAdapter(
            model_config=m_cfg_fp8,
            parallelism_config=p_cfg,
            moe_config=moe_cfg_fp8,
            quant_config=m_cfg_fp8.quant_config,
            enable_cuda_graph=True,
        )
        dp_ep_fp8 = LongCatDpEpFusedMoe(
            adapter_fp8,
            {
                W.moe_w1: w1_fp8_part,
                W.moe_s1: s1_part,
                W.moe_w2: w2_fp8_part,
                W.moe_s2: s2_part,
            },
        ).to(device)
        dp_ep_fp8._dp_capture_pad_tokens = 8

        torch.cuda.synchronize()
        dist.barrier()
        fp8_graphs: Dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        os.environ["RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD"] = "1"
        try:
            for cap_t in (8, 4, 0):
                tx, tw, tids = buckets[cap_t]
                _ = dp_ep_fp8(tx, tw, tids)
                torch.cuda.synchronize()
                g_rec = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_rec):
                    out_buf = dp_ep_fp8(tx, tw, tids)
                fp8_graphs[cap_t] = (g_rec, out_buf)
        finally:
            os.environ.pop("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD", None)

        torch.cuda.synchronize()
        dist.barrier()

        fp8_graphs[my_t][0].replay()
        torch.cuda.synchronize()
        fgot = fp8_graphs[my_t][1]
        fp8_max_abs = float((fgot - exp).abs().max().item())
        fp8_cos = float(
            torch.nn.functional.cosine_similarity(
                fgot.float().reshape(1, -1), exp.float().reshape(1, -1)
            ).item()
        )
        assert (
            fp8_max_abs < 0.08 and fp8_cos > 0.99
        ), f"FP8 asym replay 8v4 rank={rank}: {fp8_max_abs=}, {fp8_cos=}"

        fp8_graphs[my_t2][0].replay()
        torch.cuda.synchronize()
        if rank == 0:
            fp8_max_abs2 = float((fp8_graphs[4][1] - ref_4).abs().max().item())
            assert fp8_max_abs2 < 0.08, f"FP8 asym replay 4v0 rank=0: {fp8_max_abs2=}"
        else:
            assert fp8_graphs[0][1].shape == (0, hidden)

        # Large eager prefill: t_max=160 -> total_tokens=320 > 256 exercises contiguous path
        t_large = 160 if rank == 0 else 128
        x_lg = (
            (torch.randn(t_large, hidden, generator=g_in) * 0.2)
            .to(torch.bfloat16)
            .to(device)
        )
        w_lg = torch.rand(t_large, top_k, generator=g_in, dtype=torch.float32).to(
            device
        )
        ids_lg = torch.randint(
            0, n_experts, (t_large, top_k), generator=g_in, dtype=torch.int32
        ).to(device)
        ref_lg = ref_exec.execute(
            ExpertForwardPayload(
                expert_x=x_lg,
                expert_x_origin_dtype=torch.bfloat16,
                expert_topk_ids=ids_lg,
                expert_topk_weights=w_lg,
            ),
            "SiGLU",
            None,
            None,
            False,
            None,
        ).fused_expert_output
        out_lg = dp_ep_fp8(x_lg, w_lg, ids_lg)
        torch.cuda.synchronize()
        fp8_lg_cos = float(
            torch.nn.functional.cosine_similarity(
                out_lg.float().reshape(1, -1), ref_lg.float().reshape(1, -1)
            ).item()
        )
        assert fp8_lg_cos > 0.99, f"FP8 eager contiguous rank={rank}: {fp8_lg_cos=}"

        # Asymmetric chunked eager prefill: t_max=9000 > _PREFILL_CHUNK_TOKENS (8192),
        # exercising both multi-rank chunks and trailing single-rank/0-row chunks.
        t_chunk = 9000 if rank == 0 else 100
        x_chk = (
            (torch.randn(t_chunk, hidden, generator=g_in) * 0.2)
            .to(torch.bfloat16)
            .to(device)
        )
        w_chk = torch.rand(t_chunk, top_k, generator=g_in, dtype=torch.float32).to(
            device
        )
        ids_chk = torch.randint(
            0, n_experts, (t_chunk, top_k), generator=g_in, dtype=torch.int32
        ).to(device)
        ref_chk = ref_exec.execute(
            ExpertForwardPayload(
                expert_x=x_chk,
                expert_x_origin_dtype=torch.bfloat16,
                expert_topk_ids=ids_chk,
                expert_topk_weights=w_chk,
            ),
            "SiGLU",
            None,
            None,
            False,
            None,
        ).fused_expert_output
        out_chk_bf16 = dp_ep_bf16(x_chk, w_chk, ids_chk)
        out_chk_fp8 = dp_ep_fp8(x_chk, w_chk, ids_chk)
        torch.cuda.synchronize()
        bf16_chk_cos = float(
            torch.nn.functional.cosine_similarity(
                out_chk_bf16.float().reshape(1, -1), ref_chk.float().reshape(1, -1)
            ).item()
        )
        fp8_chk_cos = float(
            torch.nn.functional.cosine_similarity(
                out_chk_fp8.float().reshape(1, -1), ref_chk.float().reshape(1, -1)
            ).item()
        )
        assert (
            bf16_chk_cos > 0.99
        ), f"BF16 chunked eager prefill rank={rank}: {bf16_chk_cos=}"
        assert (
            fp8_chk_cos > 0.99
        ), f"FP8 chunked eager prefill rank={rank}: {fp8_chk_cos=}"

        dist.barrier()
        dist.destroy_process_group()
        err_q.put(
            (
                rank,
                None,
                {
                    "moe_bf16_max_abs": max_abs,
                    "moe_bf16_cos": cos,
                    "oe_max_abs": omax,
                    "oe_cos": ocos,
                    "moe_fp8_max_abs": fp8_max_abs,
                    "moe_fp8_cos": fp8_cos,
                    "moe_fp8_eager_cos": fp8_lg_cos,
                    "moe_bf16_chunk_cos": bf16_chk_cos,
                    "moe_fp8_chunk_cos": fp8_chk_cos,
                },
            )
        )
    except BaseException:
        import sys
        import traceback

        err_q.put((rank, traceback.format_exc(), None))
        sys.exit(1)


class LongCatDpEpCudaGraphTest(unittest.TestCase):
    def test_scmoe_set_dp_capture_pad_tokens(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA GPU")
        from rtp_llm.models_py.model_desc.longcat.longcat_2_5 import LongCat25Model
        from rtp_llm.models_py.modules.factory import FusedMoeFactory
        from rtp_llm.models_py.modules.factory.fused_moe.defs.type import (
            ExecutorType,
            RouterType,
        )
        from rtp_llm.models_py.modules.longcat.scmoe_layer import LongCatScMoE

        device = torch.device("cuda:0")
        hidden = 512
        inter = 256
        n_experts = 8
        e_local = n_experts // 2
        m_cfg = _make_model_cfg(hidden, n_experts)
        m_cfg.moe_k = 4
        m_cfg.moe_topk_group = 1
        m_cfg.moe_style = 1
        m_cfg.inter_size = inter
        m_cfg.quant_config = None
        moe_cfg = MoeConfig()
        moe_cfg.use_all_gather = True
        moe_cfg.use_deepep_low_latency = False
        moe_cfg.moe_strategy = "no_quant_pure_dp"

        weights_dp = {
            W.moe_gate: torch.zeros(
                (hidden, n_experts), device=device, dtype=torch.float32
            ),
            W.e_score_correction_b: torch.zeros(
                (n_experts,), device=device, dtype=torch.float32
            ),
            W.moe_w1: torch.zeros(
                (e_local, 2 * inter, hidden), device=device, dtype=torch.bfloat16
            ),
            W.moe_w2: torch.zeros(
                (e_local, hidden, inter), device=device, dtype=torch.bfloat16
            ),
        }
        scmoe_dp = LongCatScMoE(
            config=m_cfg,
            parallelism_config=_make_parallel_cfg(0, 2),
            weights=weights_dp,
            moe_config=moe_cfg,
            enable_cuda_graph=True,
        )
        self.assertIsNotNone(scmoe_dp._dp_ep_moe)
        assert scmoe_dp._dp_ep_moe is not None
        self.assertEqual(scmoe_dp._dp_ep_moe._dp_capture_pad_tokens, 0)
        scmoe_dp.set_dp_capture_pad_tokens(8)
        self.assertEqual(scmoe_dp._dp_ep_moe._dp_capture_pad_tokens, 8)

        fake_fused_moe = types.SimpleNamespace(
            fused_experts=types.SimpleNamespace(
                executor_type=lambda: ExecutorType.FUSED_MOE
            ),
            router=types.SimpleNamespace(
                tp_collective_size=1,
                MAX_SUPPORTED_TOPK=0,
                max_dispatch_tokens_per_rank=0,
                router_type=lambda: RouterType.PURE_TP,
            ),
            topk_ids_dtype=torch.int32,
        )
        with mock.patch.object(
            FusedMoeFactory, "create_fused_moe", return_value=fake_fused_moe
        ):
            scmoe_non_dp = LongCatScMoE(
                config=m_cfg,
                parallelism_config=_make_parallel_cfg(0, 1),
                weights=weights_dp,
                moe_config=MoeConfig(),
                enable_cuda_graph=True,
            )
        self.assertIsNone(scmoe_non_dp._dp_ep_moe)
        scmoe_non_dp.set_dp_capture_pad_tokens(8)

        fake_model = types.SimpleNamespace(
            has_oe=True,
            _dp_capture_pad_tokens=0,
            embed_tokens=types.SimpleNamespace(_dp_capture_pad_tokens=0),
            layers=[
                types.SimpleNamespace(moe=scmoe_dp),
                types.SimpleNamespace(moe=None),
            ],
        )
        LongCat25Model.set_dp_capture_pad_tokens(fake_model, 16)  # type: ignore[arg-type]
        self.assertEqual(fake_model._dp_capture_pad_tokens, 16)
        self.assertEqual(fake_model.embed_tokens._dp_capture_pad_tokens, 16)
        self.assertEqual(scmoe_dp._dp_ep_moe._dp_capture_pad_tokens, 16)

    def test_2gpu_dp_ep_and_oe_asymmetric_cudagraph_replay(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 CUDA GPUs")
        port = _free_port()
        ctx = mp.get_context("spawn")
        err_q = ctx.Queue()
        procs = [
            ctx.Process(target=_worker, args=(r, 2, port, err_q)) for r in range(2)
        ]
        try:
            for p in procs:
                p.start()
            deadline = time.monotonic() + 180.0
            while any(p.is_alive() for p in procs):
                for p in procs:
                    if not p.is_alive() and p.exitcode not in (None, 0):
                        early = {}
                        while not err_q.empty():
                            r_idx, tb, metrics = err_q.get()
                            early[r_idx] = (tb, metrics)
                        raise AssertionError(
                            f"Worker {p.pid} exited early with {p.exitcode}: {early}"
                        )
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for DP+EP CUDA graph workers")
                time.sleep(0.25)
            for p in procs:
                p.join(timeout=5)
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            for p in procs:
                p.join(timeout=2)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=2)
        results = {}
        while not err_q.empty():
            r, tb, metrics = err_q.get()
            results[r] = (tb, metrics)
        for p in procs:
            self.assertEqual(p.exitcode, 0, f"Worker exited {p.exitcode}: {results}")
        for r in range(2):
            self.assertIn(r, results)
            tb, metrics = results[r]
            self.assertIsNone(tb, f"Rank {r} failed:\n{tb}")
            print(f"[dp_ep_cudagraph_test] rank={r} metrics={metrics}", flush=True)

    def test_prepare_moe_forward_consensus_and_synced_t_pad_reuse(self) -> None:
        from torch import nn

        from rtp_llm.models_py.model_desc.longcat.longcat_2_5 import LongCat25Model

        dp_ep = LongCatDpEpFusedMoe.__new__(LongCatDpEpFusedMoe)
        nn.Module.__init__(dp_ep)
        dp_ep.dp_size = 2
        dp_ep.dp_rank = 0
        dp_ep.ep_size = 2
        dp_ep.ep_rank = 0
        dp_ep.top_k = 2
        dp_ep._dp_capture_pad_tokens = 0
        dp_ep._synced_t_pad = None
        dp_ep.is_fp8 = False
        dp_ep._fp8_executor = None
        dp_ep._bf16_executor = None

        fake_model = LongCat25Model.__new__(LongCat25Model)
        torch.nn.Module.__init__(fake_model)
        fake_model.parallelism_config = types.SimpleNamespace(dp_size=2)
        fake_model._ll_max_tokens = 0
        fake_model._has_dp_ep_moe = True
        fake_model._dp_ep_chunk_tokens = 8192
        fake_model._synced_moe_max_tokens = None
        fake_model._sync_device = lambda: torch.device("cpu")
        fake_model.layers = [
            types.SimpleNamespace(moe=types.SimpleNamespace(_dp_ep_moe=dp_ep))
        ]

        # Rank 0 is decode (tokens=2, is_prefill=False); peer rank 1 is prefill (tokens=5, is_prefill=True).
        # Peer prefill forces allow_graph=False even on the decode rank.
        gathered_table = torch.tensor([[2, 0, 1], [5, 1, 1]], dtype=torch.int64)
        with mock.patch(
            "rtp_llm.models_py.model_desc.longcat.longcat_2_5.all_gather",
            return_value=gathered_table.reshape(-1),
        ) as model_ag:
            allow_graph = LongCat25Model.prepare_moe_forward(
                fake_model, tokens=2, is_prefill=False
            )

        self.assertFalse(allow_graph)
        self.assertEqual(model_ag.call_count, 1)
        self.assertEqual(fake_model._synced_moe_max_tokens, 5)
        self.assertEqual(dp_ep._synced_t_pad, 5)

        seen_t_pad = []

        def _fake_forward_chunk(
            hidden_states,
            topk_weights,
            topk_ids,
            *,
            t_pad,
            capturing_or_warmup,
            activation="SiGLU",
        ):
            del topk_weights, topk_ids, capturing_or_warmup, activation
            seen_t_pad.append(t_pad)
            return hidden_states + 1.0

        dp_ep._forward_chunk = _fake_forward_chunk
        x = torch.ones((2, 8), dtype=torch.bfloat16)
        w = torch.ones((2, 2), dtype=torch.float32)
        ids = torch.zeros((2, 2), dtype=torch.int32)

        with mock.patch(
            "rtp_llm.models_py.modules.longcat.scmoe_layer.all_gather",
            side_effect=AssertionError("redundant all_gather inside forward()"),
        ):
            out = dp_ep.forward(x, w, ids)

        self.assertEqual(seen_t_pad, [5])
        self.assertIsNone(dp_ep._synced_t_pad)
        torch.testing.assert_close(out, x + 1.0)

        # When both ranks are decode AND can run CUDA graph, allow_graph=True and
        # _synced_t_pad / _synced_moe_max_tokens must NOT leak on replay.
        gathered_decode = torch.tensor([[2, 0, 1], [4, 0, 1]], dtype=torch.int64)
        with mock.patch(
            "rtp_llm.models_py.model_desc.longcat.longcat_2_5.all_gather",
            return_value=gathered_decode.reshape(-1),
        ):
            allow_graph_ok = LongCat25Model.prepare_moe_forward(
                fake_model, tokens=2, is_prefill=False, local_can_run_graph=True
            )
        self.assertTrue(allow_graph_ok)
        self.assertIsNone(fake_model._synced_moe_max_tokens)
        self.assertIsNone(dp_ep._synced_t_pad)

        # Peer local_can_run_graph=False must force eager consensus even on decode ranks.
        gathered_fallback = torch.tensor([[2, 0, 1], [2, 0, 0]], dtype=torch.int64)
        with mock.patch(
            "rtp_llm.models_py.model_desc.longcat.longcat_2_5.all_gather",
            return_value=gathered_fallback.reshape(-1),
        ):
            allow_graph_fb = LongCat25Model.prepare_moe_forward(
                fake_model, tokens=2, is_prefill=False, local_can_run_graph=True
            )
        self.assertFalse(allow_graph_fb)
        self.assertEqual(fake_model._synced_moe_max_tokens, 2)
        self.assertEqual(dp_ep._synced_t_pad, 2)

    def test_sharded_kv_cp_fail_closed_in_longcat_model_init(self) -> None:
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.longcat.longcat_2_5 import LongCat25Model
        from rtp_llm.ops import CPRotateMethod, MoeConfig

        cfg = _make_model_cfg(hidden_size=64, n_experts=4)
        pc = ParallelismConfig()
        pc.tp_size = 2
        pc.ep_size = 2
        pc.world_size = 2
        pc.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        pc.prefill_cp_config.kv_cache_sharded = True
        with self.assertRaisesRegex(ValueError, "LONGCAT_CP_SHARDED_KV_UNSUPPORTED"):
            LongCat25Model(
                model_config=cfg,
                parallelism_config=pc,
                weights=ModelWeights(0, torch.device("cpu"), torch.bfloat16),
                moe_config=MoeConfig(),
                max_generate_batch_size=4,
            )

    def test_process_meta_secondary_ptuning_preserves_lane1_and_oe(self) -> None:
        from rtp_llm.models.longcat.longcat_weight import LongCat25Weight
        from rtp_llm.ops import HWKernelConfig, KVCacheConfig

        cfg = _make_model_cfg(hidden_size=64, n_experts=4, oe=True)
        cfg.num_layers = 2
        cfg.moe_layer_index = [0, 1]
        cfg.moe_inter_size = 32
        cfg.inter_size = 64
        cfg.attn_config.head_num = 2
        cfg.attn_config.kv_head_num = 2
        cfg.attn_config.size_per_head = 16
        cfg.attn_config.nope_head_dim = 8
        cfg.attn_config.rope_head_dim = 8
        cfg.attn_config.kv_lora_rank = 16
        cfg.attn_config.v_head_dim = 16
        cfg.attn_config.q_lora_rank = 16
        w = LongCat25Weight(cfg, ParallelismConfig(), HWKernelConfig(), KVCacheConfig())
        w._process_meta(
            {},
            {
                "model.layers.0.self_attn.1.q_a_proj.weight",
                "model.layers.0.mlp.oe_embed_tokens0.weight",
            },
        )
        self.assertTrue(w.has_lane1)
        self.assertTrue(w.has_oe)
        w._process_meta({}, {"prompt_embedding.weight"})
        self.assertTrue(w.has_lane1)
        self.assertTrue(w.has_oe)


if __name__ == "__main__":
    unittest.main()
