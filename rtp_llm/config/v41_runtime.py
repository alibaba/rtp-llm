"""V4.1 PPU release constraints, independent of torch and compiled bindings."""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
from typing import Mapping

PPU_STRATEGY = "bf16_dense_w4a16_moe_sparse_mla_host_enp_v1"
CONFIG_SHA256 = "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"
MEGAMOE_DSPARK_ASYNC_FLAGS = (
    "RTP_LLM_STREAM_ASYNC",
    "RTP_LLM_DEVICE_INPUT",
    "RTP_LLM_MTP_ASYNC_PREPARE",
    "RTP_LLM_MTP_ASYNC_DEVICE_STATE",
)
DSPARK_OVERLAP_ENV = "RTP_V41_PPU_DSPARK_OVERLAP_SCHEDULER"
DSPARK_CROSS_ROUND_OVERLAP_ENV = "RTP_V41_PPU_DSPARK_CROSS_ROUND_OVERLAP"
ZERO_OVERHEAD_ENV = "RTP_V41_PPU_ZERO_OVERHEAD_SCHEDULER"
DSPARK_SIMULATED_ACCEPT_ENV = "RTP_V41_PPU_DSPARK_SIMULATED_ACCEPT_LEN"
DSPARK_OVERLAP_FLAGS = {
    "RTP_LLM_STREAM_ASYNC": "1",
    "RTP_LLM_DEVICE_INPUT": "1",
    "RTP_LLM_DROP_BROAD_SYNC": "1",
    "RTP_LLM_MTP_ASYNC_PREPARE": "0",
    "RTP_LLM_MTP_ASYNC_DEVICE_STATE": "0",
    "RTP_V41_PPU_DSPARK_PRIVATE_DRAFT_KV": "1",
    "RTP_V41_PPU_DSPARK_JOINT_KV_PUBLISH": "1",
    "RTP_V41_PPU_DSPARK_OVERLAP_VERIFY_EPILOGUE": "1",
}
DSPARK_DENSE_DECODE_DEFAULTS = {
    "RTP_V41_PPU_DSPARK_EARLY_DRAFT_COMMIT_PREPARE": "1",
    "RTP_V41_PPU_DSPARK_EARLY_VERIFY_VOTE": "1",
    "RTP_V41_PPU_DSPARK_HOST_GRAPH_VOTE": "1",
    "RTP_V41_PPU_DSPARK_PRIVATE_DRAFT_KV": "1",
    "RTP_V41_PPU_DSPARK_JOINT_KV_PUBLISH": "1",
    "RTP_V41_PPU_DSPARK_OVERLAP_VERIFY_EPILOGUE": "1",
    "RTP_V41_PPU_DSPARK_PREPARE_JOINT_PUBLICATION": "1",
    "RTP_V41_PPU_VERIFY_DEFERRED_STAGE": "1",
}
DSPARK_DECODE_DEFAULTS = {
    "ENGINE_CPU_AFFINITY": "auto",
    "RTP_V41_PPU_DSPARK_EARLY_PUBLICATION_WAKE": "1",
    "RTP_V41_PPU_DSPARK_FOLD_PROPOSAL_SAMPLER": "1",
    "RTP_V41_PPU_DSPARK_GPU_VERIFY_RECEIPT": "1",
    "RTP_V41_PPU_DSPARK_PREPARE_GRAPH_BEFORE_PUBLICATION": "1",
    "RTP_V41_PPU_DSPARK_PREPARE_PROPOSAL_DURING_PUBLICATION": "1",
    "RTP_V41_PPU_DSPARK_PROPOSAL_SAMPLER_GRAPH_LOGITS": "1",
    "RTP_V41_PPU_DSPARK_PUBLISH_ON_ENGINE": "1",
    "RTP_V41_PPU_DSPARK_REUSE_GREEDY_TEMPERATURE": "1",
    "RTP_V41_PPU_FUSED_DSPARK_COMMIT_METADATA": "1",
    "RTP_V41_PPU_FUSED_DSPARK_CONTEXT_ROWS": "1",
    "RTP_V41_PPU_VERIFY_CANDIDATE_OVERLAP": "1",
    "RTP_V41_PPU_VERIFY_DIRECT_JOURNAL": "1",
    "RTP_V41_PPU_VERIFY_INDEXER_JOURNAL_OVERLAP": "1",
    "RTP_V41_PPU_VERIFY_MOE_ROUTED_ON_CALLER": "1",
    "RTP_V41_PPU_VERIFY_SHARED_MLA_SCHEDULE": "1",
}


def enum_name(value) -> str:
    return str(getattr(value, "name", value)).rsplit(".", 1)[-1].upper()


def env_bool(env: Mapping[str, str], name: str, default=False) -> bool:
    value = env.get(name, str(int(default))).strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def select_v41_backend(device=None, env=None) -> str:
    env = os.environ if env is None else env
    if device is None:
        from rtp_llm.device.device_type import get_device_type

        device = get_device_type()
    device = enum_name(device)
    requested = env.get("RTP_V41_BACKEND", "auto").lower()
    if requested not in ("auto", "ppu", "cuda", "reference"):
        raise ValueError(f"unsupported RTP_V41_BACKEND={requested!r}")
    if requested == "reference":
        return requested
    actual = {"PPU": "ppu", "CUDA": "cuda"}.get(device)
    if actual is None or requested not in ("auto", actual):
        raise RuntimeError(
            f"V4.1 backend {requested!r} cannot run on {device}; "
            "select reference explicitly for diagnostic execution"
        )
    return actual


def zero_overhead_flags(env, *, role, speculative, graph, single_host, gamma, verify_mode, confidence):
    """Resolve the V4.1 worker profile before any native flags are cached."""
    explicit = ZERO_OVERHEAD_ENV in env
    enabled = env_bool(env, ZERO_OVERHEAD_ENV, default=True)
    if not enabled or role != "DECODE":
        return {ZERO_OVERHEAD_ENV: str(int(enabled))} if explicit else {}
    from rtp_llm.models_py.modules.dsv41.ppu.moe_precision import moe_backend

    if (speculative != "DSPARK" or not graph or gamma != 3
            or verify_mode != "dense" or confidence != "off" or moe_backend(env) != "megamoe"):
        if not explicit:
            return {}
        raise ValueError(f"{ZERO_OVERHEAD_ENV} requires MegaMoE Decode Graph with dense DSpARK gamma=3 and confidence off")
    if env.get(DSPARK_SIMULATED_ACCEPT_ENV, "0") not in ("0", "3.25"):
        if not explicit:
            return {}
        raise ValueError(f"{ZERO_OVERHEAD_ENV} requires real DSpARK acceptance or simulated acceptance 3.25")
    if not explicit and any(
        not env_bool(env, key, default=True)
        for key in (DSPARK_OVERLAP_ENV, DSPARK_CROSS_ROUND_OVERLAP_ENV)
    ):
        return {}
    dense_defaults = {
        **DSPARK_DENSE_DECODE_DEFAULTS,
        "RTP_V41_PPU_DSPARK_HOST_GRAPH_VOTE": str(int(single_host)),
        "RTP_V41_PPU_DSPARK_EARLY_VERIFY_VOTE": str(
            int(single_host or env.get("RTP_V41_PPU_DSPARK_HOST_GRAPH_VOTE") == "1")
        ),
    }
    return {
        ZERO_OVERHEAD_ENV: "1",
        **{key: env.get(key, value) for key, value in dense_defaults.items()},
        **{key: env.get(key, value) for key, value in DSPARK_DECODE_DEFAULTS.items()},
        **DSPARK_OVERLAP_FLAGS,
        DSPARK_OVERLAP_ENV: "1",
        DSPARK_CROSS_ROUND_OVERLAP_ENV: "1",
        "RTP_V41_PPU_DSPARK_GPU_VERIFY_RECEIPT": "1",
        "RTP_V41_PPU_VERIFY_DEFERRED_STAGE": "1",
        "RTP_V41_PPU_DSPARK_PREPARE_JOINT_PUBLICATION": "1",
        "RTP_V41_PPU_DSPARK_FOLD_PROPOSAL_SAMPLER": "1",
    }


def v41_backend_for_config():
    """Permit checkpoint metadata inspection on a CPU development machine."""
    from rtp_llm.device.device_type import get_device_type

    device = get_device_type()
    if (
        enum_name(device) == "CPU"
        and os.environ.get("RTP_V41_BACKEND", "auto") == "auto"
    ):
        return "cuda"
    return select_v41_backend(device)


@dataclass(frozen=True)
class V41RuntimeConfig:
    role: str
    world_size: int
    physical_tp: int
    attention_dp: int
    ep: int
    enp: int
    cp_method: str
    source_cp: int
    max_seq_len: int
    kv_sharded: bool = False
    cuda_graph: bool = False
    speculative: str = "NONE"
    eplb: str = "NONE"
    low_latency: bool = False
    ced: bool = False
    bounded_replay: bool = False
    encoder_replay: bool = False
    redundant_experts: int = 0
    normal_ep: bool = True
    all_gather_moe: bool = False
    strategy: str = PPU_STRATEGY
    moe_backend: str = "grouped"
    moe_precision: str = "w4a8"
    shared_eplb: bool = False
    shared_grouped_graph: bool = False
    dspark_verify_mode: str = "dense"

    @property
    def attention_cp(self):
        return self.physical_tp if self.role == "PREFILL" else 1

    @property
    def attention_tp(self):
        return 1

    def validate(self, *, env=None):
        decode_dp = 32 if self.world_size == 32 else 8
        expected = {
            "PREFILL": ((8, 1, "ALL_GATHER", 8), (1, 8, "DISABLED", 1)),
            "DECODE": ((1, decode_dp, "PREFILL_CP", 8), (1, decode_dp, "DISABLED", 1)),
            "PDFUSION": ((1, 8, "DISABLED", 1),),
        }
        errors = []
        if self.role not in expected:
            errors.append("role must be PREFILL, DECODE, or PDFUSION")
        elif (
            self.physical_tp,
            self.attention_dp,
            self.cp_method,
            self.source_cp,
        ) not in expected[self.role]:
            errors.append(
                f"{self.role} requires (tp, dp, cp_method, source_cp) in "
                f"{expected[self.role]}"
            )
        role_world_size = decode_dp if self.role == "DECODE" else 8
        if (self.world_size, self.ep, self.enp) != (role_world_size,) * 3:
            errors.append(f"world_size=EP=ENP={role_world_size} for {self.role}")
        if self.world_size == 32 and (
            (self.moe_backend, self.moe_precision) != ("megamoe", "w4a4")
            or self.eplb != "NONE" or self.redundant_experts
        ):
            errors.append("EP32 PPU Decode requires MegaMoE/W4A4 without EPLB or expert replicas")
        if self.max_seq_len <= 0:
            errors.append("max_seq_len must be positive and cover input + output")
        if self.kv_sharded and (self.source_cp != 8 or (self.role == "PREFILL" and self.physical_tp != 8)):
            errors.append("sharded native cache requires CP8 source; DP8P retains full local cache")
        if self.low_latency:
            errors.append("low-latency EP must be disabled")
        if self.bounded_replay and not self.ced:
            errors.append("DSV41_SWA_BOUNDED_REPLAY requires DSV41_CED=1")
        if self.encoder_replay and not self.bounded_replay:
            errors.append("encoder SWA recovery requires decoder bounded replay")
        if self.shared_grouped_graph:
            if (not self.cuda_graph or self.role != "DECODE"
                or (self.moe_backend, self.moe_precision) != ("grouped", "w4a8")):
                errors.append("shared grouped PPU Graph requires DP8 DECODE with grouped W4A8")
        elif self.cuda_graph and (
            self.role != "DECODE" or (self.moe_backend, self.moe_precision) != ("megamoe", "w4a4")
        ):
            errors.append("PPU Graph requires DECODE with MegaMoE/W4A4")
        if self.speculative not in ("NONE", "DSPARK"):
            errors.append("PPU speculative execution supports DSpark or NONE")
        megamoe_dspark = self.speculative == "DSPARK" and self.cuda_graph and self.moe_backend == "megamoe"
        overlap = env is not None and env_bool(env, DSPARK_OVERLAP_ENV)
        simulated_accept = env.get(DSPARK_SIMULATED_ACCEPT_ENV, "0") if env is not None else "0"
        if simulated_accept not in ("0", "3.25") or (simulated_accept == "3.25" and not overlap):
            errors.append("DSpARK benchmark acceptance requires scheduler overlap and a simulated length of 3.25")
        if overlap and (
            not megamoe_dspark or self.role != "DECODE" or self.physical_tp != 1
            or self.dspark_verify_mode != "dense"
            or env[DSPARK_OVERLAP_ENV] != "1"
            or any(env.get(key, "0") != value for key, value in DSPARK_OVERLAP_FLAGS.items())
        ):
            errors.append("PPU DSpARK scheduler overlap requires the TP1 dense MegaMoE decode Graph with joint KV publication")
        if megamoe_dspark and not overlap:
            if self.dspark_verify_mode != "dense" or (env is not None and any(
                env_bool(env, flag) for flag in MEGAMOE_DSPARK_ASYNC_FLAGS
            )):
                errors.append("PPU MegaMoE DSpARK Graph requires synchronous dense verification")
        if self.eplb not in ("NONE", "STATS", "EPLB", "ALL"):
            errors.append("EPLB mode must be NONE, STATS, EPLB or ALL")
        if (self.eplb != "NONE" or self.redundant_experts != 0) and not self.shared_eplb:
            errors.append("EPLB/redundancy requires explicit isolated shared PPU EPLB opt-in")
        if (not 0 <= self.redundant_experts <= 384 or self.ep <= 0
                or (384 + self.redundant_experts) % self.ep):
            errors.append("target physical E384+R requires R in [0,384] and EP divisibility")
        if not self.normal_ep or self.all_gather_moe:
            errors.append(
                "normal DeepEP without all-gather MoE is required"
            )
        if self.strategy != PPU_STRATEGY:
            errors.append(f"release strategy must be {PPU_STRATEGY}")
        if errors:
            raise ValueError("V4.1 PPU configuration: " + "; ".join(errors))
        return self

    def summary(self):
        return dict(
            asdict(self),
            attention_tp=1,
            attention_cp=self.attention_cp,
            logical_experts=384,
            physical_experts=384 + self.redundant_experts,
            local_experts=(384 + self.redundant_experts) // self.ep,
            model_top_k=6,
            communication_slots=8,
        )

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        from rtp_llm.models_py.modules.dsv41.ppu.moe_precision import (
            moe_backend,
            moe_precision,
        )

        shared_eplb = env_bool(env, "RTP_V41_PPU_EPLB")
        shared_grouped_graph = shared_grouped_graph_enabled(env)

        return cls(
            role=env.get("ROLE_TYPE", "").upper(),
            world_size=int(env.get("WORLD_SIZE", "1")),
            physical_tp=int(env.get("TP_SIZE", "1")),
            attention_dp=int(env.get("DP_SIZE", "1")),
            ep=int(env.get("EP_SIZE", "0")),
            enp=int(env.get("RTP_V41_ENP_SIZE", "8")),
            cp_method=env.get("CP_ROTATE_METHOD", "DISABLED").upper(),
            source_cp=int(env.get("PREFILL_CP_SIZE", "0")),
            max_seq_len=int(env.get("MAX_SEQ_LEN", "32768")),
            kv_sharded=env_bool(env, "PREFILL_CP_KV_CACHE_SHARDED"),
            cuda_graph=env_bool(env, "ENABLE_CUDA_GRAPH"),
            shared_grouped_graph=shared_grouped_graph,
            speculative=(env.get("SP_TYPE") or "NONE").upper(),
            eplb=env.get("EPLB_MODE", "NONE").upper(),
            shared_eplb=shared_eplb,
            low_latency=env_bool(env, "USE_DEEPEP_LOW_LATENCY"),
            ced=env_bool(env, "DSV41_CED"),
            bounded_replay=env_bool(env, "DSV41_SWA_BOUNDED_REPLAY"),
            encoder_replay=env_bool(env, "DSV41_ENCODER_SWA_REPLAY"),
            redundant_experts=int(env.get("REDUNDANT_EXPERT", "0")),
            normal_ep=env_bool(env, "USE_DEEPEP_MOE", default=True),
            all_gather_moe=env_bool(env, "USE_ALL_GATHER"),
            strategy=env.get("RTP_V41_PPU_STRATEGY", PPU_STRATEGY),
            moe_backend=moe_backend(env),
            moe_precision=moe_precision(env),
            dspark_verify_mode=env.get("SP_DSPARK_VERIFY_MODE", "dense"),
        ).validate(env=env)

    @classmethod
    def from_server(cls, config, env=None):
        from rtp_llm.models_py.modules.dsv41.ppu.moe_precision import (
            moe_backend,
            moe_precision,
        )

        p = config.parallelism_config
        cp = p.prefill_cp_config
        env = os.environ if env is None else env
        shared_eplb = env_bool(env, "RTP_V41_PPU_EPLB")
        shared_grouped_graph = shared_grouped_graph_enabled(env)
        speculative = enum_name(config.sp_config.type)
        cuda_graph = config.py_hw_kernel_config.enable_cuda_graph
        if (shared_grouped_graph or (cuda_graph and speculative == "DSPARK")) and getattr(
            config.py_hw_kernel_config, "generation_prefill_capture_token_buckets", None
        ):
            raise ValueError("shared PPU DSpARK/grouped Graph keeps generation Prefill eager")
        if config.model_args.max_seq_len is None:
            raise ValueError("V4.1 PPU requires explicit positive --max_seq_len")
        if p.local_world_size != 8:
            raise ValueError("V4.1 PPU requires local_world_size=8 for each role")
        return cls(
            role=enum_name(config.role_config.role_type),
            world_size=p.world_size,
            physical_tp=p.tp_size,
            attention_dp=p.dp_size,
            ep=p.ep_size,
            enp=int(env.get("RTP_V41_ENP_SIZE", "8")),
            cp_method=enum_name(cp.method),
            source_cp=cp.prefill_cp_size,
            max_seq_len=int(config.model_args.max_seq_len),
            kv_sharded=cp.kv_cache_sharded,
            cuda_graph=cuda_graph,
            shared_grouped_graph=shared_grouped_graph,
            speculative=speculative,
            eplb=enum_name(config.eplb_config.eplb_mode),
            shared_eplb=shared_eplb,
            low_latency=config.moe_config.use_deepep_low_latency,
            ced=env_bool(env, "DSV41_CED"),
            bounded_replay=env_bool(env, "DSV41_SWA_BOUNDED_REPLAY"),
            encoder_replay=env_bool(env, "DSV41_ENCODER_SWA_REPLAY"),
            redundant_experts=config.eplb_config.redundant_expert,
            normal_ep=config.moe_config.use_deepep_moe,
            all_gather_moe=config.moe_config.use_all_gather,
            strategy=env.get("RTP_V41_PPU_STRATEGY", PPU_STRATEGY),
            moe_backend=moe_backend(env),
            moe_precision=moe_precision(env),
            dspark_verify_mode=getattr(config.sp_config, "sp_dspark_verify_mode", "dense"),
        ).validate(env=env)


def shared_grouped_graph_enabled(env=None):
    env = os.environ if env is None else env
    return env_bool(env, "RTP_V41_PPU_SHARED_GROUPED_GRAPH")


def validate_v41_server_config(config):
    model_type = config.model_args.model_type
    if (
        model_type == "deepseek_v41_ppu_shared_eplb_smoke"
        and os.environ.get("RTP_V41_N8_EPLB_FIXTURE") == "1"
    ):
        model_type = "deepseek_v41"
    if not model_type or not model_type.startswith("deepseek_v41"):
        return
    if v41_backend_for_config() != "ppu":
        return
    if model_type not in ("deepseek_v41", "deepseek_v41_dspark"):
        raise ValueError("V4.1 PPU supports the text target and its DSpark draft only")
    role = enum_name(config.role_config.role_type)
    # A dedicated ViT worker loads the visual encoder, without an LLM engine.
    if role == "VIT" or (
        role == "PDFUSION"
        and enum_name(config.vit_config.vit_separation) == "VIT_SEPARATION_ROLE"
    ):
        return
    parallelism = config.parallelism_config
    flags = zero_overhead_flags(
        os.environ, role=role, speculative=enum_name(config.sp_config.type),
        graph=config.py_hw_kernel_config.enable_cuda_graph,
        single_host=parallelism.world_size == parallelism.local_world_size,
        gamma=getattr(config.sp_config, "gen_num_per_cycle", 0),
        verify_mode=getattr(config.sp_config, "sp_dspark_verify_mode", "dense"),
        confidence=getattr(config.sp_config, "sp_dspark_confidence_mode", "off"),
    )
    runtime = V41RuntimeConfig.from_server(config, env={**os.environ, **flags})
    os.environ.update(flags)
    logging.info("V4.1 actual topology and strategies: %s", runtime.summary())
    from rtp_llm.models_py.modules.dsv41.backend import get_v41_backend

    get_v41_backend("ppu").check_runtime(runtime)
