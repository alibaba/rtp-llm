# -*- coding: utf-8 -*-
"""Shared AST-loading helpers for CPU engine unit tests."""

import ast
from collections.abc import Mapping
from dataclasses import dataclass, replace
import json
import logging
import math
import os
from pathlib import Path
import struct
import threading
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_ENGINE_MODELS = Path(__file__).resolve().parents[2] / "engine" / "models"


class _DefaultQwen4ExpStub:
    @classmethod
    def configure_engine_config(cls, engine_config: Any, model_config: Any) -> None:
        del engine_config, model_config

    @classmethod
    def _post_build_model_config(cls, model_config: Any) -> None:
        del model_config


def exec_nodes(source_path: Path, namespace: Dict[str, Any], skip_register_calls: bool = False) -> None:
    """Execute top-level AST nodes from ``source_path``, stripping imports (and optionally ``register_model``)."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    body = [
        n
        for n in tree.body
        if type(n) not in (ast.Import, ast.ImportFrom)
        and not (
            skip_register_calls
            and type(n) is ast.Expr
            and type(n.value) is ast.Call
            and type(n.value.func) is ast.Name
            and n.value.func.id == "register_model"
        )
    ]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source_path), "exec"), namespace)  # noqa: S102


def base_face_namespace(**overrides: Any) -> Dict[str, Any]:
    """Build standard namespace required to ``exec_nodes`` ``base.py`` and ``registry.py``."""
    from rtp_llm.tpu import protocol as p
    from rtp_llm.tpu.engine.models.draft_outputs import decode_target_outputs, draft_forward_via_commit
    from rtp_llm.tpu.engine.proxy.kv_sync import resolve_engine_role

    ns: Dict[str, Any] = {
        "__name__": "models_base_under_test",
        "decode_target_outputs": decode_target_outputs,
        "draft_forward_via_commit": draft_forward_via_commit,
        "Mapping": Mapping,
        "json": json,
        "logging": logging,
        "math": math,
        "os": os,
        "struct": struct,
        "threading": threading,
        "dataclass": dataclass,
        "replace": replace,
        "Any": Any,
        "Callable": Callable,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "Sequence": Sequence,
        "Tuple": Tuple,
        "W": SimpleNamespace(lm_head="lm_head"),
        "WorkerClient": object,
        "TpuProxyModel": object,
        "install_engine_pd_seam": lambda model, **kwargs: "seam",
        "resolve_engine_role": resolve_engine_role,
        "_spawn_enabled": lambda: False,
        "_ensure_worker": lambda *a, **k: None,
        "_wait_worker_ready": lambda *a, **k: None,
        "_resolved_worker_addr": lambda: None,
        "_cfg_str": lambda cfg, key, default=None: default,
        "_cfg_int": lambda cfg, key, default=0: default,
        "register_model": lambda *_a, **_k: None,
        "check_compact_mamba_echo": lambda *_a, **_k: None,
        "AUX_HIDDEN_STATES_KEY": p.AUX_HIDDEN_STATES_KEY,
        "DEVICE_HIDDEN_HANDLE_KEY": p.DEVICE_HIDDEN_HANDLE_KEY,
        "FETCH_TIMEOUT_MS_DEFAULT": p.FETCH_TIMEOUT_MS_DEFAULT,
        "INPUT_CACHE_BLOCK_TABLES": p.INPUT_CACHE_BLOCK_TABLES,
        "METHOD_MTP_COMMIT_AND_PROPOSE": p.METHOD_MTP_COMMIT_AND_PROPOSE,
        "METHOD_MTP_ROUND_FETCH": p.METHOD_MTP_ROUND_FETCH,
        "METHOD_MTP_ROUND_SUBMIT": p.METHOD_MTP_ROUND_SUBMIT,
        "MODE_DECODE": p.MODE_DECODE,
        "MODE_PREFILL": p.MODE_PREFILL,
        "MTP_INPUT_ACCEPTED_TOKENS": p.MTP_INPUT_ACCEPTED_TOKENS,
        "MTP_INPUT_DEFER_ROUND_IDS": p.MTP_INPUT_DEFER_ROUND_IDS,
        "MTP_INPUT_DRAFT_BLOCK_TABLES": p.MTP_INPUT_DRAFT_BLOCK_TABLES,
        "MTP_INPUT_DRAFT_KV_LENS": p.MTP_INPUT_DRAFT_KV_LENS,
        "MTP_INPUT_PAIRED_HIDDEN_LENS": p.MTP_INPUT_PAIRED_HIDDEN_LENS,
        "MTP_INPUT_PAIRED_HIDDENS": p.MTP_INPUT_PAIRED_HIDDENS,
        "MTP_INPUT_PAIRED_HIDDENS_HANDLE": p.MTP_INPUT_PAIRED_HIDDENS_HANDLE,
        "MTP_INPUT_PAIRED_HIDDEN_ROWS": p.MTP_INPUT_PAIRED_HIDDEN_ROWS,
        "MTP_INPUT_SEED_FROM_FUTURE_MAP": p.MTP_INPUT_SEED_FROM_FUTURE_MAP,
        "MTP_INPUT_SEED_HIDDENS": p.MTP_INPUT_SEED_HIDDENS,
        "MTP_INPUT_SEED_HIDDENS_HANDLE": p.MTP_INPUT_SEED_HIDDENS_HANDLE,
        "MTP_INPUT_SKIP_WIRE_HIDDENS": p.MTP_INPUT_SKIP_WIRE_HIDDENS,
        "TensorPayload": p.TensorPayload,
        "WorkerRequestError": p.WorkerRequestError,
        "make_mtp_round_fetch_params": p.make_mtp_round_fetch_params,
        "make_mtp_round_submit_params": p.make_mtp_round_submit_params,
        "validate_mtp_round_fetch_ack": p.validate_mtp_round_fetch_ack,
        "validate_mtp_round_submit_ack": p.validate_mtp_round_submit_ack,
    }
    ns.update(overrides)
    return ns


def load_registry_namespace(*, post_overrides: Optional[Dict[str, Any]] = None, **overrides: Any) -> Dict[str, Any]:
    """Load flat ``engine/models/base.py`` + ``registry.py`` via AST with stubbed host models and weights."""
    q4 = overrides["Qwen4Exp"] if "Qwen4Exp" in overrides else _DefaultQwen4ExpStub
    defaults: Dict[str, Any] = {
        "DeepSeekV2": object,
        "DeepSeekV41": object,
        "Glm5": object,
        "KimiLinear": object,
        "QwenV3": object,
        "Qwen35Dense": object,
        "Qwen35Moe": object,
        "Qwen35MoeMTP": overrides["Qwen35MoeMTP"] if "Qwen35MoeMTP" in overrides else type("Qwen35MoeMTP", (overrides["Qwen35Moe"] if "Qwen35Moe" in overrides else object,), {}),
        "Qwen4Exp": q4,
        "Qwen4ExpMTP": overrides["Qwen4ExpMTP"] if "Qwen4ExpMTP" in overrides else type("Qwen4ExpMTP", (q4,), {}),
        "TpuDsparkDraftDsv41Weight": object,
        "TpuDsparkDraftQwen3Weight": object,
        "TpuDsv32Weight": object,
        "TpuDsv41Weight": object,
        "TpuGlm53Weight": object,
        "TpuGlm5Weight": object,
        "TpuKimiWeight": object,
        "TpuQwen35Weight": object,
        "TpuQwen38Weight": object,
        "TpuQwen3Weight": object,
    }
    defaults.update(overrides)
    ns = base_face_namespace(**defaults)
    exec_nodes(_ENGINE_MODELS / "base.py", ns, skip_register_calls=True)
    if post_overrides:
        ns.update(post_overrides)
    exec_nodes(_ENGINE_MODELS / "registry.py", ns, skip_register_calls=True)
    if post_overrides:
        ns.update(post_overrides)
    return ns


def load_proxy_class(proxy_path: Optional[Path] = None, extra_ns: Optional[Dict[str, Any]] = None):
    """Load ``TpuProxyModel`` class via AST without importing torch-dependent native extensions."""
    from rtp_llm.tpu import protocol as p
    from rtp_llm.tpu.engine.proxy.async_forward import AsyncForwardConsumer, resolve_enabled

    from rtp_llm.tpu.engine.config.engine_config import resolve_sync_debug
    path = proxy_path or (Path(__file__).resolve().parents[2] / "engine" / "proxy" / "tpu_proxy_model.py")
    definition = next(
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if type(n) is ast.ClassDef and n.name == "TpuProxyModel"
    )
    ns: Dict[str, Any] = {
        "logging": logging,
        "os": os,
        "threading": threading,
        "Any": Any,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "Tuple": Tuple,
        "torch": SimpleNamespace(),
        "GptModelBase": object,
        "PyModelInitResources": object,
        "PyModelInputs": object,
        "PyModelOutputs": object,
        "get_attention_inputs_value": lambda inputs: None,
        "proxy_forward_store_hook": lambda *args, **kwargs: False,
        "NativePdBridge": SimpleNamespace,
        "AsyncForwardConsumer": AsyncForwardConsumer,
        "resolve_enabled": resolve_enabled,
        "resolve_sync_debug": resolve_sync_debug,
        "SYNC_DEBUG_LOG_PREFIX": p.SYNC_DEBUG_LOG_PREFIX,
        "TensorPayload": SimpleNamespace,
        "AUX_HIDDEN_STATES_KEY": p.AUX_HIDDEN_STATES_KEY,
        "DEVICE_HIDDEN_HANDLE_KEY": p.DEVICE_HIDDEN_HANDLE_KEY,
        "INPUT_BLOCK_TABLES": p.INPUT_BLOCK_TABLES,
        "INPUT_CACHE_DEVICE_HIDDEN": p.INPUT_CACHE_DEVICE_HIDDEN,
        "INPUT_COMPUTE_LM_HEAD": p.INPUT_COMPUTE_LM_HEAD,
        "INPUT_CU_SEQLENS": p.INPUT_CU_SEQLENS,
        "INPUT_IS_TARGET_VERIFY": p.INPUT_IS_TARGET_VERIFY,
        "INPUT_LAST_TOKEN_ONLY": p.INPUT_LAST_TOKEN_ONLY,
        "INPUT_MODE": p.INPUT_MODE,
        "INPUT_POSITIONS": p.INPUT_POSITIONS,
        "INPUT_Q_LENS": p.INPUT_Q_LENS,
        "INPUT_RETURN_SAMPLED_TOKENS": p.INPUT_RETURN_SAMPLED_TOKENS,
        "INPUT_SEQ_LENS": p.INPUT_SEQ_LENS,
        "INPUT_SKIP_WIRE_HIDDEN": p.INPUT_SKIP_WIRE_HIDDEN,
        "INPUT_TOKEN_IDS": p.INPUT_TOKEN_IDS,
        "MTP_INPUT_SEED_HIDDENS": p.MTP_INPUT_SEED_HIDDENS,
        "METHOD_KV_FREE": p.METHOD_KV_FREE,
        "METHOD_RELEASE_REQUEST": p.METHOD_RELEASE_REQUEST,
        "MODE_DECODE": p.MODE_DECODE,
        "MODE_PREFILL": p.MODE_PREFILL,
        "OUTPUT_LOGITS": p.OUTPUT_LOGITS,
        "OUTPUT_SAMPLED_PROBS": p.OUTPUT_SAMPLED_PROBS,
        "OUTPUT_SAMPLED_TOKENS": p.OUTPUT_SAMPLED_TOKENS,
        "WIRE_HIDDEN_SKIPPED_KEY": p.WIRE_HIDDEN_SKIPPED_KEY,
        "WorkerClient": p.WorkerClient,
        "WorkerRemoteError": p.WorkerRemoteError,
        "WorkerRequestError": p.WorkerRequestError,
    }
    if extra_ns:
        ns.update(extra_ns)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), ns)  # noqa: S102
    return ns["TpuProxyModel"]


def load_torch_proxy_class(**extra: Any):
    """Load ``TpuProxyModel`` with standard torch/proxy/PD fakes pre-wired."""
    import torch
    from _fakes import FakeGptBase, FakeOutputs
    from rtp_llm.tpu.engine.proxy.kv_sync import NativePdBridge
    from rtp_llm.tpu.protocol import TensorPayload

    ns = {
        "torch": torch,
        "Mapping": Mapping,
        "TensorPayload": TensorPayload,
        "GptModelBase": FakeGptBase,
        "PyModelOutputs": FakeOutputs,
        "get_attention_inputs_value": lambda x: x.attention_inputs,
        "proxy_forward_store_hook": lambda *a, **k: False,
        "NativePdBridge": NativePdBridge,
        **extra,
    }
    return load_proxy_class(extra_ns=ns)
