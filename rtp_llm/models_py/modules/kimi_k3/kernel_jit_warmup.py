"""Directed K3 JIT preparation after the model's cache resources are bound."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import torch

from rtp_llm.models_py.triton_kernels.linear_replay import linear_serial_replay
from rtp_llm.utils.warmup import model_warm_up_enabled


def _inactive_replay_inputs(
    group_id: int, device: torch.device, batch: int = 1, *, unaligned: bool = False
) -> SimpleNamespace:
    """Use inactive leases with both reachable metadata pointer alignments."""
    i32 = lambda value: torch.full((batch,), value, device=device, dtype=torch.int32)
    pitch = (batch + 3) // 4 * 4
    storage = torch.full(
        ((group_id + 1) * pitch + 1,), -1, device=device, dtype=torch.int32
    )
    blocks = storage.as_strided(
        (group_id + 1, batch), (pitch, 1), storage_offset=int(unaligned)
    )
    return SimpleNamespace(
        slot_ids=i32(-1),
        state_read_block_ids=blocks,
        active_block_ids=blocks,
        prev_accept_lengths=i32(0),
        history_valid_lengths=i32(0),
        history_log_banks=i32(0),
        init_kinds=i32(0),
    )


@torch.inference_mode()
def _warmup_replay(model) -> None:
    """Compile every reachable verify width against the actual replay pool.

    Inactive rows write only scratch output. Production state and logs are
    never changed by this compile preparation.
    """
    if model.kv_cache is None:
        return
    # The MTP draft updates its own recurrence; target verification owns replay.
    if type(model).__name__ != "KimiK3Model":
        return
    max_steps = max(int(model.config.gen_num_per_cycle) + 1, 1)
    prepared = set()
    for layer in model.layers:
        attention = layer.attention
        if attention.__class__.__name__ != "KimiK3KDA":
            continue
        for cache in model.kv_cache.get_layer_cache_groups(layer.index):
            replay_cache = cache.linear_replay
            if replay_cache is None:
                continue
            decoder = attention.decode
            kv = cache.kv_cache_base.reshape(cache.kv_cache_base.shape[0], -1)
            state = decoder._get_ssm_states(kv)
            conv = decoder._get_conv_states(kv)
            h, k = decoder.local_num_k_heads, decoder.head_k_dim
            hv, v = decoder.local_num_v_heads, decoder.head_v_dim
            device = state.device
            pool_key = (
                tuple(state.shape),
                tuple(state.stride()),
                str(state.dtype),
                tuple(conv.shape),
                tuple(conv.stride()),
                str(conv.dtype),
                tuple(replay_cache.k.shape),
                tuple(replay_cache.u.shape),
                tuple(replay_cache.g.shape),
                decoder.conv_weights.stride(),
                decoder.gate_lower_bound,
                str(device),
                attention.fa_width,
                str(attention.input.weight.dtype),
                tuple(attention.input.weight.shape),
                str(attention.f_b.weight.dtype),
                tuple(attention.f_b.weight.shape),
            )
            if pool_key in prepared:
                continue
            prepared.add(pool_key)
            if max_steps > replay_cache.k.shape[1]:
                raise ValueError(
                    "K3 verify width exceeds the bound replay log capacity"
                )
            start = time.perf_counter()
            # Metadata group rows can be aligned or unaligned to 16 bytes.
            # Prepare both classes so pool deduplication is independent of group id.
            cases = [(1, steps) for steps in range(1, max_steps + 1)] + [(2, 1)]
            for unaligned, (batch, steps) in (
                (unaligned, case) for unaligned in (False, True) for case in cases
            ):
                inputs = _inactive_replay_inputs(
                    cache.group_id, device, batch, unaligned=unaligned
                )
                tokens = batch * steps
                # Keep the fused projection's row strides, as in target verify.
                hidden = torch.zeros(
                    (tokens, model.config.hidden_size),
                    device=device,
                    dtype=model.embed_tokens.weight.dtype,
                )
                fused = attention.input(hidden)
                fused = fused[
                    ..., : 4 * attention.width + attention.fa_width + attention.heads
                ]
                qkv, _, fa, beta = fused.split(
                    (
                        3 * attention.width,
                        attention.width,
                        attention.fa_width,
                        attention.heads,
                    ),
                    dim=-1,
                )
                gate = attention._project_forget(fa)
                q, key, value = qkv.split((h * k, h * k, hv * v), dim=-1)
                linear_serial_replay(
                    q,
                    key,
                    value,
                    gate,
                    beta,
                    decoder.conv_weights,
                    decoder.alog,
                    decoder.dt_bias,
                    state,
                    conv,
                    replay_cache,
                    inputs,
                    group_id=cache.group_id,
                    vector_gate=True,
                    state_v_first=False,
                    lower_bound=decoder.gate_lower_bound,
                )
            torch.cuda.synchronize(device)
            logging.info(
                "K3 LINEAR replay JIT prepared: layer=%d group=%d steps=1..%d "
                "slots=%d blocks=%d capacity=%d state_stride=%d cost=%.3fs",
                layer.index,
                cache.group_id,
                max_steps,
                replay_cache.u.shape[0],
                state.shape[0],
                replay_cache.k.shape[1],
                state.stride(0),
                time.perf_counter() - start,
            )


def warmup_kimi_k3_kernel_jit(model, init_resource) -> None:
    # Materialize the packed Decode runner before ranks enter graph warmup.
    # Optional model warmup can be off while graph warmup still runs.
    try:
        is_decode_role = init_resource.is_decode_role
    except AttributeError:
        is_decode_role = False
    if is_decode_role:
        for layer in model.layers:
            attention = layer.attention
            if attention._decode_nvfp4_ag is not None:
                from rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale import (
                    prepare_row_scale_gemm,
                )

                prepare_row_scale_gemm(attention.input.weight.device)
                break
        for layer in model.layers:
            mlp = getattr(layer, "mlp", None)
            warmup_fn = getattr(mlp, "warmup_fused_router_down", None)
            if warmup_fn is not None:
                warmup_fn()
                break
    parallelism = getattr(model, "parallelism_config", None)
    role_type = getattr(parallelism, "role_type", None)
    from rtp_llm.ops import RoleType

    if is_decode_role or (role_type is not None and role_type != RoleType.PREFILL):
        fp8_device = None
        fp8_shapes = set()
        for module in model.modules():
            weight = getattr(module, "weight", None)
            if (
                isinstance(weight, torch.Tensor)
                and weight.ndim == 2
                and weight.is_cuda
                and weight.dtype == torch.float8_e4m3fn
                and getattr(module, "scale_ue8m0", False)
            ):
                fp8_device = weight.device
                fp8_shapes.add((int(weight.shape[0]), int(weight.shape[1])))
        if fp8_device is not None and fp8_shapes:
            from rtp_llm.models_py.utils.arch import is_sm10x

            if is_sm10x(fp8_device):
                from rtp_llm.models_py.kernels.cuda.fp8_gemm_sm103_splitk import (
                    warmup_fp8_splitk,
                )

                warmup_fp8_splitk(
                    fp8_device, weight_shapes=tuple(sorted(fp8_shapes))
                )
    if not model_warm_up_enabled() or not torch.cuda.is_available():
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("K3 kernel JIT warmup cannot run during CUDA Graph capture")
    from rtp_llm.models_py.modules.kimi_k3.bounded_projection_jit_warmup import (
        warmup_kimi_k3_projection_jit,
    )
    from rtp_llm.models_py.modules.kimi_k3.mla_jit_warmup import warmup_kimi_k3_mla_jit

    warmup_kimi_k3_projection_jit(model, init_resource)
    warmup_kimi_k3_mla_jit(model, init_resource)
    if model.dsa_workspace is not None:
        from rtp_llm.models_py.modules.kimi_k3.dsa_jit_warmup import (
            warmup_kimi_k31_dsa_jit,
        )

        warmup_kimi_k31_dsa_jit(model, init_resource)
    _warmup_replay(model)
