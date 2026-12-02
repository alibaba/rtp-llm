"""Independent SM103 check of arbitrary-FP32 and pow2 MLA cache scales."""

import argparse
import importlib.metadata
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from flash_mla import flash_mla_sparse_fwd, flash_mla_with_kvcache, get_mla_metadata

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
    SparseMlaFp8Op,
    SparseMlaImpl,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_mla import (
    plan_loop_swa,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_mla_cp import (
    upconvert_contiguous_mla_rows,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
    MlaKVCacheWriteOp,
)
from rtp_llm.ops import KvCacheDataType
from rtp_llm.ops.compute_ops import LayerKVCache

PAGE_SIZE = 64
WINDOW = 128
G_TOPK = 2048
LATENT = 512
ROPE = 64
HEADS = 64
ROW_BYTES = 656
QK_NOPE_HEAD = 192
SOFTMAX_SCALE = 1 / math.sqrt(QK_NOPE_HEAD + ROPE)
DEVICE = torch.device("cuda:0")


def load_provider(path):
    spec = importlib.util.spec_from_file_location("provider_mla_quant", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.quantize_k_cache_separate


def read_rows(packed, *, floor_scales=False):
    rows = packed.reshape(-1, ROW_BYTES)
    fp8 = rows[:, :LATENT].contiguous().view(torch.float8_e4m3fn).float()
    scales = rows[:, LATENT : LATENT + 16].contiguous().view(torch.float32)
    if floor_scales:
        scales = torch.exp2(torch.floor(torch.log2(scales)))
    latent = (fp8.reshape(-1, 4, 128) * scales.unsqueeze(-1)).flatten(1)
    rope = rows[:, LATENT + 16 :].contiguous().view(torch.bfloat16)
    return torch.cat((latent.bfloat16(), rope), dim=-1)


def quantization_reference(latent, *, pow2):
    tiles = latent.float().reshape(-1, 4, 128)
    scales = tiles.abs().amax(-1) / 448
    if pow2:
        scales = scales.clamp_min(torch.finfo(torch.float32).tiny)
        scales = torch.exp2(torch.ceil(torch.log2(scales)))
    codes = (tiles / scales.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return scales, codes


def slots_for(positions, blocks):
    return blocks[positions // PAGE_SIZE] * PAGE_SIZE + positions % PAGE_SIZE


def make_cache(writer, provider_quantize, compressed, rope, blocks):
    slots = slots_for(torch.arange(compressed.shape[0], device=DEVICE), blocks)
    shape = (int(blocks.max()) + 1, PAGE_SIZE, ROW_BYTES)
    cache = LayerKVCache()
    cache.kv_cache_base = torch.zeros(shape, dtype=torch.uint8, device=DEVICE)
    writer.forward(compressed, rope, cache, SimpleNamespace(slot_mapping=slots))
    nope, rotary = provider_quantize(compressed, rope, scale_ue8m0=False)
    provider = torch.zeros_like(cache.kv_cache_base)
    provider.view(-1, ROW_BYTES).index_copy_(
        0, slots.long(), torch.cat((nope.view(-1, 528), rotary.view(-1, 128)), dim=-1)
    )

    for packed, pow2 in ((provider, False), (cache.kv_cache_base, True)):
        rows = packed.view(-1, ROW_BYTES)[slots.long()]
        scales, codes = quantization_reference(compressed, pow2=pow2)
        torch.testing.assert_close(
            rows[:, 512:528].contiguous().view(torch.float32), scales, atol=0, rtol=2e-7
        )
        torch.testing.assert_close(
            rows[:, :512], codes.flatten(1).view(torch.uint8), atol=0, rtol=0
        )
        torch.testing.assert_close(
            rows[:, 528:].contiguous().view(torch.bfloat16), rope, atol=0, rtol=0
        )
    return provider, cache.kv_cache_base


def random_bank(rows, generator, scale):
    values = torch.randn(rows, 4, 128, device=DEVICE, generator=generator)
    amplitudes = torch.tensor([0.03, 0.31, 1.7, 0.83], device=DEVICE)
    latent = (values * amplitudes[None, :, None] * scale).flatten(1).bfloat16()
    # A non-power-of-two counterexample and a tile with an exact pow2 scale.
    latent[0, :128] = 0
    latent[0, :4] = torch.tensor([4.0, 2.90625, 2.0, -4.0], device=DEVICE)
    latent[0, 128:256] = 0
    latent[0, 128:132] = torch.tensor([3.5, 2.0, 0.25, -3.5], device=DEVICE)
    rope = torch.randn(
        rows, ROPE, dtype=torch.bfloat16, device=DEVICE, generator=generator
    )
    return latent.contiguous(), rope.contiguous()


def dense_attention(query, cache, indices):
    selected = cache.index_select(0, indices.flatten().clamp_min(0))
    selected = selected.view(*indices.shape, LATENT + ROPE).float()
    scores = torch.einsum("qhd,qkd->qhk", query.float(), selected) * SOFTMAX_SCALE
    scores = scores.masked_fill(indices[:, None] == -1, float("-inf"))
    weights = scores.softmax(dim=-1).nan_to_num()
    return torch.einsum("qhk,qkv->qhv", weights, selected[..., :LATENT]).bfloat16()


def error_metrics(actual, expected):
    delta = actual.float() - expected.float()
    tiny = torch.finfo(torch.float32).tiny
    denom = expected.float().norm().clamp_min(tiny)
    row_denoms = expected.float().flatten(1).norm(dim=1).clamp_min(tiny)
    return (
        float(delta.abs().max()),
        float(delta.abs().flatten().quantile(0.99)),
        float(delta.norm() / denom),
        float((delta.flatten(1).norm(dim=1) / row_denoms).max()),
    )


def compare(label, actual, expected, *, check=True):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), label
    max_abs, p99_abs, rel_l2, max_query_rel_l2 = error_metrics(actual, expected)
    print(
        f"{label}: max_abs={max_abs:.8g} p99_abs={p99_abs:.8g} "
        f"rel_l2={rel_l2:.8g} max_query_rel_l2={max_query_rel_l2:.8g}",
        flush=True,
    )
    if check:
        torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.015)
        assert rel_l2 < 0.01 and max_query_rel_l2 < 0.01, (
            f"{label}: relative L2 exceeds 1% "
            f"(total={rel_l2:.8g}, worst query={max_query_rel_l2:.8g})"
        )
    return rel_l2


def paged_single(query, cache, indices):
    result, _ = flash_mla_with_kvcache(
        q=query.unsqueeze(0),
        k_cache=cache.unsqueeze(-2),
        block_table=None,
        cache_seqlens=None,
        head_dim_v=LATENT,
        tile_scheduler_metadata=get_mla_metadata()[0],
        softmax_scale=SOFTMAX_SCALE,
        is_fp8_kvcache=True,
        indices=indices.unsqueeze(0),
    )
    return result.squeeze(0)


def new_dual_engine():
    engine = object.__new__(SparseMlaImpl)
    engine.fmha_impl = SparseMlaFp8Op(
        HEADS, LATENT, ROPE, QK_NOPE_HEAD, PAGE_SIZE, 1.0, G_TOPK
    )
    assert math.isclose(engine.fmha_impl.scale, SOFTMAX_SCALE)
    engine.kv_lora_rank = LATENT
    engine._loop_bank_sched_meta = {}
    return engine


def verify_provider_case(label, query, provider_caches, pow2_caches, indices, engine):
    g_indices, *local = indices
    if local:
        s_indices = local[0]
        s_base = pow2_caches[0].numel() // ROW_BYTES
        local_joint = torch.where(s_indices >= 0, s_indices + s_base, s_indices)
        joint_indices = torch.cat((g_indices, local_joint), -1)
    else:
        joint_indices = g_indices

    def sparse_for(buffers, *, floor_scales=False):
        rows = torch.cat([read_rows(buf, floor_scales=floor_scales) for buf in buffers])
        result, _, _ = flash_mla_sparse_fwd(
            query,
            rows.unsqueeze(1),
            joint_indices.unsqueeze(1),
            SOFTMAX_SCALE,
            d_v=LATENT,
        )
        return result, rows

    def paged_for(buffers):
        if local:
            return engine._attend_loop_banks(query, *buffers, g_indices, s_indices)
        return paged_single(query, buffers[0], g_indices)

    provider_out, provider_rows = sparse_for(provider_caches)
    pow2_out, pow2_rows = sparse_for(pow2_caches)
    paged = paged_for(pow2_caches)
    compare(
        label + "/provider_sparse_vs_dense",
        provider_out,
        dense_attention(query, provider_rows, joint_indices),
    )
    compare(
        label + "/pow2_sparse_vs_dense",
        pow2_out,
        dense_attention(query, pow2_rows, joint_indices),
    )
    compare(label + "/paged_vs_same_pow2", paged, pow2_out)
    format_rel_l2 = compare(
        label + "/format_pow2_vs_arbitrary", pow2_out, provider_out, check=False
    )
    assert format_rel_l2 > 1e-3, label

    # Arbitrary FP32 input is intentionally paired with the wrong reader here.
    # This negative control measures the packed reader's E8M0 conversion.
    wrong = paged_for(provider_caches)
    floored, _ = sparse_for(provider_caches, floor_scales=True)
    compare(label + "/wrong_reader_vs_floor_e8m0", wrong, floored)
    wrong_rel_l2 = compare(
        label + "/wrong_reader_vs_arbitrary", wrong, provider_out, check=False
    )
    assert wrong_rel_l2 > format_rel_l2, label

    for caches, expected in (
        (provider_caches, provider_rows),
        (pow2_caches, pow2_rows),
    ):
        upconverted = torch.empty_like(expected)
        upconvert_contiguous_mla_rows(torch.cat(caches), upconverted)
        torch.testing.assert_close(upconverted, expected, atol=0, rtol=0)
    if local:
        inactive = paged[joint_indices.eq(-1).all(-1)]
        torch.testing.assert_close(inactive, torch.zeros_like(inactive), atol=0, rtol=0)


def probe_zero_tile(provider_quantize, writer):
    zero = torch.zeros((1, LATENT), device=DEVICE, dtype=torch.bfloat16)
    rope = torch.zeros((1, ROPE), device=DEVICE, dtype=torch.bfloat16)
    nope, rotary = provider_quantize(zero, rope, scale_ue8m0=False)
    provider = torch.cat((nope.view(1, 528), rotary.view(1, 128)), -1)
    cache = LayerKVCache()
    cache.kv_cache_base = torch.zeros(
        (1, PAGE_SIZE, ROW_BYTES), device=DEVICE, dtype=torch.uint8
    )
    slots = torch.zeros(1, device=DEVICE, dtype=torch.int64)
    writer.forward(zero, rope, cache, SimpleNamespace(slot_mapping=slots))
    provider_unpacked = read_rows(provider)[0]
    print(
        "zero_tile/provider_scales",
        provider[:, 512:528].contiguous().view(torch.float32).tolist(),
        "raw_fp8",
        provider[:, :512].unique().tolist(),
        "dequant_finite",
        bool(torch.isfinite(provider_unpacked).all()),
        flush=True,
    )
    zero_row = torch.zeros(LATENT + ROPE, device=DEVICE, dtype=torch.bfloat16)
    torch.testing.assert_close(provider_unpacked, zero_row, atol=0, rtol=0)
    torch.testing.assert_close(
        read_rows(cache.kv_cache_base)[0], zero_row, atol=0, rtol=0
    )


def checked_decode_window(blocks, query_positions):
    count = query_positions.numel()
    plan = plan_loop_swa(
        blocks.unsqueeze(0),
        torch.zeros(count + 1, device=DEVICE, dtype=torch.int32),
        torch.tensor([0, count], device=DEVICE, dtype=torch.int32),
        (query_positions[-1] + 1).reshape(1),
        PAGE_SIZE,
        stage_prefill=False,
    )
    offsets = torch.arange(WINDOW, device=DEVICE, dtype=torch.int32)
    logical_positions = query_positions[:, None] - (WINDOW - 1) + offsets
    expected = slots_for(logical_positions.clamp_min(0), blocks)
    expected = expected.masked_fill(logical_positions < 0, -1)
    torch.testing.assert_close(plan.attention_indices[:count], expected)
    torch.testing.assert_close(
        plan.write_slots[:count], slots_for(query_positions, blocks).long()
    )
    assert plan.active_queries.tolist() == [True] * count + [False]
    assert plan.write_slots[count].item() == -1
    assert (plan.attention_indices[count] == -1).all()
    return plan.attention_indices


@torch.inference_mode()
def main(provider_path):
    assert torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability() == (10, 3)
    version = importlib.metadata.version("flash-mla")
    print(
        f"runtime: torch={torch.__version__} flash-mla={version} "
        f"device={torch.cuda.get_device_properties(0)}",
        flush=True,
    )
    print(
        f"geometry: qk_nope_head={QK_NOPE_HEAD} rope={ROPE} absorbed_latent={LATENT} "
        f"scale={SOFTMAX_SCALE} page_size={PAGE_SIZE} window={WINDOW} g_topk={G_TOPK}",
        flush=True,
    )
    assert version == "1.0.0+9241ae3", version
    torch.set_float32_matmul_precision("highest")
    provider_quantize = load_provider(provider_path)
    writer = MlaKVCacheWriteOp(KvCacheDataType.FP8, power_of_two_scales=True)
    generator = torch.Generator(device=DEVICE).manual_seed(20261202)
    verify_start = G_TOPK + PAGE_SIZE
    query_positions = torch.arange(
        verify_start, verify_start + 3, device=DEVICE, dtype=torch.int32
    )
    rows = verify_start + query_positions.numel()
    pages = torch.arange(
        1, math.ceil(rows / PAGE_SIZE) + 1, device=DEVICE, dtype=torch.int32
    )
    block_order_g = pages.roll(3)
    block_order_s = pages.flip(0)
    latent_g, rope_g = random_bank(rows, generator, 1)
    latent_s, rope_s = random_bank(rows, generator, 1.35)
    provider_g, pow2_g = make_cache(
        writer, provider_quantize, latent_g, rope_g, block_order_g
    )
    provider_s, pow2_s = make_cache(
        writer, provider_quantize, latent_s, rope_s, block_order_s
    )

    slot = int(block_order_g[0]) * PAGE_SIZE
    examples = tuple(
        read_rows(rows)[slot, :4].tolist() for rows in (provider_g, pow2_g)
    )
    floored = read_rows(provider_g, floor_scales=True)[slot, :4].tolist()
    print(
        "calibration nonpow2",
        {"provider": examples[0], "pow2": examples[1], "floor": floored},
        flush=True,
    )
    torch.testing.assert_close(
        read_rows(provider_g)[slot, 128:256],
        read_rows(pow2_g)[slot, 128:256],
        atol=0,
        rtol=0,
    )

    # Fill all formal TopK columns, with early holes in the first two query
    # rows. The final active query must see the whole 2048-key selection.
    early_ids = torch.arange(0, 64, 2, device=DEVICE, dtype=torch.int32)
    remaining = G_TOPK - early_ids.numel() - query_positions.numel()
    later_ids = torch.arange(64, 64 + remaining, device=DEVICE, dtype=torch.int32)
    global_ids = torch.cat((early_ids, query_positions, later_ids))
    g_slots = slots_for(global_ids, block_order_g)
    g_indices = torch.full((4, G_TOPK), -1, device=DEVICE, dtype=torch.int32)
    g_indices[:3] = g_slots.expand(3, -1).masked_fill(
        global_ids > query_positions[:, None], -1
    )
    assert (g_indices >= 0).sum(-1).tolist() == [G_TOPK - 2, G_TOPK - 1, G_TOPK, 0]
    assert (g_indices[:3, 128:] >= 0).any(-1).all()
    q = torch.randn(4, HEADS, LATENT + ROPE, device=DEVICE, generator=generator)
    q = (q * 0.4).bfloat16()
    s_indices = checked_decode_window(block_order_s, query_positions)

    engine = new_dual_engine()
    verify_provider_case(
        "G/decode_q1", q[2:3], (provider_g,), (pow2_g,), (g_indices[2:3],), engine
    )
    verify_provider_case(
        "G+S/cross_page_q1",
        q[2:3],
        (provider_g, provider_s),
        (pow2_g, pow2_s),
        (g_indices[2:3], s_indices[2:3]),
        engine,
    )
    verify_provider_case(
        "G+S/cross_page_verify_q4_with_padding",
        q,
        (provider_g, provider_s),
        (pow2_g, pow2_s),
        (g_indices, s_indices),
        engine,
    )

    short_positions = torch.arange(7, 10, device=DEVICE, dtype=torch.int32)
    short_s = checked_decode_window(block_order_s, short_positions).clone()
    short_s[0].fill_(-1)
    short_g = torch.full_like(g_indices, -1)
    short_g[0, :3] = slots_for(
        torch.tensor([0, 2, 7], device=DEVICE, dtype=torch.int32), block_order_g
    )
    short_g[2, :4] = slots_for(
        torch.tensor([0, 2, 5, 9], device=DEVICE, dtype=torch.int32), block_order_g
    )
    assert (short_g >= 0).sum(-1).tolist() == [3, 0, 4, 0]
    assert (short_s >= 0).sum(-1).tolist() == [0, 9, 10, 0]
    verify_provider_case(
        "G+S/independent_masks_short_window_q4",
        q,
        (provider_g, provider_s),
        (pow2_g, pow2_s),
        (short_g, short_s),
        engine,
    )
    probe_zero_tile(provider_quantize, writer)
    torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "provider_quantizer", type=Path, help="Path to SGLang dsa_quant_k_cache.py"
    )
    main(parser.parse_args().provider_quantizer)
