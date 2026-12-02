"""Compare V4.1 checkpoint bytes against the endpoint's native page layout."""

from types import SimpleNamespace

import torch

from rtp_llm.models_py.modules.dsv4.fp8.sparse_save import SparseSaveTargets
from rtp_llm.models_py.modules.dsv41.fp8.attention_v41 import AttentionV41FP8
from rtp_llm.models_py.modules.dsv41.fp8.prefill_checkpoints import (
    copy_global_checkpoint,
    write_swa_checkpoint,
)


def targets():
    return SparseSaveTargets(
        torch.tensor([[1300, 1301]], dtype=torch.int64),
        torch.tensor([[5, 7]], dtype=torch.int32),
    )


def test_rank_owned_swa_ring_includes_native_group_scales():
    positions = torch.arange(1140, 1330, device="cuda")
    requests = torch.zeros_like(positions)
    values = torch.randn(len(positions), 512, device="cuda", dtype=torch.bfloat16)
    groups = values.cpu().float().reshape(-1, 16, 32)
    exponent = (groups.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil()
    encoded = (
        (groups / exponent.exp2()[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    )
    packed = torch.cat(
        (encoded.view(torch.uint8).reshape(-1, 512), (exponent + 127).byte()), dim=1
    )
    entries = 128
    stride = entries * 528 + 512
    for ranks in (1, 4):
        span = 256 * ranks
        for rank in range(ranks):
            expected = torch.full((9, stride), 0x5A, dtype=torch.uint8)
            for end, dst in [(1300, 5), (1301, 7)]:
                first = max((end - 1) // span * span, end - entries)
                for pos in range(first, end):
                    offset = pos % entries * 528
                    expected[dst, offset : offset + 528] = packed[pos - 1140]
            width = stride // ranks
            raw = torch.full((9, width), 0x5A, dtype=torch.uint8, device="cuda")
            other = torch.full_like(raw, 0x37)
            # The bounded decoder and ordinary layer use the same logical
            # SWA codec with distinct cache regions and distinct page values.
            tag = "swa_kv" if rank % 2 else "decoder_swa_kv"
            pools = {
                tag: raw,
                ("swa_kv" if tag == "decoder_swa_kv" else "decoder_swa_kv"): other,
            }
            owner = AttentionV41FP8.__new__(AttentionV41FP8)
            torch.nn.Module.__init__(owner)
            owner.layer_id = 0
            owner._swa_cache_region = tag
            owner._pool_spec = {"swa_kv": (torch.uint8, 528)}
            owner._cp_ctx = SimpleNamespace(
                cp_size=ranks, cp_rank=rank, kv_cache_sharded=ranks > 1
            )
            owner._kv_cache = SimpleNamespace(
                get_layer_cache=lambda layer, region: SimpleNamespace(
                    kv_cache_base=pools[region]
                ),
                get_entries_per_block=lambda region: entries,
            )
            plan = targets()
            write_swa_checkpoint(
                owner, plan, values, positions, requests, entries, span
            )
            plan.finish_layer(0, "swa_kv")
            assert torch.all(other == 0x37)
            torch.testing.assert_close(
                raw.cpu(),
                expected[:, rank * width : (rank + 1) * width],
                rtol=0,
                atol=0,
            )


def test_compressed_pages_copy_closed_native_rows_at_cp4_boundaries():
    for ratio, width in [(1, 288), (2, 288), (1, 68), (2, 68)]:
        for ranks in (1, 4):
            for rank in range(ranks):
                raw = torch.randint(
                    256, (20, 128 // ratio, width), dtype=torch.uint8, device="cuda"
                )
                expected = raw.cpu()
                source = expected.clone()
                table = (torch.arange(12, device="cuda").reshape(1, -1) % 4 + 1).int()
                plan = targets()
                for end, dst in [(1300, 5), (1301, 7)]:
                    stripe = (end - 1) // (256 * ranks)
                    start = (stripe * ranks + rank) * 256
                    for pos in range(start, min(end, start + 256)):
                        if (pos + 1) % ratio:
                            continue
                        k, within = divmod(pos - start, 128)
                        src = int(table[0, 2 * stripe + k])
                        index = within // ratio
                        if width == 288:
                            expected[dst * 2 + k, index] = source[src, index]
                        else:
                            payload = slice(index * 64, (index + 1) * 64)
                            scale_offset = raw.shape[1] * 64 + index * 4
                            scale = slice(scale_offset, scale_offset + 4)
                            for field in (payload, scale):
                                expected[dst * 2 + k].view(-1)[field] = source[
                                    src
                                ].view(-1)[field]
                copy_global_checkpoint(plan, raw, table, 256, 128, ratio, ranks, rank)
                plan.finish_layer(0, "indexer_kv" if width == 68 else "csa_kv")
                torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)


def test_ratio_two_state_preserves_odd_endpoint_predecessor_across_ranks():
    positions = torch.arange(1200, 1330, device="cuda")
    requests = torch.zeros_like(positions)
    values = torch.randn(len(positions), 512, device="cuda")
    scores = torch.randn_like(values)
    packed = torch.cat((values, scores), dim=-1).cpu()
    for rank in range(4):
        entries = 2
        pool = torch.full((9 * entries, 1024), -8.0, device="cuda")
        expected = pool.cpu()
        for end, dst in [(1300, 5), (1301, 7)]:
            for pos in range(end - entries * 4, end):
                if pos % (4 * entries) // entries == rank:
                    expected[dst * entries + pos % entries] = packed[pos - 1200]
        owner = AttentionV41FP8.__new__(AttentionV41FP8)
        torch.nn.Module.__init__(owner)
        owner._source_pool = lambda tag: pool
        owner._source_entries = lambda tag, pool: entries
        owner._cp_ctx = SimpleNamespace(kv_cache_sharded=True, cp_size=4, cp_rank=rank)
        owner._kv_cache = SimpleNamespace(get_seq_size_per_block=lambda tag: 1024)
        plan = targets()
        owner._write_checkpoint_states(plan, values, scores, positions, requests)
        plan.finish_layer(3, "csa_state")
        torch.testing.assert_close(pool.cpu(), expected, rtol=0, atol=0)
