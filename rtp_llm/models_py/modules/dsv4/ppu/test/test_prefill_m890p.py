"""Full Prefill numerical acceptance on M890P, including native FP8 GEMMs."""

import unittest
from types import SimpleNamespace

import torch
from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_tp_moe import SharedPhases
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_shared_expert import PpuTPSharedExpert

import test_prefill_optimizations as common


class PrefillM890PTest(common.PrefillOperatorsTest):
    def setUp(self):
        if not is_ppu() or torch.cuda.get_device_capability() != (8, 9):
            raise RuntimeError("Native Prefill FP8 acceptance requires M890P (PPU 1.5)")

    @torch.inference_mode()
    def test_stable_hash_gate_negative_logits_and_batch_row(self):
        from rtp_llm.models_py.triton_kernels.moe.gate_fused import (
            fused_sqrtsoftplus_hash_gate,
        )

        reference_scores = torch.full((3, 256), -20.0)
        token_to_expert = torch.tensor([[127, 3, 91, 20, 255, 92], [0, 7, 9, 21, 111, 77]])
        token_ids = torch.tensor([0, 1, 1])
        reference_scores[1, token_to_expert[1]] = torch.tensor([-40, -20, -16, -7, 0, 50.0])
        expected_ids = token_to_expert[token_ids]
        weights = torch.nn.functional.softplus(reference_scores.gather(1, expected_ids)).sqrt()
        expected_weights = weights / (weights.sum(-1, keepdim=True) + 1e-12)

        scores = reference_scores.cuda()
        ids = token_ids.cuda()
        table = token_to_expert.cuda()
        mixed_weights, mixed_indices = fused_sqrtsoftplus_hash_gate(scores, ids, table, stable_softplus=True)
        torch.testing.assert_close(mixed_indices.cpu(), expected_ids)
        torch.testing.assert_close(mixed_weights.cpu(), expected_weights, rtol=1e-5, atol=1e-8)
        for row in range(scores.size(0)):
            solo_weights, solo_indices = fused_sqrtsoftplus_hash_gate(
                scores[row : row + 1], ids[row : row + 1], table, stable_softplus=True
            )
            self.assertTrue(torch.equal(solo_weights[0], mixed_weights[row]))
            self.assertTrue(torch.equal(solo_indices[0], mixed_indices[row]))

    @torch.inference_mode()
    def test_invariant_hc_across_256_rows(self):
        from rtp_llm.models_py.modules.dsv4.ppu.hc.ppu_hc_prenorm import tf32_hc_prenorm_gemm

        torch.manual_seed(890431)
        x = torch.randn((257, 16384), device="cuda", dtype=torch.bfloat16)
        x[-1].copy_(x[0])
        weight = torch.randn((24, 16384), device="cuda") / 128

        def project(rows):
            out = torch.empty((1, rows, 24), device=x.device)
            squares = torch.empty((1, rows), device=x.device)
            tf32_hc_prenorm_gemm(x[:rows], weight, out, squares, batch_invariant=True)
            return out, squares

        small = project(256)
        large = project(257)
        for first, second in zip(small, large):
            self.assertTrue(torch.equal(first[:, 0].view(torch.int32), second[:, -1].view(torch.int32)))

    @torch.inference_mode()
    def test_invariant_swa_across_chunk_and_page_layout(self):
        from rtp_llm.models_py.kernels.ppu.attention.batch_invariant import round_trip_swa_k, sparse_attention
        from rtp_llm.models_py.modules.dsv4.fp8._swa_dequant_triton import (
            dequantize_and_gather_k_cache_slots,
        )
        from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
            quantize_and_insert_k_cache,
        )

        torch.manual_seed(890432)
        total, split, window = 264, 145, 128
        scale = 512**-0.5
        raw = torch.randn((total, 512), device="cuda", dtype=torch.bfloat16)
        query = torch.randn((total, 2, 512), device="cuda", dtype=torch.bfloat16)
        sink = torch.randn(2, device="cuda")
        pos = torch.arange(total, device="cuda", dtype=torch.int32)
        lengths = (pos + 1).clamp_max(window)
        start = pos + 1 - lengths
        index = start[:, None] + torch.arange(window, device="cuda", dtype=torch.int32)
        flat = round_trip_swa_k(raw)
        nope = raw[:, :448].cpu().float().reshape(total, 7, 64)
        exponent = torch.ceil(torch.log2(nope.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448))
        step = torch.exp2(exponent)
        restored = (nope / step).clamp(-448, 448).to(torch.float8_e4m3fn).float() * step
        expected_nope = restored.bfloat16().reshape(total, 448)
        self.assertTrue(torch.equal(flat[:, :448].cpu().view(torch.int16), expected_nope.view(torch.int16)))
        reference = sparse_attention(query, flat, index, lengths, sink, scale)
        for row in (0, window - 1, split - 1, split, 255, 256, total - 1):
            keys = flat[index[row, : lengths[row].item()].long()].float().cpu()
            logits = query[row].float().cpu() @ keys.T * scale
            weights = torch.cat((logits, sink.cpu()[:, None]), dim=1).softmax(dim=1)
            expected = weights[:, :-1] @ keys
            torch.testing.assert_close(reference[row].float().cpu(), expected, rtol=4e-3, atol=3e-4)

        # Store the prefix tail in a wrapped SWA page and rebuild the view a
        # continuation chunk sees. Its logical candidate order stays the same.
        pool = torch.zeros((4, window, 584), device="cuda", dtype=torch.uint8)
        preceding = split - window + 1
        slots = (2 * window + pos[preceding:split] % window).long()
        quantize_and_insert_k_cache(raw[preceding:split], pool, slots)
        prefix = torch.empty((1, window - 1, 512), device="cuda", dtype=torch.bfloat16)
        dequantize_and_gather_k_cache_slots(prefix, pool, slots[None], None, 0)
        self.assertTrue(torch.equal(prefix[0].view(torch.int16), flat[preceding:split].view(torch.int16)))
        continued = torch.cat((prefix[0], flat[split:]))
        result = sparse_attention(
            query[split:], continued, index[split:] - preceding, lengths[split:], sink, scale,
        )
        self.assertTrue(torch.equal(result.view(torch.int16), reference[split:].view(torch.int16)))

        # Reorder the physical pages to cover Decode's packed FP8 reader.
        page_order = torch.tensor([3, 1, 2], device="cuda", dtype=torch.int32)
        mapping = page_order[pos.long() // window] * window + pos % window
        quantize_and_insert_k_cache(raw, pool, mapping.long())
        slots = mapping[index.clamp_max(total - 1).long()]
        result = sparse_attention(query, pool, slots, lengths, sink, scale)
        self.assertTrue(torch.equal(result.view(torch.int16), reference.view(torch.int16)))

    @torch.inference_mode()
    def test_invariant_csa_and_hca_packed_attention_against_fp32(self):
        from rtp_llm.models_py.kernels.ppu.attention.batch_invariant import round_trip_swa_k, sparse_attention
        from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
            quantize_and_insert_k_cache,
        )

        torch.manual_seed(890433)
        page, window = 256, 128
        scale = 512**-0.5
        query = torch.randn((3, 2, 512), device="cuda", dtype=torch.bfloat16)
        sink = torch.randn(2, device="cuda")
        swa = torch.randn((window, 512), device="cuda", dtype=torch.bfloat16)
        extra = torch.randn((2 * page, 512), device="cuda", dtype=torch.bfloat16)
        swa_index = torch.arange(window, dtype=torch.int32, device="cuda")[None].expand(3, -1)
        swa_lengths = torch.full((3,), window, dtype=torch.int32, device="cuda")
        swa_pool = torch.zeros((2, page, 584), device="cuda", dtype=torch.uint8)
        extra_pool = torch.zeros((4, page, 584), device="cuda", dtype=torch.uint8)
        extra_index = torch.arange(2 * page, dtype=torch.int32, device="cuda")
        extra_slots = torch.cat((extra_index[:page] + 3 * page, extra_index[page:] - page))
        quantize_and_insert_k_cache(swa, swa_pool, (swa_index[0] + page).long())
        quantize_and_insert_k_cache(extra, extra_pool, extra_slots.long())
        swa_fp32 = round_trip_swa_k(swa).float().cpu()
        extra_fp32 = round_trip_swa_k(extra).float().cpu()

        for lengths in ((0, 17, 512), (0, 4, 32)):
            extra_lengths = torch.tensor(lengths, dtype=torch.int32, device="cuda")
            slots = extra_slots[None].expand(3, -1)
            actual = sparse_attention(
                query, swa_pool, swa_index + page, swa_lengths, sink, scale,
                extra_kv=extra_pool, extra_indices=slots, extra_lengths=extra_lengths,
            )
            for row, length in enumerate(lengths):
                keys = torch.cat((swa_fp32, extra_fp32[:length]))
                logits = query[row].float().cpu() @ keys.T * scale
                weights = torch.cat((logits, sink.cpu()[:, None]), dim=1).softmax(dim=1)
                expected = weights[:, :-1] @ keys
                torch.testing.assert_close(actual[row].float().cpu(), expected, rtol=4e-3, atol=3e-4)
                solo = sparse_attention(
                    query[row : row + 1], swa_pool, swa_index[row : row + 1] + page,
                    swa_lengths[row : row + 1], sink, scale,
                    extra_kv=extra_pool, extra_indices=slots[row : row + 1, : max(1, length)],
                    extra_lengths=extra_lengths[row : row + 1],
                )
                self.assertTrue(torch.equal(solo[0].view(torch.int16), actual[row].view(torch.int16)))

    @torch.inference_mode()
    def test_shared_phases_match_serial_on_nondefault_stream(self):
        torch.manual_seed(890430)

        def weight(shape):
            return (torch.randn(shape, device="cuda") / 8).to(torch.float8_e4m3fn)

        shared = PpuTPSharedExpert(
            4096,
            2048,
            {
                "w13_w": weight((1024, 4096)),
                "w13_s": torch.ones((8, 32), device="cuda"),
                "w2_w": weight((4096, 512)),
                "w2_s": torch.ones((32, 4), device="cuda"),
            },
            tp_size=4,
            tp_rank=0,
            swiglu_limit=10.0,
            platform_provider=SimpleNamespace(_bool=lambda _, default: default),
        )
        producer, aux = torch.cuda.Stream(), torch.cuda.Stream()
        producer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(producer):
            for rows in (1024, 2049):
                for _ in range(3):
                    x = torch.randn((rows, 4096), device="cuda", dtype=torch.bfloat16)
                    expected = shared(x)
                    phases = SharedPhases(shared, x, aux)
                    phases.before_up()
                    # Independent work between joins exercises stream ordering.
                    routed = x.square()
                    phases.after_up()
                    routed.add_(1)
                    phases.before_down()
                    actual = phases.output + routed
                    torch.testing.assert_close(
                        actual, expected + routed, rtol=0, atol=0
                    )
        torch.cuda.current_stream().wait_stream(producer)


if __name__ == "__main__":
    unittest.main()
