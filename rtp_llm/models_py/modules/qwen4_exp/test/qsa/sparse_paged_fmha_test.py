import unittest
from unittest.mock import patch

import torch

from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import sparse_paged_gqa_attn

_DEVICE = "cuda"


class SparsePagedIndexValidationTest(unittest.TestCase):
    def test_decode_plan_reads_one_verdict_and_fmha_reuses_exact_operands(self):
        from types import SimpleNamespace

        from rtp_llm.models_py.modules.qwen4_exp.qsa.fmha_inputs import (
            _prepare_paged_inputs,
        )

        table = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
        cache = torch.randn((3, 2, 1, 4, 8), device="cuda", dtype=torch.bfloat16)
        inputs = SimpleNamespace(
            sequence_lengths=torch.tensor([4], device="cpu", dtype=torch.int32),
            is_cuda_graph=False,
            is_s_padded=False,
            kv_cache_kernel_block_id_device=table,
        )
        owner = SimpleNamespace(
            is_target_verify=False,
            is_prefill=False,
            attn_inputs=inputs,
            q_width=8,
            kv_width=8,
            kv_head_num=1,
            head_dim=8,
            attn_configs=SimpleNamespace(kernel_tokens_per_block=4),
            _qsa_target_visible_lengths=None,
            _qsa_target_visible_lengths_masked=False,
            _qsa_decode_visible_lengths=None,
        )
        qkv = torch.zeros((1, 24), device="cuda", dtype=torch.bfloat16)
        selected = torch.tensor([[0, 4, -1]], device="cuda", dtype=torch.int32)
        original_item = torch.Tensor.item
        reads = []

        def count_gpu_item(tensor, *args, **kwargs):
            if tensor.is_cuda:
                reads.append(1)
            return original_item(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "item", count_gpu_item):
            plan = _prepare_paged_inputs(
                owner, qkv, SimpleNamespace(kv_cache_base=cache), selected
            )
        self.assertEqual(len(reads), 1)
        q = torch.zeros((1, 1, 1, 8), device="cuda", dtype=torch.bfloat16)
        expected = sparse_paged_gqa_attn(
            q, cache, table, plan.kv_lens, plan.selected_indices, page_size=4
        )
        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha._validate_sparse_paged_indices",
            side_effect=AssertionError("decode repeated validation"),
        ):
            actual = sparse_paged_gqa_attn(
                q,
                cache,
                table,
                plan.kv_lens,
                plan.selected_indices,
                page_size=4,
                _validated_plan=plan,
            )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "does not own"):
            sparse_paged_gqa_attn(
                q,
                cache,
                table,
                plan.kv_lens,
                plan.selected_indices.clone(),
                page_size=4,
                _validated_plan=plan,
            )
        table[0, 1] = 0
        with self.assertRaisesRegex(RuntimeError, "unallocated"):
            _prepare_paged_inputs(
                owner, qkv, SimpleNamespace(kv_cache_base=cache), selected
            )


class SparsePagedVerifyGraphTest(unittest.TestCase):
    def test_target_selector_and_original_split_order_on_replay(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            self.skipTest("requires SM120")
        from types import SimpleNamespace

        from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_selection import (
            select_qsa_paged_tokens,
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa.sparse_gqa_impl import (
            SparseGqaFmhaImpl,
        )

        torch.manual_seed(1724)
        steps, heads, dim, columns = 4, 12, 256, 2048
        for batch, dtype in ((8, torch.bfloat16), (16, torch.float8_e4m3fn)):
            lengths = torch.zeros(batch, steps, device="cuda", dtype=torch.int32)
            scores = torch.zeros(batch * steps, columns, device="cuda")
            cols = torch.arange(columns, device="cuda")
            table = torch.randint(1, 33, (batch, 34), device="cuda", dtype=torch.int32)
            cache = torch.randn(
                33, 2, 1, 128, dim, device="cuda", dtype=torch.bfloat16
            ).to(dtype)
            scale_args = {}
            if dtype == torch.float8_e4m3fn:
                scale_args["kv_scale"] = torch.rand(33, 2, 1, 128, device="cuda") + 0.2
            q = torch.randn(
                batch * steps, heads * dim, device="cuda", dtype=torch.bfloat16
            )
            gate = torch.randn_like(q)
            owner = SimpleNamespace(
                q_width=heads * dim,
                head_num=heads,
                kv_head_num=1,
                head_dim=dim,
                is_target_verify=True,
                attn_inputs=SimpleNamespace(is_cuda_graph=False),
                _paged_kv_scale_args=lambda _: scale_args,
            )
            plan = SimpleNamespace(
                batch=batch,
                query_len=steps,
                tokens=batch * steps,
                page_size=128,
                kv_lens=lengths,
                block_table=table,
                validated_cache_blocks=None,
            )

            def forward():
                masked = scores.masked_fill(
                    cols >= lengths.reshape(-1, 1) // 4, float("-inf")
                )
                selected = select_qsa_paged_tokens(
                    masked,
                    lengths.reshape(-1),
                    compress_ratio=4,
                    token_budget=2048,
                    validate_lengths=False,
                    scores_are_masked=True,
                ).view(batch, steps, 2051)
                plan.selected_indices = selected
                outputs = [
                    SparseGqaFmhaImpl._forward_paged(
                        owner,
                        q,
                        SimpleNamespace(kv_cache_base=cache),
                        plan,
                        gate,
                        packed_qsa_tail=packed,
                    )
                    for packed in (False, True)
                ]
                return selected, outputs

            forward()
            graph = torch.cuda.CUDAGraph()
            owner.attn_inputs.is_cuda_graph = True
            with patch(
                "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha.sparse_paged_gqa_attn",
                wraps=sparse_paged_gqa_attn,
            ) as fmha:
                with torch.cuda.graph(graph):
                    selected, (generic, exact) = forward()
                self.assertTrue(
                    fmha.call_args_list[1].kwargs["skip_empty_verify_tiles"]
                )
                self.assertNotIn("packed_qsa_tail", fmha.call_args_list[1].kwargs)

            for shift in range(5):
                base_lengths = torch.tensor(
                    ([0, 1, 126, 255, 509, 1919, 2047, 4093] * (batch // 8)),
                    device="cuda",
                    dtype=torch.int32,
                ).roll(shift)
                lengths.copy_(
                    base_lengths[:, None] + torch.arange(steps, device="cuda") + shift
                )
                lengths[-1].zero_()
                scores.random_(-8, 9)  # many ties
                scores[:, 0::17] = float("inf")
                scores[:, 1::17] = float("-nan")
                scores[:, 2::17] = float("nan")
                scores[:, 3::17] = float("-inf")
                graph.replay()
                scored_limit = (lengths // 4 * 4).clamp_max(2048)
                outside_prefix = (
                    torch.arange(2048, device="cuda") >= scored_limit[..., None]
                )
                self.assertTrue(
                    (selected[..., :2048][outside_prefix] == -1).all().item()
                )
                self.assertTrue(
                    torch.equal(generic.view(torch.int16), exact.view(torch.int16))
                )
            graph.reset()


if __name__ == "__main__":
    unittest.main()
