import itertools
from unittest import SkipTest, TestCase, main

import torch
from torch import dtype as _dtype

from rtp_llm.models_py.modules import FusedQKRMSNorm, QKRMSNorm


class FusedQKRMSNormTest(TestCase):
    DTYPES = [torch.half, torch.bfloat16]
    NUM_TOKENS = [7, 83, 4096]
    HEAD_NUM = [40, 16]
    KV_HEAD_NUM = [40, 8, 4, 2]
    SIZE_PER_HEAD = [128, 256]

    # DTYPES = [torch.bfloat16]
    # NUM_TOKENS = [4096]
    # HEAD_NUM = [40]
    # KV_HEAD_NUM =  [40]
    # SIZE_PER_HEAD = [128]

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        torch.set_default_device("cuda")

    def _run_fused_qk_rmsnorm_test(
        self,
        num_tokens: int,
        head_num: int,
        kv_head_num: int,
        size_per_head: int,
        dtype: _dtype,
    ):
        torch.manual_seed(0)

        hidden_size = head_num * size_per_head + 2 * kv_head_num * size_per_head

        q_weight = torch.randn(size_per_head, dtype=dtype)
        k_weight = torch.randn(size_per_head, dtype=dtype)

        qkrmsnorm = QKRMSNorm(q_weight, k_weight, head_num, kv_head_num, size_per_head)
        fused_qkrmsnorm = FusedQKRMSNorm(
            q_weight, k_weight, head_num, kv_head_num, size_per_head
        )

        x = torch.randn(num_tokens, hidden_size, dtype=dtype)

        # for _ in range(5):
        #     # out = qkrmsnorm(x)
        #     out = fused_qkrmsnorm(x)
        # with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as prof:
        #     for _ in range(10):
        #         # out = qkrmsnorm(x)
        #         out = fused_qkrmsnorm(x)
        # print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=100))

        self.assertTrue(
            torch.allclose(qkrmsnorm(x), fused_qkrmsnorm(x), atol=1e-2, rtol=1e-2)
        )

    def test_fusedqkrmsnorm(self):
        for params in itertools.product(
            self.NUM_TOKENS,
            self.HEAD_NUM,
            self.KV_HEAD_NUM,
            self.SIZE_PER_HEAD,
            self.DTYPES,
        ):
            with self.subTest(
                num_tokens=params[0],
                head_num=params[1],
                kv_head_num=params[2],
                size_per_head=params[3],
                dtype=params[4],
            ):
                self._run_fused_qk_rmsnorm_test(*params)

    def test_fused_split_qkv_and_empty_and_cuda_graph(self):
        torch.manual_seed(1)
        head_num, kv_head_num, size_per_head = 16, 2, 256
        qkv_size = (head_num + 2 * kv_head_num) * size_per_head
        gate_size = head_num * size_per_head
        q_weight = torch.randn(size_per_head, dtype=torch.bfloat16)
        k_weight = torch.randn(size_per_head, dtype=torch.bfloat16)
        qk_ref = QKRMSNorm(q_weight, k_weight, head_num, kv_head_num, size_per_head)
        fused = FusedQKRMSNorm(q_weight, k_weight, head_num, kv_head_num, size_per_head)

        # Empty row count should be safe
        empty = torch.empty((0, qkv_size), dtype=torch.bfloat16)
        self.assertEqual(fused(empty).shape, (0, qkv_size))

        # Strided fused qkv_gate extraction + QK RMSNorm
        for m in (1, 5, 80, 4096):
            qkv_gate = torch.randn(m, qkv_size + gate_size, dtype=torch.bfloat16)
            expected = qk_ref(qkv_gate[:, :qkv_size].contiguous())
            actual = fused.forward_split_qkv(qkv_gate, qkv_size)
            torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)

        # CUDA Graph capture + replay with input buffer mutation
        m_cg = 80
        qkv_gate_cg = torch.randn(m_cg, qkv_size + gate_size, dtype=torch.bfloat16)
        for _ in range(3):
            fused.forward_split_qkv(qkv_gate_cg, qkv_size)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_cg = fused.forward_split_qkv(qkv_gate_cg, qkv_size)
        qkv_gate_cg.normal_()
        expected_cg = qk_ref(qkv_gate_cg[:, :qkv_size].contiguous())
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_cg, expected_cg, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    main()
