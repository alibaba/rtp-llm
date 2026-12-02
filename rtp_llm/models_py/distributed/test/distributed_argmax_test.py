import unittest
from unittest import mock

import torch

from rtp_llm.models_py.distributed import collective_torch, distributed_argmax
from rtp_llm.models_py.distributed.distributed_argmax import DistributedArgmax
from rtp_llm.ops.compute_ops import rtp_llm_ops


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class DistributedArgmaxTest(unittest.TestCase):
    def test_single_rank_cuda_parity_d2t_and_vocab_padding(self) -> None:
        torch.manual_seed(11)
        device = torch.device("cuda")
        local_vocab, global_vocab, rows = 64, 53, 5
        logits = torch.randn((rows, local_vocab), device=device, dtype=torch.bfloat16)
        logits[:, global_vocab:] = 1.0e4
        d2t_map = torch.arange(global_vocab, device=device, dtype=torch.int64) * 3 + 7
        op = DistributedArgmax(1, 0, local_vocab, global_vocab, device, d2t_map=d2t_map)
        self.assertEqual(tuple(op.forward(torch.empty((0, local_vocab), device=device, dtype=torch.bfloat16)).shape), (0, 1))
        expected_local = torch.argmax(logits[:, :global_vocab].float(), dim=-1, keepdim=True).to(torch.int32)
        expected_d2t = d2t_map[expected_local.long()].to(torch.int32)
        with mock.patch.object(distributed_argmax, "try_nvlink_argmax_allgather", None), mock.patch.object(
            collective_torch, "all_gather_into", side_effect=lambda out, src, _g: out.copy_(src)
        ):
            self.assertTrue(torch.equal(op.forward(logits, apply_d2t=False), expected_local))
            ext_out = torch.empty((rows,), device=device, dtype=torch.int32)
            got_d2t = op.forward(logits, apply_d2t=True, out_token_ids=ext_out)
            self.assertEqual(got_d2t.data_ptr(), ext_out.data_ptr())
            self.assertTrue(torch.equal(got_d2t, expected_d2t))

    def test_tp2_sharded_all_gather_into_fallback_with_padding_and_d2t(self) -> None:
        torch.manual_seed(29)
        device = torch.device("cuda")
        local_vocab, global_vocab, rows = 64, 100, 4
        full_logits = torch.randn((rows, local_vocab * 2), device=device, dtype=torch.float32)
        full_logits[:, global_vocab:] = 5.0e3
        d2t_map = torch.arange(global_vocab, device=device, dtype=torch.int64) * 5 + 1
        op0 = DistributedArgmax(2, 0, local_vocab, global_vocab, device, d2t_map=d2t_map)
        op1 = DistributedArgmax(2, 1, local_vocab, global_vocab, device, d2t_map=d2t_map)
        self.assertEqual((op0.valid_cols, op1.valid_cols), (64, 36))
        shard0, shard1 = full_logits[:, :local_vocab].contiguous(), full_logits[:, local_vocab:].contiguous()
        local0 = torch.empty((2, rows), device=device, dtype=torch.int32)
        local1 = torch.empty((2, rows), device=device, dtype=torch.int32)
        ws = torch.empty((2, rows, 64), device=device, dtype=torch.int32)
        rtp_llm_ops.fast_argmax_with_val_into(shard0, op0.valid_cols, op0.vocab_offset, local0, ws)
        rtp_llm_ops.fast_argmax_with_val_into(shard1, op1.valid_cols, op1.vocab_offset, local1, ws)
        combined = torch.cat([local0, local1], dim=0).contiguous()
        expected_d2t = d2t_map[torch.argmax(full_logits[:, :global_vocab], dim=-1, keepdim=True)].to(torch.int32)
        with mock.patch.object(distributed_argmax, "try_nvlink_argmax_allgather", None), mock.patch.object(
            collective_torch, "all_gather_into", side_effect=lambda out, _src, _g: out.copy_(combined)
        ):
            self.assertTrue(torch.equal(op0.forward(shard0, apply_d2t=True).clone(), expected_d2t))
            self.assertTrue(torch.equal(op1.forward(shard1, apply_d2t=True).clone(), expected_d2t))


if __name__ == "__main__":
    unittest.main()
