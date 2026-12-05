"""CPU UTs for CP-sharded compressed-attention planning helpers."""

import unittest

from dsv4_test_utils import eq, i32, i64, load_cp_module, load_dsv4_module

load_cp_module()
SHARD = load_dsv4_module(
    "fp8/_cp_attention_shard.py",
    "rtp_llm.models_py.modules.dsv4.fp8._cp_attention_shard",
)


class CpAttentionShardTest(unittest.TestCase):
    def test_remap_topk_b1_batched_and_ragged(self) -> None:
        rm = SHARD.remap_topk_to_cp_local
        tk1, p1 = i32([[0, 1, 4, 5, 8, -1], [2, 6, 7, 10, 11, 12]]), i64([13])
        self.assertTrue(
            eq(
                rm(tk1, per_req_total_kv_lens=p1, cp_size=2, cp_rank=0, block_size=4),
                i32([[0, 1, -1, -1, 4, -1], [2, -1, -1, 6, 7, -1]]),
            )
        )
        self.assertTrue(
            eq(
                rm(tk1, per_req_total_kv_lens=p1, cp_size=2, cp_rank=1, block_size=4),
                i32([[-1, -1, 0, 1, -1, -1], [-1, 2, 3, -1, -1, 4]]),
            )
        )

        tk2, r2, p2 = (
            i32([[0, 3, 4], [1, 5, -1], [0, 4, 7]]),
            i64([0, 0, 1]),
            i64([6, 9]),
        )
        self.assertTrue(
            eq(
                rm(
                    tk2,
                    per_req_total_kv_lens=p2,
                    cp_size=2,
                    cp_rank=0,
                    block_size=4,
                    req_id_per_token=r2,
                ),
                i32([[0, 3, -1], [1, -1, -1], [4, -1, -1]]),
            )
        )
        self.assertTrue(
            eq(
                rm(
                    tk2,
                    per_req_total_kv_lens=p2,
                    cp_size=2,
                    cp_rank=1,
                    block_size=4,
                    req_id_per_token=r2,
                ),
                i32([[-1, -1, 0], [-1, 1, -1], [-1, 4, 7]]),
            )
        )
        rag = rm(
            i32([[0, 2, 5, -1], [0, 1, 3, -1]]),
            per_req_total_kv_lens=i64([6, 4]),
            cp_size=2,
            cp_rank=0,
            block_size=2,
            req_id_per_token=i64([0, 1]),
            cu_cmp_offsets=i32([0, 11]),
        )
        self.assertTrue(eq(rag, i32([[0, -1, 3, -1], [11, 12, -1, -1]])))

    def test_build_swa_cp_local_indices_b1_varlen_and_ragged(self) -> None:
        bi = SHARD.build_swa_cp_local_indices
        r0i, r0l = bi(
            i64([4, 5]),
            prefix_lengths=i64([4]),
            cp_size=2,
            cp_rank=0,
            window_size=4,
            M=20,
            N=10,
        )
        r1i, r1l = bi(
            i64([4, 5]),
            prefix_lengths=i64([4]),
            cp_size=2,
            cp_rank=1,
            window_size=4,
            M=20,
            N=10,
        )
        self.assertTrue(
            eq(r0i[:, :2], i32([[11, 13], [11, 13]]))
            and eq(r1i[:, :2], i32([[10, 12], [12, 14]]))
            and eq(r0l, i32([2, 2]))
            and eq(r1l, i32([2, 2]))
        )

        gp, req, pfx = i64([5, 6, 2]), i64([0, 0, 1]), i64([5, 2])
        kw = dict(
            prefix_lengths=pfx,
            cp_size=2,
            window_size=4,
            M=20,
            N=7,
            req_id_per_token=req,
        )
        v0i, v0l = bi(gp, cp_rank=0, **kw)
        v1i, v1l = bi(gp, cp_rank=1, **kw)
        self.assertTrue(
            eq(v0i[0, :2], i32([7, 9]))
            and eq(v1i[0, :2], i32([8, 10]))
            and eq(v0i[2, :2], i32([27, 29]))
            and eq(v1i[2, :1], i32([28]))
            and eq(v0l, i32([2, 2, 2]))
            and eq(v1l, i32([2, 2, 1]))
        )
        sr, srl = bi(
            i64([5, 2]),
            prefix_lengths=pfx,
            cp_size=2,
            cp_rank=0,
            window_size=4,
            req_id_per_token=i64([0, 1]),
            cu_swa_offsets=i32([4, 15]),
        )
        self.assertTrue(eq(sr[:, :2], i32([[4, 6], [15, 17]])) and eq(srl, i32([2, 2])))


if __name__ == "__main__":
    unittest.main()
