"""CPU UTs for CP-sharded attention LSE/O merge."""

import unittest

import torch
from dsv4_test_utils import close, eq, i64, load_dsv4_module

MERGE = load_dsv4_module(
    "fp8/_cp_attention_merge.py", "_dsv4_cp_attention_merge_for_test"
)


def _dense_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask=None):
    t_len, h, d = q.shape
    if k.shape[0] == 0:
        return torch.zeros((t_len, h, d), dtype=q.dtype, device=q.device), torch.full(
            (t_len, h), float("-inf"), device=q.device
        )
    logits = torch.einsum("thd,nhd->thn", q.float(), k.float()) * (d**-0.5)
    if mask is not None:
        logits = logits.masked_fill(~mask[:, None, :], float("-inf"))
    lse = torch.logsumexp(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    return torch.einsum("thn,nhd->thd", probs, v.float()).to(q.dtype), lse


def _merge_split(q, k, v, shards, mask=None, out_dtype=None):
    outs, lses = [], []
    for idx in shards:
        o, lse = _dense_attn(
            q,
            k.index_select(0, idx),
            v.index_select(0, idx),
            mask.index_select(1, idx) if mask is not None else None,
        )
        outs.append(o.to(out_dtype) if out_dtype is not None else o)
        lses.append(lse)
    return MERGE.merge_lse_output(torch.stack(outs, dim=0), torch.stack(lses, dim=0))


def _rr_shards(n_keys: int, cp_size: int, block_size: int) -> list[torch.Tensor]:
    shards: list[list[int]] = [[] for _ in range(cp_size)]
    for tok in range(n_keys):
        shards[(tok // block_size) % cp_size].append(tok)
    return [i64(s) for s in shards]


class CpAttentionMergeTest(unittest.TestCase):
    def test_shard_merge_parity_variants(self) -> None:
        cases = (
            (
                11,
                (7, 3, 16),
                13,
                [i64([0, 2, 4, 6, 8, 10, 12]), i64([1, 3, 5, 7, 9, 11])],
                None,
                None,
                1e-5,
            ),
            (
                12,
                (5, 2, 8),
                4,
                [i64([0, 3]), i64([]), i64([1]), i64([2])],
                None,
                None,
                1e-5,
            ),
            (13, (6, 4, 16), 17, _rr_shards(17, 3, 4), None, torch.bfloat16, 4e-3),
            (
                14,
                (7, 3, 16),
                26,
                _rr_shards(26, 4, 5),
                torch.arange(26)[None] <= torch.arange(19, 26)[:, None],
                None,
                1e-5,
            ),
        )
        for seed, qsh, n_k, shards, mask, dt, tol in cases:
            torch.manual_seed(seed)
            q, k, v = (
                torch.randn(*qsh),
                torch.randn(n_k, qsh[1], qsh[2]),
                torch.randn(n_k, qsh[1], qsh[2]),
            )
            fo, fl = _dense_attn(q, k, v, mask)
            mo, ml = _merge_split(q, k, v, shards, mask, out_dtype=dt)
            if dt is not None:
                self.assertEqual((mo.dtype, ml.dtype), (dt, torch.float32))
            close(ml, fl, rtol=1e-6, atol=1e-6)
            close(mo.float() if dt else mo, fo, rtol=tol, atol=tol)

    def test_empty_rows_and_global_topk_hazard(self) -> None:
        mo, ml = MERGE.merge_lse_output(
            torch.randn(3, 4, 2, 8), torch.full((3, 4, 2), float("-inf"))
        )
        self.assertTrue(
            eq(mo, torch.zeros_like(mo)) and eq(ml, torch.full_like(ml, float("-inf")))
        )
        q, k, v = (
            torch.ones(1, 1, 1),
            torch.tensor([[[10.0]], [[9.0]]]),
            torch.tensor([[[0.0]], [[10.0]]]),
        )
        full_top1, _ = _dense_attn(q, k, v, torch.tensor([[True, False]]))
        merged_loc, _ = _merge_split(q, k, v, [i64([0]), i64([1])])
        self.assertGreater(float((merged_loc - full_top1).abs().max()), 1.0)

    def test_varlen_batch_compressed_rr_and_replicated_swa_logical_shards(self) -> None:
        torch.manual_seed(15)
        cp_size, block_size, ratio, win, pfxs, inps = 4, 2, 4, 4, [7, 3], [3, 2]
        tots = [p + i for p, i in zip(pfxs, inps)]
        rids = [r for r, ln in enumerate(inps) for _ in range(ln)]
        qpos = [p for pr, ln in zip(pfxs, inps) for p in range(pr, pr + ln)]
        keys = [
            (kind, r, pos)
            for r, tot in enumerate(tots)
            for kind, lim in (("cmp", tot // ratio), ("swa", tot))
            for pos in range(lim)
        ]
        q, k, v = (
            torch.randn(len(qpos), 3, 8),
            torch.randn(len(keys), 3, 8),
            torch.randn(len(keys), 3, 8),
        )
        fmask = torch.zeros((len(qpos), len(keys)), dtype=torch.bool)
        rmasks = [torch.zeros_like(fmask) for _ in range(cp_size)]
        for row, (req, qp) in enumerate(zip(rids, qpos)):
            mcmp, swa_s = min((qp + 1) // ratio, tots[req] // ratio), max(
                0, qp - win + 1
            )
            for col, (kind, kr, kp) in enumerate(keys):
                if kr == req and (
                    (kind == "cmp" and kp < mcmp)
                    or (kind == "swa" and swa_s <= kp <= qp)
                ):
                    own = (
                        (kp // block_size) % cp_size if kind == "cmp" else kp % cp_size
                    )
                    fmask[row, col] = rmasks[own][row, col] = True
        union = torch.zeros_like(fmask)
        for m in rmasks:
            self.assertFalse((union & m).any())
            union |= m
        self.assertTrue(eq(union, fmask))
        fo, fl = _dense_attn(q, k, v, fmask)
        pairs = [_dense_attn(q, k, v, m) for m in rmasks]
        mo, ml = MERGE.merge_lse_output(
            torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])
        )
        close(ml, fl, rtol=1e-6, atol=1e-6)
        close(mo, fo, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
