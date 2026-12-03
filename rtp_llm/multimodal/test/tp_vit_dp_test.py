import hashlib
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.multimodal import mm_process_engine as mpe
from rtp_llm.multimodal import tp_vit_dp as tvd
from rtp_llm.multimodal.mm_process_engine import LocalPreprocessExecutor, _feature_hashes_from_result
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import MultiModalEmbeddingInterface
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_vit import (
    _VIT_FP8_ATTN_SKIP_LAYERS,
    _VIT_FP8_LINEAR_SKIP_LAYERS,
    Qwen3_5MoeVisionConfig,
    Qwen3_5MoeVisionModel,
    _apply_vit_fp8_linears,
    _resolve_vit_attn_backend,
    _VitScaledMmLinear,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType


def _fake_hash(t: torch.Tensor) -> torch.Tensor:
    t2 = t.contiguous().unsqueeze(0) if t.dim() == 1 else t.contiguous()
    return torch.tensor([int.from_bytes(hashlib.blake2b(r.detach().cpu().view(torch.uint8).numpy().tobytes(), digest_size=4).digest(), "little", signed=True) for r in t2], dtype=torch.int32)


class _DummyEmbeddingInterface(MultiModalEmbeddingInterface):
    def __init__(self, preprocess_fn=None):
        self.preprocess_input = preprocess_fn or (lambda mm_inputs, vit_config, **kw: mm_inputs[0].url)

    def get_preprocess_params(self):
        return {}

    @torch.inference_mode()
    def batched_embedding(self, data_list, mm_types, **kwargs):
        return [(torch.full((4, 8), float(idx + 1), dtype=torch.float32), None) for idx, _ in enumerate(data_list)]


class TestW2VitAccel(unittest.TestCase):
    def test_local_executor_parallel_batch_and_fp8_skip_layers(self):
        cfg = Qwen3_5MoeVisionConfig(depth=27, hidden_size=128, intermediate_size=256, num_heads=4, num_position_embeddings=2304)
        model = Qwen3_5MoeVisionModel(cfg).to(torch.bfloat16).eval()
        _apply_vit_fp8_linears(model)
        for idx, blk in enumerate(model.blocks):
            blk.attn._layer_idx = idx
            expected = _VitScaledMmLinear if idx not in _VIT_FP8_LINEAR_SKIP_LAYERS else nn.Linear
            self.assertIsInstance(blk.mlp.linear_fc1, expected)
            self.assertIsInstance(blk.attn.qkv, expected)
        model.config.enable_vit_fp8 = True
        with patch("rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_vit._get_vit_device_capability", return_value=(9, 0)):
            dev_cuda = torch.device("cuda")
            for idx, blk in enumerate(model.blocks):
                be = _resolve_vit_attn_backend(blk.attn, device=dev_cuda)
                if idx in _VIT_FP8_ATTN_SKIP_LAYERS:
                    self.assertNotEqual(be, "trtllm_fp8")
                else:
                    self.assertEqual(be, "trtllm_fp8")
        # LocalPreprocessExecutor smoke
        ex = LocalPreprocessExecutor(lambda ins, vc, **kw: ins[0].url, VitConfig(), {})
        items = [SimpleNamespace(mm_inputs=[MultimodalInput(f"img://{i}", MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig())], should_preprocess=True, mm_timeout_ms=1000, remaining_timeout_s=lambda: 1.0, future=None, preprocess_result=None) for i in range(3)]
        ex.submit_batch(items)
        for wi in items:
            ex.get_result(wi)
        self.assertEqual([wi.preprocess_result for wi in items], ["img://0", "img://1", "img://2"])
        ex.shutdown()

    def test_fast_feature_hash_parity_and_single_sync(self):
        torch.manual_seed(42)
        embs = [torch.randn(5, 16, dtype=torch.bfloat16), torch.randn(8, 16, dtype=torch.bfloat16)]
        pos, extra = [torch.arange(15, dtype=torch.int32).reshape(5, 3)], [torch.arange(5, dtype=torch.int32), torch.arange(8, dtype=torch.int32) + 100]
        calls = [0]

        def counted(t):
            calls[0] += 1
            return _fake_hash(t)

        refs = [_fake_hash(e) for e in embs]
        with patch.object(mpe, "get_multimodal_feature_hash", side_effect=counted):
            h_fast = _feature_hashes_from_result((embs, None))
            self.assertEqual(calls[0], 1)
            calls[0] = 0
            h_ext = _feature_hashes_from_result((embs, pos, extra))
            self.assertEqual(calls[0], 1)
            for a, b in zip(h_fast, refs):
                torch.testing.assert_close(a, b)
            ident = hashlib.sha256()
            for t in [*extra, *pos]:
                ident.update(memoryview(t.contiguous().numpy()))
            salt = int.from_bytes(ident.digest()[:4], "little", signed=True)
            for a, b in zip(h_ext, refs):
                torch.testing.assert_close(a, (b.to(torch.int64) ^ salt).to(torch.int32))

    def test_tp_vit_dp_nonblocking_unpack_and_worker(self):
        fake_peer, nb_flags = torch.arange(16, dtype=torch.uint8), []

        def spy_to(t, *args, **kwargs):
            if "non_blocking" in kwargs:
                nb_flags.append(bool(kwargs["non_blocking"]))
            return t.clone()

        ipc_leaf = {"__tp_vit_tensor__": True, "mode": "ipc", "offset": 0, "nbytes": 16, "dtype": torch.float32, "shape": [4], "device": "cuda"}
        blob_leaf = {"__tp_vit_tensor__": True, "mode": "blob", "blob_idx": 0, "nbytes": 16, "dtype": torch.float32, "shape": [4], "device": "cuda"}
        with patch.object(torch.Tensor, "to", new=spy_to):
            o_blk, u_blk = tvd._unpack_result_tree(ipc_leaf, fake_peer, [], torch.device("cpu"), non_blocking=False)
            o_nb, u_nb = tvd._unpack_result_tree(ipc_leaf, fake_peer, [], torch.device("cpu"), non_blocking=True)
            b_blk, ub_blk = tvd._unpack_result_tree(blob_leaf, None, [fake_peer], SimpleNamespace(type="cuda"), non_blocking=False)
            b_nb, ub_nb = tvd._unpack_result_tree(blob_leaf, None, [fake_peer], SimpleNamespace(type="cuda"), non_blocking=True)
        self.assertTrue(u_blk and u_nb and ub_nb and not ub_blk)
        self.assertEqual(nb_flags, [False, True, False, True])
        torch.testing.assert_close(o_blk, o_nb)
        torch.testing.assert_close(b_blk, b_nb)


class TestTpVitDpCoordinatorUnwind(unittest.TestCase):
    def test_run_rank_rpc_ipc_unwind_synchronizes_before_lock_release(self):
        events: list[str] = []

        class _TrackingLock:
            def acquire(self, timeout=None):
                events.append("acquire")
                return True

            def release(self):
                events.append("lock_release")

        coord = object.__new__(tvd.TpVitCoordinator)
        coord.local_device, coord._closed = SimpleNamespace(type="cuda", index=None), False
        coord._rank_locks, coord._socks, coord._peer_ipc_bufs = {1: _TrackingLock()}, {1: SimpleNamespace(settimeout=lambda *a, **kw: None)}, {1: torch.empty(16, dtype=torch.uint8)}
        specs = [(0, {"url": "img://0", "mm_type": int(MMUrlType.IMAGE), "mm_preprocess_config": [-1, -1, -1, -1, -1, -1, -1, [], 30000], "timeout_s": 5.0})]
        resp = {"ok": True, "items": [{"result": "r", "feature_hashes": "h"}]}
        for sync_fn, exp in ((lambda: events.append("sync"), ["acquire", "sync", "release_inflight", "lock_release"]), (lambda: (events.append("sync_fail"), (_ for _ in ()).throw(RuntimeError("sync boom"))), ["acquire", "sync_fail", "release_inflight", "lock_release"])):
            events.clear()
            with patch.object(tvd, "_send_frame"), patch.object(tvd, "_recv_frame", return_value=(resp, [])), patch.object(tvd, "_unpack_result_tree", side_effect=[(torch.ones(1), True), RuntimeError("boom")]), patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(synchronize=sync_fn)):
                with self.assertRaisesRegex(RuntimeError, "^boom$"):
                    coord._run_rank_rpc(rank=1, specs=specs, compute_hashes=True, deadline=time.monotonic() + 10.0, release_inflight=lambda: events.append("release_inflight"))
            self.assertEqual(events, exp)


if __name__ == "__main__":
    unittest.main()
