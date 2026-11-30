import hashlib
import io
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import ProfilingDebugLoggingConfig, VitConfig
from rtp_llm.multimodal import mm_process_engine as mpe
from rtp_llm.multimodal import tp_vit_dp as tvd
from rtp_llm.multimodal.mm_process_engine import (
    LocalPreprocessExecutor,
    MMProcessEngine,
    _feature_hashes_from_result,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    MultiModalEmbeddingInterface,
)
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe import qwen3_5_moe_mixin as qm
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe import qwen3_5_moe_vit as qv
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_mixin import (
    Qwen3_5MoeImageEmbedding,
)
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_vit import (
    _VIT_FP8_ATTN_SKIP_LAYERS,
    _VIT_FP8_LINEAR_SKIP_LAYERS,
    Qwen3_5MoeVisionConfig,
    Qwen3_5MoeVisionModel,
    _apply_vit_fp8_linears,
    _resolve_vit_attn_backend,
    _vit_fp8_enabled,
    _VitScaledMmLinear,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType


def _fake_cpu_feature_hash(t: torch.Tensor) -> torch.Tensor:
    t2 = t.contiguous()
    if t2.dim() == 1:
        t2 = t2.unsqueeze(0)
    vals = []
    for row in t2:
        raw = row.detach().cpu().view(torch.uint8).numpy().tobytes()
        h = int.from_bytes(
            hashlib.blake2b(raw, digest_size=4).digest(), "little", signed=True
        )
        vals.append(h)
    return torch.tensor(vals, dtype=torch.int32)


def _make_solid_png_bytes(rgb: tuple[int, int, int], size=(64, 64)) -> io.BytesIO:
    arr = np.empty((size[1], size[0], 3), dtype=np.uint8)
    arr[..., 0] = rgb[0]
    arr[..., 1] = rgb[1]
    arr[..., 2] = rgb[2]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    buf.seek(0)
    return buf


class _DummyEmbeddingInterface(MultiModalEmbeddingInterface):
    def __init__(self, preprocess_fn=None):
        self._preprocess_fn = preprocess_fn or (
            lambda mm_inputs, vit_config, **kw: mm_inputs[0].url
        )
        self.preprocess_input = self._preprocess_fn

    def get_preprocess_params(self):
        return {}

    @torch.inference_mode()
    def batched_embedding(self, data_list, mm_types, **kwargs):
        outputs = []
        for idx, data in enumerate(data_list):
            if isinstance(data, str) and data.startswith("img://"):
                val = int(data.split("://", 1)[1]) + 1
            else:
                val = idx + 1
            emb = torch.full((4, 8), float(val), dtype=torch.float32)
            outputs.append((emb, None))
        return outputs


class TestW2VitAccel(unittest.TestCase):
    def test_mixin_parallel_preprocess_preserves_order_and_n1_untouched(self):
        vit_config = VitConfig()
        processor = SimpleNamespace(
            image_processor=SimpleNamespace(
                size={"shortest_edge": 1024, "longest_edge": 16777216}
            )
        )
        cfg = MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000)
        colors = [(20, 40, 200), (90, 120, 150), (210, 10, 60)]
        payloads = {
            f"img://{i}": _make_solid_png_bytes(colors[i], size=(64, 64)).getvalue()
            for i in range(3)
        }
        use_barrier = False
        barrier = threading.Barrier(3, timeout=5.0)
        seen_threads: dict[str, int] = {}
        threads_lock = threading.Lock()

        def fake_get_bytes(url, *args, **kwargs):
            with threads_lock:
                seen_threads[url] = threading.get_ident()
            if use_barrier:
                barrier.wait()
            return io.BytesIO(payloads[url])

        inputs = [
            MultimodalInput(f"img://{i}", MMUrlType.IMAGE, torch.empty(0), cfg)
            for i in range(3)
        ]
        expected_single_tag = (
            "__raw_rgb_chw_uint8__"
            if qm._get_tv_decode_png()[0] is not None
            else "__raw_rgb_uint8__"
        )

        with patch.object(qm, "get_bytes_io_from_url", side_effect=fake_get_bytes):
            single = Qwen3_5MoeImageEmbedding.preprocess_input(
                [inputs[0]], vit_config, processor, factor=32
            )
            self.assertEqual(single[0], expected_single_tag)

            serial_items = [
                qm._preprocess_single_image(inp, vit_config, processor, factor=32)
                for inp in inputs
            ]

            seen_threads.clear()
            use_barrier = True
            try:
                parallel_batch = Qwen3_5MoeImageEmbedding.preprocess_input(
                    inputs, vit_config, processor, factor=32
                )
            finally:
                use_barrier = False

        self.assertGreaterEqual(len(set(seen_threads.values())), 2)
        self.assertEqual(parallel_batch[0], "__raw_rgb_uint8_batch__")
        self.assertEqual(len(parallel_batch[1]), 3)
        for idx, (ser_item, par_item) in enumerate(
            zip(serial_items, parallel_batch[1])
        ):
            self.assertEqual(par_item[0], expected_single_tag)
            torch.testing.assert_close(ser_item[1], par_item[1])
            pixel0 = (
                par_item[1][:, 0, 0].tolist()
                if par_item[0] == "__raw_rgb_chw_uint8__"
                else par_item[1][0, 0, :].tolist()
            )
            self.assertEqual(pixel0, list(colors[idx]))
            self.assertEqual(par_item[2:], ser_item[2:])

        # Verify _gpu_preprocess_images expands __raw_rgb_uint8_batch__ identically.
        fake_self = object.__new__(Qwen3_5MoeImageEmbedding)
        fake_self.visual = SimpleNamespace(
            device=torch.device("cpu"),
            dtype=torch.float32,
            patch_size=16,
            spatial_merge_size=2,
            config=SimpleNamespace(temporal_patch_size=2),
        )
        fake_self.mm_processor = SimpleNamespace(
            image_processor=SimpleNamespace(
                rescale_factor=1.0 / 255.0,
                image_mean=[0.5, 0.5, 0.5],
                image_std=[0.5, 0.5, 0.5],
            )
        )
        from_single = Qwen3_5MoeImageEmbedding._gpu_preprocess_images(
            fake_self, list(parallel_batch[1])
        )
        from_batch = Qwen3_5MoeImageEmbedding._gpu_preprocess_images(
            fake_self, [parallel_batch]
        )
        self.assertEqual(len(from_single), len(from_batch))
        for (px_a, thw_a), (px_b, thw_b) in zip(from_single, from_batch):
            torch.testing.assert_close(px_a, px_b)
            torch.testing.assert_close(thw_a, thw_b)

        # Verify _batched_vision_embedding preserves 1 output item per input item
        # even when an item is a __raw_rgb_uint8_batch__ of N images.
        fake_self.visual = (
            lambda pv, grid_thw=None, return_dict=True, **kw: SimpleNamespace(
                pooler_output=torch.ones(
                    int((grid_thw.prod(-1) // 4).sum().item()),
                    16,
                    dtype=torch.float32,
                )
            )
        )
        fake_self.visual.device = torch.device("cpu")
        fake_self.visual.dtype = torch.float32
        fake_self.visual.patch_size = 16
        fake_self.visual.spatial_merge_size = 2
        fake_self.visual.config = SimpleNamespace(temporal_patch_size=2)
        grouped = Qwen3_5MoeImageEmbedding._batched_vision_embedding(
            fake_self, [parallel_batch]
        )
        self.assertEqual(len(grouped), 1)
        self.assertEqual(len(grouped[0][0]), 3)
        self.assertEqual(len(grouped[0][1]), 3)

        # Verify exception propagation in parallel batch mode.
        def failing_get_bytes(url, *args, **kwargs):
            if url == "img://1":
                raise ValueError("corrupt image 1")
            return io.BytesIO(payloads[url])

        with patch.object(qm, "get_bytes_io_from_url", side_effect=failing_get_bytes):
            with self.assertRaisesRegex(ValueError, "corrupt image 1"):
                Qwen3_5MoeImageEmbedding.preprocess_input(
                    inputs, vit_config, processor, factor=32
                )

    def test_local_executor_parallel_batch_and_n1_sync(self):
        use_barrier = False
        barrier = threading.Barrier(3, timeout=5.0)
        seen_threads: dict[str, int] = {}
        threads_lock = threading.Lock()

        def fake_preprocess(mm_inputs, vit_config, **kwargs):
            url = mm_inputs[0].url
            with threads_lock:
                seen_threads[url] = threading.get_ident()
            if use_barrier:
                barrier.wait()
            return url

        def build_engine():
            vit_config = VitConfig()
            vit_config.use_local_preprocess = True
            vit_config.mm_cache_item_num = 8
            vit_config.mm_cache_cpu_max_bytes = 0
            vit_config.mm_cache_gpu_max_bytes = 0
            model_cfg = ModelConfig()
            engine = MMProcessEngine(
                _DummyEmbeddingInterface(fake_preprocess),
                model_cfg,
                vit_config,
                ProfilingDebugLoggingConfig(),
            )
            self.assertIsInstance(engine.preprocess_executor, LocalPreprocessExecutor)
            return engine

        cfg = MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000)
        inputs = [
            MultimodalInput(f"img://{i}", MMUrlType.IMAGE, torch.empty(0), cfg)
            for i in range(3)
        ]

        with patch.object(
            mpe, "get_log_path", return_value="/tmp/rtp_w2_test_logs"
        ), patch.object(
            mpe, "get_multimodal_feature_hash", side_effect=_fake_cpu_feature_hash
        ):
            engine_par = build_engine()
            try:
                # N=1 skips pool.
                res_n1 = engine_par.mm_embedding_impl([inputs[0]])
                self.assertIsNone(engine_par.preprocess_executor._parallel_pool)
                self.assertEqual(
                    [float(e[0, 0].item()) for e in res_n1.embeddings], [1.0]
                )

                # N>=2 fans out concurrently across pool workers and preserves order.
                inputs_par = [
                    MultimodalInput(f"img://{i}", MMUrlType.IMAGE, torch.empty(0), cfg)
                    for i in range(3)
                ]
                engine_par._embedding_cache.clear(RuntimeError("reset"))
                seen_threads.clear()
                use_barrier = True
                try:
                    res_par = engine_par.mm_embedding_impl(inputs_par)
                finally:
                    use_barrier = False

                self.assertIsNotNone(engine_par.preprocess_executor._parallel_pool)
                self.assertGreaterEqual(len(set(seen_threads.values())), 2)
                self.assertEqual(
                    [float(e[0, 0].item()) for e in res_par.embeddings],
                    [1.0, 2.0, 3.0],
                )
                for idx, h_p in enumerate(res_par.feature_hashes):
                    expected_h = _fake_cpu_feature_hash(
                        torch.full((4, 8), float(idx + 1), dtype=torch.float32)
                    )
                    torch.testing.assert_close(h_p, expected_h)

                # Verify mixed cache hits + misses preserve order cleanly.
                mixed_inputs = [
                    MultimodalInput("img://4", MMUrlType.IMAGE, torch.empty(0), cfg),
                    inputs_par[0],  # already cached (should_preprocess=False)
                    MultimodalInput("img://5", MMUrlType.IMAGE, torch.empty(0), cfg),
                    MultimodalInput("img://4", MMUrlType.IMAGE, torch.empty(0), cfg),
                ]
                res_mixed = engine_par.mm_embedding_impl(mixed_inputs)
                self.assertEqual(
                    [float(e[0, 0].item()) for e in res_mixed.embeddings],
                    [5.0, 1.0, 6.0, 5.0],
                )
            finally:
                engine_par.stop()
            self.assertIsNone(engine_par.preprocess_executor._parallel_pool)

    def test_apply_vit_fp8_linears_respects_skip_layers_and_merger(self):
        self.assertEqual(_VIT_FP8_LINEAR_SKIP_LAYERS, frozenset({0, 26}))
        self.assertEqual(_VIT_FP8_ATTN_SKIP_LAYERS, frozenset(range(6)))
        cfg = Qwen3_5MoeVisionConfig(
            depth=4,
            hidden_size=32,
            intermediate_size=48,
            num_heads=4,
            patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=32,
            attn_implementation="eager",
        )
        cfg._attn_implementation = "eager"

        # Case 1: skip layers {0, 3} and merger
        m1 = Qwen3_5MoeVisionModel(cfg).to(torch.bfloat16)
        stats1 = _apply_vit_fp8_linears(
            m1, skip_layers=frozenset({0, 3}), skip_merger=True
        )
        self.assertEqual(
            stats1, {"quant_blocks": 2, "skipped_blocks": 2, "merger_quantized": 0}
        )
        self.assertIsInstance(m1.blocks[0].mlp.linear_fc1, nn.Linear)
        self.assertIsInstance(m1.blocks[3].attn.qkv, nn.Linear)
        self.assertIsInstance(m1.blocks[1].mlp.linear_fc1, _VitScaledMmLinear)
        self.assertIsInstance(m1.blocks[2].attn.proj, _VitScaledMmLinear)
        self.assertIsInstance(m1.merger.linear_fc1, nn.Linear)

        # Case 2: quantize merger as well, verify 3D input shape preservation
        m2 = Qwen3_5MoeVisionModel(cfg).to(torch.bfloat16)
        stats2 = _apply_vit_fp8_linears(
            m2, skip_layers=frozenset({1}), skip_merger=False
        )
        self.assertEqual(
            stats2, {"quant_blocks": 3, "skipped_blocks": 1, "merger_quantized": 1}
        )
        self.assertIsInstance(m2.blocks[1].mlp.linear_fc1, nn.Linear)
        self.assertIsInstance(m2.blocks[0].mlp.linear_fc1, _VitScaledMmLinear)
        self.assertIsInstance(m2.blocks[0].attn.qkv, _VitScaledMmLinear)
        self.assertIsInstance(m2.merger.linear_fc1, _VitScaledMmLinear)
        self.assertIsInstance(m2.merger.linear_fc2, _VitScaledMmLinear)
        y_3d = m2.blocks[0].mlp.linear_fc1(torch.randn(2, 5, 32, dtype=torch.bfloat16))
        self.assertEqual(tuple(y_3d.shape), (2, 5, 48))

    def test_vit_scaled_mm_linear_parity_and_dynamo_trace(self):
        torch.manual_seed(0)
        for in_f, out_f, m_tokens, per_tok in (
            (32, 64, 64, True),
            (48, 32, 19, True),
            (48, 32, 19, False),
            (36, 52, 7, True),  # tests input/output 16-alignment padding too
        ):
            lin = nn.Linear(in_f, out_f, bias=True, dtype=torch.bfloat16)
            smm = _VitScaledMmLinear(lin, per_token=per_tok)
            x = torch.randn(m_tokens, in_f, dtype=torch.bfloat16)
            y_ref = lin(x)
            y_smm = smm(x)
            self.assertEqual(tuple(y_smm.shape), (m_tokens, out_f))
            cos = F.cosine_similarity(
                y_ref.float().flatten(), y_smm.float().flatten(), dim=0
            )
            self.assertGreater(float(cos.item()), 0.99)

        empty_out = _VitScaledMmLinear(
            nn.Linear(32, 48, bias=False, dtype=torch.bfloat16)
        )(torch.empty((0, 32), dtype=torch.bfloat16))
        self.assertEqual(tuple(empty_out.shape), (0, 48))

        from torch._subclasses.fake_tensor import FakeTensorMode

        lin = nn.Linear(64, 96, bias=True, dtype=torch.bfloat16)
        smm = _VitScaledMmLinear(lin, per_token=True)
        with FakeTensorMode(allow_non_fake_inputs=True):
            w_fake = smm.weight_fp8.to("cuda")
            s_fake = smm.weight_scale.to("cuda")
            b_fake = smm.bias.to("cuda")

            class _FakeScaledMm(nn.Module):
                def __init__(self, mod):
                    super().__init__()
                    self.in_features = mod.in_features
                    self.out_features = mod.out_features
                    self.in_pad = mod.in_pad
                    self.out_pad = mod.out_pad
                    self._pad_in = mod._pad_in
                    self._pad_out = mod._pad_out
                    self.per_token = mod.per_token
                    self.register_buffer("weight_fp8", w_fake)
                    self.register_buffer("weight_scale", s_fake)
                    self.register_buffer("bias", b_fake)

                def forward(self, x):
                    return _VitScaledMmLinear.forward(self, x)

            fake_mod = _FakeScaledMm(smm)
            compile_calls = [0]

            def count_backend(gm, example_inputs):
                compile_calls[0] += 1
                return gm.forward

            torch._dynamo.reset()
            compiled = torch.compile(fake_mod, dynamic=True, backend=count_backend)
            for m_val in (19, 32, 49):
                y = compiled(
                    torch.empty((m_val, 64), dtype=torch.bfloat16, device="cuda")
                )
                self.assertEqual(tuple(y.shape), (m_val, 96))
            self.assertEqual(compile_calls[0], 1)

    def test_vit_fp8_runtime_opts_and_attn_backend_selection(self):
        def _make_cfg(enable_vit_fp8: bool):
            cfg = Qwen3_5MoeVisionConfig(
                depth=8,
                hidden_size=32,
                intermediate_size=48,
                num_heads=4,
                patch_size=2,
                spatial_merge_size=2,
                out_hidden_size=32,
                attn_implementation="eager",
                enable_vit_fp8=enable_vit_fp8,
            )
            cfg._attn_implementation = "eager"
            return cfg

        fake_cuda = SimpleNamespace(type="cuda", index=0)

        self.assertFalse(_vit_fp8_enabled())
        self.assertFalse(_vit_fp8_enabled(None))
        self.assertFalse(_vit_fp8_enabled(False))
        self.assertTrue(_vit_fp8_enabled(True))
        self.assertFalse(Qwen3_5MoeVisionConfig().enable_vit_fp8)

        m_sm90 = Qwen3_5MoeVisionModel(_make_cfg(True)).to(torch.bfloat16)
        m_sm90_disabled = Qwen3_5MoeVisionModel(_make_cfg(False)).to(torch.bfloat16)
        with patch.dict(qv._VIT_DEVICE_CAP_CACHE, {}, clear=True), patch.object(
            torch.cuda, "is_available", return_value=True
        ), patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
            with patch.object(
                qv,
                "_get_vit_device_capability",
                side_effect=lambda dev: qv._VIT_DEVICE_CAP_CACHE.setdefault(
                    0, torch.cuda.get_device_capability(fake_cuda)
                ),
            ):
                m_sm90._apply_vit_runtime_opts()
                m_sm90_disabled._apply_vit_runtime_opts()
            for idx in range(6):
                self.assertEqual(m_sm90.blocks[idx].attn._layer_idx, idx)
                self.assertEqual(
                    _resolve_vit_attn_backend(
                        m_sm90.blocks[idx].attn, device=fake_cuda
                    ),
                    "sdpa",
                )
            for idx in (6, 7):
                self.assertEqual(
                    _resolve_vit_attn_backend(
                        m_sm90.blocks[idx].attn, device=fake_cuda
                    ),
                    "trtllm_fp8",
                )
            m_sm90.config.enable_vit_fp8 = False
            self.assertEqual(
                _resolve_vit_attn_backend(m_sm90.blocks[6].attn, device=fake_cuda),
                "sdpa",
            )
            self.assertEqual(
                _resolve_vit_attn_backend(
                    m_sm90_disabled.blocks[6].attn, device=fake_cuda
                ),
                "sdpa",
            )

        self.assertIsInstance(m_sm90.blocks[0].mlp.linear_fc1, nn.Linear)
        self.assertIsInstance(m_sm90.blocks[0].attn.qkv, nn.Linear)
        for idx in range(1, 8):
            self.assertIsInstance(m_sm90.blocks[idx].mlp.linear_fc1, _VitScaledMmLinear)
            self.assertIsInstance(m_sm90.blocks[idx].attn.qkv, _VitScaledMmLinear)
        self.assertIsInstance(m_sm90.merger.linear_fc1, nn.Linear)
        for blk in m_sm90_disabled.blocks:
            self.assertIsInstance(blk.mlp.linear_fc1, nn.Linear)
            self.assertIsInstance(blk.attn.qkv, nn.Linear)

        m_off = Qwen3_5MoeVisionModel(_make_cfg(True)).to(torch.bfloat16)
        with patch.dict(qv._VIT_DEVICE_CAP_CACHE, {}, clear=True), patch.object(
            torch.cuda, "is_available", return_value=True
        ), patch.object(
            torch.cuda, "get_device_capability", return_value=(8, 9)
        ), patch.object(
            qv,
            "_get_vit_device_capability",
            side_effect=lambda dev: qv._VIT_DEVICE_CAP_CACHE.setdefault(
                0, torch.cuda.get_device_capability(fake_cuda)
            ),
        ):
            m_off._apply_vit_runtime_opts()
            self.assertEqual(
                _resolve_vit_attn_backend(m_off.blocks[6].attn, device=fake_cuda),
                "sdpa",
            )
        for blk in m_off.blocks:
            self.assertIsInstance(blk.mlp.linear_fc1, nn.Linear)
            self.assertIsInstance(blk.attn.qkv, nn.Linear)

    def test_fast_feature_hash_parity_and_single_sync(self):
        torch.manual_seed(42)
        embs = [
            torch.randn(5, 16, dtype=torch.bfloat16),
            torch.randn(8, 16, dtype=torch.bfloat16),
            torch.randn(3, 16, dtype=torch.bfloat16),
        ]
        pos = [torch.arange(5 * 3, dtype=torch.int32).reshape(5, 3)]
        extra = [
            torch.arange(5, dtype=torch.int32),
            torch.arange(8, dtype=torch.int32) + 100,
            torch.arange(3, dtype=torch.int32) + 200,
        ]

        call_counts = [0]

        def counted_hash(t):
            call_counts[0] += 1
            return _fake_cpu_feature_hash(t)

        ref_hashes = [_fake_cpu_feature_hash(e) for e in embs]
        with patch.object(mpe, "get_multimodal_feature_hash", side_effect=counted_hash):
            call_counts[0] = 0
            h_fast = _feature_hashes_from_result((embs, None))
            self.assertEqual(call_counts[0], 1)

            call_counts[0] = 0
            h_fast_extra = _feature_hashes_from_result((embs, pos, extra))
            self.assertEqual(call_counts[0], 1)

            self.assertEqual(len(h_fast), 3)
            for a, b in zip(h_fast, ref_hashes):
                torch.testing.assert_close(a, b)
            identity = hashlib.sha256()
            for t in [*extra, *pos]:
                identity.update(memoryview(t.contiguous().numpy()))
            salt = int.from_bytes(identity.digest()[:4], "little", signed=True)
            for a, b in zip(h_fast_extra, ref_hashes):
                torch.testing.assert_close(
                    a, (b.to(torch.int64) ^ salt).to(torch.int32)
                )

            call_counts[0] = 0
            mixed = [embs[0], torch.randn(4, 24, dtype=torch.bfloat16)]
            h_mixed = _feature_hashes_from_result((mixed, None))
            self.assertEqual(call_counts[0], 2)
            self.assertEqual([h.numel() for h in h_mixed], [5, 4])

    def test_tp_vit_dp_nonblocking_ipc_pipelining_and_unpack(self):
        # 1. Verify _unpack_result_tree propagates non_blocking on .to()
        fake_peer = torch.arange(16, dtype=torch.uint8)
        recorded_nb: list[bool] = []

        def spy_to(tensor_self, *args, **kwargs):
            if "non_blocking" in kwargs:
                recorded_nb.append(bool(kwargs["non_blocking"]))
            return tensor_self.clone()

        ipc_leaf = {
            "__tp_vit_tensor__": True,
            "mode": "ipc",
            "offset": 0,
            "nbytes": 16,
            "dtype": torch.float32,
            "shape": [4],
            "device": "cuda",
        }
        blob_leaf = {
            "__tp_vit_tensor__": True,
            "mode": "blob",
            "blob_idx": 0,
            "nbytes": 16,
            "dtype": torch.float32,
            "shape": [4],
            "device": "cuda",
        }
        fake_cuda_dev = SimpleNamespace(type="cuda")
        with patch.object(torch.Tensor, "to", new=spy_to):
            out_block, used_block = tvd._unpack_result_tree(
                ipc_leaf, fake_peer, [], torch.device("cpu"), non_blocking=False
            )
            out_nb, used_nb = tvd._unpack_result_tree(
                ipc_leaf, fake_peer, [], torch.device("cpu"), non_blocking=True
            )
            blob_block, used_blob_block = tvd._unpack_result_tree(
                blob_leaf, None, [fake_peer], fake_cuda_dev, non_blocking=False
            )
            blob_nb, used_blob_nb = tvd._unpack_result_tree(
                blob_leaf, None, [fake_peer], fake_cuda_dev, non_blocking=True
            )
        self.assertTrue(used_block and used_nb)
        self.assertFalse(used_blob_block)
        self.assertTrue(used_blob_nb)
        self.assertEqual(recorded_nb, [False, True, False, True])
        torch.testing.assert_close(out_block, out_nb)
        torch.testing.assert_close(blob_block, blob_nb)

        # 2. Verify TpVitWorker._handle_embed_request pipelines packs before hashes
        from contextlib import nullcontext

        class _ImmediateExec:
            def submit(self, wi):
                wi.preprocess_result = wi.mm_inputs[0].url

            def get_result(self, wi):
                pass

        worker = object.__new__(tvd.TpVitWorker)
        worker.tp_rank = 1
        worker.device = torch.device("cpu")
        worker._preprocess_executor = _ImmediateExec()
        worker._gpu_lock = nullcontext()
        worker._vit_stream = None
        worker._staging_buf = None
        worker.mm_part = _DummyEmbeddingInterface()

        events: list[str] = []
        orig_pack = tvd._pack_result_tree

        def tracked_pack(value, staging_buf, offset, blobs, use_ipc):
            if isinstance(value, tuple):
                events.append("pack_result")
            return orig_pack(value, staging_buf, offset, blobs, use_ipc)

        def tracked_hashes(out):
            events.append("hash")
            return _feature_hashes_from_result(out)

        req = {
            "items": [
                {
                    "url": f"img://{i}",
                    "mm_type": int(MMUrlType.IMAGE),
                    "mm_preprocess_config": [-1, -1, -1, -1, -1, -1, -1, [], 30000],
                    "timeout_s": 30.0,
                }
                for i in range(3)
            ],
            "compute_hashes": True,
            "use_ipc": False,
        }
        with patch.object(
            mpe, "get_multimodal_feature_hash", side_effect=_fake_cpu_feature_hash
        ), patch.object(
            tvd, "_pack_result_tree", side_effect=tracked_pack
        ), patch.object(
            mpe, "_feature_hashes_from_result", side_effect=tracked_hashes
        ):
            events.clear()
            resp_nb, blobs_nb = worker._handle_embed_request(req)
            self.assertEqual(
                events,
                ["pack_result", "pack_result", "pack_result", "hash", "hash", "hash"],
            )

        for idx, item_b in enumerate(resp_nb["items"]):
            res_b, _ = tvd._unpack_result_tree(
                item_b["result"], None, blobs_nb, torch.device("cpu")
            )
            torch.testing.assert_close(
                res_b[0], torch.full((4, 8), float(idx + 1), dtype=torch.float32)
            )
            hash_b, _ = tvd._unpack_result_tree(
                item_b["feature_hashes"], None, blobs_nb, torch.device("cpu")
            )
            torch.testing.assert_close(hash_b[0], _fake_cpu_feature_hash(res_b[0]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_vit_scaled_mm_linear_cuda_eager_triton_quant(self):
        torch.manual_seed(0)
        for m_tokens in (64, 100):  # 100 exercises m_pad=112 tail pid >= M
            lin = nn.Linear(1152, 4304, bias=True, dtype=torch.bfloat16, device="cuda")
            smm = _VitScaledMmLinear(lin, per_token=True).cuda()
            x = torch.randn(m_tokens, 1152, dtype=torch.bfloat16, device="cuda")
            with torch.inference_mode():
                y_ref = lin(x)
                y_smm = smm(x)
            self.assertEqual(tuple(y_smm.shape), (m_tokens, 4304))
            self.assertTrue(torch.isfinite(y_smm).all())
            cos = F.cosine_similarity(
                y_ref.double().flatten(), y_smm.double().flatten(), dim=0
            )
            self.assertGreater(float(cos.item()), 0.995)


class TestTpVitDpCoordinatorUnwind(unittest.TestCase):
    def test_run_rank_rpc_ipc_unwind_synchronizes_before_lock_release(self):
        events: list[str] = []

        class _TrackingLock:
            def acquire(self, timeout=None):
                events.append("acquire")
                return True

            def release(self):
                events.append("lock_release")

        coordinator = object.__new__(tvd.TpVitCoordinator)
        coordinator.local_device = SimpleNamespace(type="cuda", index=None)
        coordinator._closed = False
        coordinator._rank_locks = {1: _TrackingLock()}
        coordinator._socks = {1: SimpleNamespace(settimeout=lambda *a, **kw: None)}
        coordinator._peer_ipc_bufs = {1: torch.empty(16, dtype=torch.uint8)}

        specs = [
            (
                0,
                {
                    "url": "img://0",
                    "mm_type": int(MMUrlType.IMAGE),
                    "mm_preprocess_config": [-1, -1, -1, -1, -1, -1, -1, [], 30000],
                    "timeout_s": 5.0,
                },
            )
        ]
        fake_resp = {
            "ok": True,
            "items": [{"result": "res_node", "feature_hashes": "hash_node"}],
        }

        def _sync_ok():
            events.append("sync")

        def _sync_fail():
            events.append("sync_fail")
            raise RuntimeError("sync boom")

        # 1. Body raises after first IPC unpack: stream.synchronize() must run before
        # release_inflight and lock.release().
        events.clear()
        with patch.object(tvd, "_send_frame"), patch.object(
            tvd, "_recv_frame", return_value=(fake_resp, [])
        ), patch.object(
            tvd,
            "_unpack_result_tree",
            side_effect=[(torch.ones(1), True), RuntimeError("boom")],
        ), patch.object(
            torch.cuda,
            "current_stream",
            return_value=SimpleNamespace(synchronize=_sync_ok),
        ):
            with self.assertRaisesRegex(RuntimeError, "^boom$"):
                coordinator._run_rank_rpc(
                    rank=1,
                    specs=specs,
                    compute_hashes=True,
                    deadline=time.monotonic() + 10.0,
                    release_inflight=lambda: events.append("release_inflight"),
                )
        self.assertEqual(
            events, ["acquire", "sync", "release_inflight", "lock_release"]
        )

        # 2. If synchronize() also fails during unwind, original body exception wins
        # while release_inflight and lock.release() still execute in order.
        events.clear()
        with patch.object(tvd, "_send_frame"), patch.object(
            tvd, "_recv_frame", return_value=(fake_resp, [])
        ), patch.object(
            tvd,
            "_unpack_result_tree",
            side_effect=[(torch.ones(1), True), RuntimeError("boom")],
        ), patch.object(
            torch.cuda,
            "current_stream",
            return_value=SimpleNamespace(synchronize=_sync_fail),
        ):
            with self.assertRaisesRegex(RuntimeError, "^boom$"):
                coordinator._run_rank_rpc(
                    rank=1,
                    specs=specs,
                    compute_hashes=True,
                    deadline=time.monotonic() + 10.0,
                    release_inflight=lambda: events.append("release_inflight"),
                )
        self.assertEqual(
            events, ["acquire", "sync_fail", "release_inflight", "lock_release"]
        )


if __name__ == "__main__":
    unittest.main()
