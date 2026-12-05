"""K3 fused RoPE correctness and warmup across token counts."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

RESULT_PREFIX = "K3_ROPE_JIT_RESULT="


def _reference_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    rotated = pairs * freqs[:, None, :]
    return torch.view_as_real(rotated).flatten(-2).to(x.dtype)


class KimiK3RopeCpuTest(unittest.TestCase):

    def test_unsupported_cpu_input_falls_back(self) -> None:
        from rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_rope_triton import (
            maybe_fused_apply_rope,
        )

        q = torch.zeros(2, 1, 8)
        freqs = torch.ones(2, 4, dtype=torch.complex64)
        self.assertIsNone(maybe_fused_apply_rope(q, q, freqs))


class KimiK3RopeTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "kimi_k3_rope_test requires a CUDA worker; check GPU routing"
            )

    def test_fused_qk_matches_complex_rotation(self) -> None:
        from rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_rope_triton import (
            maybe_fused_apply_rope,
        )

        torch.manual_seed(11)
        for length, heads, width in (
            (1, 1, 8),
            (64, 12, 72),
            (64, 12, 128),
            (257, 5, 64),
        ):
            with self.subTest(shape=(length, heads, width)):
                q = torch.randn(
                    length, heads, width, device="cuda", dtype=torch.bfloat16
                )
                k = torch.randn_like(q)
                angles = torch.randn(length, width // 2, device="cuda")
                freqs = torch.polar(torch.ones_like(angles), angles)
                fused = maybe_fused_apply_rope(q, k, freqs)
                self.assertIsNotNone(fused)
                q_out, k_out = fused
                torch.testing.assert_close(
                    q_out, _reference_rope(q, freqs), rtol=0.02, atol=0.02
                )
                torch.testing.assert_close(
                    k_out, _reference_rope(k, freqs), rtol=0.02, atol=0.02
                )


def run_warmup_rope(dtype_name: str) -> None:
    import triton

    from rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_rope_triton import (
        maybe_fused_apply_rope,
        warmup_kimi_k3_vit_rope,
    )
    from rtp_llm.utils.warmup import configure_warmup

    if not torch.cuda.is_available():
        raise RuntimeError("K3 vision RoPE JIT probe requires CUDA")
    configure_warmup(True, True)
    torch.manual_seed(31)
    heads, head_dim = 12, 128
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map[dtype_name]
    # Match MoonViT's real projection and view/unbind layout without loading a
    # vision checkpoint or running attention over a large image.
    layer = torch.nn.Module()
    layer.num_heads, layer.head_dim = heads, head_dim
    layer.wqkv = torch.nn.Linear(
        heads * head_dim, 3 * heads * head_dim, device="cuda", dtype=dtype
    )
    hits = []
    with torch.inference_mode(), triton.knobs.compilation.scope():
        triton.knobs.compilation.listener = lambda *, cache_hit, **_: hits.append(
            cache_hit
        )
        warmup_kimi_k3_vit_rope(SimpleNamespace(vision_tower=layer))
        warmup_compilations = hits.count(False)
        requests = []
        for tokens in (7, 128, 257):
            hidden = torch.randn((tokens, heads * head_dim), device="cuda", dtype=dtype)
            qkv = layer.wqkv(hidden).view(tokens, 3, heads, head_dim)
            q, k, _ = qkv.unbind(1)
            angles = torch.randn((tokens, head_dim // 2), device="cuda")
            freqs = torch.polar(torch.ones_like(angles), angles)
            hits.clear()
            result = maybe_fused_apply_rope(q, k, freqs)
            if result is None:
                raise AssertionError("the warmed K3 RoPE layout fell back to eager")
            for actual, source in zip(result, (q, k)):
                torch.testing.assert_close(
                    actual,
                    _reference_rope(source, freqs).to(dtype),
                    rtol=0.02,
                    atol=0.02,
                )
            requests.append({"tokens": tokens, "compilations": hits.count(False)})
    torch.cuda.synchronize()
    print(
        RESULT_PREFIX
        + json.dumps({"warmup_compilations": warmup_compilations, "requests": requests})
    )


class KimiK3RopeJitCacheTest(unittest.TestCase):

    def test_warmup_reuses_production_layout_across_token_counts(self) -> None:
        for dtype in ("bfloat16", "float16"):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as temporary:
                with mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": temporary}):
                    report = self._run_worker("--warmup-worker", dtype)
                print(f"K3 RoPE warmup {dtype}: {json.dumps(report, sort_keys=True)}")
                self.assertGreater(report["warmup_compilations"], 0)
                self.assertEqual(
                    report["requests"],
                    [
                        {"tokens": 7, "compilations": 0},
                        {"tokens": 128, "compilations": 0},
                        {"tokens": 257, "compilations": 0},
                    ],
                )

    def _run_worker(self, *arguments: str) -> dict:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), *arguments],
            env=env,
            text=True,
            capture_output=True,
            timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        reports = [
            line[len(RESULT_PREFIX) :]
            for line in result.stdout.splitlines()
            if line.startswith(RESULT_PREFIX)
        ]
        self.assertEqual(len(reports), 1, result.stdout + result.stderr)
        return json.loads(reports[0])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--warmup-worker":
        run_warmup_rope(sys.argv[2])
    else:
        unittest.main()
