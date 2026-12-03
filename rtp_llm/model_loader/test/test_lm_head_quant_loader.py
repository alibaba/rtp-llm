import contextlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory import ModelFactory, _is_target_quant_eligible_for_draft_lm_head
from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.model_loader.weight_manager import WeightManager
from rtp_llm.models.base_model import BaseModel
from rtp_llm.ops import HWKernelConfig, MoeConfig, ParallelismConfig, RoleType, SpeculativeType, TaskType
from rtp_llm.utils.model_weight import W


class _FakeModelLoader:
    _is_prefill_role = staticmethod(ModelLoader._is_prefill_role)
    _maybe_quantize_lm_head = ModelLoader._maybe_quantize_lm_head
    _load_dynamic_weights = ModelLoader._load_dynamic_weights
    _apply_loaded_shapes = ModelLoader._apply_loaded_shapes

    def __init__(self, model_config, load_config=None, role_type=RoleType.PDFUSION):
        self.model_config, self._task_type, self._global_weight_aliases = model_config, TaskType.LANGUAGE_MODEL, {}
        self._lm_head_quant_source, self.force_clean_called = None, 0
        self._load_config = load_config or SimpleNamespace(tp_size=1, embedding_tp_size=1, lm_head_tp_size=1, database=None)
        self._weights_info = SimpleNamespace(model_config=model_config, role_type=role_type, create_dynamic_weights=lambda: [])

    def is_global_weight_local(self, name):
        return True

    def force_clean_cuda_memory(self):
        self.force_clean_called += 1


class LmHeadQuantLoaderTest(unittest.TestCase):
    def test_target_quant_eligibility(self):
        for algo, bits, gs, exp in (("fp8", 8, 128, True), ("w4a8_int4_per_channel", 4, 32, True), ("modelopt_fp4", 4, 16, True)):
            cfg = ModelConfig()
            cfg.quant_algo.setQuantAlgo(algo, bits, gs)
            self.assertEqual(_is_target_quant_eligible_for_draft_lm_head(cfg), exp)
        cfg_plain = ModelConfig()
        cfg_plain.quantization = ""
        self.assertFalse(_is_target_quant_eligible_for_draft_lm_head(cfg_plain))

    def test_propose_policy_and_maybe_quantize_lm_head(self):
        base = ModelConfig()
        base.model_type, base.max_seq_len, base.num_layers, base.quantization = "qwen_3", 2048, 4, "FP8_PER_BLOCK"
        base.quant_algo.setQuantAlgo("fp8", 8, 128)
        propose = ModelConfig()
        propose.model_type, propose.hidden_size, propose.vocab_size = "qwen35_dense_mtp", 128, 256
        fake_cls = SimpleNamespace(_create_config=lambda _c: propose, _apply_kv_cache_config=lambda _m, _k: None, _post_build_model_config=lambda _m: None)
        ma = SimpleNamespace(tokenizer_path="", act_type="bf16", enable_fp32_lm_head=False)
        ec = SimpleNamespace(
            sp_config=SimpleNamespace(type=SpeculativeType.MTP, checkpoint_path="/tmp/fake_draft", model_type="qwen35_dense_mtp", quantization="", act_type="bf16"),
            parallelism_config=SimpleNamespace(tp_size=1), kv_cache_config=SimpleNamespace(), profiling_debug_logging_config=SimpleNamespace(),
        )

        def _build_mc(model_config, model_args, **_k):
            model_config.enable_fp32_lm_head = bool(model_args.enable_fp32_lm_head)

        with patch.object(ModelFactory, "get_model_cls", return_value=fake_cls), patch("rtp_llm.model_factory.build_model_config", side_effect=_build_mc):
            self.assertTrue(ModelFactory.create_propose_model_config(ec, base, ma).quantize_draft_lm_head)
            ma.enable_fp32_lm_head, propose.quantize_draft_lm_head = True, False
            self.assertFalse(ModelFactory.create_propose_model_config(ec, base, ma).quantize_draft_lm_head)
            ma.enable_fp32_lm_head = False
            base.model_type, propose.model_type = "deepseek_v4", "deepseek_v4_mtp"
            self.assertFalse(ModelFactory.create_propose_model_config(ec, base, ma).quantize_draft_lm_head)

        cuda_lm = MagicMock(spec=torch.Tensor, is_cuda=True, dtype=torch.bfloat16, shape=(16, 16))
        cuda_lm.dim.return_value = 2
        fake_q, fake_s = torch.ones((16, 16), dtype=torch.float8_e4m3fn), torch.ones((1, 16), dtype=torch.float32)
        mc = ModelConfig()
        mc.is_mtp, mc.enable_fp32_lm_head, mc.quantize_lm_head_fp8 = False, False, True
        loader, w = _FakeModelLoader(mc, role_type=RoleType.PDFUSION), ModelWeights(num_layers=0, device="cpu", dtype=torch.bfloat16)
        with patch("rtp_llm.model_loader.loader.is_cuda", return_value=True), patch(
            "rtp_llm.models_py.modules.factory.linear.lm_head_quant.maybe_quantize_lm_head", return_value=(fake_q.clone(), fake_s.clone(), "rowwise FP8")
        ) as mq:
            loader._maybe_quantize_lm_head(w, cuda_lm)
            mq.assert_called_once_with(cuda_lm, prefer_w4a8_mxfp4=False, allow_fp8=True)
            self.assertTrue(w.get_global_weight(W.lm_head)._rtp_requires_restart_for_update)

        mc_v4 = ModelConfig()
        mc_v4.model_type, mc_v4.is_mtp, mc_v4.enable_fp32_lm_head, mc_v4.quantize_lm_head_fp8 = "deepseek_v4", False, False, True
        loader_v4, w_v4 = _FakeModelLoader(mc_v4, role_type=RoleType.PDFUSION), ModelWeights(num_layers=0, device="cpu", dtype=torch.bfloat16)
        with patch("rtp_llm.model_loader.loader.is_cuda", return_value=True), patch(
            "rtp_llm.models_py.modules.factory.linear.lm_head_quant.maybe_quantize_lm_head"
        ) as mq_v4:
            loader_v4._maybe_quantize_lm_head(w_v4, cuda_lm)
            mq_v4.assert_not_called()
            self.assertIs(w_v4.get_global_weight(W.lm_head), cuda_lm)

        loader_pre, w_pre = _FakeModelLoader(mc, role_type=RoleType.PREFILL), ModelWeights(num_layers=0, device="cpu", dtype=torch.bfloat16)
        with patch("rtp_llm.model_loader.loader.is_cuda", return_value=True), patch(
            "rtp_llm.models_py.modules.factory.linear.lm_head_quant.maybe_quantize_lm_head"
        ) as mq_pre:
            loader_pre._maybe_quantize_lm_head(w_pre, cuda_lm)
            mq_pre.assert_not_called()

    def test_dynamic_weights_sp_fingerprint_and_restart_guard(self):
        mc = ModelConfig()
        mc.normalize_lm_head_weight, mc.logit_scale, mc.enable_fp32_lm_head = False, 2.0, True
        src = torch.ones(4, 4, dtype=torch.bfloat16)
        loader_src = _FakeModelLoader(mc)
        loader_src._lm_head_quant_source = src
        w_src = ModelWeights(num_layers=0, device="cpu", dtype=torch.bfloat16)
        loader_src._load_dynamic_weights(w_src, "cpu")
        torch.testing.assert_close(w_src.get_global_weight(W.lm_head), src * 2.0, rtol=0, atol=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            mc_fp = ModelConfig()
            mc_fp.model_type, mc_fp.ckpt_path, mc_fp.quantize_lm_head_fp8, mc_fp.quantize_draft_lm_head, mc_fp.enable_fp32_lm_head, mc_fp.phy2log_path = (
                "qwen35_dense_mtp", tmpdir, True, False, False, ""
            )
            fake_m = SimpleNamespace(
                model_config=mc_fp, parallelism_config=ParallelismConfig(), hw_kernel_config=HWKernelConfig(), moe_config=MoeConfig(),
                load_method="auto", merge_lora=False, moe_pure_tp_preshard=False, _weight_alias_names=(),
                model_weights_loader=SimpleNamespace(weights_info=SimpleNamespace(resident_weights_env_vars=())),
            )
            fp0 = BaseModel._resident_fingerprint(fake_m)
            mc_fp.quantize_draft_lm_head = True
            self.assertNotEqual(fp0, BaseModel._resident_fingerprint(fake_m))

        class _DummyAW:
            def __init__(self, name):
                self.name = name
            def update(self, tensor, device, load_config=None):
                return tensor

        weights = ModelWeights(num_layers=0, device="cpu", dtype=torch.bfloat16)
        lm_t = torch.ones((4, 4), dtype=torch.float8_e4m3fn)
        lm_t._rtp_requires_restart_for_update = True
        weights.set_global_weight(W.lm_head, lm_t)
        fake_loader = SimpleNamespace(
            _model_weights_info=SimpleNamespace(layer_weights=[], weights=[_DummyAW(W.lm_head), _DummyAW(W.embedding)]),
            get_load_config=lambda: SimpleNamespace(num_layers=0, layer_range=[]), is_global_weight_local=lambda _n: True,
        )
        fake_shm = MagicMock()
        fake_shm.build_from_meta.return_value = torch.ones((4, 4), dtype=torch.bfloat16)
        with (
            patch("rtp_llm.model_loader.weight_manager.torch.cuda.Stream"),
            patch("rtp_llm.model_loader.weight_manager.torch.cuda.stream", side_effect=lambda *_a, **_kw: contextlib.nullcontext()),
            patch("rtp_llm.model_loader.weight_manager.SharedMemoryIPCHelper", return_value=fake_shm),
            patch("rtp_llm.model_loader.weight_manager.SharedMemIpcMeta.decode", return_value="meta"),
        ):
            mgr = WeightManager("cpu", weights, fake_loader)
            with self.assertRaisesRegex(PermissionError, "requires a service restart to update"):
                mgr.update({"name": "lm_head.weight", "method": "shm", "desc": "x"})
            weights.set_global_weight(W.embedding, torch.zeros((4, 4), dtype=torch.bfloat16))
            mgr.update({"name": "embed_tokens.weight", "method": "shm", "desc": "x"})
            torch.testing.assert_close(weights.get_global_weight(W.embedding), torch.ones((4, 4), dtype=torch.bfloat16))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_lm_head_quantization_reclaims_bf16_memory(self):
        mc = ModelConfig()
        mc.is_mtp, mc.enable_fp32_lm_head, mc.quantize_lm_head_fp8, mc.normalize_lm_head_weight, mc.logit_scale = False, False, True, False, 1.0
        loader = _FakeModelLoader(mc, role_type=RoleType.DECODE)
        weights = ModelWeights(num_layers=0, device="cuda:0", dtype=torch.bfloat16)
        weights.set_global_weight(W.lm_head, torch.randn((2048, 256), device="cuda:0", dtype=torch.bfloat16))
        loader._load_dynamic_weights(weights, "cuda:0")
        self.assertIsNotNone(weights.get_global_weight_or_none(W.lm_head_s))
        self.assertTrue(weights.get_global_weight(W.lm_head)._rtp_requires_restart_for_update)


if __name__ == "__main__":
    unittest.main()
