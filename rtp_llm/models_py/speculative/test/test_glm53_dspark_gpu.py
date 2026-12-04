"""Real GPU draft execution with small synthetic GLM DSpark weights."""

import socket
import unittest

import torch
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.glm_53_dspark.model import Glm53DSparkModel
from rtp_llm.ops import (
    ActivationType,
    FMHAConfig,
    HWKernelConfig,
    KvCacheDataType,
    ParallelismConfig,
    RopeStyle,
)
from rtp_llm.ops.compute_ops import (
    CacheGroupType,
    KVCache,
    PyAttentionInputs,
    PyModelInputs,
    get_typemeta,
    init_exec_ctx,
)
from rtp_llm.utils.model_weight import W


class Glm53DSparkGpuTest(unittest.TestCase):
    WIDTH = 64
    LAYERS = 2
    PAGE = 64
    BLOCK = 8
    VOCAB = 32

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            raise RuntimeError("this test requires an NVIDIA CUDA GPU")
        props = torch.cuda.get_device_properties(0)
        print(
            f"host={socket.gethostname()} device={props.name} "
            f"cc={props.major}.{props.minor} uuid={getattr(props, 'uuid', 'unknown')}",
            flush=True,
        )
        init_exec_ctx(device_id=0)

    def setUp(self):
        torch.manual_seed(531)
        torch.cuda.manual_seed_all(531)
        self.device = torch.device("cuda", 0)
        self.dtype = torch.bfloat16
        config = ModelConfig()
        config.num_layers = self.LAYERS
        config.hidden_size = self.WIDTH
        config.vocab_size = self.VOCAB
        config.max_seq_len = 128
        config.data_type = "bf16"
        config.layernorm_eps = 1e-5
        config.activation_type = ActivationType.Swiglu
        config.inter_size = 128
        config.qk_norm = True
        config.use_kvcache = True
        config.gen_num_per_cycle = self.BLOCK
        config.dspark_noise_token_id = self.VOCAB - 1
        config.dspark_target_layer_ids = [0, 1, 2]
        config.dspark_sample_from_anchor = True
        config.glm53_dspark_config = {
            "hc_count": 4,
            "block_size": self.BLOCK,
            "conv_group_size": 16,
        }
        attention = config.attn_config
        attention.head_num = 2
        attention.kv_head_num = 1
        attention.size_per_head = self.WIDTH
        attention.tokens_per_block = self.PAGE
        attention.kernel_tokens_per_block = self.PAGE
        attention.kv_cache_dtype = KvCacheDataType.BASE
        attention.is_causal = False
        attention.use_mla = False
        attention.rope_config.style = RopeStyle.Base
        attention.rope_config.dim = self.WIDTH
        attention.rope_config.base = 8_000_000.0
        parallel = ParallelismConfig()
        hardware = HWKernelConfig()
        hardware.use_swizzleA = False
        self.weights = self._weights()
        self.model = Glm53DSparkModel(
            config,
            parallel,
            self.weights,
            max_generate_batch_size=2,
            fmha_config=FMHAConfig(),
            py_hw_kernel_config=hardware,
        )
        self.cache_tensors = [
            torch.zeros(
                3, 2, 1, self.PAGE, self.WIDTH, device=self.device, dtype=self.dtype
            )
            for _ in range(self.LAYERS)
        ]
        cache = KVCache()
        cache.kv_cache_base_by_layer = self.cache_tensors
        cache.layer_group_types = [CacheGroupType.FULL] * self.LAYERS
        cache.seq_size_per_block = self.PAGE
        cache.kernel_seq_size_per_block = self.PAGE
        cache.num_kv_heads = 1
        cache.head_dim = self.WIDTH
        self.model.kv_cache = cache

    def _random(self, *shape, scale=0.03):
        return (torch.randn(*shape, device=self.device) * scale).to(self.dtype)

    def _weights(self):
        weights = ModelWeights(self.LAYERS, str(self.device), self.dtype)
        global_weights = weights.global_weights
        global_weights[W.embedding] = self._random(self.VOCAB, self.WIDTH, scale=0.2)
        global_weights[W.dspark_fc_w] = self._random(3 * self.WIDTH, self.WIDTH)
        global_weights[W.dspark_hidden_norm_gamma] = torch.ones(
            self.WIDTH, device=self.device, dtype=self.dtype
        )

        def mixer(destination, prefix, final=False):
            hyper = 4 * self.WIDTH
            destination[prefix + ".hc_norm.weight"] = self._random(hyper)
            destination[prefix + ".input_mix_weight_down.weight"] = self._random(
                16, hyper
            )
            destination[prefix + ".input_mix_weight_up.weight"] = self._random(
                hyper, 16
            )
            if not final:
                destination[prefix + ".block_inject_weight.weight"] = self._random(
                    4, hyper
                )

        mixer(global_weights, "norm", final=True)
        for index, layer in enumerate(weights.weights):
            layer[W.attn_qkv_w] = self._random(self.WIDTH, 4 * self.WIDTH)
            layer[W.attn_o_w] = self._random(2 * self.WIDTH, self.WIDTH)
            for key in (W.q_ln_gamma, W.k_ln_gamma):
                layer[key] = torch.ones(
                    self.WIDTH, device=self.device, dtype=self.dtype
                )
            layer[W.ffn_w1] = self._random(self.WIDTH, 128)
            layer[W.ffn_w3] = self._random(self.WIDTH, 128)
            layer[W.ffn_w2] = self._random(128, self.WIDTH)
            for name in ("attn_hyper_connection", "mlp_hyper_connection"):
                mixer(layer, f"layers.{index}.{name}")
            for name in ("attention_conv", "mlp_conv"):
                prefix = f"layers.{index}.{name}."
                base = self._random(2, 2, self.WIDTH)
                base[:, 0] += 1
                layer[prefix + "base_kernel"] = base
                layer[prefix + "kernel_projection.weight"] = self._random(
                    16, self.WIDTH, scale=0.003
                )
        return weights

    def _inputs(self, length, prefix, anchors=None, features=None):
        batch = 2
        attn = PyAttentionInputs()
        attn.is_prefill = True
        attn.is_target_verify = anchors is not None
        attn.input_lengths = torch.full((batch,), length, dtype=torch.int32)
        attn.prefix_lengths = torch.full((batch,), prefix, dtype=torch.int32)
        attn.sequence_lengths = torch.empty(0, dtype=torch.int32)
        attn.total_tokens = batch * length
        attn.context_total_kv_length = batch * (prefix + length)
        attn.cu_seqlens = torch.tensor([0, length, 2 * length], dtype=torch.int32)
        attn.cu_seqlens_device = torch.tensor(
            [0, length, 2 * length], device=self.device, dtype=torch.int32
        )
        attn.cu_kv_seqlens_device = torch.tensor(
            [0, prefix + length, 2 * (prefix + length)],
            device=self.device,
            dtype=torch.int32,
        )
        attn.padding_offset = torch.zeros(
            batch * length, device=self.device, dtype=torch.int32
        )
        table = torch.tensor([[1], [2]], dtype=torch.int32)
        attn.kv_cache_block_id = table
        attn.kv_cache_kernel_block_id = table
        attn.kv_cache_block_id_device = table.to(self.device)
        attn.kv_cache_kernel_block_id_device = attn.kv_cache_block_id_device
        attn.combo_position_ids = torch.arange(
            prefix, prefix + length, device=self.device, dtype=torch.int32
        ).repeat(batch)
        attn.dtype = get_typemeta(self.cache_tensors[0])
        tokens = torch.full(
            (batch, length), self.VOCAB - 1, device=self.device, dtype=torch.int32
        )
        if anchors is not None:
            tokens[:, 0] = torch.tensor(anchors, device=self.device, dtype=torch.int32)
        inputs = PyModelInputs(input_ids=tokens.flatten(), attention_inputs=attn)
        if features is not None:
            inputs.input_hiddens = features
        return inputs

    def _propose(self, prefix, anchors=(5, 9)):
        inputs = self._inputs(self.BLOCK, prefix, anchors=anchors)
        position_snapshot = inputs.attention_inputs.combo_position_ids.clone()
        # Exercise factory dispatch and all actual kernels; no FMHA/linear mocks.
        fmha = self.model.prepare_fmha_impl(inputs)
        print(f"draft_backend={type(fmha).__name__}", flush=True)
        outputs = self.model.forward_propose(inputs, fmha).hidden_states
        torch.cuda.synchronize()
        self.assertEqual(outputs.shape, (2 * self.BLOCK, self.WIDTH))
        self.assertTrue(torch.isfinite(outputs).all().item())
        torch.testing.assert_close(
            inputs.attention_inputs.combo_position_ids,
            position_snapshot,
            rtol=0,
            atol=0,
        )
        return outputs.clone()

    @torch.inference_mode()
    def test_two_rounds_replace_scratch_preserve_prefix_and_isolate_requests(self):
        features = self._random(6, 3 * self.WIDTH, scale=0.3)
        self.model.forward_commit(self._inputs(3, 0, features=features))
        committed = [cache[1:3, :, :, :3].clone() for cache in self.cache_tensors]
        first = self._propose(3)
        self.assertGreater(first.float().abs().max().item(), 0)
        for cache, expected in zip(self.cache_tensors, committed):
            torch.testing.assert_close(cache[1:3, :, :, :3], expected, rtol=0, atol=0)
        scratch = [cache[1:3, :, :, 3:5].clone() for cache in self.cache_tensors]

        new_features = self._random(4, 3 * self.WIDTH, scale=0.4)
        self.model.forward_commit(self._inputs(2, 3, features=new_features))
        for cache, before, prefix in zip(self.cache_tensors, scratch, committed):
            self.assertFalse(torch.equal(cache[1:3, :, :, 3:5], before))
            torch.testing.assert_close(cache[1:3, :, :, :3], prefix, rtol=0, atol=0)
        extended = [cache[1:3, :, :, :5].clone() for cache in self.cache_tensors]
        second = self._propose(5, anchors=(7, 11))
        for cache, prefix in zip(self.cache_tensors, extended):
            torch.testing.assert_close(cache[1:3, :, :, :5], prefix, rtol=0, atol=0)

        # Changing request zero's query must not affect request one's output or
        # cached context. The batch shape and all request-one inputs stay fixed.
        changed = self._propose(5, anchors=(13, 11))
        torch.testing.assert_close(
            changed[self.BLOCK :], second[self.BLOCK :], rtol=0, atol=0
        )
        self.assertFalse(torch.equal(changed[: self.BLOCK], second[: self.BLOCK]))
        for cache, prefix in zip(self.cache_tensors, extended):
            torch.testing.assert_close(cache[1:3, :, :, :5], prefix, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
