import random
from types import SimpleNamespace
from typing import Dict, Optional
from unittest import SkipTest, TestCase, main, mock, skipIf

import torch

device = torch.device("cuda")

import deep_gemm


def check_cuda_version() -> bool:
    """Check if CUDA version is >= 12.9"""
    try:
        cuda_version = torch.version.cuda
        if cuda_version is None:
            return False
        major, minor = map(int, cuda_version.split(".")[:2])
        return (major, minor) >= (12, 9)
    except Exception:
        return False


CUDA_VERSION_OK = check_cuda_version()
SKIP_REASON = "CUDA version must be >= 12.9 for this test"
CUDA_VERSION_OK = False

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.modules.base.cuda import indexer_op as indexer_op_module
from rtp_llm.ops.compute_ops import PyAttentionInputs, rtp_llm_ops
from rtp_llm.utils.model_weight import W

# Only import these modules if CUDA version is >= 12.9
if CUDA_VERSION_OK:
    from rtp_llm.models_py.modules.hybrid.indexer import Indexer
    from rtp_llm.models_py.modules.hybrid.test.indexer_ref import (
        IndexerRef,
        _ref_torch_transform_ragged_impl,
    )


class PagedMqaContextLensCompatibilityTest(TestCase):
    def setUp(self):
        indexer_op_module._paged_mqa_context_lens_dim = None

    def tearDown(self):
        indexer_op_module._paged_mqa_context_lens_dim = None

    def _fake_deep_gemm(self, expected_dim: int):
        metadata_calls = []
        logits_calls = []

        def get_metadata(context_lens, block_kv, num_sms):
            metadata_calls.append(context_lens.dim())
            return torch.tensor([context_lens.dim(), block_kv, num_sms])

        def paged_logits(
            q,
            kv_cache,
            weights,
            context_lens,
            block_table,
            schedule_metadata,
            max_context_len,
            clean_logits,
        ):
            logits_calls.append(context_lens.dim())
            if context_lens.dim() != expected_dim:
                raise RuntimeError(f"expected {expected_dim}D context_lens")
            self.assertEqual(context_lens.shape, q.shape[:expected_dim])
            return torch.tensor([context_lens.dim(), max_context_len])

        return SimpleNamespace(
            get_num_sms=lambda: 80,
            get_paged_mqa_logits_metadata=get_metadata,
            fp8_paged_mqa_logits=paged_logits,
            metadata_calls=metadata_calls,
            logits_calls=logits_calls,
        )

    def _run_compat(self):
        context_lens = torch.tensor([7, 11], dtype=torch.int32)
        return indexer_op_module._fp8_paged_mqa_logits_compat(
            q=torch.empty((context_lens.numel(), 1, 32, 128), dtype=torch.float8_e4m3fn),
            kv_cache=torch.empty(0),
            weights=torch.empty(0),
            context_lens=context_lens,
            block_table=torch.empty(0),
            block_kv=64,
            max_context_len=4096,
        )

    def test_new_deep_gemm_uses_2d_context_lens(self):
        fake_deep_gemm = self._fake_deep_gemm(expected_dim=2)
        with mock.patch.object(indexer_op_module, "deep_gemm", fake_deep_gemm):
            logits = self._run_compat()

        self.assertEqual(logits.tolist(), [2, 4096])
        self.assertEqual(fake_deep_gemm.metadata_calls, [2])
        self.assertEqual(fake_deep_gemm.logits_calls, [2])

    def test_restored_legacy_kernel_uses_its_own_metadata(self):
        fake_deep_gemm = self._fake_deep_gemm(expected_dim=2)
        legacy_metadata = mock.Mock(wraps=fake_deep_gemm.get_paged_mqa_logits_metadata)
        fake_deep_gemm.get_legacy_paged_mqa_logits_metadata = legacy_metadata
        fake_deep_gemm.get_paged_mqa_logits_metadata = mock.Mock(
            side_effect=AssertionError("MX metadata cannot schedule legacy MQA")
        )
        with mock.patch.object(
            indexer_op_module, "deep_gemm", fake_deep_gemm
        ), mock.patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
            logits = self._run_compat()

        self.assertEqual(logits.tolist(), [2, 4096])
        legacy_metadata.assert_called_once()
        fake_deep_gemm.get_paged_mqa_logits_metadata.assert_not_called()

    def test_restored_legacy_kernels_keep_fallback_on_unsupported_gpus(self):
        for major in (8, 12):
            with self.subTest(major=major):
                backend = self._fake_deep_gemm(expected_dim=2)
                backend.fp8_mqa_logits = mock.Mock()
                backend.fp8_paged_mqa_logits = mock.Mock()
                backend.get_legacy_paged_mqa_logits_metadata = mock.Mock()
                with mock.patch.object(
                    indexer_op_module, "deep_gemm", backend
                ), mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(major, 0)
                ), mock.patch.object(
                    indexer_op_module, "legacy_fp8_mqa_logits", return_value="dense"
                ) as dense, mock.patch.object(
                    indexer_op_module,
                    "legacy_fp8_paged_mqa_logits",
                    return_value="paged",
                ) as paged:
                    self.assertEqual(
                        indexer_op_module._fp8_mqa_logits_compat(torch.empty(0)),
                        "dense",
                    )
                    self.assertEqual(self._run_compat(), "paged")
                dense.assert_called_once()
                paged.assert_called_once()
                backend.fp8_mqa_logits.assert_not_called()
                backend.fp8_paged_mqa_logits.assert_not_called()
                backend.get_legacy_paged_mqa_logits_metadata.assert_not_called()

    def test_old_deep_gemm_falls_back_to_1d_and_caches_layout(self):
        fake_deep_gemm = self._fake_deep_gemm(expected_dim=1)
        with mock.patch.object(indexer_op_module, "deep_gemm", fake_deep_gemm):
            first_logits = self._run_compat()
            second_logits = self._run_compat()

        self.assertEqual(first_logits.tolist(), [1, 4096])
        self.assertEqual(second_logits.tolist(), [1, 4096])
        self.assertEqual(fake_deep_gemm.metadata_calls, [2, 1, 1])
        self.assertEqual(fake_deep_gemm.logits_calls, [2, 1, 1])

    def test_cache_update_during_probe_does_not_prevent_fallback(self):
        fake_deep_gemm = self._fake_deep_gemm(expected_dim=1)
        get_metadata = fake_deep_gemm.get_paged_mqa_logits_metadata

        def get_metadata_with_cache_update(context_lens, block_kv, num_sms):
            # Simulate another call caching its successful 1D layout mid-probe.
            indexer_op_module._paged_mqa_context_lens_dim = 1
            return get_metadata(context_lens, block_kv, num_sms)

        fake_deep_gemm.get_paged_mqa_logits_metadata = get_metadata_with_cache_update
        with mock.patch.object(indexer_op_module, "deep_gemm", fake_deep_gemm):
            logits = self._run_compat()

        self.assertEqual(logits.tolist(), [1, 4096])
        self.assertEqual(fake_deep_gemm.metadata_calls, [2, 1])
        self.assertEqual(fake_deep_gemm.logits_calls, [2, 1])
        self.assertEqual(indexer_op_module._paged_mqa_context_lens_dim, 1)

    def test_cached_layout_error_is_propagated_without_probing(self):
        fake_deep_gemm = self._fake_deep_gemm(expected_dim=1)
        indexer_op_module._paged_mqa_context_lens_dim = 2
        with mock.patch.object(indexer_op_module, "deep_gemm", fake_deep_gemm):
            with self.assertRaisesRegex(RuntimeError, "expected 1D context_lens"):
                self._run_compat()

        self.assertEqual(fake_deep_gemm.metadata_calls, [2])
        self.assertEqual(fake_deep_gemm.logits_calls, [2])
        self.assertEqual(indexer_op_module._paged_mqa_context_lens_dim, 2)


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def assert_equal(
    score: torch.Tensor,
    indices_ref: torch.Tensor,
    indices_our: torch.Tensor,
    bs: int,
    k: int,
    seq_len: int,
    topk_indices_offset: Optional[torch.Tensor] = None,
    max_permit_error: int = 0,
):
    indices_our_cpu = indices_our.cpu().tolist()
    indices_ref_cpu = indices_ref.cpu().tolist()

    wrong_values = 0
    for i in range(bs):
        indices_ref_set_i = set(indices_ref_cpu[i])
        indices_our_set_i = set(indices_our_cpu[i])
        more = indices_our_set_i - indices_ref_set_i
        less = indices_ref_set_i - indices_our_set_i
        offset = topk_indices_offset[i].item() if topk_indices_offset is not None else 0
        if len(more) > 0 or len(less) > 0:
            # check whether more values are the same with less values
            # if so, either one is acceptable, since their values are the same
            more_values = sorted(score[i, idx - offset].item() for idx in more)
            less_values = sorted(score[i, idx - offset].item() for idx in less)
            if more_values != less_values:
                wrong_values += len(more)
                print(
                    f"{bs=}, {k=}, {seq_len=}, {i=}, {more=}, {less=} failed, with {more_values=}, {less_values=}"
                )
        assert wrong_values <= max_permit_error, f"{wrong_values=}, {max_permit_error=}"


class MockKVCache:
    """Mock KVCache for testing."""

    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        kv_lora_rank: int,
        rope_head_dim: int,
        tokens_per_block: int,
        device: str = "cuda",
    ):
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.kv_lora_rank = kv_lora_rank
        self.rope_head_dim = rope_head_dim
        self.tokens_per_block = tokens_per_block
        self.device = device

        # Calculate indexer size (matches implementation)
        index_head_dim = 128
        # TODO: 确认为啥？
        indexer_size = index_head_dim + 4

        # Create mock kv_cache_base
        num_blocks = (max_seq_len + tokens_per_block - 1) // tokens_per_block
        total_tokens = num_blocks * batch_size
        cache_dim = indexer_size

        self.kv_scale_base = torch.randn(
            total_tokens,
            tokens_per_block,
            cache_dim,
            dtype=torch.bfloat16,
            device=device,
        ).to(torch.float8_e4m3fn)


@skipIf(not CUDA_VERSION_OK, SKIP_REASON)
class IndexerTest(TestCase):
    """Test suite for Indexer module."""

    BATCH_SIZES = [1, 2]
    SEQ_LENS = [64, 128]
    PAGE_SIZES = [64]

    def setUp(self) -> None:
        """Set up test environment."""
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        torch.set_default_device(device)
        set_seed(42)

    def _create_test_config(self, hidden_size: int = 7168) -> ModelConfig:
        """Create a test configuration for Indexer."""
        config = ModelConfig()
        config.attn_config.head_num = 128
        config.max_seq_len = 2048
        config.hidden_size = hidden_size

        # MLA-specific config
        config.attn_config.q_lora_rank = 1536
        config.attn_config.rope_head_dim = 64
        config.attn_config.tokens_per_block = 64
        config.attn_config.use_mla = True

        # Indexer-specific config
        config.attn_config.indexer_head_num = 64
        config.attn_config.indexer_head_dim = 128
        config.attn_config.indexer_topk = 2048

        config.quant_config = None
        config.layernorm_eps = 1e-6

        return config

    def _create_test_weights(self, config: ModelConfig) -> Dict[str, torch.Tensor]:
        """Create test weights for Indexer."""
        weights = {}

        # Indexer wq_b weights
        weights[W.mla_indexer_qb_w] = torch.randn(
            config.attn_config.q_lora_rank,
            config.attn_config.indexer_head_num * config.attn_config.indexer_head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        # Indexer wk weights
        weights[W.mla_indexer_k_w] = torch.randn(
            config.hidden_size,
            config.attn_config.indexer_head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        # Indexer k_norm weights
        weights[W.mla_indexer_k_norm_w] = torch.randn(
            config.attn_config.indexer_head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        weights[W.mla_indexer_k_norm_b] = torch.randn(
            config.attn_config.indexer_head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

        # Indexer weights_proj weights
        weights[W.mla_indexer_weights_proj_w] = torch.randn(
            config.hidden_size,
            config.attn_config.indexer_head_num,
            dtype=torch.float32,
            device=device,
        )

        # Rotary embedding cos/sin cache
        max_seq_len = config.max_seq_len
        rope_dim = config.attn_config.rope_head_dim
        cos_sin_cache = torch.randn(
            max_seq_len,
            rope_dim,
            dtype=torch.float32,
            device=device,
        )
        weights[W.rope_cos_sin_cache] = cos_sin_cache

        return weights

    def _create_attention_inputs(
        self, batch_size: int, seq_len: int, is_prefill: bool = True
    ) -> PyAttentionInputs:
        """Create mock attention inputs."""
        attn_inputs = PyAttentionInputs()
        attn_inputs.is_prefill = is_prefill

        if is_prefill:
            # Prefill mode
            input_lengths = torch.tensor(
                [seq_len] * batch_size, dtype=torch.int32, device=torch.device("cpu")
            )
            attn_inputs.input_lengths = input_lengths
            attn_inputs.sequence_lengths = torch.tensor(
                [], dtype=torch.int32, device=torch.device("cpu")
            )

            # cu_seqlens: [0, seq_len, 2*seq_len, ...]
            cu_seqlens = torch.arange(
                0,
                (batch_size + 1) * seq_len,
                seq_len,
                dtype=torch.int32,
                device=device,
            )
            attn_inputs.cu_seqlens_device = cu_seqlens
            attn_inputs.cu_kv_seqlens_device = cu_seqlens

            # Create kv_cache_block_id
            page_size = 64
            num_pages = (seq_len + page_size - 1) // page_size
            kv_cache_block_id = torch.zeros(
                [batch_size, num_pages],
                dtype=torch.int32,
                device=torch.device("cpu"),
            )
            for i in range(batch_size):
                kv_cache_block_id[i, :] = torch.arange(
                    i * num_pages,
                    (i + 1) * num_pages,
                    dtype=torch.int32,
                )
            attn_inputs.kv_cache_block_id = kv_cache_block_id
            attn_inputs.kv_cache_block_id_device = kv_cache_block_id.to(device)
            attn_inputs.kv_cache_kernel_block_id = kv_cache_block_id
            attn_inputs.kv_cache_kernel_block_id_device = kv_cache_block_id.to(device)
        else:
            # Decode mode
            sequence_lengths = torch.tensor(
                [seq_len] * batch_size, dtype=torch.int32, device=torch.device("cpu")
            )
            attn_inputs.sequence_lengths = sequence_lengths
            attn_inputs.input_lengths = torch.tensor(
                [], dtype=torch.int32, device=torch.device("cpu")
            )

            # In decode mode, cu_seqlens is just [0, 1, 2, ..., batch_size]
            cu_seqlens = torch.arange(
                0,
                batch_size + 1,
                dtype=torch.int32,
                device=device,
            )
            attn_inputs.cu_seqlens_device = cu_seqlens
            attn_inputs.decode_cu_seqlens_device = cu_seqlens

            # Create kv_cache_block_id for decode
            page_size = 64
            num_pages = (seq_len + 1 + page_size - 1) // page_size
            kv_cache_block_id = torch.zeros(
                [batch_size, num_pages],
                dtype=torch.int32,
                device=torch.device("cpu"),
            )
            for i in range(batch_size):
                kv_cache_block_id[i, :] = torch.arange(
                    i * num_pages,
                    (i + 1) * num_pages,
                    dtype=torch.int32,
                )
            attn_inputs.kv_cache_block_id = kv_cache_block_id
            attn_inputs.kv_cache_block_id_device = kv_cache_block_id.to(device)
            attn_inputs.kv_cache_kernel_block_id = kv_cache_block_id
            attn_inputs.kv_cache_kernel_block_id_device = kv_cache_block_id.to(device)

        attn_inputs.prefix_lengths = torch.zeros(
            batch_size, dtype=torch.int32, device=torch.device("cpu")
        )

        return attn_inputs

    def _run_indexer_forward_test(
        self, batch_size: int, seq_len: int, is_prefill: bool
    ):
        """Helper method to run full forward test."""
        config = self._create_test_config()
        weights = self._create_test_weights(config)

        indexer = Indexer(
            attn_config=config.attn_config,
            weights=weights,
            global_weights=weights,
            layer_idx=0,
            layernorm_eps=config.layernorm_eps,
            quant_config=config.quant_config,
            scale_fmt="ue8m0",
        )
        indexer_ref = IndexerRef(
            attn_config=config.attn_config,
            weights=weights,
            layer_idx=0,
            layernorm_eps=config.layernorm_eps,
            quant_config=config.quant_config,
        )

        # Create inputs
        attn_inputs = self._create_attention_inputs(batch_size, seq_len, is_prefill)
        fmha_params = rtp_llm_ops.prepare_sparse_mla_params(
            attn_inputs, config.attn_config.tokens_per_block
        )
        try:
            get_metadata = deep_gemm.get_legacy_paged_mqa_logits_metadata
        except AttributeError:
            get_metadata = None
        if get_metadata is None:
            get_metadata = deep_gemm.get_paged_mqa_logits_metadata
        fmha_params.schedule_metadata = get_metadata(
            fmha_params.kvlen_d.view(-1, 1),
            config.attn_config.tokens_per_block,
            deep_gemm.get_num_sms(),
        )
        indexer_ref.prepare(attn_inputs)

        # Create KV cache
        kv_cache = MockKVCache(
            batch_size=batch_size,
            max_seq_len=seq_len,
            kv_lora_rank=config.attn_config.kv_lora_rank,
            rope_head_dim=config.attn_config.rope_head_dim,
            tokens_per_block=config.attn_config.tokens_per_block,
            device=device,
        )

        # Create input tensors
        if not is_prefill:
            seq_len = 1

        hidden_states = torch.randn(
            batch_size * seq_len,
            config.hidden_size,
            dtype=torch.bfloat16,
            device=device,
        )
        q_lora = torch.randn(
            batch_size * seq_len,
            config.attn_config.q_lora_rank,
            dtype=torch.bfloat16,
            device=device,
        )
        result_ref, score, topk_indices_offset = indexer_ref(
            x=hidden_states,
            qr=q_lora,
            kv_cache=kv_cache,
        )
        result = indexer(
            hidden_states=hidden_states.view(-1, config.hidden_size),
            q_lora=q_lora.view(-1, config.attn_config.q_lora_rank),
            kv_cache=kv_cache,
            params=fmha_params,
        )

        dst_page_table_our = torch.sort(result, dim=-1).values
        dst_page_table_ref = torch.sort(result_ref, dim=-1).values

        if is_prefill:
            assert_equal(
                score,
                dst_page_table_ref,
                dst_page_table_our,
                batch_size * seq_len,
                config.attn_config.indexer_topk,
                seq_len,
                topk_indices_offset,
                max_permit_error=5,
            )
        else:
            assert_equal(
                score,
                dst_page_table_ref,
                dst_page_table_our,
                batch_size,
                config.attn_config.indexer_topk,
                seq_len,
                max_permit_error=5,
            )

    def test_forward_prefill_mode(self):
        self._run_indexer_forward_test(batch_size=2, seq_len=4096, is_prefill=True)

    def test_forward_decode_mode(self):
        self._run_indexer_forward_test(batch_size=2, seq_len=4096, is_prefill=False)

    def test_fast_topk_transform_ragged_fused(self):
        from rtp_llm.models_py.kernels.cuda.fast_topk import (
            fast_topk_transform_ragged_fused,
        )

        bs = 4
        seq_len = 2048
        topk = 2048

        score = torch.randn(bs, seq_len, device=device, dtype=torch.float32)
        lengths = torch.full((bs,), seq_len, dtype=torch.int32, device=device)
        topk_indices_offset = torch.randint(
            0, 1024, (bs,), dtype=torch.int32, device=device
        )
        row_starts = None

        ref = _ref_torch_transform_ragged_impl(
            score=score,
            seq_len=seq_len,
            topk_indices_offset=topk_indices_offset,
            topk=topk,
            row_starts=row_starts,
        )
        out = fast_topk_transform_ragged_fused(
            score=score,
            lengths=lengths,
            topk_indices_offset=topk_indices_offset,
            topk=topk,
            row_starts=row_starts,
        )
        assert torch.equal(
            torch.sort(ref, dim=-1).values, torch.sort(out, dim=-1).values
        )


if __name__ == "__main__":
    main()
