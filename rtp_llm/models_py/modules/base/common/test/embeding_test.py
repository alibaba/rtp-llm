import gc
import itertools
from unittest import SkipTest, TestCase, main, mock

import torch
from torch import dtype as _dtype

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.modules import Embedding
from rtp_llm.models_py.modules.base.common import embedding as embedding_mod
from rtp_llm.models_py.modules.base.common.embedding import EmbeddingTorch
from rtp_llm.ops import ParallelismConfig


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


class EmbedingTest(TestCase):
    DTYPES = [torch.half, torch.bfloat16]
    NUM_TOKENS = [7, 83, 4096]
    HIDDEN_SIZES = [768, 769, 770, 771, 5120, 5124, 5125, 5126, 8192, 8199]

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        torch.set_default_device("cuda")

    def _run_embeding_test(self, num_tokens: int, hidden_size: int, dtype: _dtype):
        torch.manual_seed(0)
        w = torch.randn(131072, hidden_size, dtype=dtype)
        model_config = ModelConfig()
        model_config.attn_config.head_num = 1
        model_config.attn_config.size_per_head = 1
        model_config.num_layers = 1
        model_config.max_seq_len = 1
        model_config.vocab_size = 1
        
        parallelism_config = ParallelismConfig()
        parallelism_config.tp_size = 1
        parallelism_config.tp_rank = 0
        
        embeding = Embedding(model_config, parallelism_config, w)
        embeding_torch = EmbeddingTorch(w)
        x = torch.randint(0, hidden_size, (num_tokens,), dtype=torch.int32)
        # with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as prof:
        #     for _ in range(10):
        #         out = embeding(x)
        #         # out = embeding_torch(x)
        # print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=100))
        self.assertTrue(
            torch.allclose(embeding_torch(x), embeding(x), atol=1e-2, rtol=1e-2)
        )

    def test_embeding(self):
        for params in itertools.product(
            self.NUM_TOKENS,
            self.HIDDEN_SIZES,
            self.DTYPES,
        ):
            with self.subTest(
                num_tokens=params[0], hidden_size=params[1], dtype=params[2]
            ):
                self._run_embeding_test(*params)

    def test_replicated_weight_skips_tp_all_gather(self):
        hidden_size = 768
        model_config = ModelConfig()
        model_config.hidden_size = hidden_size
        model_config.attn_config.head_num = 1
        model_config.attn_config.size_per_head = 1
        model_config.num_layers = 1
        model_config.max_seq_len = 16
        model_config.vocab_size = 32

        p_cfg = ParallelismConfig()
        p_cfg.tp_size = 2
        p_cfg.tp_rank = 0
        p_cfg.world_size = 2

        full_w = torch.randn(32, hidden_size, dtype=torch.bfloat16)
        sharded_w = torch.randn(32, hidden_size // 2, dtype=torch.bfloat16)
        emb_rep = Embedding(model_config, p_cfg, full_w)
        emb_sharded = Embedding(model_config, p_cfg, sharded_w)
        self.assertEqual(emb_rep.tp_size, 1)
        self.assertEqual(emb_sharded.tp_size, 2)

        ids = torch.tensor([1, 5, 9], dtype=torch.int32)
        with mock.patch.object(
            embedding_mod,
            "all_gather",
            side_effect=AssertionError("replicated embedding must not call all_gather"),
        ):
            out = emb_rep(ids)
        torch.testing.assert_close(
            out, EmbeddingTorch(full_w)(ids), atol=1e-2, rtol=1e-2
        )

    def test_zero_token_and_mask_validation(self):
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        hidden_size = 64
        w = torch.randn(32, hidden_size, dtype=torch.bfloat16)
        model_config = ModelConfig()
        model_config.attn_config.head_num = 1
        model_config.attn_config.size_per_head = 1
        model_config.num_layers = 1
        model_config.max_seq_len = 16
        model_config.vocab_size = 32
        p_cfg = ParallelismConfig()
        p_cfg.tp_size = 1
        p_cfg.tp_rank = 0
        emb = Embedding(model_config, p_cfg, w)

        empty_ids = torch.empty((0,), dtype=torch.int32)
        empty_mask = torch.empty((0,), dtype=torch.int32)
        out_nomask = emb(empty_ids)
        out_masked = emb(empty_ids, text_tokens_mask=empty_mask)
        self.assertEqual(tuple(out_nomask.shape), (0, hidden_size))
        self.assertEqual(tuple(out_masked.shape), (0, hidden_size))
        self.assertEqual(out_nomask.dtype, torch.bfloat16)

        # Direct C++ embedding & embedding_bert 0-token calls must not launch grid(0)
        out_direct = torch.empty((0, hidden_size), dtype=torch.bfloat16)
        rtp_llm_ops.embedding(out_direct, empty_ids, w, None, None, empty_mask)
        pos_tbl = torch.randn(16, hidden_size, dtype=torch.bfloat16)
        type_tbl = torch.randn(4, hidden_size, dtype=torch.bfloat16)
        rtp_llm_ops.embedding_bert(
            out_direct, empty_ids, w, empty_ids, pos_tbl, empty_ids, type_tbl, 1.0
        )

        # Non-CUDA or mismatched text_tokens_mask must raise RuntimeError
        ids = torch.tensor([1, 2, 3], dtype=torch.int32)
        out_3 = torch.empty((3, hidden_size), dtype=torch.bfloat16)
        cpu_mask = torch.tensor([1, 0, 1], dtype=torch.int32, device="cpu")
        with self.assertRaises(RuntimeError):
            rtp_llm_ops.embedding(out_3, ids, w, None, None, cpu_mask)
        short_mask = torch.tensor([1, 0], dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            rtp_llm_ops.embedding(out_3, ids, w, None, None, short_mask)

        # embedding_bert must reject position/type tables whose width differs from the token table
        # (e.g. a column-sharded table paired with a replicated token embedding).
        pos_ids = torch.tensor([0, 1, 2], dtype=torch.int32)
        type_ids = torch.zeros(3, dtype=torch.int32)
        rtp_llm_ops.embedding_bert(
            out_3, ids, w, pos_ids, pos_tbl, type_ids, type_tbl, 1.0
        )
        narrow_pos_tbl = torch.randn(16, hidden_size // 2, dtype=torch.bfloat16)
        narrow_type_tbl = torch.randn(4, hidden_size // 2, dtype=torch.bfloat16)
        with self.assertRaises(RuntimeError):
            rtp_llm_ops.embedding_bert(
                out_3, ids, w, pos_ids, narrow_pos_tbl, type_ids, type_tbl, 1.0
            )
        with self.assertRaises(RuntimeError):
            rtp_llm_ops.embedding_bert(
                out_3, ids, w, pos_ids, pos_tbl, type_ids, narrow_type_tbl, 1.0
            )


class EmbeddingCacheUnitTest(TestCase):
    def setUp(self) -> None:
        Embedding._REPLICATED_WEIGHT_CACHE.clear()

    def tearDown(self) -> None:
        Embedding._REPLICATED_WEIGHT_CACHE.clear()

    @staticmethod
    def _make_configs(hidden_size: int, tp_size: int):
        model_config = ModelConfig()
        model_config.attn_config.head_num = 1
        model_config.attn_config.size_per_head = 1
        model_config.num_layers = 1
        model_config.max_seq_len = 1
        model_config.vocab_size = 1
        model_config.hidden_size = hidden_size

        parallelism_config = ParallelismConfig()
        parallelism_config.tp_size = tp_size
        parallelism_config.tp_rank = 0
        return model_config, parallelism_config

    def test_replicated_weight_cache_hit_key_and_weakref_eviction(self):
        vocab_rows, shard_cols, tp_size = 40000, 8, 2
        hidden_size = shard_cols * tp_size
        model_config, parallelism_config = self._make_configs(hidden_size, tp_size)

        w_rank0 = (
            torch.arange(vocab_rows * shard_cols, dtype=torch.bfloat16)
            .reshape(vocab_rows, shard_cols)
            .as_subclass(_FakeCudaTensor)
        )
        w_rank1 = torch.zeros((vocab_rows, shard_cols), dtype=torch.bfloat16) + 7.0
        chunk_rows: list[int] = []

        def fake_all_gather(tensor: torch.Tensor, group=None):
            chunk_rows.append(int(tensor.shape[0]))
            return torch.cat(
                [tensor, w_rank1[sum(chunk_rows[:-1]) : sum(chunk_rows)]], dim=0
            )

        with (
            mock.patch.object(
                embedding_mod, "distributed_environment_initialized", return_value=True
            ),
            mock.patch.object(
                embedding_mod, "all_gather", side_effect=fake_all_gather
            ),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            emb1 = Embedding(model_config, parallelism_config, w_rank0)
            self.assertEqual(chunk_rows, [32768, vocab_rows - 32768])
            self.assertEqual(len(Embedding._REPLICATED_WEIGHT_CACHE), 1)
            cache_id = id(w_rank0)
            ref_w, meta_key, cached_full, _ = Embedding._REPLICATED_WEIGHT_CACHE[
                cache_id
            ]
            self.assertIs(ref_w(), w_rank0)
            self.assertEqual(
                meta_key, ((vocab_rows, shard_cols), torch.bfloat16, tp_size, 0)
            )
            self.assertEqual(tuple(emb1.weight.shape), (vocab_rows, hidden_size))
            torch.testing.assert_close(emb1.weight[:, :shard_cols], w_rank0)
            torch.testing.assert_close(emb1.weight[:, shard_cols:], w_rank1)

            # Second Embedding sharing the exact weight tensor hits cache without all_gather.
            emb2 = Embedding(model_config, parallelism_config, w_rank0)
            self.assertEqual(len(chunk_rows), 2)
            self.assertIs(emb2.weight, cached_full)

        del emb1, emb2, w_rank0, cached_full, ref_w
        gc.collect()
        self.assertEqual(len(Embedding._REPLICATED_WEIGHT_CACHE), 0)

    def test_oversized_vocab_opts_out_of_replication(self):
        tp_size = 2
        vocab_rows = 200000
        # Force byte estimate above 3 GiB limit without allocating 3 GiB of host RAM.
        fake_hidden = 16384
        model_config, parallelism_config = self._make_configs(fake_hidden, tp_size)
        w_small = torch.zeros((vocab_rows, fake_hidden // tp_size), dtype=torch.bfloat16)
        w_cuda = w_small.as_subclass(_FakeCudaTensor)
        self.assertGreater(
            vocab_rows * fake_hidden * w_cuda.element_size(),
            embedding_mod._MAX_REPLICATED_WEIGHT_BYTES,
        )

        with mock.patch.object(embedding_mod, "all_gather") as ag_mock:
            emb = Embedding(model_config, parallelism_config, w_cuda)
            self.assertFalse(emb._replicate_enabled)
            self.assertFalse(emb._replicated)
            self.assertIs(emb.weight, w_cuda)
            ag_mock.assert_not_called()

    def test_fp8_embedding_opts_out_of_replication(self):
        tp_size = 2
        vocab_rows, shard_cols = 256, 64
        hidden_size = shard_cols * tp_size
        model_config, parallelism_config = self._make_configs(hidden_size, tp_size)
        w_fp8 = torch.zeros((vocab_rows, shard_cols), dtype=torch.float8_e4m3fn)
        w_cuda = w_fp8.as_subclass(_FakeCudaTensor)

        with (
            mock.patch.object(
                embedding_mod, "distributed_environment_initialized", return_value=True
            ),
            mock.patch.object(embedding_mod, "all_gather") as ag_mock,
        ):
            emb = Embedding(model_config, parallelism_config, w_cuda)
            self.assertFalse(emb._replicate_enabled)
            self.assertFalse(emb._replicated)
            self.assertIs(emb.weight, w_cuda)
            self.assertEqual(tuple(emb.weight.shape), (vocab_rows, shard_cols))
            ag_mock.assert_not_called()

    def test_none_config_disables_replication_without_error(self):
        tp_size = 4
        vocab_rows, shard_cols = 16, 8
        w_cuda = torch.zeros(
            (vocab_rows, shard_cols), dtype=torch.bfloat16
        ).as_subclass(_FakeCudaTensor)
        parallelism_config = ParallelismConfig()
        parallelism_config.tp_size = tp_size
        parallelism_config.tp_rank = 0

        with (
            mock.patch.object(
                embedding_mod, "distributed_environment_initialized", return_value=True
            ),
            mock.patch.object(embedding_mod, "all_gather") as ag_mock,
        ):
            emb = Embedding(None, parallelism_config, w_cuda)
            self.assertFalse(emb._replicate_enabled)
            self.assertFalse(emb._replicated)
            self.assertIs(emb.weight, w_cuda)
            ag_mock.assert_not_called()

    def test_meta_default_device_context_replicates_on_weight_device(self):
        vocab_rows, shard_cols, tp_size = 32, 8, 2
        hidden_size = shard_cols * tp_size
        model_config, parallelism_config = self._make_configs(hidden_size, tp_size)

        w_rank0 = (
            torch.arange(vocab_rows * shard_cols, dtype=torch.bfloat16)
            .reshape(vocab_rows, shard_cols)
            .as_subclass(_FakeCudaTensor)
        )
        w_rank1 = torch.ones((vocab_rows, shard_cols), dtype=torch.bfloat16) * 3.0

        def fake_all_gather(tensor: torch.Tensor, group=None):
            # Default device must be reset from outer meta context to orig_weight.device.
            self.assertNotEqual(torch.empty(1).device.type, "meta")
            return torch.cat([tensor, w_rank1], dim=0)

        with (
            mock.patch.object(
                embedding_mod, "distributed_environment_initialized", return_value=True
            ),
            mock.patch.object(embedding_mod, "all_gather", side_effect=fake_all_gather),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            torch.device("meta"),
        ):
            emb = Embedding(model_config, parallelism_config, w_rank0)

        self.assertTrue(emb._replicate_enabled)
        self.assertTrue(emb._replicated)
        self.assertEqual(emb.weight.device, w_rank0.device)
        self.assertFalse(emb.weight.is_meta)
        self.assertEqual(tuple(emb.weight.shape), (vocab_rows, hidden_size))
        torch.testing.assert_close(emb.weight[:, :shard_cols], w_rank0)
        torch.testing.assert_close(emb.weight[:, shard_cols:], w_rank1)


if __name__ == "__main__":
    main()
