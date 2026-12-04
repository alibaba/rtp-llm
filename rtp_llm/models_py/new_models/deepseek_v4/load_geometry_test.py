import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from rtp_llm.models_py.model_loader import NewLoaderConfig
from rtp_llm.models_py.new_models.deepseek_v4.load_geometry import (
    configure_lm_head,
    make_lm_head,
    validate_load_groups,
    validate_v4_static_placement,
)


class FlashLoadGeometryTest(unittest.TestCase):
    def test_pruned_head_reads_selected_rows_and_zero_pads_last_rank(self):
        model = dict(
            enable_output_vocab_pruning=True,
            output_vocab_ids=[1, 6, 8],
            output_vocab_padded_size=4,
        )
        source = torch.arange(20, dtype=torch.float32).view(10, 2)
        for rank, rows in enumerate(([1, 6], [8, None])):
            args = SimpleNamespace(vocab_size=10, dim=2, dp_size=1, ep_size=1)
            configure_lm_head(
                args,
                model,
                SimpleNamespace(
                    lm_head_tp_size=2,
                    lm_head_tp_rank=rank,
                    borrowed_parameter_paths=(),
                ),
            )
            head = make_lm_head(args, torch.float32)
            spec = head.checkpoint_read_spec("weight", tuple(source.shape))
            head.load_weights({"weight": spec.materialize(source)})
            expected = torch.stack(
                [source[i] if i is not None else torch.zeros(2) for i in rows]
            )
            torch.testing.assert_close(head.weight, expected)

    def test_head_shards_full_and_preselected_rows_have_the_same_padding(self):
        for vocab, tp, dp, ep, rows in (
            (19, 1, 1, 1, 19),
            (19, 1, 2, 1, 24),
            (18, 2, 1, 1, 16),
            (19, 2, 1, 1, 16),
            (3, 2, 1, 2, 8),
        ):
            source = torch.arange(vocab * 4).reshape(vocab, 4).float() + 1
            padded = torch.nn.functional.pad(source, (0, 0, 0, rows * tp - vocab))
            for rank in range(tp):
                args = SimpleNamespace(
                    vocab_size=vocab,
                    dim=4,
                    dp_size=dp,
                    ep_size=ep,
                    lm_head_tp_size=tp,
                    lm_head_tp_rank=rank,
                    needs_lm_head=True,
                    output_head_options={},
                )
                for presliced in (False, True):
                    with self.subTest(
                        vocab=vocab, tp=tp, rank=rank, presliced=presliced
                    ):
                        head = make_lm_head(args, torch.float32)
                        spec = head.checkpoint_read_spec("weight", tuple(source.shape))
                        value = (
                            spec.materialize(source) if spec and presliced else source
                        )
                        head.load_weights({"weight": value})
                        self.assertTrue(
                            torch.equal(head.weight, padded.chunk(tp)[rank])
                        )

    def config(self, **kwargs):
        return NewLoaderConfig(
            device="cpu",
            compute_dtype=torch.bfloat16,
            tp_size=2,
            tp_rank=1,
            **kwargs,
        )

    def test_cp2_replicates_attention_without_replicating_experts(self):
        native = SimpleNamespace(tp_size=1, tp_rank=0, ep_size=2, ep_rank=1)
        validate_load_groups(
            native, self.config(attn_tp_size=1, attn_tp_rank=0, ep_size=2, ep_rank=1)
        )

    def test_physical_tp_may_not_overwrite_cp_group(self):
        native = SimpleNamespace(tp_size=1, tp_rank=0, ep_size=2, ep_rank=1)
        with self.assertRaisesRegex(ValueError, "attention rank mismatch"):
            validate_load_groups(native, self.config(ep_size=2, ep_rank=1))

    def test_wrong_expert_rank_rejected_even_at_equal_world_size(self):
        native = SimpleNamespace(tp_size=2, tp_rank=1, ep_size=2, ep_rank=1)
        with self.assertRaisesRegex(ValueError, "expert rank mismatch"):
            validate_load_groups(native, self.config(ep_size=2, ep_rank=0))

    def test_nonidentity_and_redundancy_are_never_contiguous_ownership(self):
        native = SimpleNamespace(
            n_layers=2, n_routed_experts=4, n_physical_experts=4, commit_only=False
        )
        load = self.config(ep_size=2, ep_rank=1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "phy2log.json"
            model = SimpleNamespace(
                num_layers=2,
                phy2log_path=path,
                eplb_config=None,
                ptuning_path="",
                is_mtp=False,
                lora_infos={},
                expert_num=4,
                moe_k=0,
                moe_style=0,
                moe_layer_index=[],
                quant_config=None,
                input_vocab_size=0,
                normalize_lm_head_weight=False,
                logit_scale=1.0,
                enable_output_vocab_pruning=False,
                output_vocab_ids=(),
                output_vocab_padded_size=0,
                _checkpoint_num_layers_before_override=None,
                linear_attn_norm_activation=None,
                task_type=None,
            )
            identity = [0, 1, 2, 3]
            path.write_text(json.dumps([identity, identity]))
            validate_v4_static_placement(native, model, load)
            path.write_text(json.dumps([identity, [2, 1, 0, 3]], indent=2))
            with self.assertRaisesRegex(ValueError, "layer 1 requires identity"):
                validate_v4_static_placement(native, model, load)
            native.n_physical_experts = 6
            with self.assertRaisesRegex(ValueError, "redundant experts"):
                validate_v4_static_placement(native, model, load)
            native.commit_only = True
            validate_v4_static_placement(native, model, load)
            self.assertFalse(native.eplb_enabled)

    def test_eplb_enabled_populates_owner_routing_for_fused_moe_factory(self):
        from rtp_llm.models_py.modules.factory.fused_moe.factory import FusedMoeFactory
        from rtp_llm.models_py.modules.fp8_fp4_weight_source import OwnerWeightSource

        native = SimpleNamespace(
            n_layers=2, n_routed_experts=4, n_physical_experts=4, commit_only=False
        )
        load = self.config(ep_size=2, ep_rank=1)
        model = SimpleNamespace(
            phy2log_path="",
            eplb_config=SimpleNamespace(
                enable_eplb=lambda: True, phy_exp_num=lambda n: n
            ),
        )
        validate_v4_static_placement(native, model, load)
        self.assertTrue(native.eplb_enabled)

        class _Owner:
            def __init__(self):
                self.eplb_enabled = False
                self.num_experts = 4
                self.router_weight = torch.zeros(4, 8)

        owner = _Owner()
        source = OwnerWeightSource(owner)
        self.assertEqual(source.eplb_routing(), (None, None))

        owner.eplb_enabled = True
        log2phy, counts = source.eplb_routing()
        self.assertEqual(log2phy.tolist(), [[0], [1], [2], [3]])
        self.assertEqual(counts.tolist(), [1, 1, 1, 1])

        local_weight = torch.zeros(2, 4, 4, dtype=torch.int8)

        class _Executor:
            includes_shared_expert = False
            supports_gate_pack = False

            def get_eplb_weights(self):
                return (local_weight,)

        class _Router:
            supports_gate_pack = False

        class _Strategy:
            strategy_name = "stub_fp8_fp4"

            def create_router(self, config):
                return _Router()

            def create_executor(self, config, weights):
                return _Executor()

        class _Registry:
            def get_strategy(self, config):
                return _Strategy()

        factory = object.__new__(FusedMoeFactory)
        factory.registry = _Registry()
        adapter = SimpleNamespace(
            layer_id=0,
            ep_rank=1,
            tp_size=1,
            physical_expert_num=4,
        )
        fused = factory.create_fused_moe(adapter, source)
        self.assertIsNotNone(fused.eplb_layer)
        self.assertEqual(fused.eplb_layer.layer_id, 0)
        self.assertEqual(fused.eplb_layer.ep_rank, 1)
        self.assertIs(fused.eplb_layer.weights[0], local_weight)


if __name__ == "__main__":
    unittest.main()
