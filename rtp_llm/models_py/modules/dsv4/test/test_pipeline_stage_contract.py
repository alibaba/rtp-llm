"""CPU tests for DeepSeek-V4 pipeline layers and the CP lane carrier."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from rtp_llm.config.layer_partition import local_layer_range, stage_layer_range
from rtp_llm.models_py.modules.dsv4 import transformer
from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8
from rtp_llm.models_py.modules.dsv4.pipeline import (
    MHC_INTERMEDIATE,
    Dsv4StagePlan,
    make_mhc_intermediates,
    read_mhc_intermediate,
)
from rtp_llm.models_py.modules.dsv4.prefill import forward as prefill
from rtp_llm.utils.model_weight import W


def _stage(rank, counts=(2, 2)):
    model = SimpleNamespace(num_layers=sum(counts), is_mtp=False)
    parallel = SimpleNamespace(
        pp_size=2, pp_rank=rank, pp_stage_layer_counts=list(counts)
    )
    return Dsv4StagePlan(
        local_layer_range(model, parallel),
        model.num_layers,
        2,
        rank,
        tail_layer_ids=stage_layer_range(list(counts), 1),
    )


def test_flash_stage_plan_covers_layers_and_validates_taps_on_both_stages():
    first, tail = (_stage(rank, counts=(22, 21)) for rank in range(2))
    assert tuple(first.layer_ids) + tuple(tail.layer_ids) == tuple(range(43))
    assert first.owns_embedding and not first.owns_head
    assert tail.owns_head and not tail.owns_embedding
    for stage in (first, tail):
        stage.validate_draft_taps((40, 41, 42))
        with pytest.raises(ValueError, match="must be on the final PP stage"):
            stage.validate_draft_taps((21, 41, 42))

    draft = Dsv4StagePlan(range(3), 3, 2, 1, is_draft=True)
    assert draft.owns_embedding and draft.owns_head and not draft.partitioned
    with pytest.raises(ValueError, match="final PP stage"):
        Dsv4StagePlan(range(3), 3, 2, 0, is_draft=True)

    empty = Dsv4StagePlan(range(0), 0)
    assert empty.owns_embedding and empty.owns_head and not empty.partitioned
    with pytest.raises(ValueError, match="Invalid DeepSeek-V4 pipeline placement"):
        Dsv4StagePlan(range(0), 0, pp_size=2, pp_rank=0)


@pytest.mark.parametrize("compact", (False, True))
def test_transformer_builds_only_stage_weights_and_separates_cache_ids(compact):
    def create_block(global_id, args, **kwargs):
        layer = nn.Module()
        layer.layer_id = global_id
        layer.cache_id = kwargs["cache_layer_id"]
        assert kwargs["layer_weights"]["layer"] == global_id
        return layer

    head_globals = {
        W.final_ln_gamma: torch.ones(2, dtype=torch.bfloat16),
        W.lm_head: torch.ones((8, 2), dtype=torch.bfloat16),
        W.v4_hc_head_base: torch.zeros(2),
        W.v4_hc_head_fn: torch.zeros((2, 4)),
        W.v4_hc_head_scale: torch.ones(1),
    }
    for rank, expected in enumerate(((0, 1), (2, 3))):
        stage = _stage(rank)
        weights = SimpleNamespace(
            weights=[
                {"layer": idx} if idx in stage.layer_ids else {}
                for idx in (stage.layer_ids if compact else range(4))
            ],
            global_weights=(
                {W.embedding: torch.ones((8, 2), dtype=torch.bfloat16)}
                if stage.owns_embedding
                else head_globals
            ),
        )
        args = transformer.V4Args(
            dim=2, hc_mult=2, n_layers=4, n_mtp_layers=0, stage_plan=stage
        )
        with (
            patch.object(transformer, "_build_block", side_effect=create_block),
            patch.object(transformer, "RMSNorm", return_value=nn.Identity()),
            patch.object(transformer, "build_hc_head", return_value=nn.Identity()),
        ):
            model = transformer.V4Transformer(args, weights)
        assert tuple(layer.layer_id for layer in model.layers) == expected
        assert tuple(layer.cache_id for layer in model.layers) == (0, 1)
        assert (model.embed is not None) is stage.owns_embedding
        assert (model.head_weight is not None) is stage.owns_head
        assert (model.norm is not None) is stage.owns_head


def test_warmup_and_runtime_carriers_match_and_reject_wrong_lane_shape():
    token_ids = torch.tensor([4, 2, 0])
    template = torch.empty((3, 4), dtype=torch.bfloat16)
    carrier = make_mhc_intermediates(template, hc_mult=2, dim=4)
    hidden = read_mhc_intermediate(carrier, token_ids, hc_mult=2, dim=4)
    assert hidden.shape == (3, 2, 4)
    assert hidden.dtype == template.dtype
    assert hidden.device == template.device
    assert hidden is carrier[MHC_INTERMEDIATE]
    with pytest.raises(ValueError, match="one hidden_states"):
        read_mhc_intermediate({}, token_ids, hc_mult=2, dim=4)
    with pytest.raises(ValueError, match="expected contiguous BF16"):
        read_mhc_intermediate(carrier, token_ids[:2], hc_mult=2, dim=4)
    with pytest.raises(ValueError, match="expected contiguous BF16"):
        read_mhc_intermediate(
            {MHC_INTERMEDIATE: hidden.float()}, token_ids, hc_mult=2, dim=4
        )


def test_stage_boundary_preserves_cp_rows_and_absolute_positions():
    token_ids = torch.tensor([3, 7, 0, 0])
    cp_positions = torch.tensor([131, 136, 137, 138])
    cp_context = SimpleNamespace(global_positions=cp_positions)
    parallel = SimpleNamespace(
        tp_size=4,
        tp_rank=2,
        prefill_cp_config=SimpleNamespace(
            is_enabled=lambda: True, kv_cache_sharded=True
        ),
    )
    attn = SimpleNamespace(
        context_parallel_info=SimpleNamespace(),
        cu_seqlens=torch.tensor([0, 4]),
        cu_seqlens_device=None,
        combo_position_ids=torch.tensor([128, 129, 130, 131]),
        input_lengths=torch.tensor([4]),
        input_lengths_device=None,
    )
    writes = []
    features = []

    def stage_model(stage):
        def layer(gid):
            def run(hidden, ids, positions, boundaries, **_):
                assert torch.equal(ids, token_ids)
                assert torch.equal(positions, cp_positions)
                assert boundaries.tolist() == [0, 4]
                return hidden + gid + 1

            return run

        stage_model = SimpleNamespace(
            stage_plan=stage,
            args=SimpleNamespace(dim=2),
            hc_mult=2,
            fp8_kv_cache=False,
            layers=[layer(gid) for gid in stage.layer_ids],
            embed=Mock(
                side_effect=lambda ids: ids[:, None].to(torch.bfloat16).expand(-1, 2)
            ),
            _hc_head_reduce=Mock(side_effect=lambda h: h.mean(dim=-2)),
            norm=nn.Identity(),
            _mtp_hidden_buffer=None,
            capture_aux_hidden_layer_ids=(3,) if stage.owns_head else (),
            capture_aux_hidden=lambda gid, h: features.append((gid, h.clone())),
            _propagate_cp_ctx=Mock(),
        )
        stage_model.set_cp_info = lambda **kwargs: stage_model.__dict__.update(
            {f"_{name}": value for name, value in kwargs.items()}
        )
        return stage_model

    stage0, stage1 = (stage_model(_stage(rank)) for rank in range(2))
    cache = SimpleNamespace(get_layer_cache_groups=lambda local_id: [local_id])
    inputs = SimpleNamespace(
        input_ids=token_ids,
        attention_inputs=attn,
        pp_intermediates={},
        expert_token_counts=None,
    )
    with (
        patch.object(prefill, "build_cp_context_for_forward", return_value=cp_context),
        patch.object(prefill, "build_block_tables_batched", return_value={}),
        patch.object(
            prefill, "create_write_cache_store_impl", return_value=writes.append
        ),
    ):
        first = prefill.forward_prefill(stage0, cache, parallel, inputs)
        full = first.pp_intermediates[MHC_INTERMEDIATE]
        assert full.shape == (4, 2, 2)
        tail_inputs = SimpleNamespace(
            input_ids=token_ids,
            attention_inputs=attn,
            pp_intermediates=first.pp_intermediates,
            expert_token_counts=None,
        )
        last = prefill.forward_prefill(stage1, cache, parallel, tail_inputs)

    stage0.embed.assert_called_once()
    stage0._hc_head_reduce.assert_not_called()
    stage1.embed.assert_not_called()
    stage1._hc_head_reduce.assert_called_once()
    assert writes == [0, 1, 0, 1]
    assert [gid for gid, _ in features] == [3]
    assert not last.pp_intermediates
    assert last.hidden_states[:, 0].tolist() == [13, 17, 10, 10]


def _assert_local_cache_lookup(layer_id: int, cache_layer_id: int = 0) -> None:
    attention = AttentionFP8.__new__(AttentionFP8)
    nn.Module.__init__(attention)
    attention.layer_id = layer_id
    attention.cache_layer_id = cache_layer_id
    cache_bytes = torch.empty((2, 16), dtype=torch.uint8)
    lookup = Mock(return_value=SimpleNamespace(kv_cache_base=cache_bytes))
    attention._kv_cache = SimpleNamespace(get_layer_cache=lookup)
    attention._pool_spec = {"swa_kv": (torch.uint8, 8)}
    actual = attention._pool_raw_u8("swa_kv")
    lookup.assert_called_once_with(cache_layer_id, "swa_kv")
    assert actual.data_ptr() == cache_bytes.data_ptr()

    lookup.reset_mock()
    view_3d = attention._pool_view_3d_fp8("swa_kv")
    lookup.assert_called_once_with(cache_layer_id, "swa_kv")
    assert tuple(view_3d.shape) == (2, 2, 8)


def test_attention_lookup_uses_stage_local_cache_id():
    _assert_local_cache_lookup(layer_id=22, cache_layer_id=0)
    _assert_local_cache_lookup(layer_id=3, cache_layer_id=3)


def test_uneven_partition_boundary_rejects_origin_carrier_and_reads_local_cache_zero():
    stage0, stage1 = (_stage(rank, counts=(3, 2)) for rank in range(2))
    assert stage0.layer_ids == range(0, 3)
    assert stage1.layer_ids == range(3, 5)
    assert stage1.weight_indices(5) == range(3, 5)
    assert stage1.weight_indices(2) == range(0, 2)

    token_ids = torch.tensor([1, 2, 3])
    carrier = make_mhc_intermediates(torch.empty((3, 4), dtype=torch.bfloat16), 2, 4)
    assert stage0.resolve_incoming_carrier({}, token_ids, 2, 4) is None
    with pytest.raises(ValueError, match="does not take a carrier"):
        stage0.resolve_incoming_carrier(carrier, token_ids, 2, 4)
    resolved = stage1.resolve_incoming_carrier(carrier, token_ids, 2, 4)
    assert resolved is carrier[MHC_INTERMEDIATE]
    _assert_local_cache_lookup(layer_id=stage1.layer_ids.start, cache_layer_id=0)
