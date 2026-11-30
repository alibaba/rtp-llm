import copy
import gc
import os
import unittest
import weakref
from typing import Optional
from unittest.mock import MagicMock, patch

import torch

from rtp_llm.cpp.cuda_graph.tests.libtest_cuda_graph_runner import (
    CudaGraphRunner,
    DirtyCudaGraphCaptureError,
    cuda_graph_warmup_forward_enabled,
)
from rtp_llm.models_py.model_desc.block_map import get_primary_attention_inputs
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.state_cache_inputs import (
    state_page_table,
)
from rtp_llm.models_py.modules.factory.attention.attn_factory import (
    CudaGraphSelectionMode,
)
from rtp_llm.ops.compute_ops import (
    BertEmbeddingInputs,
    LinearReplayInputs,
    PyAttentionInputs,
    PyModelInputs,
    PyModelOutputs,
    get_typemeta,
)

GROUP_TAGS = ["full", "aux"]
HIDDEN_SIZE = 4
TOKENS_PER_BLOCK = 8
KERNEL_BLOCK_TABLE_WIDTH = 8


class TaggedBlockTableModel:
    """Small graph-safe model whose output exposes both tag-local block tables."""

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: str | None = None,
    ):
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        attention_inputs = inputs.attention_inputs
        full_id = attention_inputs["full"].kv_cache_kernel_block_id_device[0, 0]
        aux_id = attention_inputs["aux"].kv_cache_kernel_block_id_device[0, 0]
        signature = (full_id + 16 * aux_id).to(inputs.input_hiddens.dtype)
        return PyModelOutputs(inputs.input_hiddens + signature)


class GraphModeTaggedModel(TaggedBlockTableModel):
    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False):
        self.assert_graph_mode(inputs)
        return None

    @staticmethod
    def assert_graph_mode(inputs: PyModelInputs) -> None:
        for tag, attn_inputs in inputs.attention_inputs.items():
            if not attn_inputs.is_cuda_graph:
                raise RuntimeError(f"CUDA Graph mode missing for {tag}")

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        self.assert_graph_mode(inputs)
        return super().forward(inputs, fmha_impl)


class TaggedStateBlockTableModel(TaggedBlockTableModel):
    """Derive model-owned state pages from the graph's only block tables."""

    def __init__(self, blocks_per_physical=1):
        self.blocks_per_physical = blocks_per_physical

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        attention_inputs = inputs.attention_inputs
        for attention in attention_inputs.values():
            if attention.kv_cache_block_id_device is not None:
                raise RuntimeError("graph allocated an extra physical block table")
        full_id = state_page_table(
            attention_inputs["full"].kv_cache_kernel_block_id_device,
            self.blocks_per_physical,
        )[0, 0]
        aux_id = state_page_table(
            attention_inputs["aux"].kv_cache_kernel_block_id_device,
            self.blocks_per_physical,
        )[0, 0]
        signature = (full_id + 16 * aux_id).to(inputs.input_hiddens.dtype)
        return PyModelOutputs(inputs.input_hiddens + signature)


class StateTablePaddingModel(TaggedBlockTableModel):
    def __init__(self, tags, state_tag):
        self.tags = tags
        self.state_tag = state_tag

    def forward(self, inputs, fmha_impl=None):
        groups = inputs.attention_inputs
        signature = inputs.input_hiddens.new_zeros(())
        for tag in self.tags:
            attention = groups[tag] if isinstance(groups, dict) else groups
            if attention.kv_cache_block_id_device is not None:
                raise RuntimeError("graph allocated an extra physical block table")
            if tag == self.state_tag:
                table = state_page_table(attention.kv_cache_kernel_block_id_device, 2)
                signature = signature + table.sum().to(signature.dtype)
        return PyModelOutputs(inputs.input_hiddens + signature)


def _set_state_kernel_table(attention, batch, width, value, factor):
    row = torch.tensor(
        [value * factor + j for _ in range(width) for j in range(factor)],
        dtype=torch.int32,
    ).repeat(batch, 1)
    attention.kv_cache_kernel_block_id = row.pin_memory()
    attention.kv_cache_kernel_block_id_device = row.cuda()


class GraphLifecycleModel(TaggedBlockTableModel):
    requires_cuda_graph_model_input_preparation = True

    def __init__(self):
        self.events = []
        self.pending_stage = False
        self.captured = set()

    def prepare_cuda_graph_model_inputs(self, inputs):
        raise RuntimeError("obsolete input preparation hook was called")

    def forward(self, inputs, fmha_impl=None):
        if self.pending_stage:
            raise RuntimeError("warmup state leaked into another forward")
        self.pending_stage = True
        output = super().forward(inputs, fmha_impl).hidden_states
        return PyModelOutputs(output + inputs.input_ids.to(output.dtype)[:, None])

    def on_cuda_graph_warmup(self, inputs):
        if not self.pending_stage:
            raise RuntimeError("warmup callback ran before forward")
        self.pending_stage = False
        self.events.append(
            ("warmup", get_primary_attention_inputs(inputs).input_lengths.numel())
        )

    def on_cuda_graph_capture(self, key, inputs):
        if not self.pending_stage:
            raise RuntimeError("capture callback has no captured stage")
        if key != get_primary_attention_inputs(inputs).input_lengths.numel():
            raise RuntimeError("capture callback selected a different bucket")
        self.pending_stage = False
        self.captured.add(key)
        self.events.append(("capture", key))

    def on_cuda_graph_replay(self, key, inputs):
        if key not in self.captured or self.pending_stage:
            raise RuntimeError("replay callback has no matching captured stage")
        self.events.append(("replay", key))


class TaggedSequenceLengthModel:
    """Expose the cumulative lengths used by a tagged captured graph."""

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ):
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        full_inputs = inputs.attention_inputs["full"]
        signature = torch.stack(
            (
                full_inputs.cu_seqlens_device[-1],
                full_inputs.cu_kv_seqlens_device[-1],
                full_inputs.input_lengths_device.sum(),
                full_inputs.sequence_lengths_plus_1_device[-1],
            )
        ).to(inputs.input_hiddens.dtype)
        return PyModelOutputs(inputs.input_hiddens + signature)


class HostPartitionPrepare:
    """Validate the host partition consumed by attention replay preparation."""

    def __init__(self) -> None:
        self.snapshots: list[tuple[list[int], list[int]]] = []

    def prepare_cuda_graph(self, inputs: PyAttentionInputs) -> None:
        lengths = inputs.input_lengths.tolist()
        starts = inputs.cu_seqlens.tolist()
        expected = [0]
        for length in lengths:
            expected.append(expected[-1] + length)
        if starts != expected:
            raise RuntimeError("host cumulative lengths do not match input lengths")
        self.snapshots.append((lengths, starts))


class HostPartitionModel(TaggedSequenceLengthModel):
    def __init__(self) -> None:
        self.impls = {tag: HostPartitionPrepare() for tag in GROUP_TAGS}

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ):
        return self.impls


class LinearReplayMetadataModel:
    """Expose all live Verify rows and any stale graph bucket tail."""

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False):
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        replay = inputs.attention_inputs["full"].linear_replay
        valid = replay.slot_ids >= 0
        signature = (
            torch.where(valid, replay.slot_ids, 0).sum()
            + 10 * torch.where(valid, replay.active_block_ids[1], 0).sum()
            + 100 * torch.where(valid, replay.history_valid_lengths, 0).sum()
            + 1000 * torch.where(valid, replay.history_log_banks, 0).sum()
            + torch.where(valid, replay.prev_accept_lengths, 0).sum()
        )
        # Separate columns keep small metadata values exact in BF16.
        rows = torch.stack(
            (
                signature.expand_as(replay.slot_ids),
                replay.state_read_block_ids[0],
                replay.state_read_block_ids[1],
                replay.init_kinds,
            ),
            dim=1,
        )
        query_len = inputs.input_hiddens.size(0) // replay.slot_ids.numel()
        signature = rows.repeat_interleave(query_len, dim=0)
        return PyModelOutputs(inputs.input_hiddens + signature.to(torch.bfloat16))


class TaggedDecodePaddingModel:
    """Expose metadata that must describe rounded decode rows as safe dummies."""

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False):
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        full_inputs = inputs.attention_inputs["full"]
        signature = torch.stack(
            (
                full_inputs.sequence_lengths_plus_1_device.sum(),
                full_inputs.sequence_lengths_plus_1_device[-1],
                full_inputs.decode_cu_seqlens_device[-1],
                full_inputs.decode_cu_seqlens_device[-2],
            )
        ).to(inputs.input_hiddens.dtype)
        return PyModelOutputs(inputs.input_hiddens + signature)


class StaticInputTailModel:
    """Expose stale hidden rows retained by a reused graph input buffer."""

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False):
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        tail_signature = inputs.input_hiddens[-1].sum()
        return PyModelOutputs(inputs.input_hiddens + tail_signature)


class MtpSeedRowsModel:
    """Expose every captured seed row without poisoning CUDA on stale indices."""

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False):
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        rows = inputs.attention_inputs["full"].mtp_indexer_seed_rows
        return PyModelOutputs(inputs.input_hiddens + rows.sum())


class StaticTokenMetadataTailModel:
    """Expose stale token, MRoPE-position and hidden rows after graph shrink."""

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False):
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        tail_signature = torch.stack(
            (
                inputs.input_ids[-1] + inputs.input_hiddens[-1].sum().to(torch.int32),
                inputs.combo_position_ids[-3],
                inputs.combo_position_ids[-2],
                inputs.combo_position_ids[-1],
            )
        ).to(inputs.input_hiddens.dtype)
        return PyModelOutputs(inputs.input_hiddens + tail_signature)


class AuxiliaryOutputModel:
    """Return a second output whose view must follow the selected graph bucket."""

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False):
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        hidden_states = inputs.input_hiddens + 1
        target_features = torch.cat(
            (inputs.input_hiddens + 2, inputs.input_hiddens + 3), dim=1
        )
        return PyModelOutputs(hidden_states, target_features)


class FailOnceGraphPrepare:
    def __init__(self) -> None:
        self.call_count = 0

    def prepare_cuda_graph(self, inputs) -> None:
        self.call_count += 1
        if self.call_count == 1:
            raise RuntimeError("injected prepare_cuda_graph failure")


class RetryableGraphPrepareModel(TaggedBlockTableModel):
    def __init__(self) -> None:
        self.graph_prepare = FailOnceGraphPrepare()

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False):
        return self.graph_prepare


class CapturedHostLengthModel:
    """Model a HIP Graph kernel that directly consumes mapped host metadata."""

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ):
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        # FusedRopeKVCacheDecodeOp on ROCm passes the captured pinned-host
        # input/sequence-length pointers directly to a HIP kernel. A captured
        # non-blocking H2D models the same lifetime contract without tying this
        # runner regression to one attention implementation.
        first_length = inputs.attention_inputs["full"].input_lengths.to(
            device=inputs.input_hiddens.device, non_blocking=True
        )[0]
        return PyModelOutputs(inputs.input_hiddens + first_length)


class TextOnlyMultimodalCapableModel:
    """Qwen3-VL-like graph model used without request-side multimodal payload."""

    input_hiddens_numel = -1
    cuda_graph_selection_mode = None

    def __init__(self) -> None:
        self.bert_buffer_shapes: list[tuple[int, int]] = []

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: str | None = None,
    ):
        self.cuda_graph_selection_mode = cuda_graph_selection_mode
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        self.input_hiddens_numel = inputs.input_hiddens.numel()
        position_ids = inputs.bert_embedding_inputs.combo_position_ids
        token_type_ids = inputs.bert_embedding_inputs.combo_tokens_type_ids
        self.bert_buffer_shapes.append(
            (
                0 if position_ids is None else position_ids.numel(),
                0 if token_type_ids is None else token_type_ids.numel(),
            )
        )
        # Qwen3-VL reads these fields on every forward. They stay empty for a
        # pure-text request, which must not make model-level eligibility fail.
        _ = inputs.embedding_inputs.text_tokens_mask
        _ = inputs.multimodal_inputs.multimodal_features
        _ = inputs.multimodal_inputs.mm_features_locs
        _ = inputs.multimodal_inputs.mm_extra_input
        token_values = inputs.input_ids.to(torch.bfloat16).unsqueeze(1)
        if (
            inputs.combo_position_ids is not None
            and inputs.combo_position_ids.numel() > 0
        ):
            token_values = token_values + inputs.combo_position_ids.view(-1, 3)[:, :1]
        hidden_offsets = torch.arange(
            HIDDEN_SIZE, dtype=torch.bfloat16, device=inputs.input_ids.device
        ).unsqueeze(0)
        return PyModelOutputs(token_values * 10 + hidden_offsets)


class BertWeightAwareModel(TextOnlyMultimodalCapableModel):
    """Expose both fixed embedding tables and request-owned dynamic IDs."""

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        base = super().forward(inputs, fmha_impl).hidden_states
        position_bias = inputs.bert_embedding_inputs.position_encoding.index_select(
            0, inputs.bert_embedding_inputs.combo_position_ids.to(torch.int64)
        )
        token_type_bias = (
            inputs.bert_embedding_inputs.token_type_embedding.index_select(
                0, inputs.bert_embedding_inputs.combo_tokens_type_ids.to(torch.int64)
            )
        )
        return PyModelOutputs(base + position_bias + token_type_bias)


class PrefillPaddingBlockTableModel(TextOnlyMultimodalCapableModel):
    """Make any non-zero padding-row block id visible in every real output."""

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        base = super().forward(inputs, fmha_impl).hidden_states
        padding_signature = (
            inputs.attention_inputs["full"].kv_cache_kernel_block_id_device[-1].sum()
        )
        return PyModelOutputs(base + padding_signature.to(base.dtype))


class _InjectablePrepareImpl:
    def __init__(self) -> None:
        self.fail = False

    def prepare_cuda_graph(self, _attention_inputs) -> None:
        if self.fail:
            raise RuntimeError("injected prepare failure")


class InjectablePrepareFailureModel(TextOnlyMultimodalCapableModel):
    def __init__(self) -> None:
        super().__init__()
        self.impl = _InjectablePrepareImpl()

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: str | None = None,
    ):
        return self.impl


class InjectableCaptureBodyFailureModel(TextOnlyMultimodalCapableModel):
    """Raise only after graph capture has begun (the fourth forward call)."""

    def __init__(self) -> None:
        super().__init__()
        self.forward_calls = 0

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        self.forward_calls += 1
        # The datatype probe and two eager warmups run first; call four is
        # inside graphCaptureBegin()/capture_end().
        if self.forward_calls == 4:
            raise RuntimeError("injected capture-body failure")
        return super().forward(inputs, fmha_impl)


class TaggedBlockRowModel:
    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False):
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        full = inputs.attention_inputs["full"].kv_cache_kernel_block_id_device
        aux = inputs.attention_inputs["aux"].kv_cache_kernel_block_id_device
        signature = (full.sum(dim=1) + 16 * aux.sum(dim=1)).to(
            inputs.input_hiddens.dtype
        )
        return PyModelOutputs(inputs.input_hiddens + signature.unsqueeze(1))


class DraftBlockTableModel:
    """Only draft owns layers; compatibility tags must not become consumers."""

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False):
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
        attention = inputs.attention_inputs
        if isinstance(attention, dict):
            attention = attention["draft"]
        signature = attention.kv_cache_kernel_block_id_device[:, 0].to(
            inputs.input_hiddens.dtype
        )
        return PyModelOutputs(inputs.input_hiddens + signature.unsqueeze(1))


def _tag_attention_inputs(
    common: PyAttentionInputs, tags: list[str], values: dict[str, int]
) -> dict[str, PyAttentionInputs]:
    tagged = {}
    for tag in tags:
        tag_inputs = copy.copy(common)
        host_blocks = torch.full_like(
            common.kv_cache_kernel_block_id, values[tag], device="cpu"
        ).pin_memory()
        device_blocks = host_blocks.cuda()
        tag_inputs.kv_cache_kernel_block_id = host_blocks
        tag_inputs.kv_cache_kernel_block_id_device = device_blocks
        tag_inputs.kv_cache_block_id = host_blocks
        tag_inputs.kv_cache_block_id_device = device_blocks
        tagged[tag] = tag_inputs
    return tagged


def _build_common_inputs(
    attention_inputs: PyAttentionInputs,
    tags: list[str],
    values: dict[str, int],
    batch_size: int,
    token_count: int,
    block_count: int,
) -> PyModelInputs:
    inputs = PyModelInputs()
    inputs.input_ids = torch.arange(token_count, dtype=torch.int32, device="cuda")
    inputs.input_hiddens = torch.zeros(
        (token_count, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda"
    )

    attention_inputs.dtype = get_typemeta(torch.zeros(1, dtype=torch.bfloat16))
    attention_inputs.padding_offset = torch.zeros(
        token_count, dtype=torch.int32, device="cuda"
    )
    attention_inputs.total_tokens = token_count
    attention_inputs.kv_cache_kernel_block_id = torch.zeros(
        (batch_size, block_count), dtype=torch.int32
    ).pin_memory()
    attention_inputs.kv_cache_kernel_block_id_device = (
        attention_inputs.kv_cache_kernel_block_id.cuda()
    )
    attention_inputs.kv_cache_block_id = attention_inputs.kv_cache_kernel_block_id
    attention_inputs.kv_cache_block_id_device = (
        attention_inputs.kv_cache_kernel_block_id_device
    )
    inputs.attention_inputs = _tag_attention_inputs(attention_inputs, tags, values)
    return inputs


def _with_mrope_positions(inputs: PyModelInputs) -> PyModelInputs:
    token_count = inputs.input_ids.numel()
    inputs.combo_position_ids = (
        torch.arange(token_count, dtype=torch.int32, device="cuda")
        .unsqueeze(1)
        .expand(-1, 3)
        .contiguous()
    )
    return inputs


def _build_decode_inputs(
    tags: list[str],
    values: dict[str, int],
    batch_size: int = 2,
    block_count: int = 1,
) -> PyModelInputs:
    attention_inputs = PyAttentionInputs()
    attention_inputs.is_prefill = False
    attention_inputs.is_target_verify = False
    attention_inputs.prefix_lengths = torch.empty(0, dtype=torch.int32).pin_memory()
    attention_inputs.input_lengths = torch.ones(
        batch_size, dtype=torch.int32
    ).pin_memory()
    attention_inputs.sequence_lengths = torch.ones(
        batch_size, dtype=torch.int32
    ).pin_memory()
    attention_inputs.sequence_lengths_plus_1_device = torch.full(
        (batch_size,), 2, dtype=torch.int32, device="cuda"
    )
    attention_inputs.decode_cu_seqlens_device = torch.arange(
        batch_size + 1, dtype=torch.int32, device="cuda"
    )
    attention_inputs.cu_seqlens = torch.zeros(
        batch_size + 1, dtype=torch.int32
    ).pin_memory()
    attention_inputs.cu_seqlens_device = attention_inputs.cu_seqlens.cuda()
    attention_inputs.cu_kv_seqlens_device = torch.zeros_like(
        attention_inputs.cu_seqlens_device
    )
    attention_inputs.context_total_kv_length = batch_size
    return _build_common_inputs(
        attention_inputs,
        tags,
        values,
        batch_size=batch_size,
        token_count=batch_size,
        block_count=block_count,
    )


def _build_prefill_inputs(
    tags: list[str], values: dict[str, int], seq_len: int | list[int] = 4
) -> PyModelInputs:
    seq_lens = [seq_len] if isinstance(seq_len, int) else seq_len
    token_count = sum(seq_lens)
    cu_seqlens = [0]
    for length in seq_lens:
        cu_seqlens.append(cu_seqlens[-1] + length)

    attention_inputs = PyAttentionInputs()
    attention_inputs.is_prefill = True
    attention_inputs.is_target_verify = False
    attention_inputs.input_lengths = torch.tensor(
        seq_lens, dtype=torch.int32
    ).pin_memory()
    attention_inputs.prefix_lengths = torch.zeros(
        len(seq_lens), dtype=torch.int32
    ).pin_memory()
    attention_inputs.cu_seqlens = torch.tensor(
        cu_seqlens, dtype=torch.int32
    ).pin_memory()
    attention_inputs.cu_seqlens_device = attention_inputs.cu_seqlens.cuda()
    attention_inputs.cu_kv_seqlens_device = attention_inputs.cu_seqlens_device.clone()
    attention_inputs.context_total_kv_length = token_count
    return _build_common_inputs(
        attention_inputs,
        tags,
        values,
        batch_size=len(seq_lens),
        token_count=token_count,
        block_count=max(1, (max(seq_lens) + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK),
    )


def _build_target_verify_inputs(
    tags: list[str],
    values: dict[str, int],
    batch_size: int = 1,
    query_len: int = 5,
    prefix_len: int = 11,
    is_prefill: bool = True,
) -> PyModelInputs:
    token_count = batch_size * query_len

    attention_inputs = PyAttentionInputs()
    attention_inputs.is_prefill = is_prefill
    attention_inputs.is_target_verify = True
    attention_inputs.input_lengths = torch.full(
        (batch_size,), query_len, dtype=torch.int32
    ).pin_memory()
    attention_inputs.prefix_lengths = torch.full(
        (batch_size,), prefix_len, dtype=torch.int32
    ).pin_memory()
    attention_inputs.sequence_lengths = torch.empty(0, dtype=torch.int32).pin_memory()
    attention_inputs.sequence_lengths_plus_1_device = (
        attention_inputs.prefix_lengths.cuda() + 1
    )

    cu_q = torch.arange(0, token_count + 1, query_len, dtype=torch.int32).pin_memory()
    attention_inputs.cu_seqlens = cu_q
    attention_inputs.cu_seqlens_device = cu_q.cuda()
    attention_inputs.cu_kv_seqlens_device = torch.arange(
        0,
        batch_size * (query_len + prefix_len) + 1,
        query_len + prefix_len,
        dtype=torch.int32,
        device="cuda",
    )
    attention_inputs.decode_cu_seqlens = torch.arange(
        batch_size + 1, dtype=torch.int32
    ).pin_memory()
    attention_inputs.decode_cu_seqlens_device = (
        attention_inputs.decode_cu_seqlens.cuda()
    )

    attention_inputs.context_total_kv_length = batch_size * (query_len + prefix_len)

    block_count = (prefix_len + query_len + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK
    return _build_common_inputs(
        attention_inputs,
        tags,
        values,
        batch_size=batch_size,
        token_count=token_count,
        block_count=block_count,
    )


class TestCudaGraphTaggedCache(unittest.TestCase):
    def test_decode_capacity_rejects_int32_overflow_before_allocation(self):
        for capacity, max_seq_len, tokens_per_row in (
            (65536, 65536, 1),  # Padding product exceeds int32.
            (32768, 1, 65536),  # Captured token product exceeds int32.
            (2**31, 1, 1),  # Batch size itself exceeds int32.
            (1, 64, 0),
        ):
            with self.subTest(
                capacity=capacity, max_seq_len=max_seq_len, tokens=tokens_per_row
            ):
                runner = CudaGraphRunner()
                with self.assertRaisesRegex(RuntimeError, "int32 token/padding"):
                    runner.init_decode(
                        TaggedBlockTableModel(),
                        HIDDEN_SIZE,
                        max_seq_len,
                        KERNEL_BLOCK_TABLE_WIDTH,
                        [1],
                        GROUP_TAGS,
                        num_tokens_per_bs=tokens_per_row,
                        max_context_batch_size=capacity,
                    )

    def test_decode_buckets_stay_within_configured_batch_capacity(self):
        # Explicit and automatic buckets share the configured batch capacity.
        # A smaller capture range retains eager fallback above its final bucket.
        for capacity, buckets, replay_sizes, fallback_size in (
            (2048, [128, 256, 2048], [128, 200, 2048, 129], 2049),
            (33, [], [1, 8, 32, 33], 34),
            (8, [], [1, 7, 8], 9),
            (2048, [128, 512], [128, 511, 512], 513),
        ):
            with self.subTest(capacity=capacity, buckets=buckets):
                model = TaggedBlockTableModel()
                runner = CudaGraphRunner()
                runner.init_decode(
                    model,
                    HIDDEN_SIZE,
                    64,
                    KERNEL_BLOCK_TABLE_WIDTH,
                    buckets,
                    GROUP_TAGS,
                    max_context_batch_size=capacity,
                )
                for batch_size in replay_sizes:
                    inputs = _build_decode_inputs(
                        GROUP_TAGS,
                        {"full": 3, "aux": 5},
                        batch_size=batch_size,
                    )
                    inputs.input_hiddens.copy_(
                        torch.arange(batch_size, device="cuda", dtype=torch.bfloat16)
                        .unsqueeze(1)
                        .expand(-1, HIDDEN_SIZE)
                    )
                    self.assertTrue(runner.canRun(inputs))
                    output = runner.forward(inputs)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(
                        output.hidden_states, model.forward(inputs).hidden_states
                    )
                self.assertFalse(
                    runner.canRun(
                        _build_decode_inputs(
                            GROUP_TAGS,
                            {"full": 3, "aux": 5},
                            batch_size=fallback_size,
                        )
                    )
                )

    def test_decode_bucket_cannot_expand_batch_capacity(self):
        for buckets in ([128, 2048], [0], [-1]):
            with self.subTest(buckets=buckets):
                runner = CudaGraphRunner()
                with self.assertRaisesRegex(
                    RuntimeError, "DECODE_CAPTURE_CONFIG bucket"
                ):
                    runner.init_decode(
                        TaggedBlockTableModel(),
                        HIDDEN_SIZE,
                        64,
                        KERNEL_BLOCK_TABLE_WIDTH,
                        buckets,
                        GROUP_TAGS,
                        max_context_batch_size=8,
                    )

    def test_graph_phase_flags_are_scoped_to_forward(self):
        phases = []

        class PhaseModel(TaggedBlockTableModel):
            def forward(self, inputs, fmha_impl=None):
                phases.append(
                    (
                        cuda_graph_warmup_forward_enabled(),
                        torch.cuda.is_current_stream_capturing(),
                    )
                )
                return super().forward(inputs, fmha_impl)

        runner = CudaGraphRunner()
        runner.init_decode(
            PhaseModel(),
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [2],
            GROUP_TAGS,
        )
        self.assertIn((True, False), phases)
        self.assertIn((False, True), phases)
        self.assertNotIn((True, True), phases)
        self.assertFalse(cuda_graph_warmup_forward_enabled())
        self.assertFalse(torch.cuda.is_current_stream_capturing())

    def test_warmup_exception_restores_phase_flags(self):
        class FailingWarmupModel(TaggedBlockTableModel):
            def forward(self, inputs, fmha_impl=None):
                if cuda_graph_warmup_forward_enabled():
                    raise RuntimeError("injected warmup failure")
                return super().forward(inputs, fmha_impl)

        runner = CudaGraphRunner()
        with self.assertRaisesRegex(RuntimeError, "injected warmup failure"):
            runner.init_decode(
                FailingWarmupModel(),
                HIDDEN_SIZE,
                TOKENS_PER_BLOCK,
                KERNEL_BLOCK_TABLE_WIDTH,
                [2],
                GROUP_TAGS,
            )
        self.assertFalse(cuda_graph_warmup_forward_enabled())
        self.assertFalse(torch.cuda.is_current_stream_capturing())

    def test_target_linear_replay_metadata_tracks_growing_and_shrinking_batches(self):
        runner = CudaGraphRunner()
        runner.init_decode(
            LinearReplayMetadataModel(),
            HIDDEN_SIZE,
            64,
            KERNEL_BLOCK_TABLE_WIDTH,
            [4],
            GROUP_TAGS,
            is_target_verify=True,
            num_tokens_per_bs=2,
            max_context_batch_size=4,
            linear_replay_group_count=2,
        )
        for batch, first_block, history_length in ((4, 10, 1), (2, 20, 2), (3, 30, 3)):
            with self.subTest(batch=batch):
                inputs = _build_target_verify_inputs(
                    GROUP_TAGS,
                    {"full": 2, "aux": 1},
                    batch_size=batch,
                    query_len=2,
                    prefix_len=1,
                )
                replay = LinearReplayInputs()
                device = "cuda"
                replay.slot_ids = torch.arange(
                    1, batch + 1, dtype=torch.int32, device=device
                )
                replay.active_block_ids = torch.zeros(
                    (2, batch), dtype=torch.int32, device=device
                )
                replay.active_block_ids[1] = torch.arange(
                    first_block, first_block + batch, dtype=torch.int32, device=device
                )
                replay.prev_accept_lengths = torch.ones(
                    batch, dtype=torch.int32, device=device
                )
                replay.history_valid_lengths = torch.full(
                    (batch,), history_length, dtype=torch.int32, device=device
                )
                replay.history_log_banks = torch.full(
                    (batch,), history_length % 2, dtype=torch.int32, device=device
                )
                replay.init_kinds = (replay.slot_ids + history_length) % 3
                replay.state_read_block_ids = torch.stack(
                    (first_block + replay.slot_ids, 2 * first_block + replay.slot_ids)
                )
                replay.anchor_processed_lengths = torch.zeros(
                    batch, dtype=torch.int32, device=device
                )
                tagged_inputs = inputs.attention_inputs
                for tag_inputs in tagged_inputs.values():
                    tag_inputs.linear_replay = replay
                inputs.attention_inputs = tagged_inputs

                self.assertTrue(runner.canRun(inputs))
                result = runner.forward(inputs)
                expected_signature = (
                    batch * (batch + 1) // 2
                    + 10 * (batch * first_block + batch * (batch - 1) // 2)
                    + 100 * batch * history_length
                    + 1000 * batch * (history_length % 2)
                    + batch
                )
                expected = torch.stack(
                    (
                        torch.full_like(replay.slot_ids, expected_signature),
                        replay.state_read_block_ids[0],
                        replay.state_read_block_ids[1],
                        replay.init_kinds,
                    ),
                    dim=1,
                ).repeat_interleave(2, dim=0)
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    result.hidden_states,
                    expected.to(result.hidden_states.dtype),
                    rtol=0,
                    atol=0,
                )

    def test_draft_placeholder_map_preserves_eager_graph_contract(self):
        tags = ["unused", "draft", "other"]
        model = DraftBlockTableModel()
        runner = CudaGraphRunner()
        runner.init_decode(
            model,
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [2],
            tags,
        )
        for value, order in ((2, tags), (5, list(reversed(tags)))):
            inputs = _build_decode_inputs(
                order, {"unused": 31, "draft": value, "other": 47}
            )
            expected = model.forward(inputs).hidden_states.clone()
            self.assertTrue(runner.canRun(inputs))
            output = runner.forward(inputs)
            torch.cuda.synchronize()
            torch.testing.assert_close(output.hidden_states, expected)
            torch.testing.assert_close(
                output.hidden_states, torch.full_like(output.hidden_states, value)
            )
        self.assertFalse(
            runner.canRun(
                _build_decode_inputs(["draft", "other"], {"draft": 2, "other": 47})
            )
        )
        self.assertFalse(
            runner.canRun(
                _build_decode_inputs(
                    tags + ["extra"],
                    {"unused": 31, "draft": 2, "other": 47, "extra": 99},
                )
            )
        )

    def test_single_draft_group_uses_direct_graph_inputs(self):
        model = DraftBlockTableModel()
        runner = CudaGraphRunner()
        runner.init_decode(
            model,
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [2],
            ["draft"],
        )
        for value in (2, 5):
            inputs = _build_decode_inputs(["draft"], {"draft": value})
            inputs.attention_inputs = inputs.attention_inputs["draft"]
            expected = model.forward(inputs).hidden_states.clone()
            self.assertTrue(runner.canRun(inputs))
            output = runner.forward(inputs)
            torch.cuda.synchronize()
            torch.testing.assert_close(output.hidden_states, expected)

    def test_decode_heterogeneous_block_width_replay(self) -> None:
        for tags in (GROUP_TAGS, list(reversed(GROUP_TAGS))):
            for bpk in (4, 128):
                with self.subTest(tags=tags, bpk=bpk):
                    runner = CudaGraphRunner()
                    runner.init_decode(
                        TaggedBlockRowModel(),
                        HIDDEN_SIZE,
                        TOKENS_PER_BLOCK,
                        bpk,
                        [2],
                        tags,
                    )
                    for value in (1, 2):
                        inputs = _build_decode_inputs(tags, {"full": 0, "aux": value})
                        tagged = inputs.attention_inputs
                        rows = torch.stack(
                            (
                                torch.full((bpk,), value, dtype=torch.int32),
                                torch.full((bpk,), value + 1, dtype=torch.int32),
                            )
                        ).pin_memory()
                        tagged["full"].kv_cache_kernel_block_id = rows
                        tagged["full"].kv_cache_kernel_block_id_device = rows.cuda()
                        inputs.attention_inputs = tagged
                        self.assertTrue(runner.canRun(inputs))
                        output = runner.forward(inputs)
                        torch.cuda.synchronize()
                        expected = (
                            torch.tensor(
                                [
                                    bpk * value + 16 * value,
                                    bpk * (value + 1) + 16 * value,
                                ],
                                dtype=output.hidden_states.dtype,
                                device="cuda",
                            )
                            .unsqueeze(1)
                            .expand_as(output.hidden_states)
                        )
                        torch.testing.assert_close(output.hidden_states, expected)

                    oversized = _build_decode_inputs(tags, {"full": 0, "aux": 1})
                    tagged = oversized.attention_inputs
                    rows = torch.ones((2, bpk + 1), dtype=torch.int32).pin_memory()
                    tagged["full"].kv_cache_kernel_block_id = rows
                    tagged["full"].kv_cache_kernel_block_id_device = rows.cuda()
                    oversized.attention_inputs = tagged
                    self.assertTrue(runner.canRun(oversized))
                    output = runner.forward(oversized)
                    torch.cuda.synchronize()
                    expected = torch.full_like(output.hidden_states, bpk + 16)
                    torch.testing.assert_close(output.hidden_states, expected)

    def test_graph_mode_metadata_reaches_initial_and_bucket_capture(self) -> None:
        runner = CudaGraphRunner()
        runner.init_decode(
            GraphModeTaggedModel(),
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [1, 4],
            GROUP_TAGS,
        )
        for batch_size in (1, 3, 1):
            inputs = _build_decode_inputs(
                GROUP_TAGS, {"full": 2, "aux": 1}, batch_size=batch_size
            )
            self._assert_replay_signature(runner, inputs, 18)

    def _assert_replay_signature(
        self, runner: CudaGraphRunner, inputs: PyModelInputs, expected: int
    ) -> None:
        self.assertTrue(runner.canRun(inputs))
        output = runner.forward(inputs)
        torch.cuda.synchronize()
        expected_output = torch.full_like(output.hidden_states, expected)
        torch.testing.assert_close(output.hidden_states, expected_output)

    def test_tagged_state_tables_refresh_from_kernel_tables_on_replay(self) -> None:
        for target_verify in (False, True):
            with self.subTest(target_verify=target_verify):
                runner = CudaGraphRunner()
                runner.init_decode(
                    TaggedStateBlockTableModel(2),
                    HIDDEN_SIZE,
                    TOKENS_PER_BLOCK,
                    KERNEL_BLOCK_TABLE_WIDTH,
                    [2],
                    GROUP_TAGS,
                    target_verify,
                    2 if target_verify else 1,
                )
                for full, aux in ((3, 7), (5, 2)):
                    inputs = (
                        _build_target_verify_inputs(
                            GROUP_TAGS,
                            {"full": 1, "aux": 1},
                            batch_size=2,
                            query_len=2,
                            prefix_len=1,
                        )
                        if target_verify
                        else _build_decode_inputs(GROUP_TAGS, {"full": 1, "aux": 1})
                    )
                    for tag, value in (("full", full), ("aux", aux)):
                        _set_state_kernel_table(
                            inputs.attention_inputs[tag], 2, 1, value, 2
                        )
                    self._assert_replay_signature(runner, inputs, full + 16 * aux)

    def test_mtp_block_table_update_refreshes_model_state_views(self) -> None:
        runner = CudaGraphRunner()
        runner.init_decode(
            TaggedStateBlockTableModel(2),
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [2],
            GROUP_TAGS,
            True,
            2,
        )
        inputs = _build_target_verify_inputs(
            GROUP_TAGS,
            {"full": 1, "aux": 1},
            batch_size=2,
            query_len=2,
            prefix_len=1,
        )
        for tag in GROUP_TAGS:
            _set_state_kernel_table(inputs.attention_inputs[tag], 2, 1, 1, 2)
        self.assertTrue(runner.prepare(inputs))
        _set_state_kernel_table(inputs.attention_inputs["full"], 2, 1, 4, 2)
        _set_state_kernel_table(inputs.attention_inputs["aux"], 2, 1, 6, 2)
        runner.updateBlockTables(inputs)
        output = runner.forward(inputs)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            output.hidden_states, torch.full_like(output.hidden_states, 100)
        )

    def test_state_tables_follow_kernel_padding_after_shrink(self):
        for tags, state_tag in (
            (GROUP_TAGS, "full"),
            (GROUP_TAGS, "aux"),
            (["aux"], "aux"),
            (GROUP_TAGS, None),
        ):
            with self.subTest(tags=tags, state_tag=state_tag):
                runner = CudaGraphRunner()
                runner.init_decode(
                    StateTablePaddingModel(tags, state_tag),
                    HIDDEN_SIZE,
                    TOKENS_PER_BLOCK,
                    KERNEL_BLOCK_TABLE_WIDTH,
                    [4],
                    tags,
                )
                for batch, width in ((3, 2), (1, 1), (2, 1)):
                    inputs = _build_decode_inputs(
                        tags,
                        dict.fromkeys(tags, 1),
                        batch_size=batch,
                        block_count=width,
                    )
                    for attention in inputs.attention_inputs.values():
                        _set_state_kernel_table(attention, batch, width, 7, 2)
                    if len(tags) == 1:
                        inputs.attention_inputs = get_primary_attention_inputs(inputs)
                    self.assertTrue(runner.prepare(inputs))
                    runner.updateBlockTables(inputs)
                    output = runner.forward(inputs).hidden_states.clone()
                    expected = batch * width * 7 if state_tag else 0
                    torch.testing.assert_close(
                        output, torch.full_like(output, expected)
                    )

    def test_native_runner_owns_collective_capture_lifecycle(self):
        from rtp_llm.models_py.distributed import all_reduce

        communicator = MagicMock()
        communicator.allow_ipc_capture = False
        registrations = []

        def register():
            self.assertFalse(torch.cuda.is_current_stream_capturing())
            self.assertFalse(communicator.allow_ipc_capture)
            registrations.append(True)

        communicator.finish_graph_capture.side_effect = register
        test_case = self

        class Model(TaggedBlockTableModel):
            def forward(self, inputs, fmha_impl=None):
                test_case.assertEqual(
                    communicator.allow_ipc_capture,
                    torch.cuda.is_current_stream_capturing(),
                )
                return super().forward(inputs, fmha_impl)

        with patch.object(all_reduce, "_communicator", communicator):
            runner = CudaGraphRunner()
            runner.init_decode(
                Model(),
                HIDDEN_SIZE,
                TOKENS_PER_BLOCK,
                KERNEL_BLOCK_TABLE_WIDTH,
                [1, 4],
                GROUP_TAGS,
            )
            self.assertEqual(len(registrations), 2)
            self.assertFalse(communicator.allow_ipc_capture)

    def test_native_runner_calls_model_lifecycle_for_each_bucket(self):
        model = GraphLifecycleModel()
        runner = CudaGraphRunner()
        runner.init_decode(
            model,
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [1, 4],
            GROUP_TAGS,
            True,
            2,
        )
        self.assertEqual(
            model.events,
            [
                ("warmup", 128),
                ("warmup", 4),
                ("warmup", 4),
                ("capture", 4),
                ("warmup", 1),
                ("warmup", 1),
                ("capture", 1),
            ],
        )
        for batch, token in ((3, 5), (1, 9), (2, 3), (1, 7)):
            inputs = _build_target_verify_inputs(
                GROUP_TAGS,
                {"full": 2, "aux": 1},
                batch_size=batch,
                query_len=2,
                prefix_len=1,
            )
            self.assertTrue(runner.prepare(inputs))
            inputs.input_ids.fill_(token)
            output = runner.forward(inputs).hidden_states.clone()
            torch.testing.assert_close(output, torch.full_like(output, 18 + token))
            self.assertEqual(model.events[-1], ("replay", 1 if batch == 1 else 4))

    def test_prepare_sync_policy_is_role_scoped(self) -> None:
        # Run in a fresh process for each async environment: the production
        # helper intentionally caches these startup switches. Observe the
        # actual wait scopes, not elapsed time or unrelated copy synchronizations.
        stream_async = any(
            os.environ.get(name) == "1"
            for name in ("RTP_LLM_STREAM_ASYNC", "RTP_LLM_MTP_ASYNC_PREPARE")
        )
        for role in ("decode", "target_verify", "embedding", "generation"):
            runner = CudaGraphRunner()
            if role in ("decode", "target_verify"):
                runner.init_decode(
                    TaggedBlockTableModel(),
                    HIDDEN_SIZE,
                    TOKENS_PER_BLOCK,
                    KERNEL_BLOCK_TABLE_WIDTH,
                    [2],
                    GROUP_TAGS,
                    role == "target_verify",
                    2 if role == "target_verify" else 1,
                )
                inputs = (
                    _build_target_verify_inputs(
                        GROUP_TAGS,
                        {"full": 1, "aux": 2},
                        batch_size=2,
                        query_len=2,
                        prefix_len=1,
                    )
                    if role == "target_verify"
                    else _build_decode_inputs(GROUP_TAGS, {"full": 1, "aux": 2})
                )
            else:
                if role == "generation":
                    runner.init_generation_prefill(
                        TextOnlyMultimodalCapableModel(),
                        2,
                        TOKENS_PER_BLOCK,
                        KERNEL_BLOCK_TABLE_WIDTH,
                        [4],
                        HIDDEN_SIZE,
                        GROUP_TAGS,
                        0,
                    )
                else:
                    runner.init_prefill(
                        TaggedBlockTableModel(),
                        2,
                        TOKENS_PER_BLOCK,
                        KERNEL_BLOCK_TABLE_WIDTH,
                        [4],
                        HIDDEN_SIZE,
                        GROUP_TAGS,
                    )
                inputs = _build_prefill_inputs(
                    GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=[2, 2]
                )

            for skip_sync in (False, True):
                with self.subTest(role=role, skip_sync=skip_sync):
                    with torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU]
                    ) as prof:
                        self.assertTrue(
                            runner.prepare(inputs, skip_forward_event_sync=skip_sync)
                        )
                    scopes = {event.key for event in prof.key_averages()}
                    prefix = "cuda_graph.prepareAttentionInputs("
                    self.assertEqual(
                        prefix + "wait_forward_event)" in scopes,
                        role != "generation",
                    )
                    for event in (
                        "generation_prefill_wait_staging_event)",
                        "generation_prefill_wait_forward_event)",
                    ):
                        self.assertEqual(prefix + event in scopes, role == "generation")
                    torch.cuda.synchronize()

    def test_prepare_sync_policy_respects_need_host_mirrors_under_stream_async(self) -> None:
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent(
            """
            import torch
            from rtp_llm.cpp.cuda_graph.tests.libtest_cuda_graph_runner import CudaGraphRunner
            from rtp_llm.cpp.cuda_graph.tests.cuda_graph_tagged_cache_test import (
                GROUP_TAGS,
                HIDDEN_SIZE,
                KERNEL_BLOCK_TABLE_WIDTH,
                TOKENS_PER_BLOCK,
                TaggedBlockTableModel,
                _build_decode_inputs,
            )

            class DeviceOnlyPrepare:
                requires_host_mirrors = False
                def prepare_cuda_graph(self, inputs):
                    pass

            class DeviceOnlyModel(TaggedBlockTableModel):
                def __init__(self):
                    self.impls = {tag: DeviceOnlyPrepare() for tag in GROUP_TAGS}
                def prepare_fmha_impl(self, inputs, is_cuda_graph=False, cuda_graph_selection_mode=None):
                    return self.impls

            for model_cls, expect_wait in ((TaggedBlockTableModel, True), (DeviceOnlyModel, False)):
                runner = CudaGraphRunner()
                runner.init_decode(
                    model_cls(),
                    HIDDEN_SIZE,
                    TOKENS_PER_BLOCK,
                    KERNEL_BLOCK_TABLE_WIDTH,
                    [2],
                    GROUP_TAGS,
                    False,
                    1,
                )
                inputs = _build_decode_inputs(GROUP_TAGS, {"full": 1, "aux": 2})
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    assert runner.prepare(inputs, skip_forward_event_sync=True)
                scopes = {event.key for event in prof.key_averages()}
                has_wait = "cuda_graph.prepareAttentionInputs(wait_forward_event)" in scopes
                assert has_wait == expect_wait, f"{model_cls.__name__}: {scopes}"
                torch.cuda.synchronize()
            """
        )
        env = dict(os.environ)
        env["RTP_LLM_STREAM_ASYNC"] = "1"
        subprocess.run([sys.executable, "-c", script], env=env, check=True)

    def test_decode_tag_validation_and_replay_updates(self) -> None:
        runner = CudaGraphRunner()
        runner.init_decode(
            TaggedBlockTableModel(),
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [2],
            GROUP_TAGS,
        )

        self._assert_replay_signature(
            runner,
            _build_decode_inputs(GROUP_TAGS, {"full": 2, "aux": 1}),
            18,
        )
        self._assert_replay_signature(
            runner,
            _build_decode_inputs(list(reversed(GROUP_TAGS)), {"full": 5, "aux": 3}),
            53,
        )

        self.assertFalse(runner.canRun(_build_decode_inputs(["full"], {"full": 2})))
        self.assertFalse(
            runner.canRun(
                _build_decode_inputs(
                    ["full", "aux", "extra"],
                    {"full": 2, "aux": 1, "extra": 9},
                )
            )
        )
        self.assertFalse(
            runner.canRun(
                _build_decode_inputs(["full", "wrong"], {"full": 2, "wrong": 1})
            )
        )

    def test_failed_async_prepare_is_retried_by_forward(self) -> None:
        model = RetryableGraphPrepareModel()
        runner = CudaGraphRunner()
        runner.init_decode(
            model,
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [2],
            GROUP_TAGS,
        )
        inputs = _build_decode_inputs(GROUP_TAGS, {"full": 2, "aux": 1})
        self.assertTrue(runner.canRun(inputs))

        with self.assertRaisesRegex(
            RuntimeError, "injected prepare_cuda_graph failure"
        ):
            runner.prepareAttentionInputs(inputs)
        self.assertEqual(model.graph_prepare.call_count, 1)

        output = runner.forward(inputs)
        torch.cuda.synchronize()
        self.assertEqual(model.graph_prepare.call_count, 2)
        torch.testing.assert_close(
            output.hidden_states,
            torch.full_like(output.hidden_states, 18),
        )

    def test_prefill_tagged_capture_and_replay_updates(self) -> None:
        runner = CudaGraphRunner()
        runner.init_prefill(
            TaggedBlockTableModel(),
            2,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [4],
            HIDDEN_SIZE,
            GROUP_TAGS,
        )

        self._assert_replay_signature(
            runner,
            _build_prefill_inputs(GROUP_TAGS, {"full": 1, "aux": 2}),
            33,
        )
        self._assert_replay_signature(
            runner,
            _build_prefill_inputs(list(reversed(GROUP_TAGS)), {"full": 4, "aux": 3}),
            52,
        )

    def test_prefill_host_metadata_is_stable_without_device_sync(self) -> None:
        runner = CudaGraphRunner()
        runner.init_prefill(
            TaggedSequenceLengthModel(),
            2,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [4],
            HIDDEN_SIZE,
            GROUP_TAGS,
        )

        snapshots: list[tuple[torch.Tensor, int]] = []
        patterns = ([1], [1, 1], [1, 2], [2, 2]) * 4
        for seq_lens in patterns:
            inputs = _build_prefill_inputs(
                GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=list(seq_lens)
            )
            self.assertTrue(runner.prepare(inputs))
            output = runner.forward(inputs)
            # Keep the first outputs before the runner reuses its graph output
            # buffer, but intentionally do not synchronize the device between
            # prepare/replay iterations.
            snapshots.append((output.hidden_states.clone(), sum(seq_lens)))

        torch.cuda.synchronize()
        for snapshot, token_count in snapshots:
            expected_signature = torch.tensor(
                [token_count, token_count, token_count, 0],
                dtype=snapshot.dtype,
                device=snapshot.device,
            )
            torch.testing.assert_close(
                snapshot, expected_signature.unsqueeze(0).expand_as(snapshot)
            )

    def test_prefill_device_metadata_refreshes_host_partition(self) -> None:
        model = HostPartitionModel()
        runner = CudaGraphRunner()
        runner.init_prefill(
            model,
            2,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [4],
            HIDDEN_SIZE,
            GROUP_TAGS,
        )

        for seq_lens in ([1, 3], [3, 1], [2, 1], [1]):
            with self.subTest(lengths=seq_lens):
                inputs = _build_prefill_inputs(
                    GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=seq_lens
                )
                groups = inputs.attention_inputs
                for attention in groups.values():
                    attention.input_lengths = attention.input_lengths.cuda()
                    attention.prefix_lengths = attention.prefix_lengths.cuda()
                    # PyWrappedModel's device-input path has no host CU source.
                    attention.cu_seqlens = torch.empty(0, dtype=torch.int32)
                # The setter refreshes the canonical anchor as well as the map.
                inputs.attention_inputs = groups
                self.assertTrue(runner.prepare(inputs))
                output = runner.forward(inputs)
                torch.cuda.synchronize()
                for impl in model.impls.values():
                    lengths, starts = impl.snapshots[-1]
                    self.assertEqual(lengths[: len(seq_lens)], seq_lens)
                    self.assertEqual(starts[len(seq_lens)], sum(seq_lens))
                expected = torch.tensor(
                    [sum(seq_lens), sum(seq_lens), sum(seq_lens), 0],
                    dtype=output.hidden_states.dtype,
                    device=output.hidden_states.device,
                )
                torch.testing.assert_close(
                    output.hidden_states,
                    expected.unsqueeze(0).expand_as(output.hidden_states),
                )

    @unittest.skipUnless(
        torch.version.hip is not None, "ROCm-specific host-pointer ABI"
    )
    @unittest.skipUnless(
        hasattr(torch.cuda, "_sleep"), "requires an asynchronous GPU delay"
    )
    def test_rocm_replay_protects_captured_host_metadata_without_user_sync(
        self,
    ) -> None:
        runner = CudaGraphRunner()
        runner.init_prefill(
            CapturedHostLengthModel(),
            2,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [4],
            HIDDEN_SIZE,
            GROUP_TAGS,
        )

        first_inputs = _build_prefill_inputs(
            GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=[1, 3]
        )
        second_inputs = _build_prefill_inputs(
            GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=[3, 1]
        )

        # Delay the first graph so an unsafe CPU overwrite of its captured
        # pinned-host source is deterministic. There is intentionally no
        # torch.cuda.synchronize() between the two forward calls.
        torch.cuda._sleep(300_000_000)
        self.assertTrue(runner.prepare(first_inputs))
        first_output = runner.forward(first_inputs).hidden_states.clone()
        self.assertTrue(runner.prepare(second_inputs))
        second_output = runner.forward(second_inputs).hidden_states.clone()
        torch.cuda.synchronize()

        torch.testing.assert_close(first_output, torch.ones_like(first_output))
        torch.testing.assert_close(second_output, torch.full_like(second_output, 3))

    def test_prepare_failure_can_retry_and_replay(self) -> None:
        runner = CudaGraphRunner()
        model = InjectablePrepareFailureModel()
        runner.init_generation_prefill(
            model,
            2,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [TOKENS_PER_BLOCK],
            HIDDEN_SIZE,
            GROUP_TAGS,
            0,
        )
        inputs = _build_prefill_inputs(
            GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=[2, 2]
        )

        model.impl.fail = True
        with self.assertRaisesRegex(RuntimeError, "injected prepare failure"):
            runner.prepare(inputs)

        model.impl.fail = False
        self.assertTrue(runner.prepare(inputs))
        output = runner.forward(inputs)
        torch.cuda.synchronize()
        expected = inputs.input_ids.to(torch.bfloat16).unsqueeze(1) * 10 + torch.arange(
            HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
        ).unsqueeze(0)
        torch.testing.assert_close(output.hidden_states, expected)

    def test_dirty_capture_failure_is_fail_closed(self) -> None:
        # A failed capture can poison allocator/stream state by design. The
        # dedicated Bazel targets below run this test alone in a disposable
        # process; normal tagged-cache suites skip it.
        if os.environ.get("RTP_LLM_RUN_DIRTY_CAPTURE_TEST") != "1":
            self.skipTest("requires an isolated process for a dirty CUDA capture")

        def trigger_dirty_capture():
            runner = CudaGraphRunner()
            model = InjectableCaptureBodyFailureModel()
            model_ref = weakref.ref(model)
            with self.assertRaisesRegex(
                DirtyCudaGraphCaptureError, "injected capture-body failure"
            ):
                runner.init_generation_prefill(
                    model,
                    1,
                    TOKENS_PER_BLOCK,
                    KERNEL_BLOCK_TABLE_WIDTH,
                    [TOKENS_PER_BLOCK],
                    HIDDEN_SIZE,
                    GROUP_TAGS,
                    0,
                )
            self.assertEqual(model.forward_calls, 4)
            from rtp_llm.models_py.distributed import all_reduce

            self.assertFalse(all_reduce._capture_active)
            return model_ref

        retained_model = trigger_dirty_capture()
        gc.collect()
        # The dirty factory deliberately retains the runner and all graph-owned
        # memory instead of returning it to a live allocator. The model's
        # strong reference is an observable retention sentinel for that
        # fail-closed ownership decision.
        self.assertIsNotNone(retained_model())

    def test_generation_prefill_padding_row_uses_reserved_block_zero(self) -> None:
        runner = CudaGraphRunner()
        model = PrefillPaddingBlockTableModel()
        runner.init_generation_prefill(
            model,
            1,
            16,
            KERNEL_BLOCK_TABLE_WIDTH,
            [16],
            HIDDEN_SIZE,
            GROUP_TAGS,
            0,
        )

        # Nine tokens select a two-page capture table. Real rows carry nonzero
        # request blocks; the graph-owned positive-length padding row must stay
        # all-zero so the attention kernel writes only allocator-reserved page 0.
        inputs = _build_prefill_inputs(GROUP_TAGS, {"full": 7, "aux": 9}, seq_len=9)
        self.assertTrue(runner.canRun(inputs))
        output = runner.forward(inputs)
        torch.cuda.synchronize()
        expected = inputs.input_ids.to(torch.bfloat16).unsqueeze(1) * 10 + torch.arange(
            HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
        ).unsqueeze(0)
        torch.testing.assert_close(output.hidden_states, expected)

    def test_generation_prefill_uses_bucket_capacity_without_ratio_gate(self) -> None:
        runner = CudaGraphRunner()
        model = TextOnlyMultimodalCapableModel()
        runner.init_generation_prefill(
            model,
            2,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [4, TOKENS_PER_BLOCK],
            HIDDEN_SIZE,
            GROUP_TAGS,
            3,
        )
        self.assertIs(
            model.cuda_graph_selection_mode,
            CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH,
        )

        # PREPARE and FORWARD use the same position-id contract. Reject before
        # prepareAttentionInputs can attempt to copy a missing mRoPE tensor.
        missing_positions = _build_prefill_inputs(
            GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=[2, 2]
        )
        self.assertFalse(runner.canPrepare(missing_positions))
        self.assertFalse(runner.prepare(missing_positions))
        self.assertFalse(runner.canRun(missing_positions))

        # Exercise the smaller exact bucket first.
        inputs = _build_prefill_inputs(
            GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=[2, 2]
        )
        _with_mrope_positions(inputs)
        self.assertTrue(runner.canRun(inputs))
        self.assertEqual(runner.getCurrentRealGraphSize(), 4)
        # Exercise the production split prepare -> forward path. This used to
        # throw because PyWrappedModel only put mRoPE IDs in nested attention
        # inputs while the graph runner validates the top-level tensor.
        self.assertTrue(runner.prepare(inputs))
        output = runner.forward(inputs)
        torch.cuda.synchronize()
        expected = (
            inputs.input_ids.to(torch.bfloat16).unsqueeze(1)
            + inputs.combo_position_ids[:, :1]
        ) * 10 + torch.arange(
            HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
        ).unsqueeze(
            0
        )
        torch.testing.assert_close(output.hidden_states, expected)

        # Six real tokens are served by the eight-token graph. There is no
        # padding-ratio gate: any positive token count within the bucket range
        # remains eligible, and selection advances to the next captured bucket.
        larger_inputs = _build_prefill_inputs(
            GROUP_TAGS, {"full": 3, "aux": 4}, seq_len=[3, 3]
        )
        _with_mrope_positions(larger_inputs)
        self.assertTrue(runner.canRun(larger_inputs))
        self.assertEqual(runner.getCurrentRealGraphSize(), TOKENS_PER_BLOCK)
        larger_output = runner.forward(larger_inputs)
        torch.cuda.synchronize()
        larger_expected = (
            larger_inputs.input_ids.to(torch.bfloat16).unsqueeze(1)
            + larger_inputs.combo_position_ids[:, :1]
        ) * 10 + torch.arange(
            HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
        ).unsqueeze(
            0
        )
        torch.testing.assert_close(larger_output.hidden_states, larger_expected)

        # Generation prefill starts from token IDs and must not allocate the
        # decode/MTP-only input_hiddens scratch buffer.
        self.assertEqual(model.input_hiddens_numel, 0)

        reject_cases: list[tuple[str, PyModelInputs, str]] = []

        prefixed = _with_mrope_positions(
            _build_prefill_inputs(GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=[2, 2])
        )
        prefixed.attention_inputs["full"].prefix_lengths[0] = 1
        prefixed.attention_inputs["aux"].prefix_lengths[0] = 1
        reject_cases.append(("prefix", prefixed, "prefix_cache_not_supported"))

        multimodal_inputs = _build_prefill_inputs(
            GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=[2, 2]
        )
        _with_mrope_positions(multimodal_inputs)
        multimodal_inputs.multimodal_inputs.multimodal_features = [
            torch.ones((1, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda")
        ]
        multimodal_inputs.multimodal_inputs.mm_features_locs = torch.tensor(
            [0], dtype=torch.int32, device="cuda"
        )
        multimodal_inputs.embedding_inputs.text_tokens_mask = torch.ones(
            4, dtype=torch.int32, device="cuda"
        )
        reject_cases.append(
            (
                "multimodal",
                multimodal_inputs,
                "multimodal_input_not_supported",
            )
        )

        token_type_inputs = _with_mrope_positions(
            _build_prefill_inputs(GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=[2, 2])
        )
        token_type_inputs.embedding_inputs.combo_tokens_type_ids = torch.zeros(
            4, dtype=torch.int32, device="cuda"
        )
        reject_cases.append(
            (
                "token_type_input",
                token_type_inputs,
                "token_type_input_not_supported",
            )
        )

        too_many_requests = _with_mrope_positions(
            _build_prefill_inputs(GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=[1, 1, 1])
        )
        reject_cases.append(
            (
                "request_count",
                too_many_requests,
                "request_count_exceed_capture_limit",
            )
        )
        too_many_tokens = _with_mrope_positions(
            _build_prefill_inputs(
                GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=TOKENS_PER_BLOCK + 1
            )
        )
        reject_cases.append(
            (
                "token_count",
                too_many_tokens,
                "input_tokens_exceed_capture_limit",
            )
        )

        for name, rejected_inputs, expected_status in reject_cases:
            with self.subTest(rejection=name):
                self.assertFalse(runner.canRun(rejected_inputs))
                self.assertEqual(runner.getGenerationPrefillStatus(), expected_status)

    def test_generation_prefill_total_bucket_preserves_real_request_limit(self):
        runner = CudaGraphRunner()
        model = TextOnlyMultimodalCapableModel()
        runner.init_generation_prefill(
            model,
            12,
            6144,
            6144 // TOKENS_PER_BLOCK,
            [512, 6144],
            HIDDEN_SIZE,
            GROUP_TAGS,
            0,
            request_max_seq_len=1024,
        )
        for lengths in ([500] * 12, [500], [1024] * 6, [500] * 12):
            with self.subTest(lengths=lengths):
                inputs = _build_prefill_inputs(
                    GROUP_TAGS, {"full": 1, "aux": 2}, lengths
                )
                self.assertTrue(runner.canRun(inputs))
                expected = model.forward(inputs).hidden_states
                actual = runner.forward(inputs).hidden_states
                torch.cuda.synchronize()
                torch.testing.assert_close(actual, expected)
        oversized_request = _build_prefill_inputs(
            GROUP_TAGS, {"full": 1, "aux": 2}, [1025]
        )
        self.assertFalse(runner.canRun(oversized_request))
        self.assertEqual(
            runner.getGenerationPrefillStatus(), "input_tokens_exceed_capture_limit"
        )

    def test_generation_prefill_without_combo_position_ids(self) -> None:
        runner = CudaGraphRunner()
        model = TextOnlyMultimodalCapableModel()
        runner.init_generation_prefill(
            model,
            1,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [TOKENS_PER_BLOCK],
            HIDDEN_SIZE,
            GROUP_TAGS,
            0,
        )
        self.assertFalse(runner.captureSessionMayBeDirty())
        self.assertTrue(model.bert_buffer_shapes)
        self.assertEqual(set(model.bert_buffer_shapes), {(0, 0)})

        inputs = _build_prefill_inputs(GROUP_TAGS, {"full": 1, "aux": 2})
        self.assertTrue(runner.canRun(inputs))

        metadata_only = _build_prefill_inputs(GROUP_TAGS, {"full": 1, "aux": 2})
        # PyModelInputs.input_ids is a torch::Tensor field. Its generated
        # pybind setter rejects None on ROCm, so clear it through the test
        # wrapper to preserve the undefined-tensor PREPARE contract.
        runner.clear_input_ids(metadata_only)
        self.assertTrue(runner.canPrepare(metadata_only))
        self.assertFalse(runner.canRun(metadata_only))
        self.assertEqual(runner.getGenerationPrefillStatus(), "input_metadata_invalid")

        scalar_lengths = _build_prefill_inputs(
            GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=1
        )
        runner.make_input_lengths_scalar(scalar_lengths)
        self.assertFalse(runner.canRun(scalar_lengths))
        self.assertEqual(runner.getGenerationPrefillStatus(), "input_metadata_invalid")

        scalar_input_ids = _build_prefill_inputs(
            GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=1
        )
        runner.make_input_ids_scalar(scalar_input_ids)
        self.assertFalse(runner.canRun(scalar_input_ids))
        self.assertEqual(runner.getGenerationPrefillStatus(), "input_metadata_invalid")

        output = runner.forward(inputs)
        torch.cuda.synchronize()
        expected = inputs.input_ids.to(torch.bfloat16).unsqueeze(1) * 10 + torch.arange(
            HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
        ).unsqueeze(0)
        torch.testing.assert_close(output.hidden_states, expected)

    def test_prefill_zero_dimensional_metadata_falls_back(self) -> None:
        runner = CudaGraphRunner()
        runner.init_prefill(
            TextOnlyMultimodalCapableModel(),
            1,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [TOKENS_PER_BLOCK],
            HIDDEN_SIZE,
            GROUP_TAGS,
        )

        scalar_lengths = _build_prefill_inputs(
            GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=1
        )
        runner.make_input_lengths_scalar(scalar_lengths)
        self.assertFalse(runner.canRun(scalar_lengths))

        scalar_input_ids = _build_prefill_inputs(
            GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=1
        )
        runner.make_input_ids_scalar(scalar_input_ids)
        self.assertFalse(runner.canRun(scalar_input_ids))

    def test_legacy_embedding_keeps_capture_buffers_and_eligibility(self) -> None:
        weights = torch.ones((2, 1), dtype=torch.bfloat16, device="cuda")
        for has_positions, has_token_types in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(positions=has_positions, token_types=has_token_types):
                runner = CudaGraphRunner()
                model = TextOnlyMultimodalCapableModel()
                runner.init_prefill(
                    model,
                    2,
                    TOKENS_PER_BLOCK,
                    KERNEL_BLOCK_TABLE_WIDTH,
                    [4],
                    HIDDEN_SIZE,
                    GROUP_TAGS,
                    weights if has_positions else None,
                    weights if has_token_types else None,
                )
                # Main always allocates both max_seq_len * max_batch buffers;
                # both are sliced per bucket only when position weights exist.
                full_capacity = 2 * TOKENS_PER_BLOCK
                expected_shapes = {(full_capacity, full_capacity)}
                if has_positions:
                    expected_shapes.add((4, 4))
                self.assertEqual(set(model.bert_buffer_shapes), expected_shapes)

                inputs = _build_prefill_inputs(
                    GROUP_TAGS, {"full": 1, "aux": 2}, seq_len=[2, 2]
                )
                # Request-owned BERT IDs are not a legacy graph eligibility
                # requirement. The generation-only validation must not leak in.
                self.assertTrue(runner.canPrepare(inputs))
                self.assertTrue(runner.canRun(inputs))

    def test_legacy_embedding_refreshes_bert_ids_during_prepare(self) -> None:
        runner = CudaGraphRunner()
        position_encoding = torch.tensor(
            [[3], [7]], dtype=torch.bfloat16, device="cuda"
        )
        token_type_embedding = torch.tensor(
            [[5], [11]], dtype=torch.bfloat16, device="cuda"
        )
        runner.init_prefill(
            BertWeightAwareModel(),
            1,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [TOKENS_PER_BLOCK],
            HIDDEN_SIZE,
            GROUP_TAGS,
            position_encoding,
            token_type_embedding,
        )
        for ids in ([0, 1, 0, 1], [1, 0, 1, 0]):
            inputs = _build_prefill_inputs(GROUP_TAGS, {"full": 1, "aux": 2})
            positions = torch.tensor(ids, dtype=torch.int32, device="cuda")
            token_types = 1 - positions
            inputs.bert_embedding_inputs = BertEmbeddingInputs(
                positions, position_encoding, token_types, token_type_embedding, 1.0
            )
            self.assertTrue(runner.canRun(inputs))
            # No separate metadata-only prepare: forward calls prepareInputs(),
            # including the legacy attention-stage BERT ID copies.
            output = runner.forward(inputs)
            torch.cuda.synchronize()
            expected = (
                inputs.input_ids.to(torch.bfloat16).unsqueeze(1) * 10
                + torch.arange(
                    HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
                ).unsqueeze(0)
                + position_encoding.index_select(0, positions.to(torch.int64))
                + token_type_embedding.index_select(0, token_types.to(torch.int64))
            )
            torch.testing.assert_close(output.hidden_states, expected)

    def test_generation_prefill_installs_embedding_weights_before_capture(self) -> None:
        runner = CudaGraphRunner()
        model = BertWeightAwareModel()
        position_encoding = torch.tensor(
            [[3], [7]], dtype=torch.bfloat16, device="cuda"
        )
        token_type_embedding = torch.tensor(
            [[5], [11]], dtype=torch.bfloat16, device="cuda"
        )
        runner.init_generation_prefill(
            model,
            1,
            4 * TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [TOKENS_PER_BLOCK],
            HIDDEN_SIZE,
            GROUP_TAGS,
            0,
            position_encoding,
            token_type_embedding,
        )
        self.assertTrue(model.bert_buffer_shapes)
        self.assertEqual(
            set(model.bert_buffer_shapes),
            {(TOKENS_PER_BLOCK, TOKENS_PER_BLOCK)},
        )

        outputs = []
        for position_ids, token_type_ids in (
            ([0, 1, 0, 1], [0, 0, 1, 1]),
            ([1, 0, 1, 0], [1, 1, 0, 0]),
        ):
            inputs = _build_prefill_inputs(GROUP_TAGS, {"full": 1, "aux": 2})
            position_ids_tensor = torch.tensor(
                position_ids, dtype=torch.int32, device="cuda"
            )
            token_type_ids_tensor = torch.tensor(
                token_type_ids, dtype=torch.int32, device="cuda"
            )
            inputs.bert_embedding_inputs = BertEmbeddingInputs(
                position_ids_tensor,
                position_encoding,
                token_type_ids_tensor,
                token_type_embedding,
                1.0,
            )
            self.assertTrue(runner.prepare(inputs))
            self.assertTrue(runner.canRun(inputs))
            output = runner.forward(inputs)
            torch.cuda.synchronize()
            expected = (
                inputs.input_ids.to(torch.bfloat16).unsqueeze(1) * 10
                + torch.arange(
                    HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
                ).unsqueeze(0)
                + position_encoding.index_select(0, position_ids_tensor.to(torch.int64))
                + token_type_embedding.index_select(
                    0, token_type_ids_tensor.to(torch.int64)
                )
            )
            torch.testing.assert_close(output.hidden_states, expected)
            outputs.append(output.hidden_states.clone())
        self.assertFalse(torch.equal(outputs[0], outputs[1]))

    def test_duplicate_capture_tag_is_rejected(self) -> None:
        runner = CudaGraphRunner()
        with self.assertRaisesRegex(
            RuntimeError, "duplicate CUDA graph KV cache tag=full"
        ):
            runner.init_decode(
                TaggedBlockTableModel(),
                HIDDEN_SIZE,
                TOKENS_PER_BLOCK,
                KERNEL_BLOCK_TABLE_WIDTH,
                [1],
                ["full", "full"],
            )

    def test_target_verify_validates_exact_tag_set(self) -> None:
        runner = CudaGraphRunner()
        runner.init_decode(
            TaggedBlockTableModel(),
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [2],
            GROUP_TAGS,
            True,
        )

        valid = _build_target_verify_inputs(
            GROUP_TAGS,
            {"full": 2, "aux": 1},
            batch_size=2,
            query_len=1,
            prefix_len=1,
        )
        self.assertTrue(runner.canRun(valid))

        missing = _build_target_verify_inputs(
            ["full"], {"full": 2}, batch_size=2, query_len=1, prefix_len=1
        )
        self.assertFalse(runner.canRun(missing))

        wrong = _build_target_verify_inputs(
            ["full", "wrong"],
            {"full": 2, "wrong": 1},
            batch_size=2,
            query_len=1,
            prefix_len=1,
        )
        self.assertFalse(runner.canRun(wrong))

        non_prefill = _build_target_verify_inputs(
            GROUP_TAGS,
            {"full": 2, "aux": 1},
            batch_size=2,
            query_len=1,
            prefix_len=1,
            is_prefill=False,
        )
        self.assertFalse(runner.canRun(non_prefill))

    def test_target_verify_uses_reserved_block_dummy_rows(self) -> None:
        scenarios = (
            (4, 5, 11, (4, 3, 2, 1, 4)),
            # Production shape: DSpark proposes 7+1 tokens and a live batch of
            # six replays the graph-eight bucket on MI308X.
            (8, 8, 17, (8, 6, 2, 8)),
        )
        for graph_size, query_len, prefix_len, batch_sizes in scenarios:
            runner = CudaGraphRunner()
            runner.init_decode(
                TaggedSequenceLengthModel(),
                HIDDEN_SIZE,
                64,
                KERNEL_BLOCK_TABLE_WIDTH,
                [graph_size],
                GROUP_TAGS,
                True,
                query_len,
            )

            # Exercise both growth and shrink on the same graph instance. The
            # production failure appeared only after a full bucket lost a request.
            for batch_size in batch_sizes:
                with self.subTest(graph_size=graph_size, batch_size=batch_size):
                    inputs = _build_target_verify_inputs(
                        GROUP_TAGS,
                        {"full": 2, "aux": 1},
                        batch_size=batch_size,
                        query_len=query_len,
                        prefix_len=prefix_len,
                    )
                    self.assertTrue(runner.canRun(inputs))
                    self.assertEqual(runner.getCurrentRealGraphSize(), graph_size)

                    output = runner.forward(inputs)
                    torch.cuda.synchronize()
                    total_kv_length = batch_size * (query_len + prefix_len)
                    expected_signature = torch.tensor(
                        [
                            graph_size * query_len,
                            total_kv_length + (graph_size - batch_size) * query_len,
                            graph_size * query_len,
                            prefix_len + 1 if batch_size == graph_size else query_len,
                        ],
                        dtype=output.hidden_states.dtype,
                        device=output.hidden_states.device,
                    )
                    torch.testing.assert_close(
                        output.hidden_states,
                        expected_signature.unsqueeze(0).expand_as(output.hidden_states),
                    )

    def test_target_verify_clears_static_token_metadata_after_shrink(self) -> None:
        query_len = 8
        runner = CudaGraphRunner()
        runner.init_decode(
            StaticTokenMetadataTailModel(),
            HIDDEN_SIZE,
            64,
            KERNEL_BLOCK_TABLE_WIDTH,
            [8],
            GROUP_TAGS,
            True,
            query_len,
            3,
        )

        # Seed every graph-capacity row with non-zero request data. A later
        # replay with six live requests must not let rows 48..63 retain it.
        full_inputs = _build_target_verify_inputs(
            GROUP_TAGS,
            {"full": 2, "aux": 1},
            batch_size=8,
            query_len=query_len,
            prefix_len=17,
        )
        full_inputs.input_ids.fill_(91)
        full_inputs.input_hiddens.fill_(7)
        full_inputs.combo_position_ids = torch.full(
            (8 * query_len * 3,), 73, dtype=torch.int32, device="cuda"
        )
        self.assertTrue(runner.canRun(full_inputs))
        runner.forward(full_inputs)
        torch.cuda.synchronize()

        shrunk_inputs = _build_target_verify_inputs(
            GROUP_TAGS,
            {"full": 2, "aux": 1},
            batch_size=6,
            query_len=query_len,
            prefix_len=17,
        )
        shrunk_inputs.combo_position_ids = torch.arange(
            1,
            6 * query_len * 3 + 1,
            dtype=torch.int32,
            device="cuda",
        )
        self.assertTrue(runner.canRun(shrunk_inputs))
        self.assertEqual(runner.getCurrentRealGraphSize(), 8)

        output = runner.forward(shrunk_inputs)
        torch.cuda.synchronize()
        torch.testing.assert_close(output.hidden_states, shrunk_inputs.input_hiddens)

    def test_hybrid_wider_staging_row_replays_bounded_intersection(self) -> None:
        runner = CudaGraphRunner()
        runner.init_decode(
            TaggedBlockTableModel(),
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [4],
            GROUP_TAGS,
        )

        # The shared staging row is wider than the model-local capture row.
        # Upstream replay semantics permit that and copy only the intersection.
        inputs = _build_decode_inputs(
            GROUP_TAGS,
            {"full": 5, "aux": 3},
            batch_size=3,
            block_count=KERNEL_BLOCK_TABLE_WIDTH + 2,
        )
        self.assertTrue(runner.canRun(inputs))
        self.assertTrue(runner.canPrepare(inputs))
        runner.updateBlockTables(inputs)
        self._assert_replay_signature(runner, inputs, 53)

    def test_topology_real_and_fake_allocator_bounds(self) -> None:
        # Enum values: LINEAR=0, FULL=1, SWA=2. Only FULL expands physical IDs.
        self.assertEqual(
            CudaGraphRunner.topologyWidths([8, 32], [8, 8], [1, 1], 64, 0, 1), [8, 4]
        )
        self.assertEqual(
            CudaGraphRunner.topologyWidths([8, 32], [8, 8], [1, 1], 64, 1, 1), [12, 4]
        )
        self.assertEqual(
            CudaGraphRunner.topologyWidths([512], [64], [1], 513, 0, 1), [16, 8]
        )
        self.assertEqual(
            CudaGraphRunner.topologyWidths([8], [2], [0], 64, 1, 1), [8, 1]
        )
        self.assertEqual(
            CudaGraphRunner.topologyWidths([8], [2], [0], 64, 9, 1), [16, 1]
        )
        self.assertEqual(
            CudaGraphRunner.topologyWidths([8], [2], [2], 64, 9, 1), [10, 1]
        )
        self.assertEqual(
            CudaGraphRunner.topologyWidths([512], [64], [1], 1, 0, 5), [8, 40]
        )
        self.assertEqual(CudaGraphRunner.topologyWidths([8], [8], [1], 1, 0, 0), [1, 1])
        for sequence, reserve, fake in ((0, 0, 1), (2**63 - 1, 1, 1), (1, 0, 2**63)):
            with self.subTest(sequence=sequence, reserve=reserve, fake=fake):
                with self.assertRaises(RuntimeError):
                    CudaGraphRunner.topologyWidths(
                        [8], [2], [1], sequence, reserve, fake
                    )

    def test_topology_width_end_to_end_preserves_last_column(self) -> None:
        for tags in (GROUP_TAGS, list(reversed(GROUP_TAGS))):
            for reserve, fake_count, width in ((0, 1, 8), (1, 1, 12), (0, 5, 20)):
                with self.subTest(tags=tags, reserve=reserve, fake_count=fake_count):
                    spans = {"full": 8, "aux": 32}
                    real_width, fake_width = CudaGraphRunner.topologyWidths(
                        [spans[tag] for tag in tags],
                        [8, 8],
                        [1, 1],
                        64,
                        reserve,
                        fake_count,
                    )
                    self.assertEqual(max(real_width, fake_width), width)
                    runner = CudaGraphRunner()
                    runner.init_decode(
                        TaggedBlockRowModel(), HIDDEN_SIZE, 64, width, [4], tags
                    )
                    inputs = _build_decode_inputs(
                        tags, {"full": 2, "aux": 3}, batch_size=3, block_count=width
                    )
                    self._assert_replay_signature(runner, inputs, width * 50)

                    shorter = _build_decode_inputs(
                        tags, {"full": 1, "aux": 1}, batch_size=3, block_count=1
                    )
                    self._assert_replay_signature(runner, shorter, 17)

    def test_cacheless_runner_uses_explicit_width(self) -> None:
        for width in (1, KERNEL_BLOCK_TABLE_WIDTH):
            with self.subTest(width=width):
                runner = CudaGraphRunner()
                runner.init_decode(
                    TaggedBlockTableModel(), HIDDEN_SIZE, 64, width, [4], GROUP_TAGS
                )
                inputs = _build_decode_inputs(
                    GROUP_TAGS, {"full": 5, "aux": 3}, block_count=width
                )
                self._assert_replay_signature(runner, inputs, 53)

        with self.assertRaisesRegex(RuntimeError, "positive kernel block table width"):
            runner = CudaGraphRunner()
            runner.init_decode(
                TaggedBlockTableModel(), HIDDEN_SIZE, 64, 0, [4], GROUP_TAGS
            )

    def test_generation_prefill_keeps_host_width_gate(self) -> None:
        runner = CudaGraphRunner()
        runner.init_generation_prefill(
            TextOnlyMultimodalCapableModel(),
            1,
            TOKENS_PER_BLOCK,
            1,
            [TOKENS_PER_BLOCK],
            HIDDEN_SIZE,
            GROUP_TAGS,
            0,
        )
        inputs = _build_prefill_inputs(GROUP_TAGS, {"full": 1, "aux": 2})
        self.assertTrue(runner.canRun(inputs))

        wide = _build_prefill_inputs(GROUP_TAGS, {"full": 1, "aux": 2})
        wide_tags = {}
        for tag, attention in inputs.attention_inputs.items():
            attention = copy.copy(attention)
            host = torch.full((1, 2), 7, dtype=torch.int32).pin_memory()
            attention.kv_cache_kernel_block_id = host
            attention.kv_cache_kernel_block_id_device = host.cuda()
            wide_tags[tag] = attention
        wide.attention_inputs = wide_tags
        self.assertFalse(runner.canRun(wide))
        self.assertEqual(
            runner.getGenerationPrefillStatus(), "graph_input_shape_mismatch"
        )
        self.assertFalse(runner.canPrepare(wide))

    def test_decode_clears_rounded_batch_sequence_metadata(self) -> None:
        runner = CudaGraphRunner()
        runner.init_decode(
            TaggedDecodePaddingModel(),
            HIDDEN_SIZE,
            64,
            KERNEL_BLOCK_TABLE_WIDTH,
            [4],
            GROUP_TAGS,
        )

        full_inputs = _build_decode_inputs(
            GROUP_TAGS, {"full": 2, "aux": 1}, batch_size=4
        )
        self.assertTrue(runner.canRun(full_inputs))
        runner.forward(full_inputs)
        torch.cuda.synchronize()

        inputs = _build_decode_inputs(GROUP_TAGS, {"full": 2, "aux": 1}, batch_size=3)
        self.assertTrue(runner.canRun(inputs))
        self.assertEqual(runner.getCurrentRealGraphSize(), 4)

        output = runner.forward(inputs)
        torch.cuda.synchronize()
        expected_signature = torch.tensor(
            [7, 1, 4, 3],
            dtype=output.hidden_states.dtype,
            device=output.hidden_states.device,
        )
        torch.testing.assert_close(
            output.hidden_states,
            expected_signature.unsqueeze(0).expand_as(output.hidden_states),
        )

    def test_prefill_clears_mtp_seed_rows_after_graph_shrink(self) -> None:
        runner = CudaGraphRunner()
        runner.init_prefill(
            MtpSeedRowsModel(),
            4,
            24,
            KERNEL_BLOCK_TABLE_WIDTH,
            [6, 24],
            HIDDEN_SIZE,
            GROUP_TAGS,
        )
        for lengths, expected in (([6, 6, 6, 6], 56), ([6], 5)):
            inputs = _build_prefill_inputs(
                GROUP_TAGS, {"full": 2, "aux": 1}, seq_len=lengths
            )
            tagged = inputs.attention_inputs
            rows = (
                torch.tensor(lengths, dtype=torch.int32, device="cuda").cumsum(
                    0, dtype=torch.int32
                )
                - 1
            )
            for attention in tagged.values():
                attention.mtp_indexer_seed_rows = rows
            inputs.attention_inputs = tagged
            self._assert_replay_signature(runner, inputs, expected)

    def test_decode_clears_hidden_rows_after_batch_shrink(self) -> None:
        runner = CudaGraphRunner()
        runner.init_decode(
            StaticInputTailModel(),
            HIDDEN_SIZE,
            64,
            KERNEL_BLOCK_TABLE_WIDTH,
            [4],
            GROUP_TAGS,
        )

        full_inputs = _build_decode_inputs(
            GROUP_TAGS, {"full": 2, "aux": 1}, batch_size=4
        )
        full_inputs.input_hiddens[-1].fill_(7)
        self.assertTrue(runner.canRun(full_inputs))
        runner.forward(full_inputs)
        torch.cuda.synchronize()

        inputs = _build_decode_inputs(GROUP_TAGS, {"full": 2, "aux": 1}, batch_size=3)
        self.assertTrue(runner.canRun(inputs))
        output = runner.forward(inputs)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            output.hidden_states,
            torch.zeros_like(output.hidden_states),
        )

    def test_auxiliary_output_view_follows_each_graph_bucket(self) -> None:
        runner = CudaGraphRunner()
        runner.init_decode(
            AuxiliaryOutputModel(),
            HIDDEN_SIZE,
            64,
            KERNEL_BLOCK_TABLE_WIDTH,
            [1, 4],
            GROUP_TAGS,
        )

        for batch_size in (4, 1, 3, 1, 4):
            with self.subTest(batch_size=batch_size):
                inputs = _build_decode_inputs(
                    GROUP_TAGS, {"full": 2, "aux": 1}, batch_size=batch_size
                )
                inputs.input_hiddens.copy_(
                    torch.arange(
                        batch_size * HIDDEN_SIZE,
                        dtype=inputs.input_hiddens.dtype,
                        device=inputs.input_hiddens.device,
                    ).reshape(batch_size, HIDDEN_SIZE)
                )
                self.assertTrue(runner.canRun(inputs))
                output = runner.forward(inputs)
                torch.cuda.synchronize()

                expected = torch.cat(
                    (inputs.input_hiddens + 2, inputs.input_hiddens + 3), dim=1
                )
                self.assertEqual(
                    (batch_size, HIDDEN_SIZE * 2),
                    tuple(output.mtp_target_hidden_states.shape),
                )
                torch.testing.assert_close(output.mtp_target_hidden_states, expected)

    def test_compute_decode_capture_buckets_hybrid_topology(self) -> None:
        # LINEAR = 0, FULL = 1. Realistic Qwen3.5 hybrid topology (FULL=64, LINEAR=max_seq_len)
        # gives FULL-driven bucket & selection widths.
        buckets = CudaGraphRunner.computeDecodeCaptureBuckets(
            [64, 262144],
            [64, 262144],
            [1, 0],
            [32768, 65536, 131072, 262144],
            262144,
            4,
            4,
        )
        self.assertEqual(
            buckets,
            [
                [32768, 513, 512],
                [65536, 1025, 1024],
                [131072, 2049, 2048],
                [262144, 4097, 4097],
            ],
        )

        # Even if an auxiliary LINEAR group uses a smaller span, selection_width still scales with FULL.
        het_buckets = CudaGraphRunner.computeDecodeCaptureBuckets(
            [64, 16],
            [64, 16],
            [1, 0],
            [32768, 65536, 131072, 262144],
            262144,
            4,
            4,
        )
        self.assertEqual(
            het_buckets,
            [
                [32768, 2051, 512],
                [65536, 4099, 1024],
                [131072, 8195, 2048],
                [262144, 16387, 16387],
            ],
        )

    def test_decode_length_bucket_selection_and_replay_parity(self) -> None:
        captured_records: list[tuple[int, int, int, int]] = []

        class BucketInspectModel:
            def prepare_fmha_impl(
                self,
                inputs: PyModelInputs,
                is_cuda_graph: bool = False,
                cuda_graph_selection_mode: Optional[str] = None,
            ):
                return None

            def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
                full_inputs = inputs.attention_inputs["full"]
                bt = full_inputs.kv_cache_kernel_block_id_device
                if torch.cuda.is_current_stream_capturing():
                    captured_records.append(
                        (
                            int(bt.shape[0]),
                            int(bt.shape[1]),
                            int(full_inputs.sequence_lengths.data_ptr()),
                            int(full_inputs.sequence_lengths_plus_1_device.data_ptr()),
                        )
                    )
                sig = (
                    bt.sum(dim=1, keepdim=True)
                    + 100 * bt[:, -1:]
                    + full_inputs.sequence_lengths_plus_1_device.unsqueeze(1)
                ).to(inputs.input_hiddens.dtype)
                return PyModelOutputs(inputs.input_hiddens + sig)

        runner = CudaGraphRunner()
        runner.init_decode(
            BucketInspectModel(),
            HIDDEN_SIZE,
            64,
            KERNEL_BLOCK_TABLE_WIDTH,
            [1, 4],
            GROUP_TAGS,
            decode_capture_seq_len_buckets=[16, 32, 64],
        )

        # Should capture 2 batch sizes x 3 seq_len buckets = 6 graphs,
        # each with bucket-specific block-table width [2, 4, 8] and distinct length ptrs.
        self.assertEqual(len(captured_records), 6)
        widths_by_bs: dict[int, list[int]] = {}
        seq_ptrs_by_bs: dict[int, set[int]] = {}
        dev_ptrs_by_bs: dict[int, set[int]] = {}
        for bs, width, seq_ptr, dev_ptr in captured_records:
            widths_by_bs.setdefault(bs, []).append(width)
            seq_ptrs_by_bs.setdefault(bs, set()).add(seq_ptr)
            dev_ptrs_by_bs.setdefault(bs, set()).add(dev_ptr)
        self.assertEqual(widths_by_bs, {4: [8, 4, 2], 1: [8, 4, 2]})
        self.assertEqual(len(seq_ptrs_by_bs[1]), 3)
        self.assertEqual(len(dev_ptrs_by_bs[1]), 3)
        self.assertEqual(len(seq_ptrs_by_bs[4]), 3)
        self.assertEqual(len(dev_ptrs_by_bs[4]), 3)

        # First pollute the full-width [4, 8] bucket's trailing block column.
        full_inputs = _build_decode_inputs(
            GROUP_TAGS, {"full": 1, "aux": 1}, batch_size=4, block_count=8
        )
        d = full_inputs.attention_inputs
        d["full"].kv_cache_kernel_block_id[:, -1] = 9
        d["full"].kv_cache_kernel_block_id_device[:, -1] = 9
        d["full"].sequence_lengths.fill_(40)
        d["full"].sequence_lengths_plus_1_device.fill_(41)
        self.assertTrue(runner.canRun(full_inputs))
        self.assertEqual(runner.getCurrentRealGraphSize(), 4)
        self.assertEqual(runner.getCurrentRealGraphSeqLen(), 64)
        full_out = runner.forward(full_inputs)
        torch.cuda.synchronize()
        expected_full = torch.full_like(
            full_out.hidden_states, (1 * 7 + 9) + 100 * 9 + 41
        )
        torch.testing.assert_close(full_out.hidden_states, expected_full)

        # Host-length routing to smallest bucket (seq_len=16, block_width=2) with zero-padded tail check.
        short_inputs = _build_decode_inputs(
            GROUP_TAGS, {"full": 3, "aux": 1}, batch_size=1, block_count=1
        )
        short_inputs.attention_inputs["full"].sequence_lengths.fill_(10)
        short_inputs.attention_inputs["full"].sequence_lengths_plus_1_device.fill_(11)
        self.assertTrue(runner.canRun(short_inputs))
        self.assertEqual(runner.getCurrentRealGraphSize(), 1)
        self.assertEqual(runner.getCurrentRealGraphSeqLen(), 16)
        short_out = runner.forward(short_inputs)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            short_out.hidden_states,
            torch.full_like(short_out.hidden_states, 3 + 0 + 11),
        )

        # GPU-resident sequence_lengths -> zero-sync selection by live block_count.
        for block_count, expected_seq_bucket in ((2, 16), (3, 32), (4, 32), (6, 64)):
            gpu_inputs = _build_decode_inputs(
                GROUP_TAGS, {"full": 2, "aux": 1}, batch_size=3, block_count=block_count
            )
            d = gpu_inputs.attention_inputs
            seq_cuda = torch.full((3,), 5, dtype=torch.int32, device="cuda")
            for tag_attn in d.values():
                tag_attn.sequence_lengths = seq_cuda
                tag_attn.sequence_lengths_plus_1_device.fill_(6)
            gpu_inputs.attention_inputs = d
            self.assertTrue(runner.canRun(gpu_inputs))
            self.assertEqual(runner.getCurrentRealGraphSize(), 4)
            self.assertEqual(runner.getCurrentRealGraphSeqLen(), expected_seq_bucket)
            gpu_out = runner.forward(gpu_inputs)
            torch.cuda.synchronize()
            last_col = 2 if block_count == expected_seq_bucket * 8 // 64 else 0
            expected_val = 2 * block_count + 100 * last_col + 6
            torch.testing.assert_close(
                gpu_out.hidden_states,
                torch.full_like(gpu_out.hidden_states, expected_val),
            )

        # Overflow falls back instead of truncating.
        overflow_inputs = _build_decode_inputs(
            GROUP_TAGS, {"full": 1, "aux": 1}, batch_size=1, block_count=8
        )
        overflow_inputs.attention_inputs["full"].sequence_lengths.fill_(64)
        self.assertFalse(runner.canRun(overflow_inputs))

    def test_target_verify_length_buckets_and_update_block_tables(self) -> None:
        class VerifyLengthModel:
            def prepare_fmha_impl(
                self,
                inputs: PyModelInputs,
                is_cuda_graph: bool = False,
                cuda_graph_selection_mode: Optional[str] = None,
            ):
                return None

            def forward(self, inputs: PyModelInputs, fmha_impl=None) -> PyModelOutputs:
                full_inputs = inputs.attention_inputs["full"]
                bt = full_inputs.kv_cache_kernel_block_id_device
                per_req = (
                    bt.sum(dim=1)
                    + full_inputs.prefix_lengths_device
                    + full_inputs.input_lengths_device
                )
                sig = (
                    per_req.repeat_interleave(4)
                    .unsqueeze(1)
                    .to(inputs.input_hiddens.dtype)
                )
                return PyModelOutputs(inputs.input_hiddens + sig)

        runner = CudaGraphRunner()
        runner.init_decode(
            VerifyLengthModel(),
            HIDDEN_SIZE,
            64,
            KERNEL_BLOCK_TABLE_WIDTH,
            [1, 2],
            GROUP_TAGS,
            is_target_verify=True,
            num_tokens_per_bs=4,
            decode_capture_seq_len_buckets=[16, 32, 64],
        )

        # Replay at bucket 16 (prefix=8, q=4 -> 12) and bucket 32 (prefix=20, q=4 -> 24).
        for bs, prefix_len, expected_bucket in ((1, 8, 16), (2, 20, 32)):
            inputs = _build_target_verify_inputs(
                GROUP_TAGS,
                {"full": 2, "aux": 1},
                batch_size=bs,
                query_len=4,
                prefix_len=prefix_len,
            )
            self.assertTrue(runner.canRun(inputs))
            self.assertEqual(runner.getCurrentRealGraphSeqLen(), expected_bucket)
            out = runner.forward(inputs)
            torch.cuda.synchronize()
            block_count = (prefix_len + 4 + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK
            expected_sig = 2 * block_count + prefix_len + 4
            torch.testing.assert_close(
                out.hidden_states, torch.full_like(out.hidden_states, expected_sig)
            )

        # Async prepare in bucket 16 (GPU-resident lengths -> block_count=2),
        # then updateBlockTables promotes block_count to 4 -> bucket 32 safely.
        prep_inputs = _build_target_verify_inputs(
            GROUP_TAGS, {"full": 3, "aux": 1}, batch_size=1, query_len=4, prefix_len=8
        )
        d = prep_inputs.attention_inputs
        prefix_cuda = torch.tensor([8], dtype=torch.int32, device="cuda")
        input_cuda = torch.tensor([4], dtype=torch.int32, device="cuda")
        for tag_attn in d.values():
            tag_attn.prefix_lengths = prefix_cuda
            tag_attn.input_lengths = input_cuda
        prep_inputs.attention_inputs = d
        self.assertTrue(runner.prepare(prep_inputs, skip_forward_event_sync=True))
        self.assertEqual(runner.getCurrentRealGraphSeqLen(), 16)

        d = prep_inputs.attention_inputs
        bt_cpu = torch.full((1, 4), 5, dtype=torch.int32).pin_memory()
        bt_cuda = bt_cpu.cuda()
        d["full"].kv_cache_kernel_block_id = bt_cpu
        d["full"].kv_cache_kernel_block_id_device = bt_cuda
        prep_inputs.attention_inputs = d
        self.assertTrue(runner.canPrepare(prep_inputs))
        self.assertEqual(runner.getCurrentRealGraphSeqLen(), 32)
        runner.updateBlockTables(prep_inputs)
        promoted_out = runner.forward(prep_inputs)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            promoted_out.hidden_states,
            torch.full_like(promoted_out.hidden_states, 5 * 4 + 8 + 4),
        )

    def test_post_capture_warmup_preserves_multi_bs_replay_parity(self) -> None:
        runner = CudaGraphRunner()
        runner.init_decode(
            TaggedBlockTableModel(),
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [1, 2, 4, 5, 8],
            GROUP_TAGS,
        )
        # Transition across multiple batch sizes after warmUpCapturedGraphs()
        # and verify every bucket produces fresh live outputs with zero bleed.
        for bs, full_val in ((3, 2), (5, 7), (2, 11), (1, 19), (7, 23), (5, 29)):
            with self.subTest(bs=bs, full_val=full_val):
                inputs = _build_decode_inputs(
                    GROUP_TAGS, {"full": full_val, "aux": 1}, batch_size=bs
                )
                self._assert_replay_signature(runner, inputs, full_val + 16)

    def test_target_verify_k5_k6_capture_and_replay(self) -> None:
        for query_len in (6, 7):  # gen_num_per_cycle = 5 and 6
            with self.subTest(query_len=query_len):
                runner = CudaGraphRunner()
                runner.init_decode(
                    TaggedBlockTableModel(),
                    HIDDEN_SIZE,
                    64,
                    KERNEL_BLOCK_TABLE_WIDTH,
                    [1, 2, 4],
                    GROUP_TAGS,
                    is_target_verify=True,
                    num_tokens_per_bs=query_len,
                )
                for bs, full_val in ((1, 3), (2, 5), (3, 9), (4, 13)):
                    inputs = _build_target_verify_inputs(
                        GROUP_TAGS,
                        {"full": full_val, "aux": 1},
                        batch_size=bs,
                        query_len=query_len,
                        prefix_len=8,
                        is_prefill=True,
                    )
                    self.assertTrue(runner.canRun(inputs))
                    expected_bucket = 4 if bs == 3 else bs
                    self.assertEqual(runner.getCurrentRealGraphSize(), expected_bucket)
                    output = runner.forward(inputs)
                    torch.cuda.synchronize()
                    self.assertEqual(
                        tuple(output.hidden_states.shape),
                        (bs * query_len, HIDDEN_SIZE),
                    )
                    torch.testing.assert_close(
                        output.hidden_states,
                        torch.full_like(output.hidden_states, full_val + 16),
                    )

    def test_mtp_draft_prefill_k5_k6_capture_and_replay(self) -> None:
        def _primary_attn(inputs: PyModelInputs):
            attn = inputs.attention_inputs
            return attn["full"] if isinstance(attn, dict) else attn

        class PackedDraftKModel:
            def __init__(self, lanes: int):
                self.lanes = lanes

            def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
                return True

            def prepare_fmha_impl(self, inputs, is_cuda_graph: bool = False):
                return None

            def forward(self, inputs, fmha_impl=None) -> PyModelOutputs:
                rows = inputs.input_ids.numel()
                meta = _primary_attn(inputs)
                assert rows == meta.input_lengths_device.numel() * self.lanes
                return PyModelOutputs(
                    inputs.input_hiddens
                    + inputs.input_ids.to(inputs.input_hiddens.dtype)[:, None]
                )

        for lanes in (6, 7):  # gen_num_per_cycle = 5 and 6
            with self.subTest(lanes=lanes):
                runner = CudaGraphRunner()
                runner.init_mtp_draft_prefill(
                    PackedDraftKModel(lanes), 4, HIDDEN_SIZE, lanes, 1
                )
                for lengths in ([lanes] * 4, [1, lanes, max(1, lanes - 1)], [1]):
                    rows = sum(lengths)
                    inputs = _build_prefill_inputs(["full"], {"full": 1}, lengths)
                    inputs.attention_inputs = _primary_attn(inputs)
                    inputs.input_hiddens = (
                        torch.arange(
                            rows * HIDDEN_SIZE,
                            device="cuda",
                            dtype=torch.float32,
                        )
                        .remainder(17)
                        .reshape(rows, HIDDEN_SIZE)
                        .to(torch.bfloat16)
                    )
                    inputs.combo_position_ids = torch.arange(
                        rows, device="cuda", dtype=torch.int32
                    )
                    expected = (
                        inputs.input_hiddens
                        + inputs.input_ids.to(inputs.input_hiddens.dtype)[:, None]
                    )
                    self.assertTrue(runner.canRun(inputs))
                    self.assertEqual(
                        runner.getCurrentRealGraphSize(), lanes * len(lengths)
                    )
                    output = runner.forward(inputs).hidden_states.clone()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_post_forward_logits_fn_graph_capture_and_replay_recomputes_logits(
        self,
    ) -> None:
        torch.manual_seed(7)
        proj_weight = (
            torch.randn((32, HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16) * 0.1
        )
        runner = CudaGraphRunner()
        runner.init_decode(
            AuxiliaryOutputModel(),
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [1, 2, 4],
            GROUP_TAGS,
            post_forward_logits_fn=lambda hidden: torch.matmul(hidden, proj_weight.t()),
        )
        for step, bs in enumerate((2, 1, 4, 2, 3)):
            with self.subTest(step=step, bs=bs):
                inputs = _build_decode_inputs(
                    GROUP_TAGS, {"full": 2, "aux": 1}, batch_size=bs
                )
                inputs.input_hiddens.copy_(
                    (
                        torch.arange(
                            bs * HIDDEN_SIZE,
                            dtype=torch.float32,
                            device="cuda",
                        ).reshape(bs, HIDDEN_SIZE)
                        + step * 0.5
                    ).to(torch.bfloat16)
                )
                self.assertTrue(runner.canRun(inputs))
                output = runner.forward(inputs)
                logits = runner.last_replayed_logits()
                torch.cuda.synchronize()
                expected_hidden = inputs.input_hiddens + 1
                expected_logits = torch.matmul(expected_hidden, proj_weight.t())
                torch.testing.assert_close(output.hidden_states, expected_hidden)
                self.assertEqual(tuple(logits.shape), (bs, 32))
                torch.testing.assert_close(logits, expected_logits)

    def test_post_forward_logits_fn_target_verify_and_shared_buffer_reuse(
        self,
    ) -> None:
        torch.manual_seed(11)
        query_len = 5
        proj_weight = (
            torch.randn((32, HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16) * 0.1
        )
        runner = CudaGraphRunner()
        runner.init_decode(
            AuxiliaryOutputModel(),
            HIDDEN_SIZE,
            TOKENS_PER_BLOCK,
            KERNEL_BLOCK_TABLE_WIDTH,
            [1, 2, 4],
            GROUP_TAGS,
            is_target_verify=True,
            num_tokens_per_bs=query_len,
            post_forward_logits_fn=lambda hidden: torch.matmul(hidden, proj_weight.t()),
        )
        storage_ptrs: set[int] = set()
        retained_logits: list[tuple[torch.Tensor, torch.Tensor]] = []
        for step, bs in enumerate((2, 1, 4, 3)):
            with self.subTest(step=step, bs=bs):
                inputs = _build_target_verify_inputs(
                    GROUP_TAGS,
                    {"full": 2, "aux": 1},
                    batch_size=bs,
                    query_len=query_len,
                )
                rows = bs * query_len
                inputs.input_hiddens.copy_(
                    (
                        torch.arange(
                            rows * HIDDEN_SIZE,
                            dtype=torch.float32,
                            device="cuda",
                        ).reshape(rows, HIDDEN_SIZE)
                        + step * 0.25
                    ).to(torch.bfloat16)
                )
                self.assertTrue(runner.canRun(inputs))
                output = runner.forward(inputs)
                logits_view = runner.last_replayed_logits()
                logits_clone = logits_view.clone()
                storage_ptrs.add(logits_view.untyped_storage().data_ptr())
                torch.cuda.synchronize()
                expected_hidden = inputs.input_hiddens + 1
                expected_logits = torch.matmul(expected_hidden, proj_weight.t())
                torch.testing.assert_close(output.hidden_states, expected_hidden)
                self.assertEqual(tuple(logits_clone.shape), (rows, 32))
                torch.testing.assert_close(logits_clone, expected_logits)
                retained_logits.append((logits_clone, expected_logits))
        # Every bucket shares the single runner-level lm_head_logits_ allocation.
        self.assertEqual(len(storage_ptrs), 1)
        for logits_clone, expected_logits in retained_logits:
            torch.testing.assert_close(logits_clone, expected_logits)

    def test_post_forward_logits_fn_mtp_draft_prefill_in_graph_select_and_replay(
        self,
    ) -> None:
        def _primary_attn(inputs: PyModelInputs):
            attn = inputs.attention_inputs
            return attn["full"] if isinstance(attn, dict) else attn

        class PackedDraftKModel:
            def __init__(self, lanes: int):
                self.lanes = lanes

            def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
                return True

            def prepare_fmha_impl(self, inputs, is_cuda_graph: bool = False):
                return None

            def forward(self, inputs, fmha_impl=None) -> PyModelOutputs:
                rows = inputs.input_ids.numel()
                meta = _primary_attn(inputs)
                assert rows == meta.input_lengths_device.numel() * self.lanes
                return PyModelOutputs(
                    inputs.input_hiddens
                    + inputs.input_ids.to(inputs.input_hiddens.dtype)[:, None]
                )

        torch.manual_seed(17)
        lanes = 5
        proj_weight = (
            torch.randn((32, HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16) * 0.1
        )
        runner = CudaGraphRunner()

        def _in_graph_select_and_logits(
            hidden: torch.Tensor, indexes: torch.Tensor, set_selected_hidden
        ) -> torch.Tensor:
            selected = torch.index_select(hidden, 0, indexes.to(torch.int64))
            set_selected_hidden(selected)
            return torch.matmul(selected, proj_weight.t())

        runner.init_mtp_draft_prefill(
            PackedDraftKModel(lanes),
            4,
            HIDDEN_SIZE,
            lanes,
            1,
            post_forward_logits_fn=_in_graph_select_and_logits,
        )

        # Missing lm_output_indexes must cleanly fall back (canRun returns False).
        missing_idx_inputs = _build_prefill_inputs(
            ["full"], {"full": 1}, [lanes, lanes]
        )
        missing_idx_inputs.attention_inputs = _primary_attn(missing_idx_inputs)
        self.assertFalse(runner.canRun(missing_idx_inputs))

        logits_storage_ptrs: set[int] = set()
        selected_storage_ptrs: set[int] = set()
        cases = [
            ([lanes, lanes], [2, 7], True),
            ([lanes], [4], False),
            ([lanes, lanes, lanes, lanes], [0, 6, 12, 19], True),
            ([3, lanes, 4], [2, 9, 10], True),
        ]
        for step, (lengths, lm_indexes, pre_prepare_with_stale) in enumerate(cases):
            with self.subTest(step=step, lengths=lengths, lm_indexes=lm_indexes):
                rows = sum(lengths)
                inputs = _build_prefill_inputs(["full"], {"full": 1}, lengths)
                inputs.attention_inputs = _primary_attn(inputs)
                inputs.input_hiddens = (
                    torch.arange(
                        rows * HIDDEN_SIZE,
                        device="cuda",
                        dtype=torch.float32,
                    )
                    .remainder(19)
                    .reshape(rows, HIDDEN_SIZE)
                    .to(torch.bfloat16)
                    + step * 0.125
                )
                inputs.combo_position_ids = torch.arange(
                    rows, device="cuda", dtype=torch.int32
                )
                if pre_prepare_with_stale:
                    # Simulate pre-rejection prepareAttentionInputs caching stale indices
                    # before updateDecodePostDraftModelInput supplies the final ones.
                    stale = PyModelInputs()
                    stale.attention_inputs = inputs.attention_inputs
                    stale.combo_position_ids = inputs.combo_position_ids
                    stale.lm_output_indexes = torch.zeros(
                        len(lengths), dtype=torch.int32, device="cuda"
                    )
                    self.assertTrue(runner.prepare(stale, skip_forward_event_sync=True))

                inputs.lm_output_indexes = torch.tensor(
                    lm_indexes, dtype=torch.int32, device="cuda"
                )
                expected_all_hidden = (
                    inputs.input_hiddens
                    + inputs.input_ids.to(inputs.input_hiddens.dtype)[:, None]
                )
                expected_selected_hidden = torch.index_select(
                    expected_all_hidden, 0, inputs.lm_output_indexes.to(torch.int64)
                )
                expected_logits = torch.matmul(
                    expected_selected_hidden, proj_weight.t()
                )

                self.assertTrue(runner.canRun(inputs))
                output = runner.forward(inputs)
                logits_view = runner.last_replayed_logits()
                selected_view = runner.last_replayed_selected_hidden()
                logits_storage_ptrs.add(logits_view.untyped_storage().data_ptr())
                selected_storage_ptrs.add(selected_view.untyped_storage().data_ptr())
                torch.cuda.synchronize()
                torch.testing.assert_close(output.hidden_states, expected_all_hidden)
                self.assertEqual(
                    tuple(selected_view.shape), (len(lengths), HIDDEN_SIZE)
                )
                torch.testing.assert_close(selected_view, expected_selected_hidden)
                self.assertEqual(tuple(logits_view.shape), (len(lengths), 32))
                torch.testing.assert_close(logits_view, expected_logits)
        self.assertEqual(len(logits_storage_ptrs), 1)
        self.assertEqual(len(selected_storage_ptrs), 1)

    def test_target_verify_token_width_mismatch_returns_false(self) -> None:
        runner = CudaGraphRunner()
        runner.init_decode(
            TaggedBlockTableModel(),
            HIDDEN_SIZE,
            64,
            KERNEL_BLOCK_TABLE_WIDTH,
            [1, 2],
            GROUP_TAGS,
            is_target_verify=True,
            num_tokens_per_bs=5,
        )

        ok_inputs = _build_target_verify_inputs(
            GROUP_TAGS,
            {"full": 2, "aux": 1},
            batch_size=1,
            query_len=5,
        )
        self.assertTrue(runner.canRun(ok_inputs))

        mismatch_inputs = _build_target_verify_inputs(
            GROUP_TAGS,
            {"full": 2, "aux": 1},
            batch_size=1,
            query_len=3,
        )
        self.assertFalse(runner.canRun(mismatch_inputs))

        bad_hidden_inputs = _build_target_verify_inputs(
            GROUP_TAGS,
            {"full": 2, "aux": 1},
            batch_size=1,
            query_len=5,
        )
        bad_hidden_inputs.input_hiddens = torch.zeros(
            (3, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda"
        )
        self.assertFalse(runner.canRun(bad_hidden_inputs))


if __name__ == "__main__":
    unittest.main()
