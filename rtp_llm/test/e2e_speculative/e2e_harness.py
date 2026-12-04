"""Shared opaque-box E2E harness drivers and contract helpers."""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Optional

import torch

from rtp_llm.config.model_args import ModelArgs
from rtp_llm.ops import RoleType, SpeculativeType, compute_ops  # noqa: F401
from rtp_llm.ops.compute_ops import (
    PyModelInitResources,
    PyModelInputs,
    PyModelOutputs,
)

# Import the C++ test harness AFTER compute_ops so PyModelInputs / PyModelOutputs /
# globalRuntime() are registered exactly once by librtp_compute_ops.so.
_HARNESS_MODULE_NAME = "rtp_llm.test.e2e_speculative.libth_e2e_speculative_harness"


def make_model_args(
    model_type: str, ckpt_path: str, act_type: str = "bf16"
) -> ModelArgs:
    """Instantiate zero-arg ModelArgs and populate model_type, ckpt_path, tokenizer_path, and act_type."""
    args = ModelArgs()
    args.model_type = model_type
    args.ckpt_path = ckpt_path
    args.tokenizer_path = ckpt_path
    args.act_type = act_type
    return args


def load_cpp_harness():
    mod = importlib.import_module(_HARNESS_MODULE_NAME)
    mod.init_runtime(0)
    return mod


_CAP_READERS = (
    ("commit_method", lambda c: c.commit_method),
    ("propose_method", lambda c: c.propose_method),
    ("owns_draft_sampling", lambda c: c.owns_draft_sampling),
    ("skips_lm_head_on_propose", lambda c: c.skips_lm_head_on_propose),
    ("sample_method", lambda c: c.sample_method),
    ("skip_post_layers_on_commit", lambda c: c.skip_post_layers_on_commit),
    (
        "needs_target_verify_seq_len_plus_1",
        lambda c: c.needs_target_verify_seq_len_plus_1,
    ),
    ("supports_shared_target_kv", lambda c: c.supports_shared_target_kv),
    ("shared_target_kv_layers", lambda c: c.shared_target_kv_layers),
    ("supports_mtp_indexer_share", lambda c: c.supports_mtp_indexer_share),
    ("mtp_indexer_topk", lambda c: c.mtp_indexer_topk),
    ("supports_cuda_graph_clone", lambda c: c.supports_cuda_graph_clone),
    ("cuda_graph_input_hidden_size", lambda c: c.cuda_graph_input_hidden_size),
    (
        "cuda_graph_position_id_len_factor",
        lambda c: c.cuda_graph_position_id_len_factor,
    ),
    (
        "cuda_graph_draft_prefill_uses_request_lanes",
        lambda c: c.cuda_graph_draft_prefill_uses_request_lanes,
    ),
)

_POLICY_READERS = (
    ("shift_prefill_tokens", True, lambda p: p.shift_prefill_tokens),
    ("shift_prefill_positions", True, lambda p: p.shift_prefill_positions),
    ("multimodal_shift_mode", "shift_after_target", lambda p: p.multimodal_shift_mode),
    (
        "has_prepare_draft_prefill_hook",
        False,
        lambda p: p.has_prepare_draft_prefill_hook,
    ),
)


def get_speculative_capabilities(model: Any) -> Dict[str, Any]:
    """Query the post-refactor Python draft capability descriptor.

    Raises AssertionError if the refactored capability protocol is missing,
    ensuring post-refactor tests genuinely test the refactored interface.
    """
    try:
        fn = model.get_speculative_capabilities
    except AttributeError:
        fn = None
    if not callable(fn):
        raise AssertionError(
            f"{type(model).__name__} does not implement post-refactor "
            "get_speculative_capabilities()"
        )
    caps = fn()
    if type(caps) is dict:
        return dict(caps)
    # Support dataclass / object capability descriptors as well as dicts
    out: Dict[str, Any] = {}
    for key, reader in _CAP_READERS:
        try:
            out[key] = reader(caps)
        except AttributeError:
            pass
    return out


def get_draft_input_policy(model: Any) -> Dict[str, Any]:
    """Query the post-refactor DraftInputPolicy descriptor from a draft model."""
    try:
        fn = model.get_draft_input_policy
    except AttributeError:
        fn = None
    if callable(fn):
        policy = fn()
    else:
        try:
            policy = model.draft_input_policy
        except AttributeError:
            policy = None
    if policy is None:
        raise AssertionError(
            f"{type(model).__name__} does not expose post-refactor "
            "get_draft_input_policy() / draft_input_policy"
        )
    if type(policy) is dict:
        return dict(policy)
    out: Dict[str, Any] = {}
    for key, default, reader in _POLICY_READERS:
        try:
            out[key] = reader(policy)
        except AttributeError:
            out[key] = default
    return out


def make_scripted_lm_head(vocab_size: int, hidden_size: int) -> torch.Tensor:
    """Create a deterministic BF16 lm_head [V, H] on CUDA.

    Hidden vector e_k = one_hot(k % H) scaled by 8.0 produces highest logit at
    token k % min(V, H).
    """
    w = torch.zeros((vocab_size, hidden_size), dtype=torch.bfloat16, device="cuda")
    diag_n = min(vocab_size, hidden_size)
    for idx in range(diag_n):
        w[idx, idx] = 8.0
    return w


def make_hidden_for_token(token_id: int, hidden_size: int) -> torch.Tensor:
    h = torch.zeros((1, hidden_size), dtype=torch.bfloat16, device="cuda")
    h[0, int(token_id) % hidden_size] = 1.0
    return h


class ScriptedTargetPyModel:
    """Opaque-box scripted target Python model implementing GptModelBase contract.

    Next token for any input token `t` is deterministically `(t + step_delta) % mod_vocab`.
    Supports aux hidden capture (`get_mtp_target_hidden_states`) and optional
    CUDA graph lifecycle hooks (`on_cuda_graph_*`).
    """

    def __init__(
        self,
        vocab_size: int = 128,
        hidden_size: int = 64,
        step_delta: int = 1,
        mod_vocab: int = 16,
        hc_mult: int = 1,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.step_delta = step_delta
        self.mod_vocab = min(mod_vocab, vocab_size, hidden_size)
        self.hc_mult = hc_mult
        self.kv_cache = None
        self._mtp_target_hidden: Optional[torch.Tensor] = None
        self.forward_calls: List[Dict[str, Any]] = []
        self.cg_events: List[str] = []
        self.lm_head_weight = make_scripted_lm_head(vocab_size, hidden_size)

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        self.kv_cache = init_resource.kv_cache
        return True

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> Any:
        del inputs, is_cuda_graph, cuda_graph_selection_mode
        return None

    def release_buffers(self) -> None:
        self._mtp_target_hidden = None

    def get_mtp_target_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        if self._mtp_target_hidden is None:
            return None
        if num_tokens < 0:
            return self._mtp_target_hidden
        return self._mtp_target_hidden[:num_tokens]

    def on_cuda_graph_warmup(self, *args, **kwargs) -> None:
        self.cg_events.append("warmup")

    def on_cuda_graph_capture_begin(self, *args, **kwargs) -> None:
        self.cg_events.append("capture_begin")

    def on_cuda_graph_capture(self, *args, **kwargs) -> None:
        self.cg_events.append("capture")

    def on_cuda_graph_replay(self, *args, **kwargs) -> None:
        self.cg_events.append("replay")

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        del fmha_impl
        ids = inputs.input_ids.reshape(-1)
        if not torch.cuda.is_current_stream_capturing():
            pos = (
                inputs.combo_position_ids.detach().cpu().tolist()
                if inputs.combo_position_ids is not None
                and inputs.combo_position_ids.numel() > 0
                else []
            )
            attn = inputs.attention_inputs
            try:
                is_verify = bool(attn.is_target_verify)
            except AttributeError:
                is_verify = False
            self.forward_calls.append(
                {
                    "input_ids": ids.detach().cpu().tolist(),
                    "combo_position_ids": pos,
                    "is_target_verify": is_verify,
                }
            )
        next_toks = torch.remainder(
            ids.to(torch.int64) + self.step_delta, self.mod_vocab
        )
        hidden = torch.nn.functional.one_hot(
            next_toks, num_classes=self.hidden_size
        ).to(torch.bfloat16)

        mtp_feat = hidden.repeat(1, self.hc_mult) if self.hc_mult > 1 else hidden
        self._mtp_target_hidden = mtp_feat
        return PyModelOutputs(hidden, mtp_feat)


class ScriptedDraftPyModel:
    """Configurable Python draft model exercising post-refactor capabilities & hooks."""

    def __init__(
        self,
        *,
        vocab_size: int = 128,
        hidden_size: int = 64,
        step_delta: int = 1,
        mod_vocab: int = 16,
        owns_draft_sampling: bool = False,
        skips_lm_head_on_propose: bool = False,
        sample_method: Optional[str] = None,
        cuda_graph_input_hidden_size: Optional[int] = None,
        commit_method: Optional[str] = None,
        propose_method: Optional[str] = "forward",
        shift_prefill_tokens: bool = True,
        shift_prefill_positions: bool = True,
        multimodal_shift_mode: str = "shift_after_target",
        has_prepare_draft_prefill_hook: bool = False,
        needs_target_verify_seq_len_plus_1: bool = True,
        supports_shared_target_kv: bool = False,
        shared_target_kv_layers: Optional[Dict[str, List[int]]] = None,
        supports_mtp_indexer_share: bool = False,
        mtp_indexer_topk: int = 4,
        block_width: int = 1,
        emitted_prob_bias: float = 1.0,
        disable_post_layer_lm_head: Optional[bool] = None,
        cuda_graph_position_id_len_factor: Optional[int] = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.step_delta = step_delta
        self.mod_vocab = min(mod_vocab, vocab_size, hidden_size)
        self.owns_draft_sampling = owns_draft_sampling
        self.skips_lm_head_on_propose = skips_lm_head_on_propose
        self.sample_method = sample_method
        self.cuda_graph_input_hidden_size = (
            int(cuda_graph_input_hidden_size)
            if cuda_graph_input_hidden_size is not None
            else 0
        )
        self.cuda_graph_position_id_len_factor = (
            int(cuda_graph_position_id_len_factor)
            if cuda_graph_position_id_len_factor is not None
            else None
        )
        self.commit_method = commit_method
        self.propose_method = propose_method
        self.shift_prefill_tokens = shift_prefill_tokens
        self.shift_prefill_positions = shift_prefill_positions
        self.multimodal_shift_mode = multimodal_shift_mode
        self.has_prepare_draft_prefill_hook = has_prepare_draft_prefill_hook
        self.needs_target_verify_seq_len_plus_1 = needs_target_verify_seq_len_plus_1
        self.supports_shared_target_kv = supports_shared_target_kv
        self.shared_target_kv_layers: Dict[str, List[int]] = (
            dict(shared_target_kv_layers)
            if shared_target_kv_layers is not None
            else ({"full": [0]} if supports_shared_target_kv else {})
        )
        self.supports_mtp_indexer_share = supports_mtp_indexer_share
        self.mtp_indexer_topk = int(mtp_indexer_topk)
        self.block_width = block_width
        self.emitted_prob_bias = emitted_prob_bias
        self.disable_post_layer_lm_head = (
            bool(owns_draft_sampling)
            if disable_post_layer_lm_head is None
            else bool(disable_post_layer_lm_head)
        )

        self.kv_cache = None
        self.lm_head_weight = (
            torch.zeros((vocab_size, hidden_size), dtype=torch.bfloat16, device="cuda")
            if self.disable_post_layer_lm_head
            else make_scripted_lm_head(vocab_size, hidden_size)
        )
        self.initialized_resources: List[Dict[str, Any]] = []
        self.post_layer_calls: int = 0
        self.cg_events: List[str] = []
        self.commit_calls: List[Dict[str, Any]] = []
        self.propose_calls: List[Dict[str, Any]] = []
        self.forward_calls: List[Dict[str, Any]] = []
        self.prep_hook_calls: List[Dict[str, Any]] = []
        self.shared_kv_enabled: bool = False
        self.indexer_role: int = 0
        self.loaded_topk: Optional[torch.Tensor] = None
        self._last_committed_anchors: Optional[torch.Tensor] = None

    def get_speculative_capabilities(self) -> Dict[str, Any]:
        return {
            "commit_method": self.commit_method,
            "propose_method": self.propose_method,
            "owns_draft_sampling": self.owns_draft_sampling,
            "skips_lm_head_on_propose": self.skips_lm_head_on_propose,
            "sample_method": self.sample_method,
            "skip_post_layers_on_commit": self.commit_method is not None,
            "needs_target_verify_seq_len_plus_1": self.needs_target_verify_seq_len_plus_1,
            "supports_shared_target_kv": self.supports_shared_target_kv,
            "shared_target_kv_layers": dict(self.shared_target_kv_layers),
            "supports_mtp_indexer_share": self.supports_mtp_indexer_share,
            "mtp_indexer_topk": (
                self.mtp_indexer_topk if self.supports_mtp_indexer_share else 0
            ),
            "supports_cuda_graph_clone": bool(self.supports_mtp_indexer_share),
            "cuda_graph_input_hidden_size": self.cuda_graph_input_hidden_size,
            "cuda_graph_position_id_len_factor": self.cuda_graph_position_id_len_factor,
            "cuda_graph_draft_prefill_uses_request_lanes": False,
        }

    def get_draft_input_policy(self) -> Dict[str, Any]:
        return {
            "shift_prefill_tokens": self.shift_prefill_tokens,
            "shift_prefill_positions": self.shift_prefill_positions,
            "multimodal_shift_mode": self.multimodal_shift_mode,
            "has_prepare_draft_prefill_hook": self.has_prepare_draft_prefill_hook,
        }

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        self.kv_cache = init_resource.kv_cache
        return True

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> Any:
        del inputs, is_cuda_graph, cuda_graph_selection_mode
        return None

    def initialize_draft_resources(
        self, resources: Any = None, max_target_n_blocks: int = 0, **kwargs
    ) -> None:
        try:
            shared_aliased = resources.shared_target_kv_aliased
        except AttributeError:
            shared_aliased = False
        self.shared_kv_enabled = bool(shared_aliased)
        self.initialized_resources.append(
            {
                "resources": resources,
                "max_target_n_blocks": max_target_n_blocks,
                "shared_target_kv_aliased": self.shared_kv_enabled,
                **kwargs,
            }
        )

    def set_shared_target_kv_enabled(self, enabled: bool) -> None:
        self.shared_kv_enabled = bool(enabled)

    def clone_for_cuda_graph(self, **kwargs) -> "ScriptedDraftPyModel":
        del kwargs
        return self

    def set_mtp_indexer_role(self, role: int) -> None:
        self.indexer_role = int(role)

    def load_mtp_indexer_topk(self, topk: torch.Tensor) -> None:
        self.loaded_topk = topk.detach().clone()

    def snapshot_mtp_indexer_topk(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(
            (batch_size, max(1, self.mtp_indexer_topk)),
            dtype=torch.int32,
            device="cuda",
        )

    def on_cuda_graph_warmup(self, *args, **kwargs) -> None:
        self.cg_events.append("warmup")

    def on_cuda_graph_capture_begin(self, *args, **kwargs) -> None:
        self.cg_events.append("capture_begin")

    def on_cuda_graph_capture(self, *args, **kwargs) -> None:
        self.cg_events.append("capture")

    def on_cuda_graph_replay(self, *args, **kwargs) -> None:
        self.cg_events.append("replay")

    def prepare_draft_prefill_inputs(
        self, py_model_inputs: PyModelInputs, draft_prefill_ctx: Any = None
    ) -> Optional[PyModelInputs]:
        self.prep_hook_calls.append(
            {
                "input_ids": py_model_inputs.input_ids.detach().cpu().tolist(),
                "ctx": draft_prefill_ctx,
            }
        )
        return py_model_inputs

    def release_buffers(self) -> None:
        pass

    def _record_call(self, bucket: List[Dict[str, Any]], inputs: PyModelInputs) -> None:
        if torch.cuda.is_current_stream_capturing():
            return
        try:
            mm = inputs.multimodal_inputs
        except AttributeError:
            mm = None
        try:
            emb = inputs.embedding_inputs
        except AttributeError:
            emb = None
        try:
            mm_locs = mm.mm_features_locs if mm is not None else None
        except AttributeError:
            mm_locs = None
        try:
            text_mask = emb.text_tokens_mask if emb is not None else None
        except AttributeError:
            text_mask = None
        bucket.append(
            {
                "input_ids": inputs.input_ids.detach().cpu().tolist(),
                "combo_position_ids": (
                    inputs.combo_position_ids.detach().cpu().tolist()
                    if inputs.combo_position_ids is not None
                    and inputs.combo_position_ids.numel() > 0
                    else []
                ),
                "has_input_hiddens": inputs.input_hiddens is not None
                and inputs.input_hiddens.numel() > 0,
                "mm_features_locs": (
                    mm_locs.detach().cpu().tolist()
                    if mm_locs is not None and mm_locs.numel() > 0
                    else []
                ),
                "text_tokens_mask": (
                    text_mask.detach().cpu().tolist()
                    if text_mask is not None and text_mask.numel() > 0
                    else []
                ),
            }
        )

    def _build_output(
        self, inputs: PyModelInputs, *, for_propose: bool = False
    ) -> PyModelOutputs:
        ids = inputs.input_ids.reshape(-1)
        next_toks = torch.remainder(
            ids.to(torch.int64) + self.step_delta, self.mod_vocab
        )
        hidden = torch.nn.functional.one_hot(
            next_toks, num_classes=self.hidden_size
        ).to(torch.bfloat16)

        out = PyModelOutputs(hidden)
        if self.owns_draft_sampling and (for_propose or self.commit_method is None):
            # Populate post-refactor Python-owned draft sampling outputs using pure CUDA ops
            attn = inputs.attention_inputs
            b = max(1, int(attn.input_lengths.numel())) if attn is not None else 1
            if attn is not None:
                try:
                    is_prefill = bool(attn.is_prefill)
                except AttributeError:
                    is_prefill = False
            else:
                is_prefill = False
            capturing = torch.cuda.is_current_stream_capturing()
            if self.block_width > 1:
                if self.commit_method is not None and for_propose:
                    anchors = ids.reshape(b, -1)[:, 0].to(torch.int64).unsqueeze(1)
                elif (
                    is_prefill
                    and attn is not None
                    and attn.input_lengths.numel() > 0
                    and not capturing
                ):
                    lens = attn.input_lengths.to(device=ids.device, dtype=torch.int64)
                    last_idx = (torch.cumsum(lens, dim=0) - 1).clamp(
                        0, max(0, ids.numel() - 1)
                    )
                    anchors = ids[last_idx].to(torch.int64).unsqueeze(1)
                else:
                    anchors = ids.reshape(b, -1)[:, 0].to(torch.int64).unsqueeze(1)
                offsets = torch.arange(
                    1,
                    self.block_width + 1,
                    dtype=torch.int64,
                    device=ids.device,
                ).unsqueeze(0)
                sampled_t = torch.remainder(
                    anchors + offsets * self.step_delta, self.mod_vocab
                ).to(torch.int32)
            else:
                if self.commit_method is not None and for_propose:
                    anchors = ids.reshape(b, -1)[:, 0].to(torch.int64).unsqueeze(1)
                elif (
                    attn is not None
                    and attn.input_lengths.numel() > 0
                    and not capturing
                ):
                    lens = attn.input_lengths.to(device=ids.device, dtype=torch.int64)
                    last_idx = (torch.cumsum(lens, dim=0) - 1).clamp(
                        0, max(0, ids.numel() - 1)
                    )
                    anchors = ids[last_idx].to(torch.int64).unsqueeze(1)
                else:
                    anchors = ids.reshape(b, -1)[:, -1].to(torch.int64).unsqueeze(1)
                sampled_t = torch.remainder(
                    anchors + self.step_delta, self.mod_vocab
                ).to(torch.int32)
            probs = torch.nn.functional.one_hot(
                sampled_t.to(torch.int64), num_classes=self.vocab_size
            ).to(torch.float32) * float(self.emitted_prob_bias)
            try:
                out.draft_tokens = sampled_t
            except AttributeError:
                pass
            try:
                out.draft_probs = probs
            except AttributeError:
                pass
            try:
                out.draft_token_ids_are_point_mass = False
            except AttributeError:
                pass
        return out

    def forward_commit(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        del fmha_impl
        self._record_call(self.commit_calls, inputs)
        self._last_committed_anchors = inputs.input_ids
        return self._build_output(inputs, for_propose=False)

    def forward_propose(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        del fmha_impl
        self._record_call(self.propose_calls, inputs)
        return self._build_output(inputs, for_propose=True)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        del fmha_impl
        self._record_call(self.forward_calls, inputs)
        return self._build_output(inputs, for_propose=True)


def create_harness_session(
    target_model: Any,
    draft_model: Any,
    *,
    sp_type: SpeculativeType = SpeculativeType.MTP,
    executor_kind: str = "mtp",
    gen_num_per_cycle: int = 2,
    vocab_size: int = 128,
    hidden_size: int = 64,
    target_num_layers: int = 2,
    draft_num_layers: int = 1,
    num_heads: int = 4,
    kv_head_num: int = 4,
    size_per_head: int = 16,
    tokens_per_block: int = 4,
    max_seq_len: int = 128,
    dspark_mask_token_id: int = 7,
    dspark_sample_from_anchor: bool = True,
    allow_cuda_graph: bool = False,
    is_multimodal: bool = False,
    position_id_len_factor: int = 1,
    mm_position_ids_style: int = 0,
    has_positional_encoding: bool = False,
    role_type: RoleType = RoleType.PDFUSION,
    eos_token_id: int = 127,
    hc_mult: int = 1,
    draft_vocab_size: int = 0,
    target_lm_head_weight: Optional[torch.Tensor] = None,
    draft_lm_head_weight: Optional[torch.Tensor] = None,
    d2t_map: Optional[torch.Tensor] = None,
    prefill_chunk_size: int = 0,
    reuse_cache: bool = False,
    target_model_type: str = "generic_target",
    draft_model_type: str = "generic_draft",
    indexer_topk: int = 0,
    is_sparse: bool = False,
):
    harness = load_cpp_harness()
    if target_lm_head_weight is None:
        try:
            target_lm_head_weight = target_model.lm_head_weight
        except AttributeError:
            target_lm_head_weight = make_scripted_lm_head(vocab_size, hidden_size)
    if draft_lm_head_weight is None:
        eff_v = draft_vocab_size if draft_vocab_size > 0 else vocab_size
        try:
            draft_lm_head_weight = draft_model.lm_head_weight
        except AttributeError:
            draft_lm_head_weight = make_scripted_lm_head(eff_v, hidden_size)

    return harness.SpeculativeHarnessSession(
        target_py_model=target_model,
        draft_py_model=draft_model,
        sp_type=sp_type,
        executor_kind=executor_kind,
        gen_num_per_cycle=gen_num_per_cycle,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        target_num_layers=target_num_layers,
        draft_num_layers=draft_num_layers,
        num_heads=num_heads,
        kv_head_num=kv_head_num,
        size_per_head=size_per_head,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        dspark_mask_token_id=dspark_mask_token_id,
        dspark_sample_from_anchor=dspark_sample_from_anchor,
        allow_cuda_graph=allow_cuda_graph,
        is_multimodal=is_multimodal,
        position_id_len_factor=position_id_len_factor,
        mm_position_ids_style=mm_position_ids_style,
        role_type=role_type,
        eos_token_id=eos_token_id,
        hc_mult=hc_mult,
        draft_vocab_size=draft_vocab_size,
        target_lm_head_weight=target_lm_head_weight,
        draft_lm_head_weight=draft_lm_head_weight,
        prefill_chunk_size=prefill_chunk_size,
        reuse_cache=reuse_cache,
        target_model_type=target_model_type,
        draft_model_type=draft_model_type,
        indexer_topk=indexer_topk,
        is_sparse=is_sparse,
        has_positional_encoding=has_positional_encoding,
        d2t_map=d2t_map if d2t_map is not None else torch.Tensor(),
    )
