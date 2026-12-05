"""Checkpoint-owned DeepSeek V4 FP8 attention, indexer, and compressor modules.

These subclasses keep all NewLoader parameter ownership, ReadSpec slicing,
device preflight, and post-load layout preparation inside ``new_models/``
while inheriting the unmodified forward kernels from ``modules/dsv4/fp8/``.
"""

from typing import Optional

import torch
from torch import nn

from rtp_llm.models_py.module_base import (
    ResidentParameterBinderMixin,
    RtpModule,
    copy_weight_,
)
from rtp_llm.models_py.modules.dsv4.cp import _CP_ROLE_INDEXER, _CP_ROLE_MAIN
from rtp_llm.models_py.modules.dsv4.fp8._indexer_score import (
    supports_mqa_logits,
    supports_paged_mqa_logits,
)
from rtp_llm.models_py.modules.dsv4.fp8._wo_a_layout import (
    prepare_wo_a_stacked as _prepare_wo_a_stacked,
)
from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8
from rtp_llm.models_py.modules.dsv4.fp8.compressor import (
    INDEXER_ENTRY_BYTES,
    INDEXER_HEAD_DIM,
    KV_ENTRY_BYTES,
    KV_HEAD_DIM,
    CompressorFP8,
    _CompressorNorm,
)
from rtp_llm.models_py.modules.dsv4.fp8.indexer import IndexerFP8
from rtp_llm.models_py.new_models.deepseek_v4.linear_owner import Dsv4FP8Linear
from rtp_llm.models_py.read_spec import make_sharded_read_spec, unwrap_checkpoint_tensor


class OwnedV4CompressorFP8(CompressorFP8, RtpModule):
    """Checkpoint-owned FP8 KV cache compressor reusing ``CompressorFP8`` forward."""

    def __init__(
        self,
        dim: int,
        head_dim: int,
        rope_head_dim: int,
        compress_ratio: int,
        max_batch_size: int,
        *,
        cp_role: str,
        norm_eps: float = 1e-6,
        rotate: bool = False,
    ):
        super(CompressorFP8, self).__init__()
        assert head_dim in (KV_HEAD_DIM, INDEXER_HEAD_DIM), (
            f"CompressorFP8 supports head_dim in {{{KV_HEAD_DIM}, "
            f"{INDEXER_HEAD_DIM}}}; got {head_dim}"
        )
        if type(dim) is not int or dim <= 0:
            raise ValueError("Compressor dim must be a positive integer")
        if compress_ratio not in (4, 128):
            raise ValueError("Compressor checkpoint owner requires ratio 4 or 128")
        assert cp_role in (_CP_ROLE_MAIN, _CP_ROLE_INDEXER), (
            f"CompressorFP8 cp_role must be one of "
            f"{{{_CP_ROLE_MAIN!r}, {_CP_ROLE_INDEXER!r}}}; got {cp_role!r}"
        )
        self.dim = dim
        self.head_dim = head_dim
        self._cp_role = cp_role
        self.rope_head_dim = rope_head_dim
        self.compress_ratio = compress_ratio
        self.overlap = compress_ratio == 4
        self.rotate = rotate
        self.norm_eps = norm_eps
        coff = 1 + self.overlap
        self.coff = coff
        self._pool_entry_bytes = (
            KV_ENTRY_BYTES if head_dim == KV_HEAD_DIM else INDEXER_ENTRY_BYTES
        )

        self.ape = nn.Parameter(
            torch.empty((compress_ratio, coff * head_dim), dtype=torch.float32),
            requires_grad=False,
        )
        self.wkv = nn.Linear(dim, coff * head_dim, bias=False, device="meta")
        self.wgate = nn.Linear(dim, coff * head_dim, bias=False, device="meta")
        with torch.no_grad():
            self.wkv.weight = nn.Parameter(
                torch.empty((coff * head_dim, dim), dtype=torch.bfloat16),
                requires_grad=False,
            )
            self.wgate.weight = nn.Parameter(
                torch.empty((coff * head_dim, dim), dtype=torch.bfloat16),
                requires_grad=False,
            )
        self.norm = _CompressorNorm(head_dim)
        self.norm.weight = nn.Parameter(
            torch.empty(head_dim, dtype=torch.bfloat16),
            requires_grad=False,
        )

        self._wkv_wgate_fused: Optional[torch.Tensor] = None
        self._kv_cache_t: int = 0
        self.freqs_cis: Optional[torch.Tensor] = None
        self._cos_sin_cache: Optional[torch.Tensor] = None
        self._state_tokens_per_block: int = 0
        self._cp_ctx = None
        self._cp_gather_stream = None
        self._kv_cache_sharded: bool = False
        self._profile_label: Optional[str] = None

    def process_weights_after_loading(self) -> None:
        if self._wkv_wgate_fused is None:
            self._fuse_wkv_wgate(self.coff)

    def _apply(self, fn, recurse=True):
        had_fused_projection = self._wkv_wgate_fused is not None
        result = super()._apply(fn, recurse=recurse)
        if had_fused_projection and (
            self._wkv_wgate_fused.device != self.wkv.weight.device
            or self._wkv_wgate_fused.dtype != self.wkv.weight.dtype
            or self.wkv.weight.data_ptr() != self._wkv_wgate_fused.data_ptr()
            or self.wgate.weight.data_ptr()
            != self._wkv_wgate_fused[self.coff * self.head_dim :].data_ptr()
        ):
            # .to()/FST device preparation must not leave a stale CPU view in
            # the GEMM cache while the live parameters have moved elsewhere.
            self._fuse_wkv_wgate(self.coff)
        return result


class OwnedV4IndexerFP8(ResidentParameterBinderMixin, IndexerFP8, RtpModule):
    """Checkpoint-owned FP8 lightning indexer reusing ``IndexerFP8`` forward."""

    def __init__(
        self,
        dim: int,
        q_lora_rank: int,
        index_n_heads: int,
        index_head_dim: int,
        rope_head_dim: int,
        index_topk: int,
        compress_ratio: int,
        max_batch_size: int,
        max_seq_len: int,
        norm_eps: float = 1e-6,
    ):
        super(IndexerFP8, self).__init__()
        assert index_head_dim == INDEXER_HEAD_DIM, (
            f"IndexerFP8 locked to index_head_dim={INDEXER_HEAD_DIM} "
            f"(matches CompressorFP8 132B layout); got {index_head_dim}"
        )
        self.dim = dim
        self.n_heads = index_n_heads
        self.head_dim = index_head_dim
        self.rope_head_dim = rope_head_dim
        self.index_topk = index_topk
        self.q_lora_rank = q_lora_rank
        self.softmax_scale = self.head_dim**-0.5
        self.compress_ratio = compress_ratio

        self._weights_proj_folded = False
        self._resident_projection = False
        self.wq_b = Dsv4FP8Linear(q_lora_rank, index_n_heads * index_head_dim)
        self.weights_proj = nn.Parameter(
            torch.empty((index_n_heads, dim), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.compressor = OwnedV4CompressorFP8(
            dim=dim,
            head_dim=index_head_dim,
            rope_head_dim=rope_head_dim,
            compress_ratio=compress_ratio,
            max_batch_size=max_batch_size,
            cp_role=_CP_ROLE_INDEXER,
            norm_eps=norm_eps,
            rotate=True,
        )
        self.max_batch_size = max_batch_size
        self._kv_cache_t = max_seq_len // compress_ratio
        self._kv_cache_d = index_head_dim
        self.freqs_cis: Optional[torch.Tensor] = None
        self._cp_ctx = None

    def load_weights(self, weights):
        items = weights.items() if issubclass(type(weights), dict) else weights

        def checkpoint_names():
            for name, value in items:
                # Runtime consumes a Tensor, so this one checkpoint Linear
                # weight is owned directly on the indexer, without a W.* map.
                if name == "weights_proj.weight":
                    name = "weights_proj"
                yield name, value

        RtpModule.load_weights(self, checkpoint_names())

    def validate_runtime_device(self, device):
        if torch.device(device).type != "cuda" or torch.version.hip:
            raise RuntimeError("IndexerFP8 requires CUDA execution")
        self.wq_b.validate_runtime_device(device)
        # Group-128 MQA does not necessarily use DeepGEMM. In particular
        # main dispatches SM100 with DeepGEMM >=2.8.1 to Triton. Validate
        # the selected prefill and decode backends rather than forcing the
        # older wheel's symbols onto both. Decode may additionally route to
        # Triton for an unsupported pool block size.
        try:
            from rtp_llm.models_py.triton_kernels import legacy_fp8_indexer_score

            required = [
                (
                    "legacy_fp8_paged_mqa_logits",
                    lambda: legacy_fp8_indexer_score.legacy_fp8_paged_mqa_logits,
                )
            ]
            if supports_mqa_logits(device) or supports_paged_mqa_logits(device):
                import deep_gemm
            if supports_mqa_logits(device):
                required.append(("fp8_mqa_logits", lambda: deep_gemm.fp8_mqa_logits))
            else:
                required.append(
                    (
                        "legacy_fp8_mqa_logits",
                        lambda: legacy_fp8_indexer_score.legacy_fp8_mqa_logits,
                    )
                )
            if supports_paged_mqa_logits(device):
                required.extend(
                    [
                        (
                            "fp8_paged_mqa_logits",
                            lambda: deep_gemm.fp8_paged_mqa_logits,
                        ),
                        (
                            "get_paged_mqa_logits_metadata",
                            lambda: deep_gemm.get_paged_mqa_logits_metadata,
                        ),
                    ]
                )
        except (ImportError, OSError, AttributeError) as exc:
            raise RuntimeError("IndexerFP8 cannot import its score backend") from exc
        missing = []
        for name, resolve in required:
            try:
                symbol = resolve()
            except AttributeError:
                symbol = None
            if not callable(symbol):
                missing.append(name)
        if missing:
            raise RuntimeError(f"IndexerFP8 missing score symbols: {missing}")

    def bind_resident_parameters(self, bank, prefix):
        # Both cold publication and warm attach bind the raw, read-only
        # checkpoint before post-load. Do not fold into that shared record.
        self._resident_projection = True

    def process_weights_after_loading(self):
        if self._weights_proj_folded:
            return
        self.validate_weights_loaded()
        scale = self.softmax_scale * self.n_heads**-0.5
        with torch.no_grad():
            if self._resident_projection:
                # Keep the registered Parameter identity, but give this
                # runtime its own folded storage. Other workers see raw bytes.
                self.weights_proj.set_(self.weights_proj * scale)
            else:
                self.weights_proj.mul_(scale)
        self._weights_proj_folded = True


class OwnedV4AttentionFP8(AttentionFP8, RtpModule):
    """Checkpoint-owned DeepSeek V4 FP8 attention reusing ``AttentionFP8`` forward."""

    def __init__(
        self,
        layer_id: int,
        dim: int,
        n_heads: int,
        q_lora_rank: int,
        head_dim: int,
        rope_head_dim: int,
        o_lora_rank: int,
        o_groups: int,
        window_size: int,
        compress_ratio: int,
        compress_rope_theta: float,
        rope_theta: float,
        rope_factor: float,
        beta_fast: int,
        beta_slow: int,
        original_seq_len: int,
        max_batch_size: int,
        max_seq_len: int,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        norm_eps: float = 1e-6,
        tp_size: int = 1,
        tp_rank: int = 0,
    ):
        RtpModule.__init__(self)
        self.layer_id = layer_id
        self.dim = dim
        self.q_lora_rank = q_lora_rank
        self.o_lora_rank = o_lora_rank
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.window_size = window_size
        self.compress_ratio = compress_ratio
        self.eps = norm_eps
        self.softmax_scale = head_dim**-0.5
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        assert (
            n_heads % tp_size == 0
        ), f"n_heads={n_heads} not divisible by tp_size={tp_size}"
        assert (
            o_groups % tp_size == 0
        ), f"o_groups={o_groups} not divisible by tp_size={tp_size}"
        self.n_heads = n_heads // tp_size
        self.n_groups = o_groups // tp_size

        self.wq_a = Dsv4FP8Linear(dim, q_lora_rank)
        self.wq_b = Dsv4FP8Linear(
            q_lora_rank,
            n_heads * head_dim,
            tp_size=tp_size,
            tp_rank=tp_rank,
            partition="column",
        )
        self.wkv = Dsv4FP8Linear(dim, head_dim)
        self.wo_b = Dsv4FP8Linear(
            o_groups * o_lora_rank,
            dim,
            tp_size=tp_size,
            tp_rank=tp_rank,
            partition="row",
        )
        if (n_heads * head_dim) % o_groups or o_lora_rank % 128:
            raise ValueError(
                "V4 grouped output projection requires aligned, whole groups"
            )
        grouped_k = n_heads * head_dim // o_groups
        if grouped_k % 128:
            raise ValueError("V4 grouped output K must align to 128")
        self.wo_a_w = nn.Parameter(
            torch.empty(
                (self.n_groups * o_lora_rank, grouped_k), dtype=torch.float8_e4m3fn
            ),
            requires_grad=False,
        )
        self.wo_a_s = nn.Parameter(
            torch.empty(
                (self.n_groups * o_lora_rank // 128, grouped_k // 128),
                dtype=torch.float8_e8m0fnu,
            ),
            requires_grad=False,
        )
        self.q_norm = nn.Parameter(
            torch.empty(q_lora_rank, dtype=torch.bfloat16), requires_grad=False
        )
        self.kv_norm = nn.Parameter(
            torch.empty(head_dim, dtype=torch.bfloat16), requires_grad=False
        )
        self.attn_sink = nn.Parameter(
            torch.empty(self.n_heads, dtype=torch.float32), requires_grad=False
        )
        self._checkpoint_shapes = {
            "wo_a.weight": (o_groups * o_lora_rank, grouped_k),
            "wo_a.scale": (o_groups * o_lora_rank // 128, grouped_k // 128),
            "attn_sink": (n_heads,),
        }
        self.register_buffer("_wo_a_stk_w", None, persistent=False)
        self.register_buffer("_wo_a_stk_s", None, persistent=False)
        self.compressor = None
        self.indexer = None
        if compress_ratio:
            self.compressor = OwnedV4CompressorFP8(
                dim=dim,
                head_dim=head_dim,
                rope_head_dim=rope_head_dim,
                compress_ratio=compress_ratio,
                max_batch_size=max_batch_size,
                cp_role=_CP_ROLE_MAIN,
                norm_eps=norm_eps,
            )
            self.compressor._profile_label = (
                f"L{layer_id:02d}.{'csa_main' if compress_ratio == 4 else 'hca_main'}"
            )
            self.compressor.configure_kv_cache_shape(max_seq_len // compress_ratio)
            if compress_ratio == 4:
                self.indexer = OwnedV4IndexerFP8(
                    dim=dim,
                    q_lora_rank=q_lora_rank,
                    index_n_heads=index_n_heads,
                    index_head_dim=index_head_dim,
                    rope_head_dim=rope_head_dim,
                    index_topk=index_topk,
                    compress_ratio=compress_ratio,
                    max_batch_size=max_batch_size,
                    max_seq_len=max_seq_len,
                    norm_eps=norm_eps,
                )
                self.indexer.compressor._profile_label = (
                    f"L{layer_id:02d}.csa_nested_indexer"
                )
                self.indexer.compressor.configure_kv_cache_shape(
                    max_seq_len // compress_ratio
                )

        self._init_runtime_state(
            compress_ratio=compress_ratio,
            compress_rope_theta=compress_rope_theta,
            rope_theta=rope_theta,
            rope_factor=rope_factor,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            original_seq_len=original_seq_len,
            max_seq_len=max_seq_len,
            head_dim=head_dim,
            rope_head_dim=rope_head_dim,
            index_head_dim=index_head_dim,
        )

    def checkpoint_read_spec(self, name, shape):
        if name in self._checkpoint_shapes:
            expected = self._checkpoint_shapes[name]
            if tuple(shape) != expected:
                raise ValueError(
                    f"V4 attention {name} shape must be {expected}, got {tuple(shape)}"
                )
            return make_sharded_read_spec(name, expected, 0, self.tp_size, self.tp_rank)
        prefix, _, suffix = name.partition(".")
        if prefix in ("wq_a", "wq_b", "wkv", "wo_b"):
            submodule = self._modules[prefix] if prefix in self._modules else None
            if submodule is None:
                return None
            spec = submodule.checkpoint_read_spec(suffix, shape)
            return spec.for_checkpoint_name(name) if spec is not None else None
        return None

    def load_weights(self, weights):
        items = weights.items() if issubclass(type(weights), dict) else weights
        direct_names = {
            "wo_a.weight": "wo_a_w",
            "wo_a.scale": "wo_a_s",
            "attn_sink": "attn_sink",
        }
        norm_names = {"q_norm.weight": "q_norm", "kv_norm.weight": "kv_norm"}
        for name, value in items:
            if name in direct_names:
                parameter_name = direct_names[name]
                if parameter_name in self._rtp_loaded_weight_names:
                    raise RuntimeError(f"Duplicate V4 attention parameter {name}")
                tensor, applied = unwrap_checkpoint_tensor(value)
                spec = self.checkpoint_read_spec(
                    name, applied.source_shape if applied else tuple(tensor.shape)
                )
                if applied is None:
                    tensor, _ = unwrap_checkpoint_tensor(spec.materialize(tensor))
                elif (
                    applied.slices != spec.slices
                    or applied.shard_rank != spec.shard_rank
                ):
                    raise ValueError(
                        f"V4 attention {name} ReadSpec belongs to a different shard"
                    )
                copy_weight_(self.get_parameter(parameter_name), tensor, name)
                self._mark_weight_loaded(parameter_name)
            else:
                mapped = norm_names[name] if name in norm_names else name
                RtpModule.load_weights(self, [(mapped, value)])

    def validate_runtime_device(self, device):
        self.wq_a.validate_runtime_device(device)
        try:
            import deep_gemm
        except (ImportError, OSError, AttributeError) as exc:
            raise RuntimeError("V4 attention cannot import DeepGEMM") from exc
        try:
            fp8_einsum = deep_gemm.fp8_einsum
        except AttributeError:
            fp8_einsum = None
        if not callable(fp8_einsum):
            raise RuntimeError("V4 attention requires deep_gemm.fp8_einsum")

    def process_weights_after_loading(self):
        if self._wo_a_stk_w is not None:
            return
        self.validate_weights_loaded()
        self.validate_runtime_device(self.wo_a_w.device)
        self._wo_a_stk_w, self._wo_a_stk_s = _prepare_wo_a_stacked(
            self.wo_a_w,
            self.wo_a_s,
            self.n_groups,
            self.o_lora_rank,
            self.n_heads * self.head_dim // self.n_groups,
        )
        self.init_rope_cache(self.wo_a_w.device)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._wo_a_stk_w = None
        self._wo_a_stk_s = None
        return result
