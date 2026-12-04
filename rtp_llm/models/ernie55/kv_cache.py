"""ERNIE-5.5-Flash KV cache spec descriptors.

Each layer routes to independent pools selected by its ``compress_ratios``
entry (mirrors ``rtp_llm/models/dsv4_kv_cache.py``):

  ==========  ====================================================
  ratio       pools
  ==========  ====================================================
  128 (H)     ``hca_kv`` (compressed 512-d latent rows, one per
              128-token block), ``hca_state`` (compressor running
              state: fp32 ``wkv.x | wgate.x + ape[pos % 128]`` per token,
              ring of ``compression_ratio = 128`` entries), ``swa_kv``
              (token window ring, 512-d rotated latent)
  -2  (D)     ``d_kv`` (576-wide latent key per token: 512 c_kv + 64
              k_pe), ``ernie_indexer_kv`` (128-d rotated indexer K per
              token)
  ==========  ====================================================

H layers reuse the dsv4 HCA pool shapes and tags (``hca_kv`` /
``hca_state`` / ``swa_kv`` -- the dsv4 kernels hard-code ``swa_kv``).  D
layers are ERNIE-specific (absorbed-MLA latent + DSA indexer over the raw
latent): the D layer has no compressor, so there is no indexer state, and
``d_kv`` stores every token, so the 128-token window is simply the last 128
rows of ``d_kv`` (no separate D window pool).

Byte layout note: the BF16 widths (H 1024 B, D 1152 B, indexer 256 B) are
the layouts the eager paged path (``models_py/modules/ernie55/paged_pools.py``)
reads.  The FP8 branch pins the kernel-exact containers: d_kv 656 B
(512 e4m3 NoPE + 4 x fp32 128-block scales + 64 bf16 RoPE — the
``flash_mla_with_kvcache(is_fp8_kvcache=True)`` layout) and the indexer
132 B (DeepGEMM paged-mqa block-split); the H pools stay logical-width
until their kernel migration.
"""

from typing import Optional, Sequence

from rtp_llm.ops import (
    CacheCapacityPolicyDesc,
    CacheCpPolicyDesc,
    CacheReusePolicyDesc,
    CacheTailPolicyDesc,
    CpBlockSliceMode,
    CpPrefillSliceLayout,
    DataType,
    KVCacheSpecDesc,
    KVCacheSpecType,
    OpaqueBlockEntryCountMode,
)

HCA_LAYER_COMPRESS_RATIO = 128
D_LAYER_COMPRESS_RATIO = -2

HCA_KV_TAG = "hca_kv"
HCA_STATE_TAG = "hca_state"
SWA_KV_TAG = "swa_kv"
D_KV_TAG = "d_kv"
INDEXER_KV_TAG = "ernie_indexer_kv"

H_LAYER_TAGS = (HCA_KV_TAG, HCA_STATE_TAG, SWA_KV_TAG)
D_LAYER_TAGS = (D_KV_TAG, INDEXER_KV_TAG)

_COMPRESSED_KV_KIND = "compressed_kv"
_FIXED_STATE_KIND = "fixed_state"
_SLIDING_WINDOW_KV_KIND = "sliding_window_kv"

# FlashMLA-compatible block stride alignment (576-byte multiple), used when
# the FP8 entry width matches the MLA latent family.
_MLA_BLOCK_ALIGNMENT_BYTES = 576
SWA_WINDOW_ENTRIES = 128
HCA_STATE_POOL_BLOCKS = 256
TOKENS_PER_BLOCK = 256


def _make_desc(
    tag: str,
    kind: str,
    entry_elems: int,
    dtype: DataType,
    compression_ratio: int = 1,
    mla_align: bool = False,
) -> KVCacheSpecDesc:
    desc = KVCacheSpecDesc()
    desc.tag = tag
    desc.dtype = dtype
    desc.entry_elems = entry_elems
    desc.entry_dtype = dtype

    if kind == _COMPRESSED_KV_KIND:
        desc.cache_type = KVCacheSpecType.OPAQUE_KV
        desc.is_state_cache = False
        desc.entry_count_mode = OpaqueBlockEntryCountMode.KERNEL_BLOCK_COMPRESSED
        desc.compression_ratio = compression_ratio
        if mla_align:
            desc.block_stride_bytes_alignment = _MLA_BLOCK_ALIGNMENT_BYTES
        return desc

    desc.cache_type = KVCacheSpecType.OPAQUE_STATE
    desc.is_state_cache = True
    desc.entry_count_mode = OpaqueBlockEntryCountMode.STATE_RING

    reuse = CacheReusePolicyDesc()
    cp = CacheCpPolicyDesc()

    if tag == HCA_STATE_TAG:
        # Ring of one compressor block (128 entries, no overlap).  Without
        # this the ratio defaults to 1 (KVCacheSpecDesc.h) and the ring holds
        # only 2 entries (OpaqueKVCacheSpec::stateRingEntries).
        desc.compression_ratio = HCA_LAYER_COMPRESS_RATIO
        cp.align_payload = True
        cp.prefill_slice_layout = CpPrefillSliceLayout.PAYLOAD
        cp.slice = CpBlockSliceMode.PAYLOAD_BYTES
        capacity = CacheCapacityPolicyDesc()
        capacity.explicit_block_num = HCA_STATE_POOL_BLOCKS
        capacity.charge_to_paged_budget = True
        desc.capacity = capacity
        reuse.enable_prefix_reuse = False
        tail = CacheTailPolicyDesc()
        tail.active_tail_blocks = 1
        tail.validate_tail_blocks = False
        desc.tail = tail
    elif tag == SWA_KV_TAG:
        desc.compression_ratio = SWA_WINDOW_ENTRIES
        cp.align_payload = True
        cp.prefill_slice_layout = CpPrefillSliceLayout.BLOCK_STRIDE
        cp.slice = CpBlockSliceMode.EQUAL_BYTES
        if mla_align:
            desc.block_stride_bytes_alignment = _MLA_BLOCK_ALIGNMENT_BYTES

    desc.state_ring_include_gen_num_per_cycle = True
    cp.scale_seq_size = True
    desc.block_stride_alignment_min_entries = SWA_WINDOW_ENTRIES
    desc.reuse = reuse
    desc.cp = cp
    return desc


def build_ernie55_kv_cache_spec_descs(
    layer_num: int,
    layer_compress_ratios: Sequence[int],
    fp8_kv: bool = False,
    h_head_dim: int = 512,
    d_latent_dim: int = 576,
    indexer_head_dim: int = 128,
    *,
    nvfp4_kv: bool = False,
) -> list[list[KVCacheSpecDesc]]:
    """Build the per-layer ERNIE-5.5 desc lists.

    H = ``[hca_kv, hca_state, swa_kv]``; D = ``[d_kv, ernie_indexer_kv]``.
    Layers past the end of ``layer_compress_ratios`` are treated as H layers.
    """
    if layer_num <= 0:
        raise ValueError(
            f"ernie55 kv cache descs require layer_num > 0, got {layer_num}"
        )
    if fp8_kv and nvfp4_kv:
        raise ValueError("ernie55 kv cache cannot enable both fp8_kv and nvfp4_kv")

    if nvfp4_kv and (h_head_dim % 16 != 0 or d_latent_dim != 576):
        raise ValueError(
            f"ernie55 nvfp4_kv requires h_head_dim%16==0 and d_latent_dim==576, got {(h_head_dim, d_latent_dim)}"
        )

    # fp8_kv scopes to the D-layer 656 B container (H keeps 1024 B BF16);
    # nvfp4_kv switches H to 288 B (256 B E2M1 + 32 B E4M3) and D to 416 B (288 B NoPE + 128 B BF16 RoPE).
    h_latent_bytes = h_head_dim // 2 + h_head_dim // 16 if nvfp4_kv else 2 * h_head_dim
    d_latent_bytes = (
        (d_latent_dim - 64) // 2 + (d_latent_dim - 64) // 16 + 128
        if nvfp4_kv
        else ((d_latent_dim - 64) + 16 + 128 if fp8_kv else 2 * d_latent_dim)
    )
    # The indexer pool always carries the FP8 container (128 B values +
    # 4 B fp32 scale per entry, block-split within each physical block)
    # regardless of the global KV dtype: the fused quant kernel writes FP8
    # unconditionally, and the container is what DeepGEMM's paged
    # fp8_paged_mqa_logits walks (128 B values region + 4 B scale region
    # per 64-entry page, viewable only when entry_bytes == 132).
    indexer_bytes = indexer_head_dim + 4

    hca_kv = _make_desc(
        HCA_KV_TAG,
        _COMPRESSED_KV_KIND,
        h_latent_bytes,
        DataType.TYPE_UINT8,
        HCA_LAYER_COMPRESS_RATIO,
    )
    hca_state = _make_desc(
        HCA_STATE_TAG,
        _FIXED_STATE_KIND,
        2 * h_head_dim,
        DataType.TYPE_FP32,
    )
    swa_kv = _make_desc(
        SWA_KV_TAG,
        _SLIDING_WINDOW_KV_KIND,
        h_latent_bytes,
        DataType.TYPE_UINT8,
    )
    d_kv = _make_desc(
        D_KV_TAG,
        _COMPRESSED_KV_KIND,
        d_latent_bytes,
        DataType.TYPE_UINT8,
        compression_ratio=1,
        # 576-byte MLA alignment applies to the BF16 latent layout only: the
        # FP8 (656 B) and NVFP4 (416 B) containers use explicit byte-stride math.
        mla_align=(not fp8_kv and not nvfp4_kv),
    )
    indexer_kv = _make_desc(
        INDEXER_KV_TAG,
        _COMPRESSED_KV_KIND,
        indexer_bytes,
        DataType.TYPE_UINT8,
        compression_ratio=1,
    )

    ratios = list(layer_compress_ratios)
    layer_descs: list[list[KVCacheSpecDesc]] = []
    for layer_id in range(layer_num):
        ratio = ratios[layer_id] if layer_id < len(ratios) else HCA_LAYER_COMPRESS_RATIO
        if ratio == HCA_LAYER_COMPRESS_RATIO:
            layer_descs.append([hca_kv, hca_state, swa_kv])
        elif ratio == D_LAYER_COMPRESS_RATIO:
            layer_descs.append([d_kv, indexer_kv])
        else:
            raise ValueError(
                f"ERNIE-5.5 only supports compress ratios 128 (H) and -2 (D), "
                f"got {ratio} at layer {layer_id}"
            )
    return layer_descs


def build_ernie55_dspark_kv_cache_spec_descs(
    layer_num: int,
    h_head_dim: int = 512,
    *,
    nvfp4_kv: bool = False,
) -> list[list[KVCacheSpecDesc]]:
    """Build per-layer ``swa_kv``-only descriptors for ERNIE-5.5 DSpARK draft."""
    if layer_num <= 0:
        raise ValueError(
            f"ernie55 dspark kv cache descs require layer_num > 0, got {layer_num}"
        )
    if nvfp4_kv and h_head_dim % 16 != 0:
        raise ValueError(
            f"ernie55 dspark nvfp4_kv requires h_head_dim % 16 == 0, got {h_head_dim}"
        )
    entry_bytes = h_head_dim // 2 + h_head_dim // 16 if nvfp4_kv else 2 * h_head_dim
    swa_kv = _make_desc(
        SWA_KV_TAG,
        _SLIDING_WINDOW_KV_KIND,
        entry_bytes,
        DataType.TYPE_UINT8,
    )
    return [[swa_kv] for _ in range(layer_num)]


def resolve_ernie55_tokens_per_block(
    tokens_per_block: int, framework_default: int = 64
) -> Optional[int]:
    """Promote the physical block size to 256 (dsv4 convention), unless the."""
    if tokens_per_block == framework_default:
        return TOKENS_PER_BLOCK
    return None
