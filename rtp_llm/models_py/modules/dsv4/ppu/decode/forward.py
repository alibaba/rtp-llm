"""PPU decode forward helpers delegating to the shared DSV4 decode path."""

from rtp_llm.models_py.modules.dsv4.decode import forward as _base
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import primary_attention_inputs

build_paged_pool_specs = _base.build_paged_pool_specs
forward_layers = _base.forward_layers


def build_metadata_eager(
    v4_args, attn_inputs, device, paged_pool_specs, kv_cache=None, fp8_kv_cache=False
):
    if not fp8_kv_cache:
        attn = primary_attention_inputs(attn_inputs, kv_cache)
        if attn is None:
            return None
        lens = attn.prefix_lengths if attn.is_target_verify else attn.sequence_lengths
        if int(lens.shape[0]) == 0:
            return None
        raise ValueError("PPU DSV4 decode requires FP8 KV cache")
    return _base.build_metadata_eager(
        v4_args, attn_inputs, device, paged_pool_specs, kv_cache, fp8_kv_cache=True
    )


def forward_decode(
    v4, kv_cache, v4_args, inputs, fmha_impl=None, prepare_hidden_fn=None
):
    if fmha_impl is not None and not fmha_impl.is_dsv4_fp8_decode_fmha:
        fmha_impl = None
    if fmha_impl is None and not v4.fp8_kv_cache:
        build_metadata_eager(
            v4_args,
            inputs.attention_inputs,
            v4.embed.weight.device,
            {},
            kv_cache,
            False,
        )
    return _base.forward_decode(
        v4, kv_cache, v4_args, inputs, fmha_impl, prepare_hidden_fn=prepare_hidden_fn
    )
