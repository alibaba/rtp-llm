"""TPU engine-side PyWrappedModel proxy, KV sync, and forward execution subpackage (L2)."""

from .async_forward import (
    CFG_ASYNC_FORWARD, CFG_FETCH_TIMEOUT_MS, MODE_ASYNC, MODE_OFF, MODE_PROBING, MODE_V1,
    AsyncForwardConsumer, is_decode_payload, resolve_enabled, resolve_fetch_timeout_ms,
)
from .kv_sync import (
    CFG_CHUNK_MIB, CFG_NATIVE_LAYER_PUBLISH, CFG_PD_PUBLICATION_TIMEOUT_MS, CFG_STREAMS,
    ENV_CACHE_STORE_PUBLICATION_TIMEOUT_MS, ENV_ROLE_TYPE,
    LAYOUT_MHA, LAYOUT_MLA, LAYOUT_OPAQUE, NativePdBridge, NativePdLayersSpec, PdSeamError,
    format_wire_tag, install_engine_pd_seam, layer_cache_groups,
    pd_native_layer_publish_enabled, proxy_forward_store_hook, resolve_engine_role,
    resolve_group_layers, resolve_native_pd_layers, resolve_transfer_plans, rpa_packed_block_bytes, rpa_packed_shape,
    run_units, tensor_to_bytes, write_layer_kv_group,
)
from .mixed_pd import (
    INPUT_REQUEST_IDS, ForwardFetchContext, build_forward_payload, dispatch_forward_payload,
    extract_cache_block_tables, extract_explicit_request_ids, forward_mixed_pd,
    log_prefix_reuse_if_hit,
)
from .multimodal import extract_multimodal_payload, normalize_1d_positions, normalize_mrope_positions, slice_mrope_positions
from .parallel import (
    configure_bridge, configure_bridge_parallelism, configure_proxy_parallelism,
    decode_wire_bfloat16, decode_wire_tensor_bf16, encode_hiddens_wire, expand_last_token_result,
    forward_tp_broadcast, resolve_proxy_transport, resolve_tp_group, should_use_last_token_only,
)
from .vit_tpu_bridge import QWEN4_VIT_RUNNER_ALIAS, TpuVitRunnerClient, is_tpu_vit_enabled, try_create_vit_client
