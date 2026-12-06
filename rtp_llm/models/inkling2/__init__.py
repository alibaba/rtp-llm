"""Inkling-2 & Inkling-2-Loop model package.

Registration and config parsing live in ``desc.py``, exact-dtype checkpoint
weight descriptors in ``weight.py``, and the 48-logical-layer hybrid KV + sconv
cache schedule/descriptors in ``kv_cache.py``.
"""

from rtp_llm.models.inkling2.desc import (
    Inkling2,
    Inkling2Loop,
    get_inkling2_config,
    get_inkling2_logical_schedule,
)
from rtp_llm.models.inkling2.kv_cache import (
    FULL_KV_TAG,
    INKLING2_CACHE_KEY_HASH_SEED,
    SCONV_STATE_TAG,
    SWA_KV_TAG,
    Inkling2LayerStep,
    build_inkling2_kv_cache_spec_descs,
    build_inkling2_logical_schedule,
    build_inkling2_mtp_kv_cache_spec_descs,
    compute_swa_active_tail_blocks,
    configure_inkling2_kv_cache,
    configure_inkling2_mtp_kv_cache,
    resolve_local_kv_heads,
    sconv_state_entry_elems,
)
from rtp_llm.models.inkling2.mtp import (
    INKLING2_MTP_W,
    Inkling2LoopMtp,
    Inkling2Mtp,
    Inkling2MtpWeightInfo,
    get_inkling2_mtp_config,
)
from rtp_llm.models.inkling2.tokenizer import Inkling2Tokenizer
from rtp_llm.models.inkling2.weight import (
    INKLING2_W,
    Inkling2AtomicWeight,
    Inkling2ExpertAtomicWeight,
    Inkling2WeightInfo,
    merge_inkling2_loop_message_queries,
    sp_ep_0,
    sp_kv_0,
    sp_kv_1,
)

__all__ = [
    "FULL_KV_TAG",
    "INKLING2_CACHE_KEY_HASH_SEED",
    "INKLING2_MTP_W",
    "INKLING2_W",
    "SCONV_STATE_TAG",
    "SWA_KV_TAG",
    "Inkling2",
    "Inkling2AtomicWeight",
    "Inkling2ExpertAtomicWeight",
    "Inkling2LayerStep",
    "Inkling2Loop",
    "Inkling2LoopMtp",
    "Inkling2Mtp",
    "Inkling2MtpWeightInfo",
    "Inkling2Tokenizer",
    "Inkling2WeightInfo",
    "build_inkling2_kv_cache_spec_descs",
    "build_inkling2_logical_schedule",
    "build_inkling2_mtp_kv_cache_spec_descs",
    "compute_swa_active_tail_blocks",
    "configure_inkling2_kv_cache",
    "configure_inkling2_mtp_kv_cache",
    "get_inkling2_config",
    "get_inkling2_logical_schedule",
    "get_inkling2_mtp_config",
    "merge_inkling2_loop_message_queries",
    "resolve_local_kv_heads",
    "sconv_state_entry_elems",
    "sp_ep_0",
    "sp_kv_0",
    "sp_kv_1",
]
