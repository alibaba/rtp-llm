"""Qwen3.8-Flash-Next cache group tags.

A leaf module on purpose: the graph-replay and state-view code validates cache
metadata and needs nothing but these names, so it must not drag in the config
and native-op stack that ``qwen4_exp_kv_cache`` needs to build spec descs.
``qwen4_exp_kv_cache`` re-exports these, so they have one definition.
"""

PLE_STATE_TAG = "ple_conv_state"
PLE_NGRAM_CTX_TAG = "ple_ngram_ctx"
INDEXER_KV_TAG = "indexer_kv"
INDEXER_STATE_TAG = "indexer_state"
INDEXER_ROPE_POS_TAG = "indexer_rope_positions"
