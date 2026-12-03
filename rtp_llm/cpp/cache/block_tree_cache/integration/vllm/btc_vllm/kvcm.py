# SPDX-License-Identifier: Apache-2.0


def configured_kvcm(extra):
    if "btc_v6d" in extra or "btc_tree_library" in extra:
        raise ValueError("Use btc_kvcm and the standalone block-tree-cache wheel")
    if "btc_kvcm" in extra and "btc_pace" in extra:
        raise ValueError("Set only one of btc_kvcm and its legacy alias btc_pace")
    options = extra.get("btc_kvcm", extra.get("btc_pace"))
    if options is None:
        return None
    if not isinstance(options, dict):
        raise ValueError("btc_kvcm must contain the KVCM backend configuration")

    from btc_kvcm import KVCMStorageBackend
    from btc_vllm.torchtpu.rank_rpc import RankClient

    return KVCMStorageBackend(options, client_factory=RankClient)
