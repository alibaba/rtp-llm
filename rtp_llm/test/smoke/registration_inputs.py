"""Construct a real fork and unique before/after delimiters in tokenizer space."""

import hashlib
import json

RELEASES = {
    "ordinary": (
        "DeepSeek-V4-Flash-0731",
        "6c8f3d2d3b48707541b88f32f22ef3f0f8a6b57d8523281e2b8d3cdb0ae9a023",
        "98efab455cf08dfbbbaaba6f570e1bf10bf927d2b4c3c453a59c2f6f0e3be92b",
    ),
    "mtp": (
        "DeepSeek-V4-Flash-MTP-202608",
        "b628e63398a645abc711d92207f8737dd8140f7a4ef1e0a5b3616019e0ddd818",
        "7e975ba3bef8947a94e7da0abd60888375b232b4dfad883d59653e65c6ba522a",
    ),
}


def create_view(base, mode, view):
    name, config_hash, index_hash = RELEASES["ordinary" if mode == "dspark" else mode]
    release = base / name
    cfg = (release / "config.json").read_bytes()
    idx = (release / "model.safetensors.index.json").read_bytes()
    if (hashlib.sha256(cfg).hexdigest(), hashlib.sha256(idx).hexdigest()) != (
        config_hash,
        index_hash,
    ):
        raise ValueError(f"checkpoint differs from pinned fixture: {release}")
    if mode == "dspark":
        return release
    config = json.loads(cfg)
    config["num_hidden_layers"] = 4
    config["num_nextn_predict_layers"] = int(mode == "mtp")
    config["compress_ratios"] = [0, 0, 4, 128] + ([0] if mode == "mtp" else [])
    view.mkdir()
    (view / "config.json").write_text(json.dumps(config))
    weights = {}
    for key, file in json.loads(idx)["weight_map"].items():
        if key.startswith("layers.") and int(key.split(".")[1]) >= 4:
            continue
        if key.startswith("mtp.") and not (mode == "mtp" and key.startswith("mtp.0.")):
            continue
        weights[key] = file
    expected = (7856, 7) if mode == "mtp" else (6281, 6)
    if (len(weights), len(set(weights.values()))) != expected:
        raise ValueError("incorrect four-layer tensor selection")
    (view / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weights})
    )
    files = {
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "encoding",
        *weights.values(),
    }
    for name in files:
        source = release / name
        if not source.exists():
            raise FileNotFoundError(source)
        (view / name).symlink_to(source)
    return view


def make_inputs(encode, collision=False, stem="Cache registration sample:"):
    def pad(prompt, size):
        result = prompt + " record" * (size - len(encode(prompt)))
        if len(encode(result)) != size:
            raise ValueError(f"unexpected tokenization at {size}")
        return result

    prefix = pad(stem, 800)
    source = pad(prefix + " red", 1300)
    branch = prefix + " blue"
    cut = pad(branch, 1091)
    marker = cut + " violet"
    terminal = pad(marker, 1554) + " silver"
    source_ids, ids = encode(source), encode(terminal)
    later = pad(terminal, 1600)
    later_fork = pad(prefix + " orange", 1600)
    if not (
        source_ids[:800] == ids[:800] == encode(later_fork)[:800]
        and len({source_ids[800], ids[800], encode(later_fork)[800]}) == 3
        and len(ids) == 1555
        and encode(later)[:1555] == ids
        and len(encode(marker)) == 1092
    ):
        raise ValueError(
            "fixture tokenizer did not produce distinct requested endpoints"
        )
    before, after = (800, 1555) if collision else (1091, 1092)
    before_token, after_token = ids[before], ids[after - 1]
    if (
        ids.count(before_token) != 1
        or ids.count(after_token) != 1
        or before_token in source_ids
        or after_token in source_ids
    ):
        raise ValueError("segment rules must be unique and absent from the source")
    return (
        (source, terminal, later, later_fork),
        {"before": [[before_token]], "after": [[after_token]]},
        (before, after),
    )


def required_writers(mode, compress_ratios, target_layers, cp):
    swa = (
        "quantize_and_insert_k_cache_cp_byte_sliced"
        if cp > 1
        else "quantize_and_insert_k_cache"
    )
    state, compressed = "run_save_partial_states", "run_fused_compress_kv_write"
    required = set()
    for layer in range(target_layers):
        required.add(("target", layer, "swa_kv", swa))
        ratio = compress_ratios[layer]
        if ratio == 4:
            required.update(
                {
                    ("target", layer, "csa_kv", compressed),
                    ("target", layer, "indexer_kv", compressed),
                    ("target", layer, "csa_state", state),
                    ("target", layer, "indexer_state", state),
                }
            )
        elif ratio == 128:
            required.update(
                {
                    ("target", layer, "hca_kv", compressed),
                    ("target", layer, "hca_state", state),
                }
            )
        elif ratio != 0:
            raise ValueError(f"unexpected compression ratio {ratio}")
    if mode == "mtp":
        required.add(("mtp", 0, "swa_kv", swa))
    if mode == "dspark":
        required.update(("dspark", layer, "swa_kv", swa) for layer in range(3))
    return required
