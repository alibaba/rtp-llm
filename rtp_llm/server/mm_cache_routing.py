from array import array
from itertools import islice
from typing import Any, Dict, List, Optional, Sequence, Tuple


def multimodal_routing_tokens(
    token_ids: List[int],
    separators: List[List[int]],
    include_separators: bool,
    keys: List[str],
    metadata: Optional[Dict[str, Any]],
    max_seq_len: int,
    compact: bool = False,
    expanded_spans: Optional[List[Tuple[int, int]]] = None,
    expanded_position_grids: Optional[List[Optional[Tuple[int, int]]]] = None,
) -> Tuple[Sequence[int], Optional[int]]:
    """Expand routing hashes independently of local embedding residency."""
    from libth_transformer_config import get_multimodal_token_spans

    if expanded_spans is not None:
        expanded_spans.clear()
    if expanded_position_grids is not None:
        expanded_position_grids.clear()
    spans = get_multimodal_token_spans(token_ids, separators, include_separators)
    if not spans:
        return [], None
    safe_prefix = token_ids[: spans[0][0]]
    if not keys or not metadata:
        return safe_prefix, None
    entries = {entry["key"]: entry for entry in metadata["entries"]}
    output, cursor, segment = array("i") if compact else [], 0, 0
    for key in keys:
        entry = entries.get(key)
        if not entry or not entry.get("hash_hit", entry.get("hit", False)):
            if segment >= len(spans):
                return safe_prefix, None
            output.extend(token_ids[i] for i in range(cursor, spans[segment][0]))
            return output, None
        sizes, hashes = entry["split_size"], entry["feature_hashes"]
        if not sizes or any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("invalid multimodal segment lengths")
        if sum(sizes) != len(hashes) or any(
            type(h) is not int or not -(1 << 31) <= h < (1 << 31) for h in hashes
        ):
            raise ValueError("invalid multimodal row hashes")
        hash_values = iter(hashes)
        native_segments = entry.get("routing_segments", ())
        if native_segments and len(native_segments) != len(sizes):
            raise ValueError("invalid ViT routing segment count")
        for index, size in enumerate(sizes):
            if not native_segments or index == 0:
                if segment >= len(spans):
                    raise ValueError("multimodal metadata exceeds tag count")
                begin, end = spans[segment]
                if len(output) + begin - cursor >= max_seq_len:
                    return safe_prefix, None
                output.extend(token_ids[i] for i in range(cursor, begin))
                cursor, segment = end, segment + 1
            grid, prefix, suffix = None, (), ()
            if native_segments:
                sidecar = native_segments[index]
                height, width = sidecar["grid_height"], sidecar["grid_width"]
                if height <= 0 or width <= 0 or height * width != size:
                    raise ValueError("invalid ViT routing grid")
                grid = (height, width)
                prefix, suffix = sidecar["prefix_ids"], sidecar["suffix_ids"]
            if len(output) + len(prefix) + size + len(suffix) >= max_seq_len:
                return safe_prefix, None
            output.extend(prefix)
            if expanded_spans is not None:
                expanded_spans.append((len(output), size))
            if expanded_position_grids is not None:
                expanded_position_grids.append(grid)
            output.extend(islice(hash_values, size))
            output.extend(suffix)
    if segment != len(spans):
        raise ValueError("multimodal metadata does not match tag count")
    output.extend(token_ids[i] for i in range(cursor, len(token_ids)))
    if len(output) >= max_seq_len:
        return safe_prefix, None
    return output, len(output)
