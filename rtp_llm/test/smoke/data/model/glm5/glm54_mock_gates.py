"""Deterministic test weights for the two GLM5 loop Damp Gates.

The fixture uses independent RMSNorm gains and bias-free scalar projections in
FP32. These synthetic coefficients exercise token-dependent writes in both
passes; they are not the trained coefficients of a released model checkpoint.
"""

import json
import math
import struct

GATE_SHARD = "synthetic-loop-gates.safetensors"


def make_mock_gate_shard(hidden_size):
    if type(hidden_size) is not int or hidden_size <= 0:
        raise ValueError("Mock GLM5 Damp Gates require a positive hidden size")

    header = {}
    payload = bytearray()
    for pass_index, amplitude in enumerate((0.5, 1.25)):
        prefix = f"model.loop_damp_gates.{pass_index}"
        scale = amplitude / math.sqrt(hidden_size)
        for name, shape, values in (
            (
                "norm",
                [hidden_size],
                (
                    1 + ((column + pass_index) % 5 - 2) / 32
                    for column in range(hidden_size)
                ),
            ),
            (
                "proj",
                [1, hidden_size],
                (
                    ((column * (7 + 6 * pass_index) + 3 * pass_index) % 31 - 15)
                    * scale
                    / 15
                    for column in range(hidden_size)
                ),
            ),
        ):
            begin = len(payload)
            payload.extend(struct.pack(f"<{hidden_size}f", *values))
            header[f"{prefix}.{name}.weight"] = {
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [begin, len(payload)],
            }
    raw_header = json.dumps(header, separators=(",", ":")).encode("ascii")
    raw_header += b" " * (-len(raw_header) % 8)
    shard = struct.pack("<Q", len(raw_header)) + raw_header + payload
    return tuple(header), shard, len(payload)
