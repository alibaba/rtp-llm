"""Observe the actual V4.1 prefill prefix on every prefill rank."""

import json
import os
from pathlib import Path

import torch.distributed as dist
from rtp_llm.models_py.modules.dsv41.kv_cache_utils import as_tagged_attention_inputs


def rank_id():
    return dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", 0))


def record(ctx, event, **row):
    out = Path(ctx.runtime.config["evidence"])
    label = (out / "active_request").read_text().strip()
    rank = rank_id()
    with (out / f"{label}.v41.rank{rank}.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(event=event, pid=os.getpid(), **row)) + "\n")


def cache_namespace(ctx):
    rank = rank_id()
    path = Path(ctx.runtime.config["evidence"]) / f"cache-namespace.rank{rank}.json"
    if not path.exists():
        config = ctx.args[0].config
        path.write_text(
            json.dumps(
                {
                    "seed": int(config.cache_key_hash_seed),
                    "min_replay_tokens": int(config.cache_min_replay_tokens),
                }
            )
        )


def prefill(ctx):
    if (
        Path(ctx.runtime.config["evidence"]) / "active_request"
    ).read_text().strip() == "startup":
        return
    inputs = ctx.args[3]
    attn = as_tagged_attention_inputs(inputs.attention_inputs)
    positions = inputs.combo_position_ids
    record(
        ctx,
        "forward",
        prefixes=attn.prefix_lengths.reshape(-1).tolist(),
        shuffle=attn.context_parallel_info.prefill_shuffle_indices.reshape(-1).tolist(),
        input_ids=inputs.input_ids.reshape(-1).tolist(),
        positions=positions.reshape(-1).tolist() if positions is not None else [],
    )


def finished_layer(ctx):
    targets, layer, tag = ctx.args
    record(ctx, "written", tag=tag, layer=layer, rows=list(targets.rows()))
