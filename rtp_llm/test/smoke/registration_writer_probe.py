"""Record completed sparse writers and the real device pages selected by the service."""

import json
import os
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import as_attention_inputs_by_tag

_scope = threading.local()


def _rank():
    return dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", 0))


def _record(ctx, **row):
    dest = Path(ctx.runtime.config["evidence"])
    rank = _rank()
    label = (dest / "active_request").read_text().strip()
    with (dest / f"{label}.rank{rank}.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(row, rank=rank, pid=os.getpid())) + "\n")


def _begin(ctx, producer, cache, inputs):
    _scope.producer = producer
    _scope.prefill_only = (
        Path(ctx.runtime.config["evidence"]) / "active_request"
    ).read_text().strip() == "prefill-only"
    _scope.pools = {}
    for layer in range(cache.layer_count):
        for group in cache.get_layer_cache_groups(layer):
            addr = group.kv_cache_base.data_ptr()
            if addr in _scope.pools:
                raise AssertionError(f"layer pools alias at {addr}")
            _scope.pools[addr] = (layer, str(group.tag))
    destinations = []
    for tag, group in as_attention_inputs_by_tag(inputs, cache).items():
        if _scope.prefill_only and producer == "target" and str(tag) == "swa_kv":
            _scope.swa_table = group.kv_cache_kernel_block_id_device.reshape(
                -1
            ).tolist()
            _scope.swa_span = cache.get_seq_size_per_block(tag)
        points = group.cache_save_positions
        blocks = group.cache_save_block_ids
        if points is not None and blocks is not None:
            for point, block in zip(
                points.reshape(-1).tolist(), blocks.reshape(-1).tolist()
            ):
                if point > 0 and block >= 0:
                    destinations.append(
                        {"endpoint": point, "tag": str(tag), "id": block}
                    )
    _record(
        ctx,
        event="forward",
        producer=producer,
        layers=cache.layer_count,
        prepared=destinations,
    )


def forward_started(ctx):
    cache = ctx.args[1]
    _begin(
        ctx,
        "mtp" if cache.layer_count == 1 else "target",
        cache,
        ctx.kwargs["attention_inputs"],
    )


def forward_finished(ctx):
    _record(
        ctx,
        event="forward_returned",
        producer=_scope.producer,
        layers=ctx.args[1].layer_count,
    )


def commit_started(ctx):
    _begin(ctx, "dspark", ctx.args[0].kv_cache, ctx.args[1].attention_inputs)


def commit_finished(ctx):
    _record(
        ctx,
        event="forward_returned",
        producer="dspark",
        layers=ctx.args[0].kv_cache.layer_count,
    )


def _expected_rows(endpoint, positions, layout):
    rank = layout.get("cp_rank", 0)
    world = layout.get("cp_size", 1)
    if "ratio" in layout:
        physical, ratio = layout["physical_tokens_per_block"], layout["ratio"]
        begin = (((endpoint - 1) // physical // world) * world + rank) * physical
        return sum(
            begin <= p < min(endpoint, begin + physical) and (p + 1) % ratio == 0
            for p in positions
        )
    span, entries = layout["tokens_per_block"], layout["entries_per_block"]
    begin = max((endpoint - 1) // span * span, endpoint - entries * world)
    return sum(
        begin <= p < endpoint and (p // entries) % world == rank for p in positions
    )


def observe_slots(ctx):
    original = ctx.runtime._patched[ctx.target].original_callable

    def generate():
        targets, positions, requests = ctx.args[:3]
        if targets is None:
            yield from original(*ctx.args, **ctx.kwargs)
            return
        # This smoke pins one request per forward. Independently predict how many rows
        # its token positions contribute to this rank, including empty compressed pages.
        token_positions = positions[requests == 0].tolist()
        ids = {point: block for _, point, block in targets.rows()}
        geometry = ctx.kwargs
        if "ratio" in geometry:
            stride = (
                geometry["physical_tokens_per_block"]
                // geometry["kernel_tokens_per_block"]
                * geometry["entries_per_kernel_block"]
            )
        else:
            stride = geometry["entries_per_block"]
        for endpoint, slots in original(*ctx.args, **geometry):
            selected = {
                "endpoint": int(endpoint),
                "slots": slots,
                "id": ids[endpoint],
                "stride": stride,
                "expected_rows": _expected_rows(endpoint, token_positions, geometry),
            }
            previous = getattr(_scope, "selected", None)
            _scope.selected = selected
            try:
                yield endpoint, slots
            finally:
                _scope.selected = previous

    return generate()


def runtime_slots(ctx):
    if (
        not getattr(_scope, "prefill_only", False)
        or _scope.producer != "target"
        or getattr(_scope, "selected", None) is not None
    ):
        return
    pool, slots = ctx.args[1:3]
    if _scope.pools.get(pool.data_ptr()) != (0, "swa_kv"):
        return
    # Read the mapping before the real layer-zero launch. This probe cannot
    # complete that writer on behalf of the executor.
    cp = ctx.runtime.config["cp"]
    entries = pool.shape[1] if cp == 1 else pool.shape[1] * cp // 584
    mapping = slots.reshape(-1).tolist()
    valid = [slot for slot in mapping if slot >= 0]
    pages = sorted({slot // entries for slot in valid})
    if cp > 1:
        if (
            entries != ctx.kwargs["full_entries_per_block"]
            or ctx.kwargs["cp_rank"] != _rank()
            or ctx.kwargs["cp_size"] != cp
        ):
            raise AssertionError("runtime SWA CP slice layout mismatch")
        # index_copy_ uses this compact page vector as its actual physical destination.
        compaction = ctx.kwargs["compaction"]
        blocks = compaction.unique_blocks.tolist()
        compact_slots = compaction.compact_slots.reshape(-1).tolist()
        restored = [
            blocks[s // entries] * entries + s % entries if s >= 0 else -1
            for s in compact_slots
        ]
        if sorted(blocks) != pages or restored != mapping:
            raise AssertionError(
                ("runtime SWA compact destination slots", blocks, pages)
            )
    _record(
        ctx,
        event="runtime_slots",
        producer="target",
        layer=0,
        tag="swa_kv",
        writer=ctx.target.rsplit(".", 1)[-1],
        pool=pool.data_ptr(),
        mapping=mapping,
        valid_count=len(valid),
        pages=pages,
        pool_blocks=pool.shape[0],
        entries=entries,
        span=_scope.swa_span,
        table=_scope.swa_table,
    )


def writer_returned(ctx):
    selected = getattr(_scope, "selected", None)
    name = ctx.target.rsplit(".", 1)[-1]
    if selected is None:
        if getattr(_scope, "prefill_only", False) and name.startswith(
            "quantize_and_insert"
        ):
            pool, slots = ctx.args[1:3]
            identity = _scope.pools.get(pool.data_ptr())
            if identity is not None and identity[0] == 0:
                _record(
                    ctx,
                    event="runtime_writer_returned",
                    producer=_scope.producer,
                    layer=identity[0],
                    tag=identity[1],
                    writer=name,
                    pool=pool.data_ptr(),
                )
        return
    if name == "run_save_partial_states":
        pool, slots = ctx.args[4:6]
    elif name == "run_fused_compress_kv_write":
        pool, slots = ctx.args[8:10]
    else:
        pool, slots = ctx.args[1:3]
    if slots.data_ptr() != selected["slots"].data_ptr():
        return
    layer, tag = _scope.pools[pool.data_ptr()]
    if (
        selected["endpoint"] == 800
        and _scope.producer == "target"
        and layer == 0
        and tag == "swa_kv"
        and _rank() == 1
        and selected["expected_rows"] > 0
    ):
        evidence = Path(ctx.runtime.config["evidence"])
        gate = evidence / "hold-fork-800"
        if gate.exists():
            gate.unlink()
            # The real private kernel has returned. Hold its writer scope before
            # the existing verification sync and before any later layer can run.
            marker = evidence / "held-fork-800.json"
            tmp = marker.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(
                        rank=_rank(),
                        layer=layer,
                        tag=tag,
                        endpoint=800,
                        producer=_scope.producer,
                        writer=name,
                        page=selected["id"],
                        pid=os.getpid(),
                        entered_ns=time.monotonic_ns(),
                    )
                )
            )
            tmp.replace(marker)
            deadline = time.monotonic() + 120
            while not (evidence / "release-fork-800").exists():
                if time.monotonic() > deadline:
                    (evidence / "writer-hold-timed-out").touch()
                    raise AssertionError(
                        "cancellation fixture did not release the private writer"
                    )
                time.sleep(0.05)
            _record(ctx, event="writer_released", resumed_ns=time.monotonic_ns())
    positive = slots[slots >= 0]
    torch.cuda.current_stream(slots.device).synchronize()
    count = positive.numel()
    block_ids = (positive // selected["stride"]).unique().tolist()
    _record(
        ctx,
        event="cuda_writer_completed",
        endpoint=selected["endpoint"],
        producer=_scope.producer,
        layer=layer,
        tag=tag,
        writer=name,
        count=count,
        expected_rows=selected["expected_rows"],
        block_id=selected["id"],
        actual_block_ids=block_ids,
    )
