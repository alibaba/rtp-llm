"""Read actual prefill offsets and immutable/private GPU pages at each forward."""

import hashlib
import json
import threading
from pathlib import Path

import torch
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    DSV4_KERNEL_ROW_TAGS,
    as_attention_inputs_by_tag,
)
from rtp_llm.test.smoke import device_resume_attention as attention
from rtp_llm.test.smoke import registration_writer_probe as registration
from rtp_llm.test.smoke.device_resume_attention import (
    attention_enter,
    compressed,
    native_output,
    projected_query,
    projection,
    route,
)
from rtp_llm.test.smoke.device_resume_draft import packed_slice
from rtp_llm.test.smoke.registration_writer_probe import observe_slots

_draft = {}


def drop_draft():
    _draft.pop(threading.get_ident(), None)


def mtp_input(ctx):
    out, label, _ = _context(ctx)
    plan = _draft_plan(out)
    if not plan:
        return
    origin = label == plan["producer"]
    if not origin and not label.startswith(("reader_", "cold_")):
        return
    model, inputs, pre_hc, positions = ctx.args[:4]
    real = (
        model.v4.layers[0].attn._cp_ctx.local_is_real
        if ctx.runtime.config["cp"] > 1
        else torch.ones_like(positions, dtype=torch.bool)
    )
    anchor, end = plan["endpoint"], plan["length"]
    points = [anchor - 1] if origin else [anchor - 1, anchor, end - 1]
    snapshots = {}
    for point in points:
        index = torch.where((positions.reshape(-1) == point) & real.reshape(-1))[0]
        if not index.numel():
            continue
        if index.numel() != 1:
            raise ValueError(f"multiple MTP input rows at {point}")
        row = int(index.item())
        # Both inputs may share a workspace that draft forward subsequently reuses.
        snapshots[point] = (
            row,
            inputs.reshape(-1)[row].detach().clone(),
            pre_hc[row].detach().clone(),
        )
    _draft[threading.get_ident()] = snapshots


def _draft_plan(out):
    path = out / "draft-case.json"
    return json.loads(path.read_text()) if path.exists() else None


def _swa(ctx, cache, inputs, producer, stage):
    out, label, rank = _context(ctx)
    plan = _draft_plan(out)
    if not plan or not label.startswith(("reader_", "cold_")):
        return
    end, anchor = plan["length"], plan["endpoint"]
    if producer == "mtp":
        if stage != "after":
            return
        positions = [anchor - 1, anchor, end - 1]
    else:
        begin = max(0, end - plan["window"])
        if stage == "before" and (not label.startswith("reader_") or begin >= anchor):
            return
        positions = list(range(begin, anchor if stage == "before" else end))
    group = as_attention_inputs_by_tag(inputs, cache)["swa_kv"]
    table = group.kv_cache_kernel_block_id_device
    physical = cache.get_seq_size_per_block("swa_kv")
    rows = [
        packed_slice(
            cache.get_layer_cache(layer, "swa_kv").kv_cache_base,
            table,
            positions,
            physical,
            rank,
            ctx.runtime.config["cp"],
        )
        for layer in range(cache.layer_count)
    ]
    torch.save(
        {"positions": positions, "rows": torch.stack(rows)},
        out / f"{label}.{producer}.rank{rank}.{stage}.swa.pt",
    )


def _mtp(ctx):
    out, label, rank = _context(ctx)
    plan = _draft_plan(out)
    if not plan:
        return
    origin = label == plan["producer"]
    if not origin and not label.startswith(("cold_", "reader_")):
        return
    model = ctx.args[0]
    hidden = ctx.result
    snapshots = _draft.pop(threading.get_ident())
    rows = {}
    for point, (idx, token, pre_hc) in snapshots.items():
        h = hidden[idx : idx + 1]
        rows[point] = {
            "next_id": int(token),
            "target_pre_hc": pre_hc.float().cpu(),
            "draft_hidden": h.detach().float().cpu(),
            "draft_logits": torch.mm(
                h.to(model.head_weight.dtype), model.head_weight.t()
            )
            .detach()
            .float()
            .cpu(),
        }
    torch.save(rows, out / f"{label}.mtp.rank{rank}.shift.pt")
    _swa(ctx, ctx.args[1], ctx.kwargs["attention_inputs"], "mtp", "after")


def _context(ctx):
    out = Path(ctx.runtime.config["evidence"])
    return out, (out / "active_request").read_text().strip(), registration._rank()


def _digest(group, indices):
    digest = hashlib.sha256()
    for tensor in (group.kv_cache_base, group.kv_scale_base):
        if tensor is None or tensor.numel() == 0:
            continue
        rows = tensor.index_select(
            0, torch.tensor(indices, device=tensor.device, dtype=torch.long)
        )
        digest.update(rows.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def _capture(ctx, stage, producer, cache, inputs):
    out, label, rank = _context(ctx)
    tagged = as_attention_inputs_by_tag(inputs, cache)
    prefix = int(next(iter(tagged.values())).prefix_lengths.reshape(-1)[0])
    watch = (
        json.loads((out / "watch.json").read_text())
        if (out / "watch.json").exists()
        else {}
    )
    rows = []
    origin = out / "origin.json"
    if stage == "after" and origin.exists():
        plan = json.loads(origin.read_text())
        if label == plan["label"]:
            for layer in range(cache.layer_count):
                for group in cache.get_layer_cache_groups(layer):
                    tag = str(group.tag)
                    meta = tagged[tag]
                    points = meta.cache_save_positions.reshape(-1)
                    chosen = meta.cache_save_block_ids.reshape(-1)[
                        points == plan["endpoint"]
                    ].tolist()
                    if len(chosen) != 1 or chosen[0] < 0:
                        raise ValueError(
                            f"missing original {label} page at {layer}/{tag}"
                        )
                    block = chosen[0]
                    n = cache.get_seq_size_per_block(
                        tag
                    ) // cache.get_kernel_seq_size_per_block(tag)
                    preceding = []
                    if tag not in DSV4_KERNEL_ROW_TAGS:
                        last_slot = (
                            plan["endpoint"] - 1
                        ) // cache.get_seq_size_per_block(tag)
                        table = meta.kv_cache_kernel_block_id_device.reshape(-1)
                        # These fixtures' 128-token windows span at most one prior 256-token page.
                        if last_slot > 0:
                            ids = table[(last_slot - 1) * n : last_slot * n].tolist()
                            if len(ids) == n and min(ids) > 0:
                                preceding.append(
                                    {
                                        "slot": last_slot - 1,
                                        "source": ids[0] // n,
                                        "source_sha256": _digest(group, ids),
                                    }
                                )
                    rows.append(
                        {
                            "preceding": preceding,
                            "layer": layer,
                            "tag": tag,
                            "source": block,
                            "source_sha256": _digest(
                                group, list(range(block * n, (block + 1) * n))
                            ),
                        }
                    )
    if watch and label.startswith("reader_"):
        anchor = watch["endpoint"]
        for layer in range(cache.layer_count):
            for group in cache.get_layer_cache_groups(layer):
                tag = str(group.tag)
                physical = cache.get_seq_size_per_block(tag)
                pages = physical // cache.get_kernel_seq_size_per_block(tag)
                block = watch["ids"][tag]
                source_indices = list(range(block * pages, (block + 1) * pages))
                span = (
                    physical * ctx.runtime.config["cp"]
                    if tag in DSV4_KERNEL_ROW_TAGS
                    else physical
                )
                column = (anchor - 1) // span * pages
                table = tagged[tag].kv_cache_kernel_block_id_device.reshape(1, -1)
                runtime_indices = table[0, column : column + pages].tolist()
                history = []
                for page in watch["history"]:
                    if page["tag"] != tag:
                        continue
                    start = page["slot"] * pages
                    first = page["id"] * pages
                    private = table[0, start : start + pages].tolist()
                    history.append(
                        {
                            "slot": page["slot"],
                            "source": page["id"],
                            "runtime": private,
                            "source_sha256": _digest(
                                group, list(range(first, first + pages))
                            ),
                            "runtime_sha256": (
                                _digest(group, private) if stage == "before" else None
                            ),
                        }
                    )
                rows.append(
                    {
                        "layer": layer,
                        "tag": tag,
                        "history": history,
                        "source": block,
                        "runtime": runtime_indices,
                        "pages": pages,
                        "source_sha256": _digest(group, source_indices),
                        "runtime_sha256": (
                            _digest(group, runtime_indices)
                            if stage == "before"
                            else None
                        ),
                    }
                )
    record = {
        "label": label,
        "producer": producer,
        "rank": rank,
        "stage": stage,
        "prefix": prefix,
        "rows": rows,
    }
    with (out / f"{label}.resume.rank{rank}.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")


def forward_started(ctx):
    registration.forward_started(ctx)
    out, label, _ = _context(ctx)
    for tag in as_attention_inputs_by_tag(ctx.kwargs["attention_inputs"], ctx.args[1]):
        _state_spans[threading.get_ident(), tag] = ctx.args[1].get_seq_size_per_block(
            tag
        )
    attention.begin(
        ctx, out, label, "mtp" if ctx.args[1].layer_count == 1 else "target"
    )
    cache = ctx.args[1]
    _capture(
        ctx,
        "before",
        "mtp" if cache.layer_count == 1 else "target",
        cache,
        ctx.kwargs["attention_inputs"],
    )


def forward_finished(ctx):
    registration.forward_finished(ctx)
    out, label, rank = _context(ctx)
    cache = ctx.args[1]
    producer = "mtp" if cache.layer_count == 1 else "target"
    _capture(ctx, "after", producer, cache, ctx.kwargs["attention_inputs"])
    attention.finish(ctx, out, label, producer)
    if producer == "mtp":
        try:
            _mtp(ctx)
        finally:
            drop_draft()
    if producer != "target" or not label.startswith(("cold_", "reader_")):
        return
    hidden = ctx.result
    model = ctx.args[0]
    if ctx.runtime.config["cp"] > 1:
        cp = model.layers[0].attn._cp_ctx
        last = hidden[(cp.global_positions == cp.seq_len_total - 1) & cp.local_is_real]
    else:
        last = hidden[-1:]
    if last.shape[0]:
        logits = torch.mm(
            last.to(model.head_weight.dtype), model.head_weight.t()
        ).float()
        torch.save(
            {"hidden": last.detach().float().cpu(), "logits": logits.detach().cpu()},
            out / f"{label}.rank{rank}.last.pt",
        )


def commit_started(ctx):
    registration.commit_started(ctx)
    _swa(ctx, ctx.args[0].kv_cache, ctx.args[1].attention_inputs, "dspark", "before")
    _capture(
        ctx, "before", "dspark", ctx.args[0].kv_cache, ctx.args[1].attention_inputs
    )


def commit_finished(ctx):
    _dspark.pop(threading.get_ident(), None)
    _swa(ctx, ctx.args[0].kv_cache, ctx.args[1].attention_inputs, "dspark", "after")
    _capture(ctx, "after", "dspark", ctx.args[0].kv_cache, ctx.args[1].attention_inputs)


def decode_dispatch(ctx):
    from rtp_llm.models_py.modules.dsv4.kv_cache_utils import primary_attention_inputs

    out, label, _ = _context(ctx)
    if not label.startswith("reader_"):
        return
    cache, inputs = ctx.args[1], ctx.args[3]
    meta = primary_attention_inputs(inputs.attention_inputs, cache)
    out.joinpath(f"{label}.decode-dispatch.json").write_text(
        json.dumps(
            {
                "verify": bool(meta.is_target_verify),
                "layers": cache.layer_count,
            }
        )
    )


def decode_enter(ctx):
    out, label, _ = _context(ctx)
    if not label.startswith("reader_"):
        return
    model, cache, ids, meta = ctx.args[:4]
    cfg = json.loads((out / "attention-case.json").read_text())
    if not cfg["active"] or cache.layer_count != cfg["layers"]:
        return
    length = cfg["length"]
    start = int(meta.start_pos[0])
    dispatch = json.loads((out / f"{label}.decode-dispatch.json").read_text())
    if dispatch["verify"] and meta.q_len_per_req > 1:
        with (out / f"{label}.verify.jsonl").open("a") as stream:
            stream.write(
                json.dumps({"start": start, "ids": ids.reshape(-1).tolist()}) + "\n"
            )
    transfer = out / f"{label}.decode-transfer.pt"
    if start != length or transfer.exists():
        return
    positions = list(range(length - meta.window_size + 1, length))
    rows = [
        packed_slice(
            cache.get_layer_cache(i, "swa_kv").kv_cache_base,
            meta.pool_block_tables["swa_kv"],
            positions,
            cache.get_seq_size_per_block("swa_kv"),
            0,
            1,
        )
        for i in range(cache.layer_count)
    ]
    compressed, states = {}, {}
    for i in range(cache.layer_count):
        for group in cache.get_layer_cache_groups(i):
            tag = str(group.tag)
            if tag in DSV4_KERNEL_ROW_TAGS:
                compressed[i, tag] = attention.raw_compressed(
                    cache, i, tag, meta.pool_block_tables[tag], length, 0, 1
                )
            elif tag.endswith("_state"):
                states[i, tag] = attention.raw_state(
                    cache, i, tag, meta.pool_block_tables[tag], length, 0, 1
                )
    torch.save(
        {
            "start": start,
            "positions": positions,
            "packed": torch.stack(rows),
            "compressed": compressed,
            "state": states,
        },
        transfer,
    )


def dspark_positions(ctx):
    out, label, _ = _context(ctx)
    path = out / "attention-case.json"
    if not path.exists():
        return
    plan = json.loads(path.read_text())
    if not plan["active"] or (
        not label.startswith("reader_") and label not in plan["donors"]
    ):
        return
    positions = ctx.kwargs.get("gathered_positions")
    if positions is None:
        positions = ctx.args[4]
    _dspark[threading.get_ident()] = (int(ctx.args[1]), positions.detach().cpu())


_dspark = {}


def writer_returned(ctx):
    registration.writer_returned(ctx)
    out, label, rank = _context(ctx)
    name = ctx.target.rsplit(".", 1)[-1]
    plan_path = out / "attention-case.json"
    if not plan_path.exists():
        return
    plan = json.loads(plan_path.read_text())
    donor = label in plan["donors"]
    if not plan["active"] or (not donor and not label.startswith("reader_")):
        return
    selected = getattr(registration._scope, "selected", None)
    if (
        name.startswith("quantize_and_insert")
        and getattr(registration._scope, "producer", None) == "dspark"
        and selected is None
    ):
        layer, positions = _dspark[threading.get_ident()]
        end = plan["endpoint"] if donor else plan["length"]
        points = (positions >= end - 128) & (positions < end)
        k = ctx.args[0].reshape(-1, 512)[points.to(ctx.args[0].device)].detach().cpu()
        torch.save(
            {"positions": positions[points], "k": k},
            out / f"{label}.dspark.rank{rank}.layer{layer}.projected.pt",
        )
    if name == "run_fused_compress_kv_write" and selected is None:
        layer, tag = registration._scope.pools[ctx.args[8].data_ptr()]
        end = plan["endpoint"] if donor else plan["length"]
        packet = attention.compressed_operands(
            ctx,
            _state_spans[threading.get_ident(), tag],
            end,
            rank,
            ctx.runtime.config["cp"],
        )
        torch.save(packet, out / f"{label}.rank{rank}.layer{layer}.{tag}.projected.pt")
    if name == "run_save_partial_states" and donor and selected is None:
        k, score, ape, pos, pool, _ = ctx.args[:6]
        layer, tag = registration._scope.pools[pool.data_ptr()]
        points = attention.state_positions(tag, plan["endpoint"])
        include = torch.isin(
            pos, torch.tensor(points, device=pos.device, dtype=pos.dtype)
        )
        pp = pos[include]
        reference = torch.cat(
            (
                k[include].float(),
                score[include].float() + ape[pp % ctx.kwargs["compress_ratio"]].float(),
            ),
            dim=1,
        ).cpu()
        torch.save(
            {"positions": pp.cpu(), "reference": reference},
            out / f"{label}.rank{rank}.layer{layer}.{tag}.operands.pt",
        )
    if (
        name != "run_save_partial_states"
        or not donor
        or selected is None
        or selected["endpoint"] != plan["endpoint"]
    ):
        return
    k, score, ape, pos, pool, slots = ctx.args[:6]
    layer, tag = registration._scope.pools[pool.data_ptr()]
    valid = slots >= 0
    idx = torch.where(valid)[0]
    edge = plan["endpoint"]
    rank_count = ctx.runtime.config["cp"]
    physical = _state_spans[(threading.get_ident(), tag)]
    eb, width = pool.shape[1:]
    start = max(edge - eb * rank_count, (edge - 1) // physical * physical)
    expected_mask = (
        (pos >= start) & (pos < edge) & ((pos % (eb * rank_count)) // eb == rank)
    )
    expected_slots = selected["id"] * eb + pos[idx] % eb
    if not torch.equal(expected_mask, valid) or not torch.equal(
        slots[idx], expected_slots
    ):
        raise AssertionError((layer, tag, "wrong producer state positions/destination"))
    values = pool[selected["id"], pos[idx] % eb]
    # Some state pools have padded row widths. Only the stored KV and score lanes are live.
    head = k.shape[1]
    actual = (
        torch.cat((values[:, :head], values[:, width // 2 : width // 2 + head]), dim=1)
        .float()
        .cpu()
    )
    reference = torch.cat(
        (
            k[idx].float(),
            score[idx].float() + ape[pos[idx] % ctx.kwargs["compress_ratio"]].float(),
        ),
        dim=1,
    ).cpu()
    torch.save(
        {
            "positions": pos[idx].cpu(),
            "source_id": selected["id"],
            "entries": eb,
            "state_width": width,
            "actual": actual,
            "reference": reference,
        },
        out / f"{label}.rank{rank}.layer{layer}.{tag}.state.pt",
    )


_state_spans = {}
