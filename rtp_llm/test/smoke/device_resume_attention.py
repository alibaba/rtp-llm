"""Inspect real FlashMLA inputs, their physical cache rows and native BF16 output."""

import hashlib
import json
import threading
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import torch
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import as_attention_inputs_by_tag
from rtp_llm.test.smoke import device_resume_compress as compressor
from rtp_llm.test.smoke.device_resume_draft import (
    dequantize,
    packed_slice,
    unpack_slices,
)
from rtp_llm.test.smoke.registration_writer_probe import _rank

_sessions = {}


@lru_cache(maxsize=1)
def kernel_provenance():
    import flash_mla_legacy.cuda as extension
    import flash_mla_legacy.flash_mla_interface as interface

    # The cuda13 x86 wheel is pinned in deps/requirements_torch_gpu_cuda13.txt.
    values = {
        "version": metadata.version("flash_mla_legacy"),
        "binary_sha256": hashlib.sha256(
            Path(extension.__file__).read_bytes()
        ).hexdigest(),
        "wrapper_sha256": hashlib.sha256(
            Path(interface.__file__).read_bytes()
        ).hexdigest(),
        "source": "9241ae3ef9bac614dd25e45e507e089f888280e0",
        "dispatch": "sm100::fwd::head64::run_fwd_phase1_kernel<512>",
        "tile": 64,
        "warp_vote_heads": 32,
        "tile_max_log2_delta": 6,
        "score_dtype": "BF16",
        "denominator_dtype": "FP32",
    }
    if (values["version"], values["binary_sha256"], values["wrapper_sha256"]) != (
        "1.0.0+9241ae3.rtp1",
        "c08252e0be2f17846c30b04866a85115a71b208ec3e48ec9def78ff6186aa0a0",
        "4f29d3381b1b6c481642803332feae9e929a02bf2f0c264c66cab2a5e38971fa",
    ):
        raise AssertionError(("unverified native kernel version", values))
    return values


def sample_points(edge, length, window, ratio, physical, cp):
    points = {edge, edge + 1, length - 1, edge + window - 1, edge + window}
    for stride in (ratio, physical, physical * cp):
        if stride:
            boundary = (edge // stride + 1) * stride
            points.update((boundary - 1, boundary))
    return sorted(p for p in points if edge <= p < length)


def packed_reference(k):
    k = k.to(torch.bfloat16).contiguous()
    tiles = k[:, :448].float().reshape(-1, 7, 64)
    exponent = torch.ceil(torch.log2(tiles.abs().amax(-1).clamp_min(1e-4) / 448))
    quantized = (
        (tiles / torch.exp2(exponent.unsqueeze(-1)))
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    return torch.cat(
        (
            quantized.flatten(1).view(torch.uint8),
            k[:, 448:].contiguous().view(torch.uint8),
            (exponent + 127).to(torch.uint8),
        ),
        dim=-1,
    )


def dual_mma_scores(q, k):
    """Replay head64's dual QK grouping independently from the FlashMLA output."""
    # wheel 9241ae3: csrc/sm100/prefill/sparse/fwd/head64/phase1.cuh reinterprets 128 columns
    # as two 64-column streams. Each follows BF16 MMA K=16 updates. Tensor
    # Core truncation is modeled by a toward-zero FP32 accumulator update.
    # This is an independent arithmetic model, not a bit-exact ISA simulator.
    accum = [torch.zeros((len(q), len(k)), dtype=torch.float32) for _ in range(2)]
    for start in range(0, 512, 16):
        side = (start // 64) % 2
        products = q[:, start : start + 16].double() @ k[:, start : start + 16].double().T
        value = accum[side].double() + products
        nearest = value.float()
        accum[side] = torch.where(
            nearest.double().abs() > value.abs(),
            torch.nextafter(nearest, torch.zeros_like(nearest)),
            nearest,
        )
    return accum[0] + accum[1]


def staged_attention(q, k, sink, scale, *, qk=None):
    log2e = 1.4426950408889634
    if qk is None:
        qk = q.float() @ k.float().T
    if qk.shape[0] != 64:
        raise ValueError("the pinned SM100 FlashMLA head64 reference requires 64 heads")
    m = torch.full((64, 1), -1e30)
    sums = torch.zeros_like(m)
    out = torch.zeros_like(q.float())
    for i in range(0, len(k), 64):
        s = qk[:, i : i + 64]
        tile_max = s.amax(-1, keepdim=True) * (scale * log2e)
        change = (
            (tile_max - m > 6)
            .reshape(2, 32)
            .any(1)
            .repeat_interleave(32)
            .reshape(64, 1)
        )
        new = torch.where(change, torch.maximum(m, tile_max), m)
        adjust = torch.exp2(m - new)
        weights = torch.exp2(torch.addcmul(-new, s, torch.tensor(scale * log2e)))
        sums = sums * adjust + weights.sum(-1, keepdim=True)
        out = out * adjust + weights.to(torch.bfloat16).float() @ k[i : i + 64].float()
        m = new
    return (
        (out / (sums + torch.exp2(sink.float().reshape(-1, 1) * log2e - m)))
        .bfloat16()
        .float()
    )


def native_reference(q, k, sink, scale, observed, kernel):
    logits = q.float() @ k.float().T * scale
    weights = torch.softmax(
        torch.cat((logits, sink.float().reshape(-1, 1)), dim=1), dim=1
    )
    reference = weights[:, :-1] @ k.float()
    staged = staged_attention(q, k, sink, scale)
    results = {
        "fp32": bf16_criterion(observed, reference),
        "staged": bf16_criterion(observed, staged),
    }
    results["accepted_reference"] = "staged" if results["staged"]["passed"] else None
    if results["accepted_reference"] is not None:
        return results
    # The same raw Q/K, positions, scale and native outputs have already been
    # authenticated above. Limit this additional model to its qualified dispatch.
    if not (
        kernel.get("source") == "9241ae3ef9bac614dd25e45e507e089f888280e0"
        and kernel.get("dispatch") == "sm100::fwd::head64::run_fwd_phase1_kernel<512>"
        and kernel.get("sm") == [10, 3]
        and kernel.get("binary_sha256") == "c08252e0be2f17846c30b04866a85115a71b208ec3e48ec9def78ff6186aa0a0"
        and kernel.get("wrapper_sha256") == "4f29d3381b1b6c481642803332feae9e929a02bf2f0c264c66cab2a5e38971fa"
        and q.shape == (64, 512) and k.ndim == 2 and k.shape[1] == 512
        and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and observed.dtype == torch.bfloat16
    ):
        return results
    modeled = staged_attention(q, k, sink, scale, qk=dual_mma_scores(q, k))
    modeled_status = bf16_criterion(observed, modeled)
    actual = observed.reshape_as(staged).float()
    delta = (actual - staged).abs()
    rejected = ((delta >= 8e-4) & (delta / (staged.abs() + 1e-6) >= 3.01 / 128)).any(dim=1)
    rejected_heads = rejected.nonzero().flatten().tolist()
    exact_heads = torch.equal(
        observed.reshape_as(staged)[rejected].contiguous().view(torch.uint8),
        modeled[rejected].bfloat16().contiguous().view(torch.uint8),
    )
    results["dual_mma"] = {
        **modeled_status, "original_rejected_heads": rejected_heads,
        "bitwise_on_original_rejected_heads": exact_heads,
    }
    if rejected_heads and exact_heads and modeled_status["passed"]:
        results["accepted_reference"] = "dual_mma"
    return results


def bf16_criterion(observed, reference):
    actual = observed.reshape_as(reference).float()
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise AssertionError("nonfinite native attention/reference")
    error = (actual - reference).abs()
    rel = error / (reference.abs() + 1e-6)
    # FlashMLA legacy wheel 9241ae3, tests/test_flash_mla_sparse_prefill.py:46
    # and tests/kernelkit/compare.py (FP64 cosine, FP32 absolute/relative errors).
    ref64, act64 = reference.double(), actual.double()
    cosine = (
        0.0
        if ref64.square().sum() < 1e-12
        else float(
            1
            - 2 * (act64 * ref64).sum() / (act64.square().sum() + ref64.square().sum())
        )
    )
    return {
        "max_abs": float(error.max()),
        "max_rel": float(rel.max()),
        "cosine_error": cosine,
        "outside": int(((error >= 8e-4) & (rel >= 3.01 / 128)).sum()),
        "passed": bool(((error < 8e-4) | (rel < 3.01 / 128)).all())
        and abs(cosine) <= 7e-6,
    }


def raw_compressed(cache, layer, tag, table, end, rank, cp):
    ratio = 128 if tag == "hca_kv" else 4
    width, scales = (128, 4) if tag == "indexer_kv" else (576, 8)
    physical = cache.get_seq_size_per_block(tag)
    kernel = cache.get_kernel_seq_size_per_block(tag)
    buf = cache.get_layer_cache(layer, tag).kv_cache_base.view(torch.uint8)
    positions = torch.arange(ratio - 1, end, ratio, device=buf.device)
    positions = positions[(positions // physical) % cp == rank]
    columns = (positions // physical // cp) * (
        physical // kernel
    ) + positions % physical // kernel
    pages = table.reshape(-1)[columns].long()
    if (pages <= 0).any():
        raise AssertionError((tag, layer, "missing compressed runtime page"))
    offset = positions % kernel // ratio
    entries = buf.shape[1] // (width + scales)
    data = offset[:, None] * width + torch.arange(width, device=buf.device)
    scale_columns = (
        entries * width
        + offset[:, None] * scales
        + torch.arange(4 if tag == "indexer_kv" else 7, device=buf.device)
    )
    return {
        "ids": (positions // ratio).cpu(),
        "page_ids": pages.cpu(),
        "rows": buf[pages[:, None], torch.cat((data, scale_columns), dim=1)].cpu(),
    }


def begin(ctx, out, label, producer):
    path = out / "attention-case.json"
    if not path.exists():
        return
    plan = json.loads(path.read_text())
    donor = label in plan["donors"]
    reader = label.startswith(("reader_pair", "reader_")) and plan["active"]
    if not plan["active"] or (not donor and not reader):
        return
    op, cache = ctx.args[:2]
    meta = as_attention_inputs_by_tag(ctx.kwargs["attention_inputs"], cache)
    prefix = int(meta["swa_kv"].prefix_lengths.reshape(-1)[0])
    edge = plan["endpoint"]
    cp, rank = int(ctx.runtime.config["cp"]), _rank()
    packet = {
        "prefix": prefix,
        "edge": edge,
        "rank": rank,
        "cp": cp,
        "layers": {},
        "producer": producer,
        "reader": reader,
        "length": plan["length"],
        "label": label,
    }
    _sessions[threading.get_ident()] = packet
    for i, block in enumerate(op.layers):
        attn = block.attn
        win, ratio = attn.window_size, attn.compress_ratio
        span = cache.get_seq_size_per_block("swa_kv")
        info = {
            "window": win,
            "ratio": ratio,
            "physical": span,
            "sink": attn.attn_sink.detach().cpu(),
            "scale": float(attn.softmax_scale),
            "rows": {},
        }
        packet["layers"][attn.layer_id] = info
        if reader:
            info["state_before"] = {
                str(group.tag): raw_state(
                    cache,
                    i,
                    str(group.tag),
                    meta[str(group.tag)].kv_cache_kernel_block_id_device,
                    edge,
                    rank,
                    cp,
                )
                for group in cache.get_layer_cache_groups(i)
                if str(group.tag).endswith("_state")
            }
            if prefix != edge:
                raise AssertionError((label, producer, prefix, edge))
            hist = list(range(max(0, edge - win + 1), edge))
            info["history"] = packed_slice(
                cache.get_layer_cache(i, "swa_kv").kv_cache_base,
                meta["swa_kv"].kv_cache_kernel_block_id_device,
                hist,
                span,
                rank,
                cp,
            )


def projection(ctx):
    state = _sessions.get(threading.get_ident())
    if state is None:
        return
    op, _, projected = ctx.args[:3]
    layer = state["layers"][op.layer_id]
    values = projected.reshape(-1, op.head_dim)
    start, edge = state["prefix"], state["edge"]
    lo = max(start, edge - layer["window"] + 1)
    hi = min(start + len(values), state["length"] if state["reader"] else edge)
    layer["computed_end"] = start + len(values)
    layer["projected_start"] = lo
    layer["projected"] = values[max(0, lo - start) : max(0, hi - start)].detach().cpu()


def attention_enter(ctx):
    state = _sessions.get(threading.get_ident())
    if state is None or not state["reader"]:
        return
    op = ctx.args[0]
    cp = getattr(op, "_cp_ctx", None)
    if state["cp"] > 1:
        positions = cp.global_positions.reshape(-1).tolist()
        real = cp.local_is_real.reshape(-1).tolist()
    else:
        positions = ctx.args[2].reshape(-1).tolist()
        real = [True] * len(positions)
    layer = state["layers"][op.layer_id]
    layer["real_positions"] = [p for p, v in zip(positions, real) if v]
    points = sample_points(
        state["edge"],
        state["length"],
        op.window_size,
        op.compress_ratio,
        layer["physical"],
        state["cp"],
    )
    state["owners"] = {
        p: idx for idx, (p, v) in enumerate(zip(positions, real)) if v and p in points
    }


def compressed(ctx):
    state = _sessions.get(threading.get_ident())
    if state is not None and state["reader"]:
        state["layers"][ctx.args[0].layer_id]["compressed_rows"] = int(ctx.args[3].N)


def route(ctx):
    state = _sessions.get(threading.get_ident())
    if state is None or not state["reader"]:
        return
    op = ctx.args[0]
    layer = state["layers"][op.layer_id]
    kw = ctx.kwargs
    kv = kw["kv"].reshape(-1, op.head_dim)
    major, minor = torch.cuda.get_device_capability(kv.device)
    if (
        major != 10
        or (op.n_heads, op.head_dim) != (64, 512)
        or kw["q"].dtype != torch.bfloat16
    ):
        raise AssertionError("unverified sparse prefill kernel dispatch")
    layer["kernel"] = {
        **kernel_provenance(),
        "sm": [major, minor],
        "heads": op.n_heads,
        "head_dim": op.head_dim,
        "native_q_rows": len(kw["q"]),
        "indices_width": kw["indices"].shape[-1],
        "path": kw["profile_name"],
    }
    state["offset"] = 0
    # Independent compact layout: keep this rank's Q row and selected KV values,
    # remap every physical slot and rerun the unchanged native kernel.
    from rtp_llm.models_py.utils.flash_mla_legacy import flash_mla_sparse_fwd

    for p, idx in state["owners"].items():
        live = int(kw["topk_length"][idx])
        slots = kw["indices"][idx].reshape(-1)[:live].long()
        if (slots < 0).any():
            raise AssertionError((p, "negative live attention slot"))
        compact = kv.index_select(0, slots).contiguous()
        ids = torch.full_like(kw["indices"][idx : idx + 1], -1)
        ids.reshape(-1)[:live] = torch.arange(live, device=ids.device, dtype=ids.dtype)
        replay, _, _ = flash_mla_sparse_fwd(
            q=kw["q"][idx : idx + 1],
            kv=compact.unsqueeze(1),
            indices=ids,
            topk_length=kw["topk_length"][idx : idx + 1],
            attn_sink=op.attn_sink,
            sm_scale=op.softmax_scale,
        )
        layer["rows"][p] = {
            "q": kw["q"][idx].detach().cpu(),
            "slots": slots.cpu(),
            "replay": replay[0].detach().cpu(),
            "k": kv.index_select(0, slots).detach().cpu(),
            "freq": kw["freqs_cis"][idx].detach().cpu(),
        }


def native_output(ctx):
    state = _sessions.get(threading.get_ident())
    if state is None or not state["reader"]:
        return
    op, part, freq = ctx.args[:3]
    layer = state["layers"][op.layer_id]
    start = state["offset"]
    for p, idx in state["owners"].items():
        if start <= idx < start + len(part):
            row = layer["rows"][p]
            if "native" in row or not torch.equal(
                freq[idx - start].detach().cpu(), row["freq"]
            ):
                raise AssertionError((p, "duplicate/misaligned native attention row"))
            row["native"] = part[idx - start].detach().cpu()
    state["offset"] += len(part)


def finish(ctx, out, label, producer):
    state = _sessions.pop(threading.get_ident(), None)
    if state is None:
        return
    try:
        cache = ctx.args[1]
        meta = as_attention_inputs_by_tag(ctx.kwargs["attention_inputs"], cache)
        cp, rank = state["cp"], state["rank"]
        for layer, info in state["layers"].items():
            # MTP layer_id is a global model index, but its cache has a single local row.
            i = 0 if producer == "mtp" else layer
            end = (
                state["length"]
                if state["reader"]
                else min(state["edge"], info["computed_end"])
            )
            info["compressed"] = {}
            if info["ratio"]:
                for tag in (
                    ("csa_kv", "indexer_kv") if info["ratio"] == 4 else ("hca_kv",)
                ):
                    info["compressed"][tag] = raw_compressed(
                        cache,
                        i,
                        tag,
                        meta[tag].kv_cache_kernel_block_id_device,
                        end,
                        rank,
                        cp,
                    )
            if state["reader"]:
                length = state["length"]
                info["state_after"] = {
                    str(group.tag): raw_state(
                        cache,
                        i,
                        str(group.tag),
                        meta[str(group.tag)].kv_cache_kernel_block_id_device,
                        length,
                        rank,
                        cp,
                    )
                    for group in cache.get_layer_cache_groups(i)
                    if str(group.tag).endswith("_state")
                }
                positions = list(range(length - info["window"] + 1, length))
                info["transfer"] = packed_slice(
                    cache.get_layer_cache(i, "swa_kv").kv_cache_base,
                    meta["swa_kv"].kv_cache_kernel_block_id_device,
                    positions,
                    info["physical"],
                    rank,
                    cp,
                )
        state.pop("owners", None)
        torch.save(state, out / f"{label}.{producer}.rank{rank}.attention.pt")
    finally:
        state.clear()


def assemble_compressed(packets, tag):
    records = [p["compressed"][tag] for p in packets]
    ids = torch.cat([r["ids"] for r in records])
    rows = torch.cat([r["rows"] for r in records])
    order = torch.argsort(ids)
    if not torch.equal(ids[order], torch.arange(len(ids))):
        raise AssertionError((tag, "invalid CP ownership of compressed rows"))
    return rows[order]


def verify(out, label, donor_names, kind, cp, expected_layers, endpoint, length, pd):
    def load(name):
        return [
            torch.load(
                out / f"{name}.{kind}.rank{r}.attention.pt",
                map_location="cpu",
                weights_only=True,
            )
            for r in range(cp)
        ]

    readers = load(label)
    donors = [load(n) for n in donor_names]
    layer_ids = sorted(readers[0]["layers"])
    if len(layer_ids) != expected_layers:
        raise AssertionError((kind, layer_ids, expected_layers))
    edge = endpoint
    results = {}
    for layer in layer_ids:
        ls = [packet["layers"][layer] for packet in readers]
        if any(
            (p["rank"], p["edge"], p["length"], p["prefix"], p["cp"])
            != (i, edge, length, edge, cp)
            for i, p in enumerate(readers)
        ):
            raise AssertionError((label, "inconsistent rank/length/edge"))
        owner_positions = sorted(p for rank in ls for p in rank["real_positions"])
        if owner_positions != list(range(edge, length)):
            raise AssertionError((label, layer, "missing or duplicate executor rows"))
        for r, rank in enumerate(ls):
            width = (length - edge + 2 * cp - 1) // (2 * cp)
            chunks = [r, 2 * cp - r - 1]
            expected = [
                p
                for chunk in chunks
                for p in range(
                    edge + chunk * width, min(length, edge + (chunk + 1) * width)
                )
            ]
            if rank["real_positions"] != expected:
                raise AssertionError((kind, layer, r, "incorrect CP zigzag owner"))
        first = ls[0]
        win, ratio = first["window"], first["ratio"]
        hist_start = max(0, edge - win + 1)
        saved = unpack_slices([row["history"] for row in ls])
        # Later donor forwards replace only positions that they actually computed.
        # Positions below an already reused canonical parent come from the earlier donor.
        history = {}
        for packets in donors:
            for rank, packet in enumerate(packets):
                d = packet["layers"][layer]
                f, x = d["projected_start"], d["projected"]
                if rank and (
                    f != packets[0]["layers"][layer]["projected_start"]
                    or not torch.equal(x, packets[0]["layers"][layer]["projected"])
                ):
                    raise AssertionError(
                        (kind, layer, "donor gathered K differs by CP rank")
                    )
                history.update({f + i: row for i, row in enumerate(x)})
        expected_packed = packed_reference(
            torch.stack([history[p] for p in range(hist_start, edge)])
        )
        if not torch.equal(saved, expected_packed):
            raise AssertionError(
                (
                    kind,
                    layer,
                    "source SWA payload/scales differ from independently packed donor operands",
                    int((saved != expected_packed).sum()),
                )
            )
        fresh = first["projected"]
        if len(fresh) != length - edge or any(
            r["projected_start"] != edge or not torch.equal(fresh, r["projected"])
            for r in ls
        ):
            raise AssertionError((kind, layer, "fresh gathered projector rows"))
        full_swa = torch.cat((dequantize(saved).bfloat16(), fresh.bfloat16()))
        expected_end = torch.cat((saved, packed_reference(fresh)))[-(win - 1) :]
        if not torch.equal(
            unpack_slices([row["transfer"] for row in ls]), expected_end
        ):
            raise AssertionError(
                (
                    label,
                    layer,
                    "written SWA differs from independently packed projected rows",
                )
            )
        for tag in first["state_before"]:
            points = state_positions(tag, edge)
            actual_state = assemble_state([r["state_before"][tag] for r in ls], points)
            expected_state = {}
            for donor in donor_names:
                path = out / f"{donor}.rank0.layer{layer}.{tag}.operands.pt"
                operand = torch.load(path, weights_only=True, map_location="cpu")
                expected_state.update(
                    zip(operand["positions"].tolist(), operand["reference"])
                )
            if points and not torch.equal(
                actual_state, torch.stack([expected_state[p] for p in points])
            ):
                raise AssertionError(
                    (
                        label,
                        layer,
                        tag,
                        "restored fixed state differs from original KV/score/APE",
                    )
                )
        compressed_rows = None
        for tag in first["compressed"]:
            physical = assemble_compressed(ls, tag)
            origin = assemble_compressed([r["layers"][layer] for r in donors[-1]], tag)
            if (
                len(physical) != length // ratio
                or len(origin) != edge // ratio
                or not torch.equal(physical[: len(origin)], origin)
            ):
                raise AssertionError(
                    (kind, layer, tag, "compressed payload/scales vs producer runtime")
                )
            refs = {}
            for name, packets in zip(donor_names + [label], donors + [readers]):
                for rank in range(cp):
                    measured = torch.load(
                        out / f"{name}.rank{rank}.layer{layer}.{tag}.projected.pt",
                        weights_only=True,
                        map_location="cpu",
                    )
                    summary = compressor.verify_writer(
                        measured,
                        packets[rank]["layers"][layer]["compressed"][tag],
                        rank,
                        cp,
                        ratio,
                    )
                    with (out / f"{label}.{kind}.compressed.jsonl").open("a") as f:
                        f.write(
                            json.dumps(
                                {
                                    "producer": name,
                                    "rank": rank,
                                    "layer": layer,
                                    "tag": tag,
                                    **summary,
                                }
                            )
                            + "\n"
                        )
                    refs.update(zip(measured["ids"].tolist(), measured["packed"]))
            if sorted(refs) != list(range(len(physical))):
                raise AssertionError(
                    (label, layer, tag, "missing independently packed compressed row")
                )
            packed = torch.stack([refs[i] for i in range(len(physical))])
            if not torch.equal(physical, packed):
                where = torch.where((physical != packed).any(1))[0]
                raise AssertionError(
                    (
                        label,
                        layer,
                        tag,
                        "compressed bytes disagree with independent producer packing",
                        where.tolist(),
                    )
                )
            if tag != "indexer_kv":
                compressed_rows = dequantize(physical).bfloat16()
        expected_points = sample_points(edge, length, win, ratio, first["physical"], cp)
        if sorted(p for rank in ls for p in rank["rows"]) != expected_points:
            raise AssertionError((kind, layer, "missing/duplicate native point"))
        checks = {}
        for r, rank in enumerate(ls):
            for p, row in rank["rows"].items():
                n = rank.get("compressed_rows", 0)
                if n != (length // ratio if ratio else 0):
                    raise AssertionError((layer, p, n, ratio))
                slots = row["slots"]
                cmp, swa = slots[:-win], slots[-win:]
                positions = torch.arange(p - win + 1, p + 1)
                # The test checkpoint's index_topk=512 exceeds the entire compressed
                # history of these prompts. CSA may permute that set; HCA is dense.
                count = (p + 1) // ratio if ratio else 0
                if count > 512 or not torch.equal(
                    cmp.sort().values, torch.arange(count)
                ):
                    raise AssertionError(
                        (
                            layer,
                            p,
                            "compressed selection differs from eligible positions",
                        )
                    )
                if not torch.equal(swa - n + hist_start, positions):
                    raise AssertionError((layer, p, "invalid logical SWA positions"))
                expected = full_swa[positions - hist_start]
                if ratio:
                    expected = torch.cat((compressed_rows[cmp], expected))
                if not torch.equal(row["k"], expected):
                    raise AssertionError(
                        (
                            layer,
                            p,
                            "consumed K differs from reconstructed causal pool and fresh operands",
                        )
                    )
                if not torch.equal(row["replay"], row["native"]):
                    raise AssertionError(
                        (
                            layer,
                            p,
                            "native compact-layout replay differs with identical Q and ordered K",
                        )
                    )
                projected_q = rank["projected_q"][p]
                if not torch.equal(projected_q, row["q"]) or not torch.equal(
                    rank["projected_freq"][p], row["freq"]
                ):
                    raise AssertionError(
                        (
                            layer,
                            p,
                            "consumed Q/frequency differs from the independently captured RMSNorm-RoPE projection",
                        )
                    )
                math = native_reference(
                    projected_q, expected, rank["sink"], rank["scale"], row["native"], rank["kernel"]
                )
                if math["accepted_reference"] is None:
                    disposition = "BLOCK"
                elif math["accepted_reference"] == "dual_mma":
                    disposition = "pinned dual QK model reproduced complete original rejected heads"
                elif math["fp32"]["passed"]:
                    disposition = "direct FP32 passed"
                else:
                    disposition = (
                        "FP32 residual explained by pinned online BF16 PV staging"
                    )
                checks[p] = {
                    "owner": r,
                    "disposition": disposition,
                    "kernel": rank["kernel"],
                    "compact_native_bitwise_equal": True,
                    **math,
                }
        results[layer] = checks
    path = out / f"{label}.{kind}.attention.json"
    path.write_text(json.dumps(results, indent=2))
    if not all(
        row["accepted_reference"] is not None for layer in results.values() for row in layer.values()
    ):
        raise AssertionError(
            f"native BF16 attention exceeded its sparse prefill reference criterion: {path}"
        )
    if pd and kind == "target":
        transfer = torch.load(
            out / f"{label}.decode-transfer.pt", weights_only=True, map_location="cpu"
        )
        for i, layer in enumerate(layer_ids):
            expected = unpack_slices([p["layers"][layer]["transfer"] for p in readers])
            ls = [p["layers"][layer] for p in readers]
            for tag in ls[0]["compressed"]:
                if not torch.equal(
                    assemble_compressed(ls, tag),
                    transfer["compressed"][layer, tag]["rows"],
                ):
                    raise AssertionError(
                        (label, layer, tag, "P-to-D compressed KV/scales")
                    )
            for tag in ls[0]["state_after"]:
                expected_rows = assemble_state(
                    [r["state_after"][tag] for r in ls], state_positions(tag, length)
                )
                received = assemble_state(
                    [transfer["state"][layer, tag]], state_positions(tag, length)
                )
                if not torch.equal(expected_rows, received):
                    raise AssertionError((label, layer, tag, "P-to-D fixed state"))
            if not torch.equal(expected, transfer["packed"][i].byte()):
                raise AssertionError((label, layer, "P-to-D SWA payload/scales"))
    return str(path.name)


def state_positions(tag, end):
    ratio = 128 if tag == "hca_state" else 4
    first = max(0, (end // ratio - int(ratio == 4)) * ratio)
    return list(range(first, end))


def raw_state(cache, layer, tag, table, end, rank, cp):
    points = state_positions(tag, end)
    size = (
        (128 if tag == "indexer_state" else 512) * (1 if tag == "hca_state" else 2) * 2
    )
    buf = cache.get_layer_cache(layer, tag).kv_cache_base.view(torch.float32)
    entries = buf.shape[1] // size
    if entries <= 0:
        raise AssertionError((tag, "invalid FP32 state width", buf.shape))
    pp = torch.tensor(points, device=buf.device, dtype=torch.long)
    pp = pp[(pp % (entries * cp)) // entries == rank]
    columns = pp // cache.get_seq_size_per_block(tag)
    pages = table.reshape(-1)[columns].long()
    if (pages <= 0).any():
        raise AssertionError((layer, tag, "unbound fixed-state page"))
    offset = (pp % entries)[:, None] * size + torch.arange(size, device=buf.device)
    return {
        "positions": pp.cpu(),
        "page_ids": pages.cpu(),
        "rows": buf[pages[:, None], offset].cpu(),
    }


def assemble_state(records, expected):
    pos = torch.cat([r["positions"] for r in records])
    ids = torch.argsort(pos)
    if pos[ids].tolist() != expected:
        raise AssertionError("missing or duplicate fixed-state CP owner")
    return torch.cat([r["rows"] for r in records])[ids]


def compressed_operands(ctx, physical, end, rank, cp):
    """Independent reconstruction from compressor KV, gates, APE and any saved state."""
    (
        state,
        _,
        pos,
        _,
        table,
        weight,
        eps,
        rotary,
        pool,
        slots,
        kv,
        gate,
        ape,
        scalar_start,
    ) = ctx.args[:14]
    kw = ctx.kwargs
    ratio, dim, rope = kw["compress_ratio"], kw["head_dim"], kw["rope_head_dim"]
    coff = 1 + int(kw["overlap"])
    valid = (pos < end) & ((pos + 1) % ratio == 0)
    expected = valid & ((pos // physical) % cp == rank)
    if not torch.equal(expected, valid & (slots >= 0)):
        raise AssertionError("compressed writer did not cover its causal CP rows")
    ends = pos[expected].long()
    native, pages, lanes = compressor.physical_rows(pool, slots[expected], dim)
    result = {
        "ids": (ends // ratio).cpu(),
        "native": native.cpu(),
        "pages": pages.cpu(),
        "lanes": lanes.cpu(),
        "physical": int(physical),
        "entries": pool.shape[1],
        "rank": rank,
        "cp": cp,
        "dispatch": compressor.dispatch(ctx),
    }
    if not ends.numel():
        return {
            **result,
            "packed": result["native"].clone(),
            "eager": result["native"].clone(),
            "raw_disagreements": {},
        }
    start = (
        int(kw["seq_start_per_req"][0])
        if kw.get("seq_start_per_req") is not None
        else int(scalar_start)
    )
    window = torch.arange(coff * ratio, device=pos.device)
    positions = ends[:, None] - coff * ratio + 1 + window
    offsets = (window // ratio) * dim
    channels = offsets[:, None] + torch.arange(dim, device=pos.device)
    local = positions - start
    from_raw = (
        (local >= 0)
        & (local < len(kv))
        & (
            ~torch.full_like(
                positions, bool(kw.get("disable_raw_path", False)), dtype=torch.bool
            )
        )
    )
    local = local.clamp(0, len(kv) - 1)
    keys = kv[local[:, :, None], channels].float()
    scores = (
        gate[local[:, :, None], channels].float()
        + ape[(positions % ratio)[:, :, None], channels].float()
    )
    old = (positions >= 0) & ~from_raw
    if old.any():
        columns = (
            positions.clamp_min(0) // kw["state_tokens_per_block"]
        ) % table.shape[1]
        pages = table.reshape(-1)[columns].long()
        if (pages[old] <= 0).any():
            raise AssertionError(
                "compressor consumed an unavailable historical state page"
            )
        index = positions % state.shape[1]
        src = pages.clamp_min(0)[:, :, None]
        cache_keys = state[src, index[:, :, None], channels]
        cache_scores = state[src, index[:, :, None], channels + state.shape[-1] // 2]
        keys = torch.where(old[:, :, None], cache_keys, keys)
        scores = torch.where(old[:, :, None], cache_scores, scores)
    keys = keys.masked_fill(positions[:, :, None] < 0, 0)
    scores = scores.masked_fill(positions[:, :, None] < 0, float("-inf"))
    weights = torch.softmax(scores, dim=1)
    pooled = (weights * keys).sum(dim=1)
    norm = (
        pooled
        * torch.rsqrt(pooled.square().mean(dim=1, keepdim=True) + float(eps))
        * weight.float()
    )
    frequencies = rotary[(ends // ratio) * ratio].float()
    c, s = frequencies.chunk(2, dim=1)
    even, odd = norm[:, -rope::2], norm[:, -rope + 1 :: 2]
    rotated = torch.stack((even * c - odd * s, odd * c + even * s), dim=-1).flatten(1)
    eager_vector = torch.cat((norm[:, :-rope], rotated), dim=1)
    eager = compressor.pack(eager_vector, packed_reference)
    projected, staged_pool, staged_norm = compressor.independent_projection(
        keys, scores, weight, frequencies, eps
    )
    staged = compressor.pack(projected, packed_reference)
    delta = ((eager != native) | (staged != native)).any(1)
    raw = {}
    if delta.any():
        raw = {
            k: v[delta].detach().cpu()
            for k, v in {
                "ends": ends,
                "positions": positions,
                "keys": keys,
                "scores_plus_ape": scores,
                "rotary": frequencies,
                "eager_pooled": pooled,
                "staged_pooled": staged_pool,
                "eager_normalized": norm,
                "staged_normalized": staged_norm,
                "eager_pre_bf16": eager_vector,
                "staged_pre_bf16": projected,
            }.items()
        }
        raw.update(rms_weight=weight.detach().cpu(), eps=float(eps))
    return {
        **result,
        "packed": staged.cpu(),
        "eager": eager.cpu(),
        "raw_disagreements": raw,
    }


def projected_query(ctx):
    state = _sessions.get(threading.get_ident())
    if state is None or not state["reader"]:
        return
    op, _, common = ctx.args[:3]
    q = ctx.result.q
    if q.dtype != torch.bfloat16 or tuple(q.shape[1:]) != (op.n_heads, op.head_dim):
        raise AssertionError("unexpected projected and rotated Q layout")
    layer = state["layers"][op.layer_id]
    layer["projected_q"] = {p: q[i].detach().cpu() for p, i in state["owners"].items()}
    layer["projected_freq"] = {
        p: common.freqs_cis[i].detach().cpu() for p, i in state["owners"].items()
    }
