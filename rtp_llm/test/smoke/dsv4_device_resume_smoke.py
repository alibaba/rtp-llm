"""Compare deterministic service paths and validate the actual device-resume operands."""

import argparse
import hashlib
import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from rtp_llm.test.smoke import device_resume_attention, dsv4_precise_registration_smoke
from rtp_llm.test.smoke.device_resume_draft import dequantize, unpack_slices
from rtp_llm.test.smoke.dsv4_precise_registration_smoke import RegistrationService
from rtp_llm.test.smoke.registration_inputs import make_inputs
from rtp_llm.test.smoke.registration_tree_capture import DeviceTreeCapture


def consumers(encode, text, point, length, *, third_point=None):
    def make(end, color):
        words = text.split(" ")
        low, high = 1, len(words)
        while low < high:
            mid = (low + high) // 2
            if len(encode(" ".join(words[:mid]))) < end:
                low = mid + 1
            else:
                high = mid
        prefix = " ".join(words[:low])
        start = prefix + color
        prompt = start + " record" * (length - len(encode(start)))
        ids, original = encode(prompt), encode(text)
        if (
            len(ids) != length
            or ids[:end] != original[:end]
            or (len(original) > end and ids[end] == original[end])
        ):
            raise ValueError(f"consumer does not diverge at {end}")
        return prompt

    first = make(point, " green")
    third = make(point if third_point is None else third_point, " purple")
    cut = point if third_point is None else third_point
    a, b = encode(first), encode(third)
    if a[:cut] != b[:cut] or a[cut] == b[cut]:
        raise ValueError("two consumers must fork at the specified token")
    return first, third


class ResumeService(RegistrationService):
    probe_file = "device_resume_probe.py"

    def configure_hooks(self, hooks):
        for hook in hooks:
            if hook.get("before") == "commit_started":
                hook["after"] = "commit_finished"
        if self.settings.mode == "dspark":
            hooks.append(
                {
                    "target": "rtp_llm.models_py.model_desc.deepseek_v4_dspark_model.DeepSeekV4DSparkModel._commit_layer_features",
                    "before": "dspark_positions",
                }
            )
        if self.settings.mode == "mtp":
            hooks.append(
                {
                    "target": "rtp_llm.models_py.model_desc.deepseek_v4_mtp_model.DeepSeekV4MtpModel._build_fused",
                    "before": "mtp_input",
                }
            )
        root = "rtp_llm.models_py.modules.dsv4.fp8.attention.AttentionFP8."
        for method, callback in (
            ("_forward_prefill", "attention_enter"),
            ("_prefill_write_swa_fp8_paged", "projection"),
            ("_attn_via_workspace", "compressed"),
            ("_flash_mla_sparse_fwd_chunked_projected", "route"),
            ("_prefill_output_proj_into", "native_output"),
        ):
            hooks.append({"target": root + method, "before": callback})
        hooks.append(
            {"target": root + "_materialize_prefill_q", "after": "projected_query"}
        )
        return hooks

    def start_servers(self):
        probe = Path(__file__).with_name(self.probe_file).resolve()
        cfg = self.out / "decode-hook.json"
        cfg.write_text(
            json.dumps(
                {
                    "hook_file": str(probe),
                    "evidence": str(self.out),
                    "cp": 1,
                    "function_hooks": [
                        {
                            "target": "rtp_llm.models_py.model_desc.deepseek_v4_model.forward_decode",
                            "before": "decode_dispatch",
                        },
                        {
                            "target": "rtp_llm.models_py.modules.dsv4.decode.forward.forward_layers",
                            "before": "decode_enter",
                        },
                    ],
                }
            )
        )
        epoch = "source" if getattr(self, "prefill", None) is not None else "cold"

        class Manager(dsv4_precise_registration_smoke.MagaServerManager):
            def __init__(self, *args, **kw):
                if kw.get("role_name") == "registration_decode":
                    kw["env_args"] = {
                        **kw["env_args"],
                        "RTP_HOT_HOOK": "1",
                        "RTP_HOT_HOOK_CONFIG": str(cfg),
                        "RTP_HOT_HOOK_FILE": str(probe),
                    }
                kw["role_name"] = epoch + "_" + kw["role_name"]
                super().__init__(*args, **kw)

        with patch.object(
            dsv4_precise_registration_smoke, "MagaServerManager", Manager
        ):
            super().start_servers()

    def attention_plan(self, source, branch, endpoint, length, active):
        model = json.loads((self.model / "config.json").read_text())
        self.assertEqual(model["index_topk"], 512)
        donors = [source] + ([branch] if branch != source else [])
        plan = dict(
            donors=donors,
            endpoint=endpoint,
            length=length,
            active=active,
            layers=model["num_hidden_layers"],
        )
        (self.out / "attention-case.json").write_text(json.dumps(plan))
        return donors

    def verify_attention(self, name, donors, endpoint, length, response):
        layers = len(
            {
                layer
                for prod, layer, tag, _ in self.required
                if prod == "target" and tag == "swa_kv"
            }
        )
        receipt = [
            device_resume_attention.verify(
                self.out,
                name,
                donors,
                "target",
                self.settings.cp,
                layers,
                endpoint,
                length,
                not self.local_prefill,
            )
        ]
        if self.settings.mode == "mtp":
            receipt.append(
                device_resume_attention.verify(
                    self.out,
                    name,
                    donors,
                    "mtp",
                    self.settings.cp,
                    1,
                    endpoint,
                    length,
                    False,
                )
            )
            steps = [
                json.loads(line)
                for line in (self.out / f"{name}.verify.jsonl").read_text().splitlines()
            ]
            self.assertTrue(steps)
            emitted = response["output_ids"][0]
            for i, step in enumerate(steps):
                j = step["start"] - length
                self.assertGreaterEqual(j, 0)
                self.assertEqual(step["ids"][0], emitted[j])
                if i + 1 < len(steps):
                    accepted = steps[i + 1]["start"] - step["start"] - 1
                    self.assertGreaterEqual(accepted, 0)
                    self.assertEqual(
                        step["ids"][1 : accepted + 1], emitted[j + 1 : j + 1 + accepted]
                    )
        if self.settings.mode == "dspark":
            self.verify_dspark(name, donors, endpoint, length)
        return receipt

    def verify_dspark(self, label, donors, endpoint, length):
        positions = list(range(length - 128, length))
        actual = self.draft_rows(label, "dspark", "after", positions, 3)
        for layer in range(3):
            all_rows = {}
            for name in donors + [label]:
                packets = [
                    torch.load(
                        self.out / f"{name}.dspark.rank{r}.layer{layer}.projected.pt",
                        weights_only=True,
                        map_location="cpu",
                    )
                    for r in range(self.settings.cp)
                ]
                for packet in packets[1:]:
                    for key in ("positions", "k"):
                        self.assertTrue(torch.equal(packet[key], packets[0][key]))
                packet = packets[0]
                pp = packet["positions"].tolist()
                self.assertEqual(len(pp), len(set(pp)))
                for i, p in enumerate(pp):
                    all_rows[p] = packet["k"][i]
            packed = device_resume_attention.packed_reference(
                torch.stack([all_rows[p] for p in positions])
            )
            self.assertTrue(
                torch.equal(actual[layer], packed),
                (label, layer, "DSpARK unshifted projected KV"),
            )
        kept = [p for p in positions if p < endpoint]
        if kept:
            before = self.draft_rows(label, "dspark", "before", kept, 3)
            self.assertTrue(torch.equal(before, actual[:, : len(kept)]))

    def check_prefix(self, name, response, expected):
        aux = response["aux_info"]
        measured = (
            "local_reuse_len" if self.local_prefill else "prefill_total_reuse_len"
        )
        self.assertEqual(aux[measured], expected, (name, aux))
        prefix = "" if self.local_prefill else "prefill_"
        self.assertEqual(aux[prefix + "local_reuse_len"], expected)
        for tier in ("remote", "memory", "disk"):
            self.assertEqual(aux[prefix + tier + "_reuse_len"], 0)
        records = []
        for rank in range(self.settings.cp):
            path = self.out / f"{name}.resume.rank{rank}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            producers = (
                {"target"}
                if self.settings.mode == "ordinary"
                else {"target", self.settings.mode}
            )
            self.assertEqual(
                {(row["producer"], row["stage"]) for row in rows},
                {(p, s) for p in producers for s in ("before", "after")},
            )
            self.assertTrue(
                all(row["prefix"] == expected for row in rows),
                (name, rank, rows),
            )
            records.extend(rows)
        return records

    def post(self, name, path, data):
        if "generate_config" in data:
            vocab = json.loads((self.model / "config.json").read_text())["vocab_size"]
            data["generate_config"].update(
                return_logits=True,
                select_tokens_id=[vocab * i // 16 for i in range(1, 16)],
                return_cum_log_probs=True,
            )
        return super().post(name, path, data)

    def assert_same_path(self, reference, actual):
        for field in ("input_ids", "output_ids", "response"):
            self.assertEqual(reference[field], actual[field], field)
        scores = {}
        for key, left, right in (
            ("logits", reference, actual),
            ("cum_log_probs", reference["aux_info"], actual["aux_info"]),
        ):
            self.assertEqual(key in left, key in right, key)
            self.assertEqual(left.get(key), right.get(key), key)
            values = right.get(key)
            if key == "logits" and values:
                self.assertEqual(len(values), 1)
                values = values[0]
                self.assertEqual(len(values), 15)
            if self.settings.mode == "ordinary":
                self.assertTrue(
                    values,
                    f"{key} missing from a sampler that exposes generation scores",
                )
            if values:
                self.assertTrue(all(math.isfinite(x) for x in values), key)
            scores[key] = {"present": key in right, "count": len(values or [])}
        return scores

    def numeric(self, cold, warm, label):
        self.assertEqual(cold["input_ids"], warm["input_ids"])
        report = {
            "rtol": 0.002,
            "atol": 0.002,
            "output_ids_equal": cold["output_ids"] == warm["output_ids"],
            "text_equal": cold["response"] == warm["response"],
        }
        values = []
        for name in ("cold", "reader"):
            files = list(self.out.glob(f"{name}_{label}.rank*.last.pt"))
            self.assertEqual(len(files), 1, (name, label, files))
            values.append(torch.load(files[0], map_location="cpu", weights_only=True))
        for field in ("hidden", "logits"):
            direct, actual = (x[field] for x in values)
            report[field] = self.cross_path_observation(direct, actual)
        (self.out / f"{label}.numeric.json").write_text(json.dumps(report))

    @staticmethod
    def cross_path_observation(cold, warm):
        if cold.shape != warm.shape or not cold.numel():
            raise AssertionError((cold.shape, warm.shape))
        outside = int((~torch.isclose(warm, cold, rtol=0.002, atol=0.002)).sum())
        return {
            "max_abs": (warm - cold).abs().max().item(),
            "outside": outside,
            "count": warm.numel(),
            "passed_002": outside == 0,
        }

    def draft_rows(self, label, producer, stage, points, layers):
        packets = []
        for rank in range(self.settings.cp):
            path = self.out / f"{label}.{producer}.rank{rank}.{stage}.swa.pt"
            value = torch.load(path, weights_only=True, map_location="cpu")
            self.assertEqual(value["positions"], points, path)
            self.assertEqual(
                tuple(value["rows"].shape), (layers, len(points), 583), path
            )
            packets.append(value["rows"])
        return unpack_slices(packets)

    def mtp_outputs(self, label, points):
        rows = {}
        for rank in range(self.settings.cp):
            packet = torch.load(
                self.out / f"{label}.mtp.rank{rank}.shift.pt",
                weights_only=True,
                map_location="cpu",
            )
            self.assertFalse(
                rows.keys() & packet.keys(), "duplicate owner for MTP position"
            )
            rows.update(packet)
        self.assertEqual(set(rows), set(points))
        return rows

    def check_draft(self, cold, hot, label, source, endpoint, length):
        mode = self.settings.mode
        cold_label, reader_label = "cold_" + label, "reader_" + label
        diagnostic = {}
        if mode == "mtp":
            points = [endpoint, length - 1]
            direct = self.mtp_outputs(cold_label, [endpoint - 1, *points])
            warm = self.mtp_outputs(reader_label, points)
            for p in points:
                a, b = direct[p], warm[p]
                if p + 1 < length:
                    token = cold["input_ids"][0][p + 1]
                    self.assertEqual((a["next_id"], b["next_id"]), (token, token))
                else:
                    self.assertEqual(a["next_id"], cold["output_ids"][0][0])
                    self.assertEqual(b["next_id"], hot["output_ids"][0][0])
                for field in ("target_pre_hc", "draft_hidden", "draft_logits"):
                    diagnostic[f"{p}.{field}"] = self.cross_path_observation(
                        a[field], b[field]
                    )
            donor = self.mtp_outputs(source, [endpoint - 1])[endpoint - 1]
            self.assertNotEqual(
                donor["next_id"],
                hot["input_ids"][0][endpoint],
                "borrower must exercise a changed successor",
            )
            # Include the retained donor row in the packed KV diagnostic.
            points = [endpoint - 1, *points]
            layers = 1
        else:
            window = json.loads((self.out / "draft-case.json").read_text())["window"]
            points = list(range(max(0, length - window), length))
            layers = 3
        reference = self.draft_rows(cold_label, mode, "after", points, layers)
        actual = self.draft_rows(reader_label, mode, "after", points, layers)
        diagnostic["packed_swa_dequantized"] = self.cross_path_observation(
            dequantize(reference), dequantize(actual)
        )
        (self.out / f"{label}.draft-numeric.json").write_text(json.dumps(diagnostic))
        if mode == "dspark" and points[0] < endpoint:
            retained = [p for p in points if p < endpoint]
            before = self.draft_rows(reader_label, mode, "before", retained, layers)
            self.assertTrue(
                torch.equal(before, actual[:, : len(retained)]),
                "DSpARK erased a live row in the private runtime page",
            )

    def check_cow(self, records, preserved, history_hashes):
        for row in records:
            expected = {
                (layer, tag)
                for p, layer, tag, _ in self.required
                if p == row["producer"]
            }
            observed = {(g["layer"], g["tag"]) for g in row["rows"]}
            self.assertEqual(observed, expected)
            self.assertEqual(len(observed), len(row["rows"]))
            for g in row["rows"]:
                key = (row["producer"], row["rank"], g["layer"], g["tag"])
                source = g["source"]
                pages = g["pages"]
                self.assertEqual(len(g["runtime"]), pages, key)
                dst = g["runtime"][0] // pages
                self.assertGreater(dst, 0, key)
                self.assertNotEqual(dst, source, key)
                self.assertEqual(
                    g["runtime"], list(range(dst * pages, (dst + 1) * pages)), key
                )
                signature = (source, g["source_sha256"])
                self.assertEqual(preserved[key], signature, key)
                if row["stage"] == "before":
                    self.assertEqual(g["runtime_sha256"], g["source_sha256"], key)

                self.assertEqual(
                    {item["slot"] for item in g["history"]},
                    {k[-1] for k in history_hashes if k[:-1] == key},
                )
                for item in g["history"]:
                    hkey = (*key, item["slot"])
                    dst = item["runtime"][0] // pages
                    self.assertGreater(dst, 0, hkey)
                    self.assertNotEqual(dst, item["source"], hkey)
                    self.assertEqual(
                        item["runtime"],
                        list(range(dst * pages, (dst + 1) * pages)),
                        hkey,
                    )
                    signature = (item["source"], item["source_sha256"])
                    self.assertEqual(history_hashes[hkey], signature, hkey)
                    if row["stage"] == "before":
                        self.assertEqual(
                            item["runtime_sha256"], item["source_sha256"], hkey
                        )

    def watch(self, endpoint, name, producer_resp, label):
        pages = self.prepared_pages_for(name, endpoint)
        key = next(iter(self.endpoint_keys(producer_resp["input_ids"][0], {endpoint})))
        tree = json.loads((self.out / f"prepared_{label}-device-tree.json").read_text())
        nodes = [node for node in tree["nodes"] if node["key"] == key]
        self.assertEqual(len(nodes), 1)
        tokens = producer_resp["input_ids"][0]
        stride = 256 * self.settings.cp
        self.assertEqual(
            nodes[0]["checkpoint_edge"], tokens[endpoint // stride * stride : endpoint]
        )
        history = nodes[0]["history"]
        seen = {(h["slot"], h["tag"]) for h in history}
        self.assertEqual(len(seen), len(history))
        # Fixed-state/SWA tables use a CP-scaled 256-token physical span here.
        # Nonreusable HCA scratch spans only the unfinished compression group.
        expected_history = set()
        for tag in ("swa_kv", "csa_state", "indexer_state", "hca_state"):
            if tag not in pages:
                continue
            start = (
                endpoint // 128 * 128 if tag == "hca_state" else max(0, endpoint - 128)
            )
            expected_history.update(
                (slot, tag) for slot in range(start // stride, (endpoint - 1) // stride)
            )
        self.assertEqual(seen, expected_history)
        self.assertTrue(
            all(
                h["slot"] >= 0 and h["id"] > 0 and h["in_tree"] and h["pool"]
                for h in history
            )
        )
        (self.out / "watch.json").write_text(
            json.dumps({"endpoint": endpoint, "ids": pages, "history": history})
        )
        return key, pages

    def prepared_pages_for(self, name, point):
        events = [
            r
            for r in self.records(name, 0)
            if r["event"] == "forward" and r["producer"] == "target"
        ]
        self.assertEqual(len(events), 1)
        chosen = [r for r in events[0]["prepared"] if r["endpoint"] == point]
        self.assertEqual({r["tag"] for r in chosen}, self.tags)
        self.assertEqual(len(chosen), len(self.tags))
        return {r["tag"]: r["id"] for r in chosen}

    def verify_tree_source(self, before, after, key, endpoint, ids, enabled):
        self.assertIsNone(self.capture.error, self.capture.error)
        original = None
        for name in (before, after):
            tree = json.loads((self.out / f"{name}-device-tree.json").read_text())
            self.assertNotIn("error", tree, tree)
            nodes = [n for n in tree["nodes"] if n["key"] == key]
            if not enabled:
                # The reader may create a new fork at this point on its own release.
                if name == before:
                    self.assertFalse(nodes)
                continue
            self.assertEqual(len(nodes), 1)
            node = nodes[0]
            self.assertEqual(
                (node["endpoint"], node["checkpoint_key"]), (endpoint, key)
            )
            self.assertTrue(all(p["in_tree"] and p["pool"] for p in node["pages"]))
            self.assertEqual({p["tag"]: p["id"] for p in node["pages"]}, ids)
            if original is None:
                original = node
            self.assertEqual(
                node, original, "checkpoint identity/history changed after borrower"
            )

    def prompts_for(self, label, endpoint, length, active):
        # Distinct first words keep each test case in a separate token namespace.
        stems = {
            "fork": "Ferns",
            "before": "Cobalt",
            "after": "Amber",
            "tail": "Rivers",
            "model_tail": "Device",
            "mtp_fork": "Tulips",
            "dspark_short": "Quartz",
        }
        stem = stems[label] if self.settings.case == "matrix" else "Device"
        fixture, _, _ = make_inputs(self.encode, stem=f"{stem} read {label}:")
        a, b = fixture[:2]
        if label in ("model_tail", "dspark_short"):
            b = a
        gap = 256 * self.settings.cp
        base = endpoint // gap * gap
        # When F is enabled, the first sibling can register its own strict fork
        # at a previously absent endpoint. Cut the fallback control one token
        # earlier to keep the verified canonical parent as the longest source.
        third_point = (
            endpoint - 1 if not active and self.settings.mask[1] == "1" else endpoint
        )
        queries = consumers(self.encode, b, endpoint, length, third_point=third_point)
        short = min(length, base + gap)
        if short < length:
            # A longer repeated borrower would hit its own next canonical page.
            pair = consumers(self.encode, b, endpoint, endpoint + 20)[0].replace(
                " green", " amber"
            )
            self.assertEqual(len(self.encode(pair)), endpoint + 20)
            self.assertEqual(self.encode(pair)[:endpoint], self.encode(b)[:endpoint])
            self.assertNotEqual(
                self.encode(pair)[endpoint], self.encode(queries[0])[endpoint]
            )
        else:
            pair = queries[0]
        return a, b, queries, pair, base

    def draft_plan(self, label, endpoint, length, a, b):
        if self.settings.mode != "ordinary":
            model = json.loads((self.model / "config.json").read_text())
            (self.out / "draft-case.json").write_text(
                json.dumps(
                    {
                        "endpoint": endpoint,
                        "length": length,
                        "window": model["sliding_window"],
                        "producer": ("source_" if a == b else "branch_") + label,
                    }
                )
            )

    def exercise(self, label, endpoint, length, active):
        a, b, queries, pair, base = self.prompts_for(label, endpoint, length, active)
        self.draft_plan(label, endpoint, length, a, b)
        cold = []
        for index, prompt in enumerate(queries):
            name = f"{label}_{index}"
            ctrl = self.generate("cold_" + name, prompt, reuse=False)
            self.check_prefix("cold_" + name, ctrl, 0)
            cold.append(ctrl)
        source = "source_" + label
        (self.out / "origin.json").write_text(
            json.dumps(
                {
                    "label": (
                        ("branch_" + label if b != a else source) if active else None
                    ),
                    "endpoint": endpoint,
                }
            )
        )
        donors = self.attention_plan(
            source, "branch_" + label if b != a else source, endpoint, length, active
        )
        prime = self.generate(source, a)
        if self.capture is None:
            pid = next(
                row["pid"]
                for row in self.records(source, 0)
                if row["event"] == "forward"
            )
            self.capture = DeviceTreeCapture(self.out, self.prefill.server_pid, pid)
            self.addCleanup(self.capture.close)
        if b != a:
            source = "branch_" + label
            prime = self.generate(source, b)
        self.snapshot("prepared_" + label)
        key = next(iter(self.endpoint_keys(self.encode(b), {endpoint})))
        ids = {}
        if active:
            key, ids = self.watch(endpoint, source, prime, label)
        else:
            (self.out / "watch.json").write_text("{}")
        history_hashes = {}
        preserved = {}
        history = json.loads((self.out / "watch.json").read_text()).get("history", [])
        if active:
            for rank in range(self.settings.cp):
                for line in (
                    (self.out / f"{source}.resume.rank{rank}.jsonl")
                    .read_text()
                    .splitlines()
                ):
                    row = json.loads(line)
                    if row["stage"] != "after":
                        continue
                    for group in row["rows"]:
                        identity = (row["producer"], rank, group["layer"], group["tag"])
                        self.assertNotIn(identity, preserved)
                        self.assertEqual(group["source"], ids[group["tag"]])
                        preserved[identity] = (group["source"], group["source_sha256"])
                        previous = {row["slot"]: row for row in group["preceding"]}
                        for h in history:
                            if h["tag"] == group["tag"]:
                                entry = previous[h["slot"]]
                                self.assertEqual(entry["source"], h["id"])
                                history_hashes[(*identity, h["slot"])] = (
                                    entry["source"],
                                    entry["source_sha256"],
                                )

            expected = {
                (p, rank, l, t)
                for p, l, t, _ in self.required
                for rank in range(self.settings.cp)
            }
            self.assertEqual(set(preserved), expected)
        comparisons = []
        contract = self.contracts[label]
        if active:
            for prod, layer, tag, _ in self.required:
                if prod != "target" or not tag.endswith("_state"):
                    continue
                for rank in range(self.settings.cp):
                    path = self.out / f"{source}.rank{rank}.layer{layer}.{tag}.state.pt"
                    state = torch.load(path, weights_only=True, map_location="cpu")
                    self.assertEqual(state["source_id"], ids[tag])
                    self.assertTrue(
                        torch.equal(state["actual"], state["reference"]),
                        (source, layer, tag, rank),
                    )

            pair_length = len(self.encode(pair))
            self.draft_plan(label, endpoint, pair_length, a, b)
            self.attention_plan(donors[0], donors[-1], endpoint, pair_length, active)
            previous = None
            for i in (1, 2):
                name = f"reader_pair{i}_{label}"
                hot = self.generate(name, pair)
                rows = self.check_prefix(name, hot, endpoint)
                self.check_cow(rows, preserved, history_hashes)
                comparisons.append((name, donors, endpoint, pair_length, hot))
                self.snapshot(f"pair{i}_{label}")
                self.verify_tree_source(
                    "prepared_" + label, f"pair{i}_{label}", key, endpoint, ids, True
                )
                contract["requests"].append(
                    dict(name=name, reuse=True, expected_prefix=endpoint)
                )
                if self.settings.mode == "mtp":
                    points = [endpoint, pair_length - 1]
                    donor_row = self.mtp_outputs(source, [endpoint - 1])[endpoint - 1]
                    shifts = self.mtp_outputs(name, points)
                    self.assertNotEqual(
                        donor_row["next_id"], hot["input_ids"][0][endpoint]
                    )
                    self.assertEqual(
                        shifts[pair_length - 1]["next_id"], hot["output_ids"][0][0]
                    )
                    for p in points[:-1]:
                        self.assertEqual(
                            shifts[p]["next_id"], hot["input_ids"][0][p + 1]
                        )
                    if previous is not None:
                        old = self.mtp_outputs(f"reader_pair1_{label}", points)
                        for p in points:
                            for field in (
                                "target_pre_hc",
                                "draft_hidden",
                                "draft_logits",
                            ):
                                self.assertTrue(
                                    torch.equal(old[p][field], shifts[p][field])
                                )
                if previous is not None:
                    contract["warm_scores"] = self.assert_same_path(previous, hot)
                previous = hot
            contract["source"] = {
                "label": source,
                "key": key,
                "endpoint": endpoint,
                "ids": ids,
            }
            self.draft_plan(label, endpoint, length, a, b)
            self.attention_plan(donors[0], donors[-1], endpoint, length, active)
        for i, prefix in enumerate(("bypass_", "bypass_repeat_")):
            name = prefix + label
            response = self.generate(name, pair, reuse=False)
            self.check_prefix(name, response, 0)
            contract["requests"].append(dict(name=name, reuse=False, expected_prefix=0))
            contract["bypass_scores"] = self.assert_same_path(
                self.baselines[label], response
            )
        (self.out / f"{label}.contract.json").write_text(json.dumps(contract, indent=2))
        for index, prompt in enumerate(queries):
            name = f"{label}_{index}"
            hot = self.generate("reader_" + name, prompt)
            rows = self.check_prefix(
                "reader_" + name, hot, endpoint if active else base
            )
            if active:
                self.check_cow(rows, preserved, history_hashes)
                comparisons.append(("reader_" + name, donors, endpoint, length, hot))
            self.numeric(cold[index], hot, name)
            if self.settings.mode != "ordinary" and active:
                self.check_draft(cold[index], hot, name, source, endpoint, length)
        self.snapshot("consumed_" + label)
        self.verify_tree_source(
            "prepared_" + label, "consumed_" + label, key, endpoint, ids, active
        )

        for args in comparisons:
            with self.subTest(reader=args[0]):
                contract.setdefault("attention", []).extend(
                    self.verify_attention(*args)
                )
        (self.out / f"{label}.contract.json").write_text(json.dumps(contract, indent=2))

    def topology(self):
        roles = [self.prefill] + ([] if self.local_prefill else [self.decode])
        return {
            "model": {
                name: hashlib.sha256((self.model / name).read_bytes()).hexdigest()
                for name in ("config.json", "model.safetensors.index.json")
            },
            "roles": [
                {"devices": r._device_ids, "args": r._smoke_args_str} for r in roles
            ],
        }

    def cases(self):
        if self.settings.case == "matrix":
            t, f, s = (x == "1" for x in self.settings.mask)
            for label, ep, active in (
                ("fork", 800, f),
                ("before", 1091, s),
                ("after", 1092, s),
                ("tail", 1555, t),
            ):
                yield label, ep, ep + 42, active
        elif self.settings.case == "fork":
            yield "fork", 800, 2000, True
        else:
            yield "model_tail", 1300, self.settings.length, True
            if self.settings.mode == "mtp":
                yield "mtp_fork", 800, 820, True
            if self.settings.mode == "dspark":
                yield "dspark_short", 1300, 1320, True

    def test_resume(self):
        self.baselines, self.contracts = {}, {}
        cases = list(self.cases())
        cold_topology = self.topology()
        for label, endpoint, length, active in cases:
            _, _, _, pair, _ = self.prompts_for(label, endpoint, length, active)
            requests = []
            contract = {
                "requests": requests,
                "pair_length": len(self.encode(pair)),
                "long_length": length,
                "active": active,
                "cold_epoch_pid": self.prefill.server_pid,
            }
            for prefix, reuse in (
                ("baseline_", False),
                ("baseline_repeat_", False),
                ("fill_", True),
            ):
                name = prefix + label
                response = self.generate(name, pair, reuse=reuse)
                self.check_prefix(name, response, 0)
                requests.append(dict(name=name, reuse=reuse, expected_prefix=0))
                if label in self.baselines:
                    contract["cold_scores"] = self.assert_same_path(
                        self.baselines[label], response
                    )
                else:
                    self.baselines[label] = response
            self.contracts[label] = contract
        # Discard only these test-owned service processes and their device cache.
        # A previous identical full fill could otherwise outrank the intended donor.
        self.prefill.stop_server()
        if not self.local_prefill:
            self.decode.stop_server()
        self.start_servers()
        source_topology = self.topology()
        self.assertEqual(cold_topology, source_topology)
        for case in cases:
            self.contracts[case[0]].update(
                cold_topology=cold_topology, source_topology=source_topology
            )

            with self.subTest(label=case[0]):
                self.contracts[case[0]]["source_epoch_pid"] = self.prefill.server_pid
                self.exercise(*case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("ordinary", "mtp", "dspark"), default="ordinary"
    )
    parser.add_argument("--mask", choices=[f"{i:03b}" for i in range(8)], required=True)
    parser.add_argument("--cp", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--case", choices=("matrix", "fork", "tail"), default="matrix")
    parser.add_argument("--length", type=int, default=1320)
    parser.add_argument("--model-root", type=Path, default=Path("/mnt/nas1/hf"))
    ResumeService.settings = parser.parse_args()
    ResumeService.local_prefill = ResumeService.settings.cp == 4
    unittest.main(argv=[__file__, "ResumeService.test_resume"])
