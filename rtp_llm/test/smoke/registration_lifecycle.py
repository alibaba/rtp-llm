"""Observe prefill-only completion and a canceled in-flight private checkpoint writer."""

import json
import time

import grpc
from google.protobuf.json_format import MessageToDict
from rtp_llm.config.exceptions import ExceptionType
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
    CacheVersionPB,
    GenerateConfigPB,
    GenerateInputPB,
    StatusVersionPB,
)
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc import RpcServiceStub


def verify_runtime_slots(rows, length, rank):
    evidence = [r for r in rows if r["event"] == "runtime_slots"]
    returned = [
        r
        for r in rows
        if r["event"] == "runtime_writer_returned" and r["producer"] == "target"
    ]
    if len(evidence) != 1 or len(returned) != 1:
        raise AssertionError("expected one real target layer-zero SWA writer per rank")
    point = evidence[0]
    if (point["rank"], point["layer"], point["tag"]) != (rank, 0, "swa_kv"):
        raise AssertionError("wrong target SWA producer")
    for key in ("producer", "rank", "pid", "pool", "layer", "tag", "writer"):
        if point[key] != returned[0][key]:
            raise AssertionError(("runtime SWA writer identity", key))
    entries, span, table = point["entries"], point["span"], point["table"]
    if min(entries, span, point["pool_blocks"]) <= 0:
        raise AssertionError("invalid runtime SWA pool geometry")
    expected = []
    for pos in range(length):
        col = pos // span
        page = table[col] if col < len(table) else -1
        if page >= point["pool_blocks"]:
            raise AssertionError(("SWA block table points outside pool", page))
        tail = min((col + 1) * span, length) - entries
        expected.append(
            page * entries + pos % entries if page > 0 and pos >= tail else -1
        )
    valid = [slot for slot in expected if slot >= 0]
    if (
        point["mapping"] != expected
        or point["valid_count"] != len(valid)
        or point["pages"] != sorted({v // entries for v in valid})
    ):
        raise AssertionError(
            ("unexpected runtime SWA destination slots", point["rank"], point["pages"])
        )
    return len(valid)


def prefill_only(service, prompt, canonical, exact):
    label = "prefill-only"
    (service.out / "active_request").write_text(label)
    tokens = service.encode(prompt)
    status, reply = service.post(
        label,
        "",
        {
            "prompt": prompt,
            "generate_config": {
                "max_new_tokens": 0,
                "reuse_cache": True,
                "enable_device_cache": True,
                "can_use_pd_separation": True,
                "aux_info": True,
                "return_input_ids": True,
                "return_output_ids": True,
            },
        },
    )
    service.assertEqual(status, 200, reply)
    service.assertIs(reply["finished"], True)
    service.assertEqual(reply["response"], "")
    service.assertIn(reply.get("output_ids"), (None, [], [[]]))
    service.assertEqual(reply["input_ids"], [tokens])
    aux = reply["aux_info"]
    for key, value in (
        ("output_len", 0),
        ("step_output_len", 0),
        ("input_len", len(tokens)),
        ("reuse_len", 0),
        ("pd_sep", False),
    ):
        service.assertEqual(aux[key], value, (key, aux))
    producers = ["target"]
    # The DP1 MTP early-return path needs no draft for a cache-disabled target-only
    # request. DSpARK executes its commit-only forward even for this request.
    if service.settings.mode == "dspark":
        producers.append("dspark")
    total_written = 0
    for rank in range(service.settings.cp):
        rows = service.records(label, rank)
        service.assertEqual(
            [r["producer"] for r in rows if r["event"] == "forward"], producers
        )
        service.assertEqual(
            [r["producer"] for r in rows if r["event"] == "forward_returned"], producers
        )
        service.assertFalse(
            any(
                r.get("prepared") or r["event"] == "cuda_writer_completed" for r in rows
            )
        )
        total_written += verify_runtime_slots(rows, len(tokens), rank)
    service.assertGreater(
        total_written, 0, "no CP rank wrote a valid runtime SWA destination"
    )
    service.assertEqual(service.snapshot(label), canonical)
    service.expected_trees[label] = exact


def _wait(description, check, seconds=45):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {description}")


def canceled_writer(service, prompt, canonical, exact):
    label = "canceled_branch"
    out = service.out
    gate = out / "hold-fork-800"
    release = out / "release-fork-800"
    (out / "active_request").write_text(label)
    request = GenerateInputPB(
        request_id=time.time_ns() // 1000,
        token_ids=service.encode(prompt),
        generate_config=GenerateConfigPB(
            max_new_tokens=1,
            num_beams=1,
            top_k=1,
            top_p=1,
            temperature=1,
            repetition_penalty=1,
            reuse_cache=True,
            enable_device_cache=True,
            can_use_pd_separation=False,
            ignore_eos=True,
        ),
    )
    address = f"127.0.0.1:{service.prefill.port+1}"
    service.addCleanup(release.touch)
    gate.touch()
    with grpc.insecure_channel(address) as channel:
        stub = RpcServiceStub(channel)
        run = stub.GenerateStreamCall(request, timeout=240)
        report = {
            "peer": address,
            "method": "/RpcService/GenerateStreamCall",
            "request": MessageToDict(request, preserving_proto_field_name=True),
        }

        def save():
            (out / "cancellation.json").write_text(json.dumps(report, indent=2))

        save()
        try:
            _wait(
                "rank-one private CUDA writer",
                lambda: (out / "held-fork-800.json").is_file(),
                120,
            )
            report["writer"] = json.loads((out / "held-fork-800.json").read_text())
            service.assertEqual(
                (
                    report["writer"]["rank"],
                    report["writer"]["layer"],
                    report["writer"]["tag"],
                    report["writer"]["endpoint"],
                    report["writer"]["producer"],
                ),
                (1, 0, "swa_kv", 800, "target"),
            )
            rank_one = next(
                r
                for r in service.records(label, 1)
                if r["event"] == "forward" and r["producer"] == "target"
            )
            service.assertEqual(rank_one["pid"], report["writer"]["pid"])
            pages = service.prepared_pages(label, service.extra)
            service.assertEqual(report["writer"]["page"], pages[800, "swa_kv"])
            private = [
                {"endpoint": point, "tag": tag, "id": page}
                for (point, tag), page in sorted(pages.items())
            ]
            (out / "cancel-private-pages.json").write_text(json.dumps(private))
            service.assertIs(run.cancel(), True)
            service.assertEqual(run.code(), grpc.StatusCode.CANCELLED)

            def backend_cancel():
                status = stub.GetWorkerStatus(
                    StatusVersionPB(latest_finished_version=-1), timeout=5
                )
                return next(
                    (
                        r
                        for r in status.finished_task_list
                        if r.request_id == request.request_id
                    ),
                    None,
                )

            stopped = _wait(
                "backend acknowledgment of the same canceled RPC", backend_cancel
            )
            service.assertEqual(
                stopped.error_info.error_code, int(ExceptionType.CANCELLED), stopped
            )
            service.assertEqual(stopped.input_length, len(request.token_ids))
            report["backend_ack_ns"] = time.monotonic_ns()
            report["backend_finished"] = MessageToDict(
                stopped, preserving_proto_field_name=True
            )
            save()

            def snapshot(tag):
                # GetCacheStatus reads the tree under its own mutex; it does not
                # enqueue a stream or wait for the model executor.
                service.assertIsNone(service.capture.error)
                service.capture.select(tag)
                with grpc.insecure_channel(address) as inspection:
                    cache = RpcServiceStub(inspection).GetCacheStatus(
                        CacheVersionPB(latest_cache_version=-2, need_cache_keys=True),
                        timeout=10,
                    )
                service.assertEqual(set(cache.cache_key_list), canonical)
                (out / f"{tag}-grpc-tree.json").write_text(
                    json.dumps(MessageToDict(cache, preserving_proto_field_name=True))
                )
                path = out / f"{tag}-device-tree.json"
                tree = json.loads(path.read_text())
                service.assertNotIn("error", tree, tree)
                service.expected_trees[tag] = exact
                observed = tree["failed_pages"]
                service.assertEqual(
                    [(p["endpoint"], p["tag"], p["id"]) for p in observed],
                    [(p["endpoint"], p["tag"], p["id"]) for p in private],
                )
                return observed

            protected = snapshot("during-cancel")
            service.assertTrue(
                all(
                    p["allocated"] and p["references"] > 0 and p["tree_references"] == 0
                    for p in protected
                ),
                protected,
            )
            report["protected_ns"] = time.monotonic_ns()
        finally:
            release.touch()
            gate.unlink(missing_ok=True)
            run.cancel()
            save()

    def all_forward_returned():
        return all(
            any(
                r["event"] == "forward_returned" and r["producer"] == "target"
                for r in service.records(label, i)
            )
            for i in range(service.settings.cp)
        )

    _wait("both real target forwards to finish", all_forward_returned)
    resumed = [
        r["resumed_ns"]
        for r in service.records(label, 1)
        if r["event"] == "writer_released"
    ]
    service.assertEqual(len(resumed), 1)
    service.assertFalse((out / "writer-hold-timed-out").exists())
    service.assertTrue(
        report["writer"]["entered_ns"]
        < report["backend_ack_ns"]
        <= report["protected_ns"]
        < resumed[0]
    )
    report["resumed_ns"] = resumed[0]
    service.check_writers(label, service.extra)
    attempt = 0

    def released():
        nonlocal attempt
        attempt += 1
        name = f"after-cancel-{attempt}"
        pages = snapshot(name)
        if all(
            (p["allocated"], p["references"], p["tree_references"]) == (0, 0, 0)
            for p in pages
        ):
            return name
        return None

    report["released_snapshot"] = _wait(
        "scheduler release of every private page", released
    )
    save()
