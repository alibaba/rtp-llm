"""GDB script for the smoke-owned prefill backend. Read the tree under its mutex."""

import json
import os
from pathlib import Path

import gdb

directory = Path(os.environ["TEST_UNDECLARED_OUTPUTS_DIR"])
capture = directory / "capture-tree"


def elements(vector):
    impl = vector["_M_impl"]
    ptr = impl["_M_start"]
    return [(ptr + i).dereference() for i in range(int(impl["_M_finish"] - ptr))]


def pool_counter(pool, field, block):
    impl = pool[field]["_M_impl"]
    start = impl["_M_start"]
    if not 0 <= block < int(impl["_M_finish"] - start):
        raise ValueError(f"invalid pool index {block} for {field}")
    return int((start + block).dereference())


def backing_location(page):
    backing = page["backing"]["_M_ptr"]
    if not int(backing):
        return {"tier": "device", "storage_id": int(page["id"])}
    location = backing.dereference()
    return {
        "tier": str(location["medium"]).split("::")[-1].lower(),
        "storage_id": int(location["block"]),
    }


def read_nodes(tree, result, failed_pages):
    pools = {}
    # Read the libstdc++ deque/vector layout without calling C++ in the inferior.
    impl = tree["prefill_checkpoints_"]["_M_impl"]
    first = impl["_M_start"]
    finish = impl["_M_finish"]
    page = first["_M_node"]
    ptr = first["_M_cur"]
    page_end = first["_M_last"]
    nodes = []
    while ptr != finish["_M_cur"] or page != finish["_M_node"]:
        node = ptr.dereference().dereference()
        checkpoint = node["prefill_checkpoint"]["_M_ptr"].dereference()
        for physical in elements(checkpoint["pages"]):
            tag = physical["tag"]["_M_dataplus"]["_M_p"].string()
            pools[tag] = physical["pool"]["_M_ptr"]
        pages = [
            {
                **backing_location(p),
                "tag": p["tag"]["_M_dataplus"]["_M_p"].string(),
                "id": int(p["id"]),
                "in_tree": bool(p["in_tree"]),
                "pool": bool(int(p["pool"]["_M_ptr"])),
            }
            for p in elements(checkpoint["pages"])
        ]
        history = [
            {
                **backing_location(entry["second"]),
                "slot": int(entry["first"]),
                "tag": entry["second"]["tag"]["_M_dataplus"]["_M_p"].string(),
                "id": int(entry["second"]["id"]),
                "in_tree": bool(entry["second"]["in_tree"]),
                "pool": bool(int(entry["second"]["pool"]["_M_ptr"])),
            }
            for entry in elements(checkpoint["history_pages"])
        ]
        nodes.append(
            {
                "key": int(node["cache_key"]),
                "checkpoint_key": int(checkpoint["key"]),
                "checkpoint_address": str(checkpoint.address),
                "checkpoint_edge": [
                    int(t) for t in elements(checkpoint["edge_tokens"])
                ],
                "canonical_path": [
                    int(k) for k in elements(checkpoint["canonical_path"])
                ],
                "endpoint": int(checkpoint["endpoint"]),
                "edge": [int(t) for t in elements(node["token_ids"])],
                "pages": pages,
                "history": history,
            }
        )
        ptr += 1
        if ptr == page_end:
            page += 1
            ptr = page.dereference()
            page_end = ptr + (first["_M_last"] - first["_M_first"])
    result["nodes"] = nodes
    if failed_pages is not None:
        released = []
        for page in failed_pages:
            block = page["id"]
            pool = pools[page["tag"]].dereference()
            released.append(
                dict(
                    page,
                    allocated=pool_counter(pool, "allocated_", block),
                    references=pool_counter(pool, "refcounts_", block),
                    tree_references=pool_counter(pool, "tree_refcounts_", block),
                )
            )
        result["failed_pages"] = released


class TreeSnapshot(gdb.Breakpoint):
    def stop(self):
        if not capture.exists():
            return False
        label = capture.read_text().strip()
        if label == "detach":
            return True
        path = directory / (label + "-device-tree.json")
        if path.exists():
            return False
        result = {"pid": gdb.selected_inferior().pid, "label": label}
        try:
            failed_pages = None
            if label == "during-cancel" or label.startswith("after-cancel-"):
                failed_pages = json.loads(
                    (directory / "cancel-private-pages.json").read_text()
                )
            read_nodes(gdb.parse_and_eval("*this"), result, failed_pages)
        except Exception as error:
            result["error"] = str(error)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result))
        temporary.rename(path)
        return False


if gdb.selected_inferior().pid <= 0:
    raise RuntimeError("GDB could not attach to the smoke-owned prefill backend")
TreeSnapshot("rtp_llm::BlockTree::cacheKeys() const")
if "<PENDING>" in gdb.execute("info breakpoints", to_string=True):
    raise RuntimeError(
        "BlockTree::cacheKeys() has no resolved address in the prefill backend"
    )
print("REGISTRATION_SNAPSHOT_ARMED", flush=True)
gdb.execute("continue")
if gdb.selected_inferior().pid > 0:
    gdb.execute("detach")
