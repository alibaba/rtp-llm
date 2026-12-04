# SPDX-License-Identifier: Apache-2.0
"""Build the referenced-CREATE-lease patch for the qualified V6D image."""
import argparse
import ast
import copy
import hashlib
from pathlib import Path
import textwrap

BASE_DISCARD_SHA256 = "66731f95a0fa28d68af812e2fc08a1390e18ee4c929d6c9be8c939834f301714"
DISCARD_SOURCE = 'async def discard(self, lease_id: str, request_id: str = None) -> List[str]:\n    """Discard unreferenced keys and return the keys physically removed."""\n    lease = self._get_lease(lease_id)\n    if not lease:\n        return []\n\n    request_id = lease.request_id\n    logger.debug(lambda: f"[VineyardPeer.discard] lease_id={lease_id}, request_id={request_id}")\n    all_keys = list(lease.object_key)\n    original_object_ids = lease.object_ids\n    original_blob_ids = lease.blob_ids\n    retained_keys = set()\n    if lease.scope == Scope.CREATE and any(\n        self._obj_refcnt.get(key, 0) > 1 for key in all_keys\n    ):\n        own_counts = {}\n        for key in all_keys:\n            own_counts[key] = own_counts.get(key, 0) + 1\n        pinned_candidates = {\n            key for key, count in own_counts.items()\n            if self._obj_refcnt.get(key, 0) > count\n        }\n        own_blobs = {key: set() for key in pinned_candidates}\n        for index, key in enumerate(all_keys):\n            if key in own_blobs:\n                own_blobs[key].update(\n                    blob.id for blob in original_blob_ids[index]\n                    if blob is not None and blob.id != -1\n                )\n        if pinned_candidates:\n            with self._creating_obj_lock:\n                for key in pinned_candidates:\n                    meta = self._local_creating_obj.get(key)\n                    remote_owner = lease_id in self._remote_creating_obj.get(key, {})\n                    current_blobs = ({\n                        buffer.object_id.id for buffer in meta.buffer\n                    } if meta is not None else set())\n                    local_owner = bool(current_blobs) and current_blobs <= own_blobs[key]\n                    if local_owner or remote_owner:\n                        retained_keys.add(key)\n    if retained_keys:\n        retained_indices = [i for i, key in enumerate(all_keys) if key in retained_keys]\n        discarded_keys = [key for key in all_keys if key not in retained_keys]\n        # Same partial-lease representation used by native partial seal.\n        lease.object_key = [all_keys[i] for i in retained_indices]\n        lease._object_ids = [original_object_ids[i] for i in retained_indices]\n        lease._blob_ids = [original_blob_ids[i] for i in retained_indices]\n        lease.expired_at = 0.0\n        self._dec_refcnt(discarded_keys)\n    else:\n        self._del_lease(lease_id, request_id)\n        discarded_keys = all_keys\n\n    if lease.scope == Scope.READ: raise ValueError("Cannot discard read lease")\n    keys_to_drop = self._filter_safe_keys_for_discard(discarded_keys)\n\n    if not keys_to_drop:\n        return []\n\n    # Build index mapping for safe keys\n    safe_set = set(keys_to_drop)\n    safe_indices = [i for i, k in enumerate(all_keys) if k in safe_set]\n\n    start = time.time()\n    self.vineyard_server.drop_names(keys_to_drop, request_id)\n    end = time.time()\n    logger.debug(f"[_discard] drop_names cost time: {(end - start) * 1000:.2f} ms, keys nums={len(keys_to_drop)}, request_id={request_id}")\n\n    with self._creating_obj_lock:\n         for key in keys_to_drop:\n             if key in self._local_creating_obj:\n                 del self._local_creating_obj[key]\n             if key in self._remote_creating_obj:\n                 self._remote_creating_obj[key].pop(lease_id, None)\n                 if len(self._remote_creating_obj[key]) == 0:\n                     del self._remote_creating_obj[key]\n\n    # For valid object IDs (if any)\n    start = time.time()\n    ids_to_del = [original_object_ids[i] for i in safe_indices\n                  if original_object_ids[i] and hasattr(original_object_ids[i], "id") and original_object_ids[i].id != -1]\n    if ids_to_del:\n        self.vineyard_server.del_metadata(ids=ids_to_del, request_id=request_id)\n    end = time.time()\n    logger.debug(f"[_discard] del_metadata cost time: {(end - start) * 1000:.2f} ms, ids nums={len(ids_to_del)}, request_id={request_id}")\n\n    # Delete blobs to free vineyard memory\n    start = time.time()\n    blob_ids_to_del = []\n    for i in safe_indices:\n        if i >= len(original_blob_ids):\n            continue\n        for blob_id in original_blob_ids[i]:\n            if blob_id and hasattr(blob_id, "id") and blob_id.id != -1:\n                blob_ids_to_del.append(blob_id)\n    if blob_ids_to_del:\n        logger.debug(lambda: f"[VineyardPeer.discard] Deleting blobs: {blob_ids_to_del}, request_id={request_id}")\n        self.vineyard_server.del_blob(ids=blob_ids_to_del, request_id=request_id)\n    self.record_evictions(len(ids_to_del))\n    end = time.time()\n    logger.debug(f"[_discard] del_blob cost time: {(end - start) * 1000:.2f} ms, blob_ids nums={len(blob_ids_to_del)}, request_id={request_id}")\n    return keys_to_drop'


def patch_source(source):
    tree = ast.parse(source)
    methods = [node for cls in tree.body
               if isinstance(cls, ast.ClassDef) and cls.name == "VineyardPeer"
               for node in cls.body
               if isinstance(node, ast.AsyncFunctionDef) and node.name == "discard"]
    if len(methods) != 1:
        raise ValueError("Expected one VineyardPeer.discard method")
    node = methods[0]
    lines = source.splitlines(keepends=True)
    current = textwrap.dedent("".join(lines[node.lineno - 1:node.end_lineno])).strip()
    if hashlib.sha256(current.encode()).hexdigest() != BASE_DISCARD_SHA256:
        raise ValueError("V6D discard source differs from the qualified baseline")
    replacement = textwrap.indent(DISCARD_SOURCE.rstrip("\n"), " " * node.col_offset) + "\n"
    result = "".join(lines[:node.lineno - 1]) + replacement + "".join(lines[node.end_lineno:])
    updated = ast.parse(result)

    def other_methods(value):
        value = copy.deepcopy(value)
        for cls in value.body:
            if isinstance(cls, ast.ClassDef) and cls.name == "VineyardPeer":
                cls.body = [item for item in cls.body if not (
                    isinstance(item, ast.AsyncFunctionDef) and item.name == "discard")]
        return ast.dump(value, include_attributes=False)

    if other_methods(tree) != other_methods(updated):
        raise ValueError("Patch changed code outside VineyardPeer.discard")
    compile(result, "<v6d-referenced-create-lease>", "exec")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Build into a separate output file")
    args.output.write_text(patch_source(args.source.read_text()))


if __name__ == "__main__":
    main()
