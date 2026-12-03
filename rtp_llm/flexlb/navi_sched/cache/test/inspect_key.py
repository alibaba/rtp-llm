"""Read-only key metadata inspection; excluded from the production wheel."""

import argparse
import json
import os
from pathlib import Path
import tempfile

from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheKey
from navi_sched.cache import _navi_sched_cache_core as core


def inspect_key(client, key, *, expected_nodes, expect, files=False):
    if type(expected_nodes) is not int or expected_nodes < 1 or expect not in ('present', 'empty'):
        raise ValueError('expected_nodes must be positive and expect must be present or empty')
    nodes = client._nodes()
    if len(nodes) != expected_nodes:
        raise RuntimeError('Incomplete node view')
    key_hash = key.hash()
    requests = ([client._root_request(core._Action.LIST_FILES, key) for _ in nodes] if files
                else [client._request(core._Action.LIST, key_hash) for _ in nodes])
    replies = client._runtime.call(
        nodes, requests,
        client._config.timeout_ms,
    )
    if (len(replies) != expected_nodes or any(
            reply is None or reply.status != 0 or reply.key_hash != key_hash
            for reply in replies)):
        raise RuntimeError('Incomplete or unrelated key metadata')
    counts = [len(reply.files if files else reply.chunks) for reply in replies]
    present = any(counts)
    if present != (expect == 'present'):
        raise AssertionError('Key metadata did not match expected state')
    return dict(event='cache_key_inspection',status='PASS',key_hash=key_hash,
                node_count=len(nodes),inspection_mode="files" if files else "flat",
                **({"files_per_node": counts} if files else {"chunks_per_node": counts}),expected_state=expect,
                payload_get_requests=0,mutations=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", action="store_true", help="inspect root ownership directory, including orphaned file tails")
    arguments = parser.parse_args()
    key = NaviSchedCacheKey()
    key.tenant_id = os.environ['NAVI_SCHED_CACHE_INSPECT_TENANT_ID']
    key.namespace_name = os.environ['NAVI_SCHED_CACHE_INSPECT_NAMESPACE']
    key.key = os.environ['NAVI_SCHED_CACHE_INSPECT_KEY']
    root = os.environ.get('NAVI_SCHED_CACHE_INSPECT_ATTRIBUTE_ROOT')
    if root is not None:
        key.attributes = {'root': root}
    expected_nodes = int(os.environ['NAVI_SCHED_CACHE_INSPECT_EXPECTED_NODES'])
    expect = os.environ['NAVI_SCHED_CACHE_INSPECT_EXPECT']
    directory = Path(os.environ['GET_TEMP_DATA_PATH'])
    directory.mkdir(parents=True,exist_ok=True)
    os.chdir(tempfile.mkdtemp(prefix='cache-key-inspection-',dir=directory))
    with NaviSchedCacheClient() as client:
        print(json.dumps(inspect_key(client,key,expected_nodes=expected_nodes,expect=expect,files=arguments.files)),flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
