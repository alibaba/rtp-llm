"""Finite cloud monitoring verification with isolated cache data; not packaged."""

import json
import os
from pathlib import Path
import tempfile
import time
import uuid

from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheKey
from navi_sched.cache import _navi_sched_cache_core as core


def main():
    directory = Path(os.environ['GET_TEMP_DATA_PATH'])
    directory.mkdir(parents=True, exist_ok=True)
    os.chdir(tempfile.mkdtemp(prefix='cache-monitoring-probe-', dir=directory))
    key = NaviSchedCacheKey()
    key.tenant_id = 'cache-monitoring-verification'
    key.namespace_name = 'isolated-probe'
    key.key = uuid.uuid4().hex
    payload = bytes(range(256)) * 256
    with NaviSchedCacheClient() as writer:
        nodes = writer._nodes()
        assert len(nodes) == 3, 'Expected the deployed three-node cache cluster'
        assert writer.append(key, payload) == len(payload)
        assert writer.append(key, payload) == 2 * len(payload)
        with NaviSchedCacheClient() as reader:
            assert reader.get(key) == payload * 2
            # An ordinary read miss on this isolated key exercises the bounded
            # operation/status tags, including the non-success series.
            request = reader._request(core._Action.GET, key.hash(), 'missing-probe-generation')
            replies = reader._runtime.call([nodes[0]], [request], 5000)
            assert len(replies) == 1 and replies[0] is not None and replies[0].status != 0
            miss_status = replies[0].status
        with NaviSchedCacheClient() as cleaner:
            cleaner.delete(key)
            assert cleaner.get(key) is None
        print(json.dumps(dict(event='cache_monitoring_probe', status='PASS', node_count=len(nodes),
            bytes_verified=2 * len(payload), miss_status=miss_status,
            hippo_app=os.environ.get('HIPPO_APP'), hippo_role=os.environ.get('HIPPO_ROLE'),
            pod_ip=os.environ.get('POD_IP'), physical_host_ip=os.environ.get('HIPPO_SLAVE_IP'),
            deployment=os.environ.get('NAVI_SCHED_CACHE_DEPLOYMENT_NAME'))), flush=True)
        # Allow native KMonitor's own reporting to publish the process's final
        # samples. This is a single bounded test grace period, not a heartbeat.
        time.sleep(45)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
