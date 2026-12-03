# SPDX-License-Identifier: Apache-2.0

import mmap
import uuid
from unittest.mock import Mock

import pytest

from btc_vllm.torchtpu import storage_worker
from btc_vllm.torchtpu.host_region import BtcHostGeometry, open_tpu_host_region
from btc_vllm.torchtpu.layout import BtcHostRows
from btc_vllm.torchtpu.worker import BtcTpuWorker


@pytest.mark.parametrize("close_fails", [False, True])
def test_worker_releases_host_mapping_only_after_pace_closes(close_fails, monkeypatch):
    geometry = BtcHostGeometry("btc_test_" + uuid.uuid4().hex, 1, 64, mmap.PAGESIZE, 1)
    region = open_tpu_host_region(geometry)
    mapping = region.mmap_obj
    retained = []
    monkeypatch.setattr(storage_worker, "_quarantined", retained)
    transfer = Mock(spec=["close"])
    if close_fails:
        transfer.close.side_effect = RuntimeError("PACE close failed")
    monkeypatch.setattr(storage_worker, "PaceHostTransfer", Mock(return_value=transfer))
    try:
        assert region.detach_name()
        rows = BtcHostRows(geometry.num_slots, geometry.row_bytes, (geometry.rank_bytes,))
        with region.create_kv_memoryview() as memory:
            storage = storage_worker.RankStorageWorker("127.0.0.1", 0, rows, lambda: region, memory, region.fd)
        jobs = Mock()
        worker = object.__new__(BtcTpuWorker)
        worker._region, worker._storage_worker = region, storage
        worker._jobs, worker._tensors = jobs, []
        if close_fails:
            with pytest.raises(RuntimeError, match="PACE close failed"):
                worker.close()
            assert retained == [(region, storage)]
            assert not mapping.closed
        else:
            worker.close()
            assert retained == []
        worker.close()
        jobs.close.assert_called_once_with()
        transfer.close.assert_called_once_with()
        assert worker._region is None
        assert len(retained) == int(close_fails)
        assert mapping.closed == (not close_fails)
    finally:
        if not mapping.closed:
            region.cleanup()
