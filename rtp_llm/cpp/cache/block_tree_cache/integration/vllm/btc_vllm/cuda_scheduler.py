# SPDX-License-Identifier: Apache-2.0
"""GPU scheduler entry points for vLLM builds with the BTC joint-match hooks."""

from btc_vllm.connector import BtcCudaConnector
from btc_vllm.scheduler_adapter import BtcSchedulerAdapter
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler


class _CudaScheduler:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.connector, BtcCudaConnector):
            raise ValueError("The BTC CUDA scheduler requires BtcCudaConnector")
        if not hasattr(self, "_get_local_prefix_cache_hit") or not hasattr(self.connector.scheduler, "manager"):
            raise ValueError("vLLM must expose the BTC joint-match and Host handshake hooks")
        BtcSchedulerAdapter(self, self.connector)


class BtcCudaScheduler(_CudaScheduler, Scheduler):
    """Use with synchronous scheduling."""


class BtcCudaAsyncScheduler(_CudaScheduler, AsyncScheduler):
    """Use with asynchronous scheduling."""
