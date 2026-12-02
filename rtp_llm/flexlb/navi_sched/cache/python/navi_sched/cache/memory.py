"""Container memory specification exposed by the deployment platform."""

from . import _navi_sched_cache_core as core


def container_memory_bytes():
    # Hippo virtualizes /proc/meminfo to the container specification, as used
    # by free and the existing autil utility. Do not require a cgroup layout.
    limit = core._container_memory_bytes()
    if limit <= 0:
        raise RuntimeError("container memory specification is unavailable")
    return limit
