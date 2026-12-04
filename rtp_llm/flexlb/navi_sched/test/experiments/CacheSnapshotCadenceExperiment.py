"""Build a temporary snapshot cadence experiment without changing SDK defaults."""
import json

DEFAULT_CONTROL_PATH = "/workspace/.navi_sched/diagnostics/cache-snapshot-cadence-ms"
_HELPER = r"""
# Temporary experiment overlay; not part of the SDK default implementation.
_CACHE_SNAPSHOT_CONTROL_PATH_FOR_TEST = "/workspace/.navi_sched/diagnostics/cache-snapshot-cadence-ms"


def _cache_snapshot_interval_ns_for_test():
    try:
        with open(_CACHE_SNAPSHOT_CONTROL_PATH_FOR_TEST, "rb") as control:
            value = control.read(8)
    except OSError:
        return _CACHE_SNAPSHOT_INTERVAL_NS
    if value == b"500\n":
        return 500_000_000
    return _CACHE_SNAPSHOT_INTERVAL_NS

"""


def build_overlay(source, control_path=DEFAULT_CONTROL_PATH):
    constant = "_CACHE_SNAPSHOT_INTERVAL_NS = 100_000_000\n"
    statement = "self._next_v6d_snapshot_poll_ns = now + _CACHE_SNAPSHOT_INTERVAL_NS"
    if source.count(constant) != 1 or source.count(statement) != 1:
        raise ValueError("unexpected observer snapshot polling implementation")
    helper = _HELPER.replace(json.dumps(DEFAULT_CONTROL_PATH), json.dumps(str(control_path)))
    result = source.replace(constant, constant + helper, 1).replace(
        statement,
        "self._next_v6d_snapshot_poll_ns = now + _cache_snapshot_interval_ns_for_test()",
        1,
    )
    compile(result, "snapshot-cadence-experiment", "exec")
    return result
