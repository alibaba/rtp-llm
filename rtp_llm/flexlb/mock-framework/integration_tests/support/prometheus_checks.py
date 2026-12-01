import os
import shutil
import time

from tests.support.runtime import wait_for


def prometheus_recipe():
    binary = os.environ.get("PROMETHEUS_BIN") or shutil.which("prometheus")
    if binary:
        return {"binary": binary, "scrape_interval": "250ms"}
    return None


async def wait_for_positive_metric(monitoring, metric):
    return await wait_for(
        lambda: monitoring.query(metric, time.time(), 2),
        lambda samples: any(sample.value > 0 for sample in samples),
        f"positive Prometheus samples for {metric}",
    )
