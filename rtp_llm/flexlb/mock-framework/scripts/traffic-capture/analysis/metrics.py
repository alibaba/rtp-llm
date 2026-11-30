"""Arrival, historical reuse and complete-subtree statistics for one capture."""

import numpy as np

TOKEN_BOUNDS = [0, 512, 4096, 16384, 65536, 262144]
TREE_BOUNDS = [0, 1, *TOKEN_BOUNDS[1:]]
RATIO_LABELS = ["0 blocks", "(0,25%)", "[25,75%)", "[75,95%)", ">=95%"]


def percentiles(values):
    return np.percentile(values, [50, 95]).tolist() if len(values) else [None, None]


def histogram(values, bounds):
    return np.bincount(
        np.searchsorted(bounds, values, side="right") - 1, minlength=len(bounds)
    ).tolist()


def hottest(groups, times, seconds):
    # Compare complete aligned 10-second bins with the preceding six bins.
    windows = seconds // 10
    eligible = (groups > 0) & (times // 10000 < windows)
    if windows < 7 or not eligible.any():
        return None
    keys, counts = np.unique(
        groups[eligible].astype(np.int64) * windows + times[eligible] // 10000,
        return_counts=True,
    )
    candidates = np.flatnonzero(keys % windows >= 6)
    if not candidates.size:
        return None
    sums = np.r_[0, counts.cumsum()]
    baseline = sums[candidates] - sums[np.searchsorted(keys, keys[candidates] - 6)]
    gains = counts[candidates] * 6 - baseline
    which = int(np.argmax(gains))
    if gains[which] <= 0:
        return None
    pos = candidates[which]
    group, slot = divmod(int(keys[pos]), windows)
    series = np.zeros(windows, dtype=int)
    left, right = np.searchsorted(keys, [group * windows, (group + 1) * windows])
    series[keys[left:right] % windows] = counts[left:right]
    return dict(
        group=group,
        second=slot * 10,
        requests=int(counts[pos]),
        baseline_requests=int(baseline[which]),
        delta_qps=float(gains[which] / 60),
        counts_10s=series.tolist(),
    )


def summarize(directory, text_only):
    records = np.memmap(directory / "history", mode="r", dtype="<i4").reshape(-1, 10)
    times, depths, best, ages, group512, group4096 = records[:, :6].T
    seconds = int(times[-1]) // 1000 + 1
    qps = np.bincount(times // 1000, minlength=seconds)
    prefix = np.r_[0, qps.cumsum()]
    starts = np.arange(60, seconds - 9)
    burst = None
    if len(starts):
        current = (prefix[starts + 10] - prefix[starts]) / 10
        baseline = (prefix[starts] - prefix[starts - 60]) / 60
        i = int(np.argmax(current - baseline))
        burst = dict(
            second=int(starts[i]),
            qps=float(current[i]),
            baseline_qps=float(baseline[i]),
        )
    ratio = np.zeros(len(best), dtype=np.int8)
    ratio[best > 0] = 1
    for category, cutoff in enumerate((25, 75, 95), 2):
        ratio[(best > 0) & (100 * best >= cutoff * depths)] = category
    trees = np.fromfile(directory / "history.trees", dtype="<i4").reshape(-1, 2)
    tree_band = np.searchsorted(TREE_BOUNDS, trees[:, 0], side="right") - 1
    tree_stats = []
    for i in range(len(TREE_BOUNDS)):
        covers = trees[tree_band == i, 1]
        tree_stats.append(
            dict(
                count=len(covers),
                mean=float(covers.mean()) if len(covers) else None,
                p50_p95=percentiles(covers),
                maximum=int(covers.max()) if len(covers) else None,
            )
        )
    return dict(
        requests=len(times),
        seconds=seconds,
        text_only=text_only,
        qps_1s=qps.tolist(),
        avg_qps=len(times) / seconds,
        qps_p50_p95=percentiles(qps),
        peak_qps=int(qps.max()),
        burst=burst,
        hottest={
            str(h): hottest(groups, times, seconds)
            for h, groups in [(512, group512), (4096, group4096)]
        },
        ratio_counts=np.bincount(ratio, minlength=5).tolist(),
        token_counts=histogram(best, TOKEN_BOUNDS),
        theoretical_token_reuse=(
            float(best.sum() / depths.sum()) if depths.sum() else None
        ),
        threshold_age_ms=[
            percentiles(column[column >= 0]) for column in records[:, 6:].T
        ],
        deepest_age_ms=[percentiles(ages[ratio == i]) for i in range(1, 5)],
        trees=tree_stats,
    )
