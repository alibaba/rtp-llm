"""Portable report; exported pages use the same figures as the offline HTML."""

import base64
from html import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .metrics import RATIO_LABELS

TOKENS = ["0", "512-<4K", "4K-<16K", "16K-<64K", "64K-<256K", ">=256K"]
TREE = ["0", "1-511", *TOKENS[1:]]


def bars(ax, title, labels, series, unit):
    width = 0.8 / len(series)
    for i, (name, values) in enumerate(series.items()):
        heights = np.asarray(values, dtype=float)
        x = np.arange(len(labels)) + (i - (len(series) - 1) / 2) * width
        valid = np.isfinite(heights)
        ax.bar(x[valid], heights[valid], width, label=name)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set(title=title, ylabel=unit)


def export(results, out):
    images = []
    with PdfPages(out / "traffic.pdf") as pdf:

        def save(fig, name, title):
            for ax in fig.axes:
                ax.grid(axis="y", alpha=0.2)
                handles, _ = ax.get_legend_handles_labels()
                if handles:
                    ax.legend(fontsize=8, loc="best")
            fig.tight_layout()
            png = out / (name + ".png")
            fig.savefig(png, dpi=125)
            pdf.savefig(fig)
            plt.close(fig)
            images.append((name, title, base64.b64encode(png.read_bytes()).decode()))

        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        for name, record in results.items():
            qps = np.asarray(record["qps_1s"])
            starts = np.arange(0, len(qps), 10)
            counts = np.add.reduceat(qps, starts)
            length = np.minimum(10, len(qps) - starts)
            axes[0].plot(starts / 60, counts / length, label=name)
            full = counts[length == 10]
            if len(full) > 6:
                baseline = np.convolve(full, np.ones(6) / 6, mode="valid")[:-1]
                gain = np.divide(
                    full[6:] - baseline,
                    baseline,
                    out=np.full(len(baseline), np.nan),
                    where=baseline > 0,
                )
                axes[1].plot(starts[6 : 6 + len(gain)] / 60, 100 * gain, label=name)
            for depth, event in record["hottest"].items():
                if event is None:
                    continue
                relative = np.arange(len(event["counts_10s"])) * 10 - event["second"]
                show = (relative >= -60) & (relative <= 90)
                axes[2].plot(
                    relative[show],
                    np.asarray(event["counts_10s"])[show] / 10,
                    label=f"{name} / {depth} tokens / t={event['second']}s",
                )
        axes[0].set(
            title="Overall arrival rate",
            xlabel="Minutes since capture start",
            ylabel="Requests / second",
        )
        axes[1].set(
            title="10-second QPS change from preceding 60 seconds",
            xlabel="Minutes since capture start",
            ylabel="%",
        )
        axes[2].set(
            title="Fixed prefix with largest absolute QPS increase",
            xlabel="Seconds from selected window",
            ylabel="Requests / second",
        )
        save(fig, "traffic", "Traffic and prefix bursts")

        fig, axes = plt.subplots(4, 1, figsize=(12, 13))
        for ax, key, labels, title in [
            (
                axes[0],
                "ratio_counts",
                RATIO_LABELS,
                "Historical longest match / input length",
            ),
            (axes[1], "token_counts", TOKENS, "Historical longest match (tokens)"),
        ]:
            bars(ax, title, labels, {n: r[key] for n, r in results.items()}, "Requests")
        for ax, key, labels, title in [
            (
                axes[2],
                "threshold_age_ms",
                ["1 block", ">=25%", ">=75%", ">=95%"],
                "Time since latest request satisfying threshold",
            ),
            (
                axes[3],
                "deepest_age_ms",
                RATIO_LABELS[1:],
                "Time since latest request sharing the deepest matched block",
            ),
        ]:
            series = {
                f"{n} P{pct}": [None if v[i] is None else v[i] / 1000 for v in r[key]]
                for n, r in results.items()
                for i, pct in enumerate([50, 95])
            }
            bars(ax, title, labels, series, "Seconds")
            ax.set_yscale("symlog", linthresh=0.1)
        save(fig, "reuse", "Historical prefix reuse")

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        bars(
            axes[0],
            "Branch and duplicate-terminal subtree count",
            TREE,
            {n: [b["count"] for b in r["trees"]] for n, r in results.items()},
            "Trees",
        )
        size = {}
        for n, r in results.items():
            size[f"{n} mean"] = [b["mean"] for b in r["trees"]]
            for i, pct in enumerate([50, 95]):
                size[f"{n} P{pct}"] = [b["p50_p95"][i] for b in r["trees"]]
        bars(axes[1], "Requests covered by a subtree", TREE, size, "Requests per tree")
        save(fig, "trees", "Prefix trees")
    html = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Traffic comparison</title><style>body{font:16px system-ui;max-width:1100px;margin:auto;padding:1em} img{width:100%} nav a{margin-right:1em}</style>",
        "<h1>Capture comparison</h1><nav>",
    ]
    html.extend(f'<a href="#{key}">{escape(title)}</a>' for key, title, _ in images)
    html.append(
        "</nav><p>Historical matches use complete 512-token text blocks. K = 1,024 tokens. Parent and child subtree coverage overlaps.</p>"
    )
    html.extend(
        f'<section id="{key}"><h2>{escape(title)}</h2><img alt="{escape(title)}" src="data:image/png;base64,{data}"></section>'
        for key, title, data in images
    )
    (out / "index.html").write_text("\n".join(html) + "</html>\n")
