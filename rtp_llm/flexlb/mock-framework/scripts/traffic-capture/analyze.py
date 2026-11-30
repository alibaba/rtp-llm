"""Analyze sealed MCKINDEX captures and export the comparison as HTML, PDF and PNG."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from analysis.metrics import summarize
from analysis.reader import unpack
from analysis.report import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument(
        "--output", required=True, type=Path, help="new report directory"
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="exclude image-bearing requests before matching",
    )
    args = parser.parse_args()
    inputs = [p.resolve(strict=True) for p in args.captures]
    if len({p.stem for p in inputs}) != len(inputs):
        parser.error("use distinct input filenames as dataset labels")
    target = args.output.resolve()
    if target.exists():
        parser.error(f"output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    worker = Path(__file__).parent / "analysis" / "PrefixHistory.java"
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / "report"
        staging.mkdir()
        for path in inputs:
            with tempfile.TemporaryDirectory(dir=temp) as scratch:
                work = Path(scratch)
                metadata = unpack(path, work)
                if (
                    args.text_only
                    and metadata["multimodal_requests"] == metadata["requests"]
                ):
                    parser.error(f"{path.name}: no text-only requests")
                command = [
                    "java",
                    str(worker.resolve()),
                    str(work / "input"),
                    str(work / "history"),
                ]
                if args.text_only:
                    command.append("text-only")
                subprocess.run(command, check=True)
                results[path.stem] = dict(
                    source=metadata, **summarize(work, args.text_only)
                )
        (staging / "metrics.json").write_text(
            json.dumps(results, allow_nan=False, indent=2) + "\n"
        )
        export(results, staging)
        os.rename(staging, target)
    print(target / "index.html")


if __name__ == "__main__":
    main()
