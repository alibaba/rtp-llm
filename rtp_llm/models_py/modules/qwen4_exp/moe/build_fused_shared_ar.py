"""Build the SM120 Qwen4 TP2 fused shared-expert reduction against FlashInfer."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import flashinfer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path to the output shared library")
    args = parser.parse_args()
    include = Path(flashinfer.__file__).resolve().parent / "data" / "include"
    nvcc = os.getenv("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        parser.error("Set NVCC or add the CUDA 13 toolkit to PATH")
    source = Path(__file__).with_name("fused_shared_ar.cu")
    command = [
        nvcc,
        "-std=c++17",
        "-O3",
        "-shared",
        "-Xcompiler=-fPIC",
        "-arch=sm_120",
        f"-I{include}",
    ]
    if os.getenv("NVCC_CCBIN"):
        command += ["-ccbin", os.environ["NVCC_CCBIN"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        built = Path(work) / "fused_shared_ar.so"
        subprocess.run([*command, str(source), "-o", str(built)], check=True)
        built.replace(args.output)


if __name__ == "__main__":
    main()
