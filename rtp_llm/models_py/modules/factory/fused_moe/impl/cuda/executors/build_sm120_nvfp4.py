"""Build the optional Qwen4 CUTLASS MoE module in a separate FlashInfer environment.

Install flashinfer-python==0.7.3 with CUDA 13 in the build environment, then run
this file with a destination path. Set RTP_QWEN4_SM120_NVFP4_LIBRARY (decode)
or RTP_QWEN4_PREFILL_NVFP4_LIBRARY (prefill) to the copied library and set
RTP_QWEN4_SM120_NVFP4_SHA256 to the printed digest in the RTP runtime.
"""

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination shared library")
    args = parser.parse_args()

    # FlashInfer reads the target architecture during import.
    os.environ["FLASHINFER_CUDA_ARCH_LIST"] = "12.0f"
    import flashinfer
    import torch
    from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module

    if (
        flashinfer.__version__ != "0.7.3"
        or flashinfer.__git_commit__ != "775207deb34055667df89ed618fb4b06fc84de74"
    ):
        parser.error("Use the published FlashInfer 0.7.3 build (775207de)")
    if torch.version.cuda != "13.0":
        parser.error("Use the CUDA 13.0 build of PyTorch")

    spec = gen_cutlass_fused_moe_sm120_module(use_fast_build=False)
    module = spec.build_and_load()
    runner = module.init(
        torch.bfloat16,
        torch.int64,
        torch.bfloat16,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    if (runner.get_gemm1_tactic_count(), runner.get_gemm2_tactic_count()) != (16, 16):
        raise RuntimeError("Unexpected Qwen4 SM120 MoE tactic table")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        library = Path(work) / "fused_moe_120.so"
        shutil.copyfile(spec.get_library_path(), library)
        digest = hashlib.sha256(library.read_bytes()).hexdigest()
        library.replace(args.output)
    print(f"RTP_QWEN4_SM120_NVFP4_SHA256={digest}")


if __name__ == "__main__":
    main()
