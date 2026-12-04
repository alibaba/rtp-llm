"""Bazel entrypoint for resource-aware Qwen4 component and integration tests."""

import os


def _run():
    # Hide devices before models_py package initialization can probe CUDA.
    if os.environ.get("GPU_COUNT") == "0":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        # gpu_lock asks the child for stacks before stopping a hung test.
        from rtp_llm.test.utils import hang_watchdog

        hang_watchdog.install(seconds=0)
    from rtp_llm.models_py.test.test_runner import main

    main()


if __name__ == "__main__":
    _run()
