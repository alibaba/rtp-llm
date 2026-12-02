# rtp_llm/tpu/tests/worker/BUILD.bzl — single-source globs for worker test packaging.
#
# Plain string-list literals consumed by tests/worker/BUILD and validated
# against catalog.py by test_catalog.py.

#: ``worker_cpu_test`` srcs globs (covers catalog.CPU_FILES).
CPU_TEST_SRCS_GLOBS = [
    "test_*.py",
]

#: ``worker_test_data`` filegroup globs (covers all worker tests and helpers).
WORKER_TEST_DATA_GLOBS = [
    "*.py",
]
