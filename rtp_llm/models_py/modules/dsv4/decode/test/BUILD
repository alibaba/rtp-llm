py_test_deps = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
]

_CUDA13_X86 = select({
    "@//:using_cuda13_x86": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

py_test(
    name = "decode_attn_metadata_test",
    srcs = ["decode_attn_metadata_test.py"],
    deps = ["//rtp_llm/models_py:dsv4_decode_cpu"],
    tags = [
        "open_skip",
    ],
    target_compatible_with = _CUDA13_X86,
)

py_test(
    name = "indexer_decode_test",
    srcs = ["indexer_decode_test.py"],
    deps = py_test_deps,
    tags = [
        "open_skip",
    ],
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    target_compatible_with = _CUDA13_X86,
)

py_test(
    name = "kv_write_decode_test",
    srcs = ["kv_write_decode_test.py"],
    deps = ["//rtp_llm/models_py:dsv4_decode_cpu"],
    tags = [
        "open_skip",
    ],
    target_compatible_with = _CUDA13_X86,
)

py_test(
    name = "decode_metadata_in_place_test",
    srcs = ["decode_metadata_in_place_test.py"],
    deps = py_test_deps,
    tags = [
        "open_skip",
    ],
    target_compatible_with = _CUDA13_X86,
)

py_test(
    name = "decode_fmha_impl_test",
    srcs = ["decode_fmha_impl_test.py"],
    deps = py_test_deps,
    tags = [
        "open_skip",
    ],
    target_compatible_with = _CUDA13_X86,
)

py_test(
    name = "fp8_kv_quant_decode_test",
    srcs = ["fp8_kv_quant_decode_test.py"],
    deps = py_test_deps,
    tags = [
        "open_skip",
    ],
    target_compatible_with = _CUDA13_X86,
)

py_test(
    name = "fp8_sparse_attn_decode_test",
    srcs = ["fp8_sparse_attn_decode_test.py"],
    deps = py_test_deps,
    tags = [
        "open_skip",
    ],
    target_compatible_with = _CUDA13_X86,
)
