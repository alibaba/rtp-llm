load("//rtp_llm/models_py:checkpoint_test_platforms.bzl", "ue8m0_test_env", "ue8m0_test_platforms")

py_test(
    name = "release_moe_header_test",
    srcs = ["release_moe_header_test.py"],
    deps = ["//rtp_llm/models_py:new_weight_loader", "//rtp_llm:safetensors", "//rtp_llm:torch"],
    target_compatible_with = ue8m0_test_platforms(),
    # Reads headers from the supplied release checkpoint; never downloads it.
    tags = ["manual", "local"],
    env_inherit = ["V4_RELEASE_CHECKPOINT"],
)

py_test(
    name = "cuda_rms_order_test",
    srcs = ["cuda_rms_order_test.py"],
    deps = ["//rtp_llm/models_py:new_weight_loader", "//rtp_llm:torch"],
    tags = ["SM100_ARM_CU13"],
    env = {"GPU_COUNT": "1"},
    exec_properties = {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
    target_compatible_with = select({
        "@//:using_cuda13_arm": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "ppu_moe_bind_device_test",
    srcs = ["ppu_moe_bind_device_test.py", "ppu_moe_owner_test.py"],
    data = ["//rtp_llm/models_py:ppu_sources"],
    deps = [
        "//rtp_llm/models_py:new_weight_loader",
        "//rtp_llm/models_py/modules/dsv4/ppu/test:ppu_test_runtime",
    ],
    tags = ["PPU-ZW810E"],
    exec_properties = {"gpu": "PPU-ZW810E", "gpu_count": "1"},
    target_compatible_with = select({
        "@//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "ppu_moe_owner_test",
    target_compatible_with = ue8m0_test_platforms(),
    srcs = ["ppu_moe_owner_test.py"],
    data = ["//rtp_llm/models_py:ppu_sources"],
    deps = ["//rtp_llm/models_py:new_weight_loader"],
    env = ue8m0_test_env(),
)

py_test(
    name = "moe_owner_test",
    target_compatible_with = ue8m0_test_platforms(),
    srcs = ["moe_owner_test.py"],
    deps = ["//rtp_llm/models_py:new_weight_loader"],
    env = ue8m0_test_env(),
)

py_test(
    name = "ppu_attention_owner_test",
    target_compatible_with = ue8m0_test_platforms(),
    srcs = ["ppu_attention_owner_test.py"],
    deps = ["//rtp_llm/models_py:new_weight_loader"],
    env = ue8m0_test_env(),
)

py_test(
    name = "ppu_linear_owner_test",
    target_compatible_with = ue8m0_test_platforms(),
    srcs = ["ppu_linear_owner_test.py"],
    deps = ["//rtp_llm/models_py:new_weight_loader"],
    env = {
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
    },
)

py_test(
    name = "ppu_backbone_layout_test",
    srcs = ["ppu_backbone_layout_test.py"],
    deps = ["//rtp_llm/models_py:checkpoint_reader_test_support", "//rtp_llm/models_py:new_weight_loader"],
    data = ["//rtp_llm/models_py:ppu_sources"],
    env = ue8m0_test_env(),
    # Layout only, on CPU: PPU runs scratch, native-reader locks also run FST.
    target_compatible_with = ue8m0_test_platforms(),
)

py_test(
    name = "ppu_whole_backbone_test",
    srcs = [
        "ppu_whole_backbone_test.py",
        "//rtp_llm/models_py:new_models/deepseek_v4/backbone_test.py",
    ],
    main = "ppu_whole_backbone_test.py",
    deps = ["//rtp_llm/models_py:checkpoint_reader_test_support", "//rtp_llm/models_py:new_weight_loader", "//rtp_llm:models"],
    data = ["//rtp_llm/models_py:ppu_sources"],
    env = ue8m0_test_env(),
    env_inherit = ["PPU_FLASH_RELEASE_PATH"],
    target_compatible_with = ue8m0_test_platforms(),
)

py_test(
    name = "ppu_owned_projection_device_test",
    srcs = ["ppu_owned_projection_device_test.py"],
    deps = [
        "//rtp_llm:device",
        "//rtp_llm/models_py:new_weight_loader",
        "//rtp_llm/models_py/modules/dsv4/ppu/test:ppu_test_runtime",
    ],
    data = ["//rtp_llm/models_py:ppu_sources"],
    tags = ["manual", "local", "gpu", "M890P"],
    target_compatible_with = select({
        "@//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "ppu_globals_test",
    target_compatible_with = ue8m0_test_platforms(),
    srcs = ["ppu_globals_test.py"],
    deps = ["//rtp_llm/models_py:new_weight_loader"],
    env = ue8m0_test_env(),
)

# Direct, CPU-side checkpoint contract tests for V4 FP8 owners; no GPU kernel claims.
[
    py_test(
        name = name,
        target_compatible_with = ue8m0_test_platforms(),
        srcs = [name + ".py"],
        env = {
            "GPU_COUNT": "0",
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        deps = ["//rtp_llm/models_py:new_weight_loader"],
    )
    for name in [
        "dsv4_attention_checkpoint_test",
        "dsv4_compressor_checkpoint_test",
        "dsv4_fp8_checkpoint_test",
        "dsv4_indexer_checkpoint_test",
    ]
]

py_test(
    name = "dsv4_indexer_resident_test",
    srcs = ["dsv4_indexer_resident_test.py", "dsv4_indexer_checkpoint_test.py"],
    main = "dsv4_indexer_resident_test.py",
    deps = ["//rtp_llm/models_py:new_weight_loader", "//rtp_llm/resident_weights"],
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
)
