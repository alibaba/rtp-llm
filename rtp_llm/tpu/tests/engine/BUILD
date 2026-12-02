# Engine CPU unit tests (torch/numpy provided by @arch_config requirement macro).
load("@arch_config//:arch_select.bzl", "requirement")
load("@pip_dsv4_test//:requirements.bzl", test_requirement = "requirement")

requirement(["torch", "numpy", "safetensors", "pydantic"])

py_test(
    name = "engine_cpu_test",
    timeout = "moderate",
    srcs = ["lane_main.py"] + glob(["test_*.py"]),
    data = [
        "//rtp_llm/tpu:engine_test_data",
        "//rtp_llm/tpu:_oss_io.py",
        "//tools:tpu_device_env",
        "conftest.py",
        "_ast_util.py",
        "_fakes.py",
        "//rtp_llm/tpu/tests:_lane_main.py",
        # Deliberately omit //rtp_llm:__init__.py so rtp_llm stays a namespace
        # package in CPU runfiles without triggering rtp_llm.ops import during pytest setup.
        "//rtp_llm:model_factory_register.py",
        "//rtp_llm:utils/backend_registry.py",
        "//rtp_llm:utils/import_util.py",
        "//rtp_llm:config/layer_partition.py",
        "//rtp_llm:config/mega_moe.py",
        "//rtp_llm:config/quant_config.py",
        "//rtp_llm:device/__init__.py",
        "//rtp_llm:device/device_type.py",
        "//rtp_llm:openai/reasoning_effort.py",
        "//rtp_llm:openai/renderer_factory_register.py",
        "//rtp_llm:frontend/tokenizer_factory/tokenizer_factory_register.py",
        "//rtp_llm:multimodal/multimodal_mixin_register.py",
    ],
    legacy_create_init = 0,
    main = "lane_main.py",
    env = {
        "JAX_PLATFORMS": "cpu",
        "TPU_NO_PY312_BUNDLE": "1",
    },
    tags = [
        "cpu",
        "manual",
        "tpu-contract",
    ],
    visibility = ["//visibility:public"],
    deps = [
        test_requirement("pytest"),
        ":numpy",
        ":pydantic",
        ":safetensors",
        ":torch",
        "//rtp_llm:lora",
        "//rtp_llm/model_loader:loader",
    ],
)
