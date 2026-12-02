load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive", "http_file")
load("@bazel_tools//tools/build_defs/repo:utils.bzl", "maybe")

# accl/solar/tnet/ali-rdma-core RPMs stay closed-only: deps/impls.bzl declares
# them and no open target may depend on accl.

def clean_dep(dep):
    return str(Label(dep))

def http_deps():
    # Use only the stable-ABI V3.2 reader and its license. Installing the wheel
    # as a Python dependency would shadow the existing flash_mla package.
    http_archive(
        name = "glm54_flashmla_v32_cuda13_x86",
        urls = [
            "https://files.pythonhosted.org/packages/36/5e/4d6f856b64dd3063bbd9bd9355c35270c67700693b65f751989e27767989/sgl_flash_mla-1.0.5-cp310-abi3-manylinux2014_x86_64.whl",
        ],
        sha256 = "f6513d46ad005283063f5fe9af7acab098ed77fee3e6d88423a687a6a811a84f",
        type = "zip",
        build_file_content = """
exports_files([
    "flash_mla/_C_legacy.abi3.so",
    "sgl_flash_mla-1.0.5.dist-info/licenses/LICENSE",
], visibility = ["//visibility:public"])
""",
    )
    http_archive(
        name = "torch_2.11_py312_ppu",
        sha256 = "34ec402766652465f13482025b8ebc35fe7a0921a5325c6b7d308fe31976d7ff",
        urls = [
            "https://pkg.flytiger-eco.com/artifactory/pypi_generic/torch/2.11.0+v0.2.0.ppu2.2.0/torch-2.11.0+cu130alios7u2oe-cp312-cp312-linux_x86_64.whl",
        ],
        type = "zip",
        build_file = clean_dep("@rtp_llm//:BUILD.pytorch"),
    )
    http_archive(
        name = "nvcomp_cuda13_x86",
        urls = [
            "https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/cu130/nvidia_nvcomp_cu13-5.0.0.6-py3-none-manylinux_2_28_x86_64.whl",
            "https://mirrors.aliyun.com/pypi/packages/56/c9/f8a1b957f949ab4c4dc29e7f56316a2224b92c78cad9a66aeab2b36f8857/nvidia_nvcomp_cu13-5.0.0.6-py3-none-manylinux_2_28_x86_64.whl",
        ],
        sha256 = "91a4e4b1dc15b0f38e54a3353c917086c99c9f415e1ad79a57d5f28d62b68a4d",
        type = "zip",
        build_file = clean_dep("@rtp_llm//3rdparty/nvcomp:nvcomp.BUILD"),
    )
    http_archive(
        name = "nvcomp_cuda13_arm",
        urls = [
            "https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/cu130/nvidia_nvcomp_cu13-5.0.0.6-py3-none-manylinux_2_28_aarch64.whl",
            "https://mirrors.aliyun.com/pypi/packages/a3/86/e5eccb10e8be41501dfb7191a6b2cff32558d0bba3370ae67f37561caf43/nvidia_nvcomp_cu13-5.0.0.6-py3-none-manylinux_2_28_aarch64.whl",
        ],
        sha256 = "13910a5e5dbf7d4ce21c807c801a1f10c261b9a2d538896e93b736c21d7d6b1d",
        type = "zip",
        build_file = clean_dep("@rtp_llm//3rdparty/nvcomp:nvcomp.BUILD"),
    )
    http_archive(
        name = "rules_pkg",
        urls = [
            "https://mirror.bazel.build/github.com/bazelbuild/rules_pkg/releases/download/0.6.0/rules_pkg-0.6.0.tar.gz",
            "https://github.com/bazelbuild/rules_pkg/releases/download/0.6.0/rules_pkg-0.6.0.tar.gz",
        ],
        sha256 = "62eeb544ff1ef41d786e329e1536c1d541bb9bcad27ae984d57f18f314018e66",
    )

    http_archive(
        name = "bazel_skylib",
        sha256 = "cd55a062e763b9349921f0f5db8c3933288dc8ba4f76dd9416aac68acee3cb94",
        urls = ["https://github.com/bazelbuild/bazel-skylib/releases/download/1.5.0/bazel-skylib-1.5.0.tar.gz"],
    )

    http_archive(
        name = "io_bazel_rules_closure",
        sha256 = "5b00383d08dd71f28503736db0500b6fb4dda47489ff5fc6bed42557c07c6ba9",
        strip_prefix = "rules_closure-308b05b2419edb5c8ee0471b67a40403df940149",
        urls = [
            "https://github.com/bazelbuild/rules_closure/archive/refs/tags/0.12.0.zip",
        ],
    )

    http_archive(
        name = "torch_2.1_py310_cpu",
        sha256 = "bf3ca897f8c7c218dd6c4b1cc5eec57b4f4e71106b0b8120e92f5fdaf4acf6cd",
        urls = [
            "https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.1.2%2Bcpu-cp310-cp310-linux_x86_64.whl",
        ],
        type = "zip",
        build_file = clean_dep("@rtp_llm//:BUILD.pytorch"),
    )

    http_archive(
        name = "torch_2.6_py310_cuda",
        sha256 = "c55280b4da58e565d8a25e0e844dc27d0c96aaada7b90b4de70a45397faf604e",
        urls = [
            "https://mirrors.aliyun.com/pytorch-wheels/cu126/torch-2.6.0%2Bcu126-cp310-cp310-manylinux_2_28_x86_64.whl",
        ],
        type = "zip",
        build_file = clean_dep("@rtp_llm//:BUILD.pytorch"),
    )

    http_archive(
        name = "torch_2.8_py310_cuda",
        sha256 = "54d240b5d3b1f9075d4ee6179675a22c1974f7bef1885d134c582678d5180cd3",
        urls = [
            "https://mirrors.aliyun.com/pytorch-wheels/cu129/torch-2.8.0%2Bcu129-cp310-cp310-manylinux_2_28_x86_64.whl",
        ],
        type = "zip",
        build_file = clean_dep("@rtp_llm//:BUILD.pytorch"),
    )

    http_archive(
        name = "torch_2.11_py310_cuda",
        sha256 = "4c5be01584b7fee22d3c0d04062fd28026044acd07ffd0ee64cbd54b60e62d39",
        urls = [
            "https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/cu130/torch-2.11.0%2Bcu130-cp310-cp310-manylinux_2_28_x86_64.whl",
            "https://mirrors.aliyun.com/pytorch-wheels/cu130/torch-2.11.0%2Bcu130-cp310-cp310-manylinux_2_28_x86_64.whl",
        ],
        type = "zip",
        build_file = clean_dep("@rtp_llm//:BUILD.pytorch"),
    )

    http_archive(
        name = "torch_2.11_py310_cuda-aarch64",
        sha256 = "4af01fad0822353e766770ff2c7d6bdc2cbcc2ac7fcd6da93a9e3c6f3f932b21",
        urls = [
            "https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/cu130/torch-2.11.0%2Bcu130-cp310-cp310-manylinux_2_28_aarch64.whl",
        ],
        type = "zip",
        build_file = clean_dep("@rtp_llm//:BUILD.pytorch"),
    )

    # Legacy cuda12_arm platform (torch 2.9 + cu129; kept for --define=using_cuda12_arm=true
    # builds while cuda13_arm is the supported ARM lane).  Wheel mirrored from the
    # artlab pytorch mirror to rtp-opensource; the sha matches the cuda12_arm lock pin.
    http_archive(
        name = "torch_2.9_py310_cuda-aarch64",
        sha256 = "37780eb80e4319d6e004ea9597353da0b3947681866d7adff4757ece164a5cd9",
        urls = [
            "https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/cu129/torch-2.9.0%2Bcu129-cp310-cp310-manylinux_2_28_aarch64.whl",
        ],
        type = "zip",
        build_file = clean_dep("@rtp_llm//:BUILD.pytorch"),
    )

    http_archive(
        name = "torch_rocm",
        sha256 = "521d1febc9bfebe44fb321727ad550dcaf05900dd917b20bed52fb307f43bf3a",
        urls = [
            "https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/rocm/torch-2.9.1%2Bgit7e1940d-cp310-cp310-linux_x86_64.whl",
        ],
        type = "zip",
        build_file = clean_dep("@rtp_llm//:BUILD.pytorch"),
    )

    http_archive(
        name = "aiter",
        sha256 = "47840027132b1caf0e0985a8376d3e6d24f31c994983482378a5caf46ad6c50f",
        urls = [
            "https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/rocm/amd_aiter-0.1.23.dev134%2Bg8449f416b-cp310-cp310-linux_x86_64.whl",
        ],
        type = "zip",
        build_file = clean_dep("@rtp_llm//:BUILD.aiter"),
    )

    http_archive(
        name = "torch_2.3_py310_cpu_aarch64",
        sha256 = "bef6996c27d8f6e92ea4e13a772d89611da0e103b48790de78131e308cf73076",
        urls = [
            "https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.1.2-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl#sha256=bef6996c27d8f6e92ea4e13a772d89611da0e103b48790de78131e308cf73076",
        ],
        type = "zip",
        build_file = clean_dep("@rtp_llm//:BUILD.pytorch"),
    )

    http_archive(
        name = "arm_compute",
        sha256 = "6d7aebfa9be74d29ecd2dbeb17f69e00c667c36292401f210121bf26a30b38a5",
        urls = ["https://github.com/ARM-software/ComputeLibrary/archive/refs/tags/v24.04.tar.gz"],
        strip_prefix = "ComputeLibrary-24.04",
    )

    http_archive(
        # Hedron's Compile Commands Extractor for Bazel
        name = "hedron_compile_commands",
        urls = ["https://github.com/hedronvision/bazel-compile-commands-extractor/archive/4f28899228fb3ad0126897876f147ca15026151e.tar.gz"],
        strip_prefix = "bazel-compile-commands-extractor-4f28899228fb3ad0126897876f147ca15026151e",
        sha256 = "658122cfb1f25be76ea212b00f5eb047d8e2adc8bcf923b918461f2b1e37cdf2",
    )

    http_file(
        name = "hf3fs_rpm",
        urls = ["https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/package/3fs/hf3fs-1.3.0-1.alios7.x86_64.rpm"],
        sha256 = "dd375f794557a1135934b40b23a7435569644922c5c7116cb69dd36f699ad5a4",
    )

    maybe(http_file,
        name = "hf3fs_rpm_aarch64",
        urls = ["https://github.com/alibaba/tair-kvcache/releases/download/__binary-dependency-0.0.2/libhf3fs_api_shared-1.2.1-1.aarch64.rpm"],
        sha256 = "94c10e4aa3916600b6e2fcb531f137a53ecc38bf7e19662ce09b6bec16ee7462",
    )

    maybe(http_file,
        name = "remote_kv_cache_manager_client_rpm",
        urls = [
            "https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/package/kvcm/kv-cache-manager-client-2026_04_29_14_29.rpm",
        ],
        sha256 = "8a50e27c6c009bb2e9d55c7ff44ccef53268cc0b67559b95fd7e22221f1e9600",
    )

    maybe(http_file,
        name = "remote_kv_cache_manager_client_rpm_cuda130_x86",
        urls = [
            "https://rtp-maga.oss-cn-zhangjiakou.aliyuncs.com/kv_cache_manager/client/kv-cache-manager-client-2026_10_13_22_33-79404320-cuda130.x86_64.rpm",
        ],
        sha256 = "24e3d6b828dc560d6c71d8ab3baae8727d8d2de74d63a5d425cc8c9f78081bae",
    )

    maybe(http_file,
        name = "remote_kv_cache_manager_client_rpm_cuda130_arm",
        urls = [
            "https://rtp-maga.oss-cn-zhangjiakou.aliyuncs.com/kv_cache_manager/client/kv-cache-manager-client-2026_10_13_22_33-79404320-cuda130.aarch64.rpm",
        ],
        sha256 = "d4bfe547429c6f6d76f1278451a053e94bba570b7ecfc24c8eef152f749749a3",
    )

    maybe(http_file,
        name = "remote_kv_cache_manager_client_rpm_cuda12_x86",
        urls = [
            "https://rtp-maga.oss-cn-zhangjiakou.aliyuncs.com/kv_cache_manager/client/kv-cache-manager-client-2026_10_13_22_33-79404320-cuda12.x86_64.rpm",
        ],
        sha256 = "0eceae95bf35805c3a299567794f8c2cbba3fe13661a7f58acf4124fafaf7aee",
    )

    maybe(http_file,
        name = "remote_kv_cache_manager_client_rpm_cuda129_x86",
        urls = [
            "https://rtp-maga.oss-cn-zhangjiakou.aliyuncs.com/kv_cache_manager/client/kv-cache-manager-client-2026_10_13_22_33-79404320-cuda129.x86_64.rpm",
        ],
        sha256 = "fdde24106e6a5418429058d8176a52e1fde03a455a820ddfcffb4d379df02ada",
    )

    http_archive(
        name = "remote_kv_cache_manager_server",
        urls = [
            "https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/package/kvcm/kv_cache_manager_server_2026_04_29_14_32.tar.gz",
        ],
        sha256 = "6808080358f137c78205495b70b560261d59abff6eeddafc861e7511104c5b1a",
        build_file_content = """
exports_files(["bin/kv_cache_manager_bin"])
        """,
    )

    http_archive(
        name = "remote_kv_cache_manager_server_cuda130",
        urls = [
            "https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/cu130/kv_cache_manager_server_2026_08_19_20_01.tar.gz",
        ],
        sha256 = "facbcee3395e3fa129cf45c7034d82e576fefc5af7017fead26ed795bb6f7bf6",
        build_file_content = """
exports_files(["bin/kv_cache_manager_bin"])
        """,
    )
