"""Worker test file classification catalog (single-source registry for CPU and device lanes)."""

from typing import NamedTuple

LANES = ("cpu", "device")


class CatalogEntry(NamedTuple):
    path: str
    lane: str
    remote_target: str
    note: str


def _cpu(path):
    return CatalogEntry(path, "cpu", "", "")


def _device(path, note):
    return CatalogEntry(path, "device", "worker_device_remote_test", note)


CATALOG = (
    # ---- CPU / CPU-JAX tests (worker_cpu_test) ----
    _cpu("test_all_models_pd_cpep_dpep_handoff.py"),
    _cpu("test_aot_dispatch.py"),
    _cpu("test_async_chain.py"),
    _cpu("test_catalog.py"),
    _cpu("test_common_shard_stream.py"),
    _cpu("test_compile_cache.py"),
    _cpu("test_dspark_draft.py"),
    _cpu("test_dsv41_zero_recompile.py"),
    _cpu("test_exec_disk_cache.py"),
    _cpu("test_fp8_kv_pool.py"),
    _cpu("test_glm53_pd_and_weights.py"),
    _cpu("test_gmm_counting_sort.py"),
    _cpu("test_layer_compile_and_sampling.py"),
    _cpu("test_models_common.py"),
    _cpu("test_moe_dispatch.py"),
    _cpu("test_multi_node_pipeline.py"),
    _cpu("test_multihost_spmd_placement.py"),
    _cpu("test_mxfp_moe.py"),
    _cpu("test_nvfp4_moe.py"),
    _cpu("test_pd_kv_wire_formats.py"),
    _cpu("test_qwen35_slo.py"),
    _cpu("test_qwen35_state_and_mixed.py"),
    _cpu("test_qwen35_zero_recompile.py"),
    _cpu("test_qwen38_c3_decode_rs.py"),
    _cpu("test_qwen38_critical.py"),
    _cpu("test_qwen38_pool_sharding.py"),
    _cpu("test_qwen38_prefix_ckpt_tap.py"),
    _cpu("test_qwen38_qsa_paged_attn.py"),
    _cpu("test_qwen38_slot_lifecycle.py"),
    _cpu("test_qwen38_tp_dense_sharding.py"),
    _cpu("test_qwen38_zero_recompile_e2e.py"),
    _cpu("test_secondary_zero_recompile.py"),
    _cpu("test_spmd_coordinator_runner.py"),
    _cpu("test_trackb_worker_sampling.py"),
    _cpu("test_worker_server_seams.py"),
    # ---- TPU device pytest suites (worker_device_remote_test) ----
    _device("test_aot_dispatch_device_node.py", "requires jax/TPU (require_tpu); worker_device_remote_test (SPMD AotDispatcher)"),
    _device("test_dpep_decode_trio_device_node.py", "requires jax/TPU (require_tpu); worker_device_remote_test (DP+EP decode + async + MTP/DSpARK)"),
    _device("test_gmm_on_node.py", "requires TPU hardware (require_tpu); worker_device_remote_test (GMM control-plane + EP parity)"),
    _device("test_kimi_mega_fused_node.py", "requires jax/TPU (require_tpu); worker_device_remote_test (KDA Pallas mega-fused parity)"),
    _device("test_nvfp4_pallas_device_node.py", "requires TPU7x hardware (require_tpu); worker_device_remote_test (NVFP4 Pallas g16 + BF16 PLE)"),
    _device("test_qwen38_vit_mrope_device_node.py", "requires TPU7x hardware (require_tpu); worker_device_remote_test (3D mRoPE YaRN + Qwen4ViT)"),
)

CPU_FILES = tuple(entry.path for entry in CATALOG if entry.lane == "cpu")
DEVICE_FILES = tuple(entry.path for entry in CATALOG if entry.lane == "device")
EXCLUDED = {entry.path: entry.note for entry in CATALOG if entry.lane != "cpu"}
