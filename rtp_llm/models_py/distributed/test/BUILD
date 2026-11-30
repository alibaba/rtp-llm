py_test(
    name = "deepep_group_test",
    srcs = ["deepep_group_test.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
        "//rtp_llm/models_py/distributed:deepep_wrapper",
    ],
    timeout = "short",
)

py_test (
    name = "deepep_test",
    srcs = ["deepep_test.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    env = {"GPU_COUNT": "2"},
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "2",
    },
)

py_test (
    name = "moriep_test",
    srcs = ["moriep_test.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    timeout = "eternal",
    tags = ["rocm"],
    exec_properties = {
        "gpu": "MI308X-ROCM7",
        "gpu_count": "8",
    },
)

# Needs 4 *visible* devices, not 4 devices that can talk directly: every
# collective here goes through NCCL, and the symm_mem fast path in
# collective_torch.all_reduce/all_gather is never eligible because this test
# only ever builds float32 tensors while symm_mem.py:147-149 requires bfloat16.
# Verified on L20_CU13 (sm89): 4 tests run, 0 skipped, OK -- NCCL falls back
# to its shared-memory transport when peer access is unavailable (originally
# proven on sm86 hardware without peer access). The L20 executor presents 8
# GPUs per node, so gpu_count 4 is satisfiable. Verification records live
# with the internal CI evidence, not here.
py_test(
    name = "collective_torch_test",
    srcs = ["collective_torch_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    timeout = 'moderate',
    env = {"GPU_COUNT": "4"},
    tags = [
        "L20_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "L20_CU13",
        "gpu_count": "4",
    },
)

# Pure stdlib unit test; no testlib dep so it builds without torch/triton repos.
py_test(
    name = "rank_layout_test",
    srcs = ["rank_layout_test.py"],
    deps = [
        "//rtp_llm/models_py/distributed:rank_layout",
    ],
    timeout = "short",
)

# PP-aware process group topology: CPU-only gloo, no GPU.
py_test(
    name = "pp_group_topology_test",
    srcs = ["pp_group_topology_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    timeout = 'moderate',
)

py_test(
    name = "collective_torch_hipgraph_unit_test",
    srcs = ["collective_torch_hipgraph_unit_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    timeout = "short",
)

py_test(
    name = "collective_torch_comm_ops_unit_test",
    srcs = ["collective_torch_comm_ops_unit_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    timeout = "short",
)

# Kept on H20: this one needs 4 devices that can address each other, not just 4
# visible devices. allocate_shared_buffer/open_ipc_handle go through
# cudaIpcGetMemHandle + cudaIpcOpenMemHandle(cudaIpcMemLazyEnablePeerAccess)
# (kernels/user_buffer/user_buffers.cu:114, :121-122), and the transfer itself
# dereferences the peer mapping from the device: userbuffers_send memcpys into
# comm->peer_ptr (:38-39) and kuserbuffers_inc atomicAdd_system's a peer flag
# (:7-9, :40) that kuserbuffers_pushrecv spins on (:11-25). Note user_buffers.py
# :118-140 only *warns* when can_device_access_peer is false, so there is no
# guard to fall back on. Measured on sm86 without peer access (8x RTX 3090):
# "CUDA error: peer access is not supported between these two devices",
# 2/2 errors -- it fails loudly rather than skipping, but it does fail. A10 has
# no NVLink and the peer-access/native-peer-atomic status of the A10 CI pool
# could not be established, so moving this is not yet safe.
py_test(
    name = "symm_mem_unit_test",
    srcs = ["symm_mem_unit_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    timeout = "short",
)

py_test(
    name = "all_reduce_unit_test",
    srcs = ["all_reduce_unit_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    timeout = "short",
)

py_test(
    name = "flashinfer_all_reduce_unit_test",
    srcs = ["flashinfer_all_reduce_unit_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    timeout = "short",
)

py_test(
    name = "flashinfer_all_reduce_integration_test",
    srcs = ["flashinfer_all_reduce_integration_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    env = {"GPU_COUNT": "2"},
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "2",
    },
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    # Cold flashinfer trtllm_comm JIT compilation pushes this test to ~220s;
    # keep headroom above the 480s per-rank join budget for genuine hangs.
    timeout = "long",
)

py_test(
    name = "flashinfer_all_reduce_sm103_tp2_test",
    srcs = ["flashinfer_all_reduce_integration_test.py"],
    main = "flashinfer_all_reduce_integration_test.py",
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    env = {"GPU_COUNT": "2"},
    exec_properties = {
        "gpu": "SM103_CU13",
        "gpu_count": "2",
    },
    tags = [
        "SM103_CU13",
        "open_skip",
    ],
    timeout = "long",
)

py_test(
    name = "flashinfer_all_reduce_sm103_tp4_test",
    srcs = ["flashinfer_all_reduce_integration_test.py"],
    main = "flashinfer_all_reduce_integration_test.py",
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    env = {"GPU_COUNT": "4"},
    exec_properties = {
        "gpu": "SM103_CU13",
        "gpu_count": "4",
    },
    tags = [
        "SM103_CU13",
        "open_skip",
    ],
    timeout = "long",
)

py_test(
   name = "user_buffers_test",
   srcs = ["user_buffers_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
        "//rtp_llm/models_py/distributed:user_buffers",
    ],
   env = {"GPU_COUNT": "4"},
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "4",
    },
)

# Needs 4 visible devices, no interconnect: the roundtrip is plain NCCL
# all_gather + reduce_scatter on float32 tensors (cp_moe_allgather_rs_test.py:82-92),
# and float32 disqualifies the symm_mem fast path (symm_mem.py:147-149,
# :183-199 require bfloat16). Passed on sm86 with peer access unavailable
# (8x RTX 3090): 2 tests, OK. A10 CI workers expose 4 GPUs -- see the note on
# collective_torch_test above.
py_test(
    name = "cp_moe_allgather_rs_test",
    srcs = ["cp_moe_allgather_rs_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    timeout = 'moderate',
    env = {"GPU_COUNT": "4"},
    tags = [
        "L20_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "L20_CU13",
        "gpu_count": "4",
    },
)

py_test(
    name = "canonical_p2p_integration_test",
    srcs = ["canonical_p2p_integration_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    env = {"GPU_COUNT": "8"},
    tags = ["manual", "open_skip", "RTX_5000_PRO_CU13"],
    exec_properties = {"gpu": "RTX_5000_PRO_CU13", "gpu_count": "8"},
)

py_test(
    name = "flashinfer_ipc_all_reduce_integration_test",
    srcs = ["flashinfer_ipc_all_reduce_integration_test.py"],
    deps = ["//rtp_llm:testlib"],
    tags = ["RTX_5000_PRO_CU13"],
    exec_properties = {"gpu": "RTX_5000_PRO_CU13", "gpu_count": "2"},
    env = {"GPU_COUNT": "2", "TEST_USING_DEVICE": "CUDA"},
)

py_test(
    name = "collective_initialization_test",
    srcs = ["collective_initialization_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    timeout = "short",
)

py_test(
    name = "pynccl_cp_unit_test",
    srcs = ["pynccl_cp_unit_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py/distributed:collective_torch"],
)

py_test(
    name = "pynccl_cp_integration_test",
    srcs = ["pynccl_cp_integration_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py/distributed:collective_torch"],
    env = {"GPU_COUNT": "2"},
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "2",
    },
    tags = ["H20_CU13", "open_skip"],
    timeout = "moderate",
)

py_test(
    name = "nvlink_fused_ar_unit_test",
    srcs = ["nvlink_fused_ar_test.py"],
    main = "nvlink_fused_ar_test.py",
    args = ["NvlinkFusedArUnitTest"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    timeout = "short",
)

py_test(
    name = "nvlink_fused_ar_single_gpu_test",
    srcs = ["nvlink_fused_ar_test.py"],
    main = "nvlink_fused_ar_test.py",
    args = ["NvlinkFusedArIntegrationTest.test_sp_triton_helpers_single_gpu"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    env = {"GPU_COUNT": "1"},
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "1",
    },
    tags = ["H20_CU13"],
    timeout = "moderate",
)

py_test(
    name = "nvlink_fused_ar_tp2_test",
    srcs = ["nvlink_fused_ar_test.py"],
    main = "nvlink_fused_ar_test.py",
    args = ["NvlinkFusedArIntegrationTest.test_tp2_nvlink_fused_ar_and_argmax"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    env = {"GPU_COUNT": "2"},
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "2",
    },
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    timeout = "moderate",
)

py_test(
    name = "nvlink_fused_ar_tp4_test",
    srcs = ["nvlink_fused_ar_test.py"],
    main = "nvlink_fused_ar_test.py",
    args = ["NvlinkFusedArIntegrationTest.test_tp4_nvlink_fused_ar_and_argmax"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    env = {"GPU_COUNT": "4"},
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "4",
    },
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    timeout = "moderate",
)

py_test(
    name = "lamport_fused_ar_quant_single_gpu_test",
    srcs = ["test_lamport_fused_ar_quant.py"],
    main = "test_lamport_fused_ar_quant.py",
    args = ["LamportFusedArQuantTest.test_single_gpu_logic_and_routing"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    env = {"GPU_COUNT": "1"},
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "1",
    },
    tags = ["H20_CU13"],
    timeout = "moderate",
)

py_test(
    name = "lamport_fused_ar_quant_tp4_test",
    srcs = ["test_lamport_fused_ar_quant.py"],
    main = "test_lamport_fused_ar_quant.py",
    args = ["LamportFusedArQuantTest.test_tp4_lamport_fused_ar_quant"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/distributed:collective_torch",
    ],
    env = {"GPU_COUNT": "4"},
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "4",
    },
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    timeout = "moderate",
)
