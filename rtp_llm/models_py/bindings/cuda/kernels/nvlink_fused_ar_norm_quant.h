#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include <ATen/Tensor.h>

namespace rtp_llm {

inline constexpr int kNvlinkMaxTp         = 8;
inline constexpr int kNvlinkNumChannels   = 2;
inline constexpr int kNvlinkSlots         = 4;
inline constexpr int kNvlinkMaxDecodeRows = 128;
inline constexpr int kNvlinkMaxHidden     = 8192;
inline constexpr int kNvlinkMaxGroups     = kNvlinkMaxHidden / 128;  // 64
inline constexpr int kNvlinkMaxArgmaxBs   = 2048;

struct alignas(64) NvlinkIpcHandlePacket {
    cudaIpcMemHandle_t ipc_handle{};
    uint64_t           raw_ptr{0};
    uint64_t           instance_id{0};
    uint64_t           boot_hash{0};
    int64_t            pid{0};
    int32_t            device_id{-1};
    int32_t            tp_rank{-1};
    int32_t            tp_size{0};
    int32_t            reserved{0};
};

// Creates local CUDA IPC workspace for this TP rank and returns a 1D uint8 CPU tensor
// containing serialized NvlinkIpcHandlePacket.
at::Tensor nvlink_ar_create_handle(int64_t tp_rank, int64_t tp_size, int64_t device_id);

// Opens peer IPC handles from all ranks [tp_size, sizeof(NvlinkIpcHandlePacket)] uint8 CPU tensor.
// Returns true iff NVLink/PCIe P2P access is verified and all peer pointers are mapped.
bool nvlink_ar_connect_peers(const at::Tensor& all_handles_u8, int64_t tp_rank, int64_t tp_size, int64_t device_id);

// Releases peer IPC mappings and local device workspace. Must only run outside CUDA graph capture.
void nvlink_ar_destroy();

// Returns true iff IPC P2P workspace is initialized and ready for use.
bool nvlink_ar_is_ready();

// Returns the C function pointer (ExecOps::NvlinkArgmaxGatherFn) for C++ distributed argmax
// [2, B] int32 AllGather over NVLink Channel 1.
uintptr_t nvlink_ipc_argmax_gather_fn_ptr();

// Fused 1-shot NVLink AllReduce + ResidualAdd + RMSNorm + Dynamic 1x128 Blockwise FP8 Quant.
// Supported shapes: M in [1, kNvlinkMaxDecodeRows], H % 128 == 0, H <= kNvlinkMaxHidden,
// hidden_states BF16 CUDA tensor, tp_size in {2, 4, 8}.
// Returns (output_fp8 [M, H], output_scales [M, ngroups/scale_cols] col-major,
//          output_bf16_opt [M, H], updated_residual [M, H]).
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> nvlink_fused_ar_res_norm_quant_cuda(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    double                           eps         = 1e-6,
    bool                             return_bf16 = false,
    bool                             scale_ue8m0 = false,
    bool                             plus_one    = false);

// Gathers local [2, B] int32 packed (val_bits, global_idx) into [tp_size * 2, B] int32 via Channel 1.
at::Tensor nvlink_argmax_allgather_cuda(const at::Tensor&                  packed_local,
                                        const std::optional<at::Tensor>& packed_gathered = std::nullopt);

// C-ABI entry invoked directly by ExecOps::tryNvlinkArgmaxAllGather.
bool nvlink_ipc_argmax_gather_impl(const int32_t* local_packed,
                                   int32_t*       gathered_packed,
                                   int64_t        batch_size,
                                   int64_t        tp_size,
                                   cudaStream_t   stream);

}  // namespace rtp_llm
