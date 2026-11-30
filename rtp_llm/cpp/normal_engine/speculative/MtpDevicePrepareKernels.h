#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>
#include <torch/extension.h>

namespace rtp_llm {
namespace mtp_device_kernels {

/**
 * Per-instance thread-safe pool of pinned host + paired device staging slots
 * guarded by CUDA events so host writes never race ahead of pending H2D copies
 * without adding synchronous CPU stalls.
 */
class MtpPinnedScratchPool {
public:
    MtpPinnedScratchPool();
    ~MtpPinnedScratchPool();

    MtpPinnedScratchPool(const MtpPinnedScratchPool&)            = delete;
    MtpPinnedScratchPool& operator=(const MtpPinnedScratchPool&) = delete;

    /**
     * Copies `bytes` from `src_host` into a reusable pinned slab and queues an
     * async H2D copy onto the current CUDA stream for `device`.
     * Returns the device pointer valid on the current CUDA stream.
     * Note: when CUDA stream capture is active, allocates an untracked pair held
     * for the caller's stream capture lifetime via `capture_hold`.
     */
    const void* stageAndCopyAsync(const void*                 src_host,
                                  size_t                      bytes,
                                  const at::Device&           device,
                                  std::vector<torch::Tensor>* capture_hold = nullptr);

    /**
     * Pre-allocates `slot_count` pinned-host / device scratch buffers and CUDA events
     * so subsequent async staging calls avoid cold-start `cudaHostAlloc` stalls.
     */
    void prewarm(const at::Device& device, size_t min_bytes = 4096, size_t slot_count = 4);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct GatherTargetTokenRowDesc {
    const void* tokens_ptr;
    const void* len_ptr;
    int32_t     cols;
    int32_t     fallback_token;
    uint8_t     tokens_is_i64;
    uint8_t     len_is_i64;
    uint16_t    pad;
};

struct DecodeDraftRowDesc {
    const void* propose_ptr;
    const void* next_seq_len_ptr;
    int32_t     host_token;
    int32_t     host_seq_len;
    int32_t     host_input_len;
    uint8_t     propose_is_i64;
    uint8_t     seq_len_is_i64;
    uint8_t     pad[2];
};

struct CacheSnapshotOverlayDesc {
    const int32_t* src_blocks;
    const int32_t* src_kernel_blocks;
    int32_t        row_b;
    int32_t        src_w;
    int32_t        src_kw;
    int32_t        src_group_stride;
    int32_t        src_kernel_group_stride;
    int32_t        pad;
};

struct DispatchStateRowDesc {
    const int32_t* prev_seq_len_ptr;
    int32_t        host_prev_seq_len;
    int32_t        pad;
};

struct KvSnapshotPatchDesc {
    int32_t g;
    int32_t b;
    int32_t col;
    int32_t val;
    uint8_t is_kernel;
    uint8_t pad[3];
};

/**
 * Extracts `accept_tokens[b, clamp(accept_len[b] - 1, 0, cols - 1)]` into
 * contiguous CUDA int32 `out_tokens [B]`, writing `0` when `tokens_ptr == nullptr`.
 */
void invokeMtpGatherPreviousTargetTokens(const std::vector<GatherTargetTokenRowDesc>& rows,
                                         torch::Tensor&                             out_tokens,
                                         MtpPinnedScratchPool*                      scratch);

/**
 * Single-launch decode draft input builder: populates `combo_tokens`,
 * `sequence_lengths`, `prefix_lengths`, `lm_output_indexes`, optional
 * `input_lengths`, and optional `combo_position_ids [B * factor]` from per-row
 * device pointers and/or host fallbacks.
 */
void invokeMtpPrepareDecodeDraftInput(const std::vector<DecodeDraftRowDesc>& rows,
                                      int                                    factor,
                                      const std::vector<int32_t>*            pos_offsets,
                                      torch::Tensor&                         out_combo_tokens,
                                      torch::Tensor&                         out_sequence_lengths,
                                      torch::Tensor&                         out_prefix_lengths,
                                      torch::Tensor*                         out_input_lengths,
                                      torch::Tensor&                         out_lm_output_indexes,
                                      torch::Tensor*                         out_combo_position_ids,
                                      MtpPinnedScratchPool*                  scratch);

/**
 * Single-launch out-of-place advance for draft decode loop steps:
 * `out_seq_len = in_seq_len + 1`, and when `in_pos.defined()`,
 * `out_pos = in_pos + 1`.
 */
void invokeMtpAdvanceDraftInput(const torch::Tensor& in_seq_len,
                                const torch::Tensor& in_pos,
                                torch::Tensor&       out_seq_len,
                                torch::Tensor&       out_pos);

/**
 * Single-launch target-verify position expansion from an already-computed
 * step-0 `[B * factor]` device position tensor (`mode 1`):
 * `out[(b * width + w) * factor + d] = base_pos[b * factor + d] + w`.
 */
void invokeMtpExpandPositionIdsFromStep0(const torch::Tensor& base_pos,
                                         int                  batch_size,
                                         int                  width,
                                         int                  factor,
                                         torch::Tensor&       out_pos);

/**
 * Single-launch target-verify position expansion from `[B]` device prefix
 * lengths + optional per-row scalar `pos_offsets` (`nullptr` for text-only,
 * i.e. 0 H2D): `out[(b * width + w) * factor + d] = prefix[b] + offset[b] + w`.
 */
void invokeMtpExpandPositionIdsFromPrefix(const torch::Tensor&        prefix_lengths,
                                          const std::vector<int32_t>* pos_offsets,
                                          int                         width,
                                          int                         factor,
                                          torch::Tensor&              out_pos,
                                          MtpPinnedScratchPool*       scratch);

/**
 * Single-launch `lm_output_indexes[b] = b * stride + clamp(accept_len[b] - 1, 0, stride - 1)`
 * for fixed-width draft prefill after target verification.
 */
void invokeMtpBuildFixedWidthDraftOutputIndexes(const torch::Tensor& accept_len,
                                                int                  stride,
                                                torch::Tensor&       out_indexes);

/**
 * Single-launch overlay of per-stream GPU KV cache block snapshots (`[G, 1, src_w]`)
 * onto `[G, B, dst_w]` (physical and optional kernel tables), zero-padding
 * `[src_w, dst_w)` on overlaid rows. Avoids `torch::cat`, pageable H2D row indices,
 * and `index_copy_`.
 */
void invokeMtpOverlayCacheSnapshots(const std::vector<CacheSnapshotOverlayDesc>& rows,
                                    torch::Tensor&                             dst_blocks,
                                    torch::Tensor*                             dst_kernel_blocks,
                                    MtpPinnedScratchPool*                      scratch);

/**
 * Single-launch dispatch state update + hidden gather:
 * computes `out_next_seq_len[b] = prev_seq_len[b] + accept_len[b]` AND copies
 * `draft_all_hidden[b * stride + clamp(accept_len[b] - 1, 0, stride - 1), :]`
 * into `out_last_hidden[b, :]` using vectorized 16-byte loads/stores when aligned.
 */
void invokeMtpDispatchStateAndGatherHidden(const std::vector<DispatchStateRowDesc>& rows,
                                           const torch::Tensor&                     accept_len,
                                           const torch::Tensor&                     draft_all_hidden,
                                           int                                      stride,
                                           torch::Tensor&                           out_next_seq_len,
                                           torch::Tensor&                           out_last_hidden,
                                           torch::Tensor*                           out_prev_seq_len,
                                           MtpPinnedScratchPool*                    scratch);

/**
 * Single-launch copy/widen + sparse boundary patch of physical and kernel
 * KV cache snapshots prior to `invokeMtpAdvanceLinearCacheBlockTable`.
 * Eliminates `.clone()` D2Ds on normal steps and applies Task-1 boundary
 * pre-reserve updates atomically on block-crossing steps.
 */
void invokeMtpCopyPatchKvCacheSnapshots(const torch::Tensor&                    src_phys,
                                        torch::Tensor&                          dst_phys,
                                        const torch::Tensor&                    src_kern,
                                        torch::Tensor*                          dst_kern,
                                        const std::vector<KvSnapshotPatchDesc>& patches,
                                        MtpPinnedScratchPool*                   scratch);

/**
 * Single-launch pure-greedy speculative acceptance:
 *   draft_token_ids:   CUDA int32 contiguous [B, gamma]
 *   target_token_ids:  CUDA int32 contiguous [B * (gamma + 1), token_stride]
 *                      (reads last column token_stride - 1)
 *   force_accept:      optional CUDA bool contiguous [B] (nullptr when unused)
 *   all_force:         when true, forces full acceptance [draft, bonus] for all rows
 *   out_accept_tokens: preallocated CUDA int32 contiguous [B, gamma + 1]
 *   out_accept_len:    preallocated CUDA int32 contiguous [B]
 * Clamps all accepted tokens to >= 0 and writes 0 for rejected/trailing slots.
 */
void invokeMtpGreedyAccept(const torch::Tensor& draft_token_ids,
                           const torch::Tensor& target_token_ids,
                           const torch::Tensor* force_accept,
                           bool                 all_force,
                           torch::Tensor&       out_accept_tokens,
                           torch::Tensor&       out_accept_len);

/**
 * Fused F6-A post-target greedy verification + draft-prefill metadata prep.
 * Accepts `draft_token_ids` of shape `[B, gamma]` OR `[B, gamma + 1]` (reading
 * columns `[1 .. gamma]` directly without `.slice(1, 1).contiguous()`), writes
 * `out_accept_tokens`, `out_accept_len`, optional `out_lm_output_indexes`
 * (`FIXED_WIDTH`), and optional zero-padded `out_draft_prefill_input_ids`.
 */
void invokeMtpGreedyAcceptAndPrepareDraftPrefill(const torch::Tensor& draft_token_ids,
                                                  const torch::Tensor& target_token_ids,
                                                  const torch::Tensor* force_accept,
                                                  bool                 all_force,
                                                  torch::Tensor&       out_accept_tokens,
                                                  torch::Tensor&       out_accept_len,
                                                  int32_t*             out_lm_output_indexes,
                                                  int32_t              cap_lm_output_indexes,
                                                  int32_t*             out_draft_prefill_input_ids,
                                                  int32_t              cap_draft_input_ids,
                                                  cudaStream_t         stream);

/** Copies `live_bytes` from `src` to `dst` and zero-pads `[live_bytes, cap_bytes)` cleanly on `stream`. */
void invokeMtpCopyZeroPaddedBytes(const void*       src,
                                  void*             dst,
                                  int64_t           live_bytes,
                                  int64_t           cap_bytes,
                                  const at::Device& device,
                                  cudaStream_t      stream);

static constexpr int32_t kMaxDirectDecodeStep0SeqTargets  = 32;
static constexpr int32_t kMaxDirectDecodeStep0BlockTables = 8;

struct DirectDecodeStep0BlockTableDesc {
    const int32_t* src_ptr        = nullptr;
    int32_t*       dst_ptr        = nullptr;
    int32_t        src_cols       = 0;
    int32_t        src_row_stride = 0;
    int32_t        dst_rows       = 0;
    int32_t        dst_cols       = 0;
};

struct DirectDecodeStep0SeqTargetDesc {
    int32_t* ptr         = nullptr;
    int32_t  cg_n        = 0;
    int32_t  is_rope_buf = 0;
};

struct DirectStep0KvOffsetTargetDesc {
    int32_t* dst_ptr         = nullptr;
    int32_t  block_table_idx = 0;
    int32_t  dst_rows        = 0;
    int32_t  dst_cols        = 0;
};

struct DirectDecodeStep0GraphInputsParams {
    int32_t batch_size = 0;

    const int32_t* src_tokens    = nullptr;
    int32_t*       dst_input_ids = nullptr;
    int32_t        cap_input_ids = 0;

    const int32_t* src_seq_lens   = nullptr;
    int32_t*       dst_seq_plus_1 = nullptr;
    int32_t        cap_seq_plus_1 = 0;

    const int32_t* src_pos_ids  = nullptr;
    int32_t*       dst_pos_ids  = nullptr;
    int32_t        live_pos_ids = 0;
    int32_t        cap_pos_ids  = 0;

    const void* src_hiddens        = nullptr;
    void*       dst_hiddens        = nullptr;
    int64_t     live_hiddens_bytes = 0;
    int64_t     cap_hiddens_bytes  = 0;

    int32_t                        num_seq_targets = 0;
    DirectDecodeStep0SeqTargetDesc seq_targets[kMaxDirectDecodeStep0SeqTargets]{};

    int32_t                         num_block_tables = 0;
    DirectDecodeStep0BlockTableDesc block_tables[kMaxDirectDecodeStep0BlockTables]{};

    int32_t                       num_kv_offset_targets = 0;
    DirectStep0KvOffsetTargetDesc kv_offset_targets[kMaxDirectDecodeStep0SeqTargets]{};
};

struct DirectMultiTokenGraphInputsParams {
    int32_t batch_size           = 0;
    int32_t tokens_per_bs        = 0;
    int32_t cap_bs               = 0;
    int32_t is_draft_extend      = 0;
    // F6-A: when non-zero, skip dst_input_ids / dst_hiddens / dst_lm_output_indexes
    // (which will be populated downstream inside the merged CUDA graph).
    int32_t defer_dynamic_inputs = 0;

    const int32_t* src_tokens    = nullptr;
    int32_t*       dst_input_ids = nullptr;
    int32_t        cap_input_ids = 0;

    const int32_t* src_pos_ids  = nullptr;
    int32_t*       dst_pos_ids  = nullptr;
    int32_t        live_pos_ids = 0;
    int32_t        cap_pos_ids  = 0;

    const void* src_hiddens        = nullptr;
    void*       dst_hiddens        = nullptr;
    int64_t     live_hiddens_bytes = 0;
    int64_t     cap_hiddens_bytes  = 0;

    const int32_t* src_prefix_lengths = nullptr;
    const int32_t* src_seq_plus_1     = nullptr;
    int32_t*       dst_prefix_lengths = nullptr;
    int32_t*       dst_input_lengths  = nullptr;
    int32_t*       dst_cu_seqlens     = nullptr;
    int32_t*       dst_cu_kv_seqlens  = nullptr;
    int32_t*       dst_seq_plus_1     = nullptr;

    const int32_t* src_lm_output_indexes = nullptr;
    int32_t*       dst_lm_output_indexes = nullptr;
    int32_t        cap_lm_output_indexes = 0;

    int32_t                        num_seq_targets = 0;
    DirectDecodeStep0SeqTargetDesc seq_targets[kMaxDirectDecodeStep0SeqTargets]{};

    int32_t                         num_block_tables = 0;
    DirectDecodeStep0BlockTableDesc block_tables[kMaxDirectDecodeStep0BlockTables]{};

    int32_t                       num_kv_offset_targets = 0;
    DirectStep0KvOffsetTargetDesc kv_offset_targets[kMaxDirectDecodeStep0SeqTargets]{};
};

/**
 * Single-launch zero-GIL decode step-0 graph input & attention metadata preparation:
 * writes live and zero-padded tails for `input_ids`, optional `combo_position_ids`,
 * optional `input_hiddens`, `sequence_lengths_plus_1_device`, registered FMHA/RoPE
 * CUDA graph `seq_lens` targets (`seq+1`/pad `1` and `max(seq, 0)`/pad `0`),
 * 1 or more zero-padded 2D `kv_cache_kernel_block_id_device` tables, and optional
 * BF16 KV cache offset tables `[rows, 2, cols]` in one kernel.
 */
void invokeMtpPrepareDecodeStep0GraphInputs(const DirectDecodeStep0GraphInputsParams& params,
                                            const at::Device&                        device);

/**
 * Single-launch zero-GIL multi-token (target_verify / draft_prefill) graph input &
 * attention metadata preparation: writes live and tail-invariant slices for
 * `input_ids`, optional `combo_position_ids`, optional `input_hiddens`,
 * `prefix_lengths`, `input_lengths`, `cu_seqlens`, `cu_kv_seqlens`, optional
 * `sequence_lengths_plus_1`, optional `lm_output_indexes`, registered FMHA `_cg.seq_lens`,
 * zero-padded 2D block tables, and optional BF16 KV cache offset tables `[rows, 2, cols]`.
 */
void invokeMtpPrepareMultiTokenGraphInputs(const DirectMultiTokenGraphInputsParams& params,
                                           const at::Device&                        device);

/**
 * Fused D0->D1 dispatch preparation (`O11-O2`):
 * Packs host descriptor vectors (`rows` when B>1 and `patches`) into <=1 pinned H2D
 * copy and launches a single CUDA kernel that:
 *   1. Updates `out_next_seq_len[b] = prev_seq_len[b] + accept_len[b]` (+ optional `out_prev_seq_len`);
 *   2. Gathers `out_last_hidden[b]` from `draft_all_hidden` using `accept_len[b]`;
 *   3. Copies/zero-pads `src_phys`/`src_kern` -> `dst_phys`/`dst_kern`, applies `patches`,
 *      and performs in-place linear cache block table swaps for groups in `linear_group_mask`.
 */
void invokeMtpDispatchDecodePrepare(const std::vector<DispatchStateRowDesc>& rows,
                                    const torch::Tensor&                     accept_len,
                                    const torch::Tensor&                     draft_all_hidden,
                                    int                                      stride,
                                    torch::Tensor&                           out_next_seq_len,
                                    torch::Tensor&                           out_last_hidden,
                                    torch::Tensor*                           out_prev_seq_len,
                                    const torch::Tensor&                     src_phys,
                                    torch::Tensor&                           dst_phys,
                                    const torch::Tensor&                     src_kern,
                                    torch::Tensor*                           dst_kern,
                                    const std::vector<KvSnapshotPatchDesc>&  patches,
                                    uint64_t                                 linear_group_mask,
                                    int64_t                                  seq_size_per_block,
                                    MtpPinnedScratchPool*                    scratch);

}  // namespace mtp_device_kernels
}  // namespace rtp_llm
