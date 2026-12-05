#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <cuda_runtime_api.h>

#include "rtp_llm/models_py/bindings/core/QsaHostPageRecord.h"

namespace rtp_llm::qsa {

constexpr int32_t kHostGatherCounterCount = 4;
constexpr int32_t kCounterResidentHits    = 0;
constexpr int32_t kCounterHotCacheHits    = 1;
constexpr int32_t kCounterHostMisses      = 2;
constexpr int32_t kCounterHostMissBytes   = 3;

// The publisher keeps all mapped host records and destination pages leased
// through the completion of the attention that consumes the gathered atoms.
struct HostGatherRow {
    uint64_t generation;
    int32_t  visible_tokens;
    int32_t  count;
};

struct HostGatherAtom {
    uint64_t page_generation;
    int32_t  token;
    int32_t  device_page;
    int32_t  device_token;
};

struct HostGatherPlane {
    uint8_t* device_base;
    size_t   host_offset;
    size_t   device_page_stride;
    int32_t  bytes_per_head_token;
    size_t   device_capacity_bytes;
};

enum class HostGatherStatus : uint8_t {
    EMPTY,
    READY,
    STALE,
    INVALID
};

struct HostGatherPlan {
    const HostGatherRow*  rows;
    const uint64_t*       expected_generations;
    const HostGatherPage* pages;
    const HostGatherAtom* atoms;
    HostGatherStatus*     status;
    int32_t               batch;
    int32_t               page_columns;
    int32_t               atoms_per_row;
    int32_t               page_tokens;
    int32_t               atom_tokens;
    int32_t               device_pages;
    int32_t               kv_planes;  // K and V planes times local KV heads.
    int32_t               scratch_base = 0;  // Virtual ID of scratch page zero.
};

// Persistent per-request-slot, per-layer GPU hot-atom directory & exact LRU ring.
// Each slot owns `hot_atoms` entries (<= 32767). A slot caches one immutable host
// atom keyed by (mapped_record_addr, page_generation, atom_in_page).
struct HostHotCacheState {
    uint64_t* slot_addr         = nullptr;  // [max_slots, hot_atoms], 0 = empty
    uint64_t* slot_generation   = nullptr;  // [max_slots, hot_atoms], HostGatherPage::generation
    int32_t*  slot_atom_in_page = nullptr;  // [max_slots, hot_atoms], 0..atoms_per_page-1 or -1
    int32_t*  slot_logical_atom = nullptr;  // [max_slots, hot_atoms], logical atom hint or -1
    int16_t*  lru_slots         = nullptr;  // [max_slots, hot_atoms], oldest first -> MRU last
    uint64_t* counters          = nullptr;  // [4]: resident_hits, hot_cache_hits, host_misses, host_miss_bytes
    int32_t   hot_atoms         = 0;
    int32_t   max_slots         = 0;        // <= 0 defaults to plan.batch (1:1 row == slot)
};

// The reader supplies packed query selections and leased hot/scratch pages.
// Both the input descriptors and output workspace have the CUDA Graph bucket
// shape. input_rows[k].count is the number of live queries for request k.
struct HostGatherResolve {
    const HostGatherRow* input_rows;
    const int32_t*       selected;
    const int32_t*       visible_lengths;
    const int32_t*       device_table;
    const int32_t*       hot_pages;
    HostGatherRow*       resolved_rows;
    HostGatherAtom*      resolved_atoms;
    int32_t*             directory;
    int32_t*             locators;
    int32_t              queries_per_row;
    int32_t              selected_width;
    int32_t              selected_stride;
    int32_t              hot_pages_per_row;
    bool                 selected_has_count;
    HostHotCacheState    hot_cache         = {};
    int32_t*             unique_host_atoms = nullptr;  // [batch, hot_atoms]
    int16_t*             lru_scratch       = nullptr;  // [batch, hot_atoms]
    uint8_t*             slot_flags        = nullptr;  // [batch, hot_atoms]
    int32_t*             hash_keys         = nullptr;  // optional global fallback when hash_capacity > SMEM cap
    int32_t*             hash_vals         = nullptr;
    int32_t              hash_capacity     = 0;        // power of 2
    const int32_t*       cache_slots       = nullptr;  // optional [batch] stable slot in [0, hot_cache.max_slots)
};

inline bool validHostGatherPlane(const HostGatherPlane& plane, const HostGatherPlan& plan, size_t alignment) {
    const auto address = reinterpret_cast<uintptr_t>(plane.device_base);
    if (address == 0 || alignment == 0 || address % alignment != 0 || plane.bytes_per_head_token <= 0
        || plane.host_offset % alignment != 0 || plane.device_page_stride == 0
        || plane.device_page_stride % alignment != 0 || plane.device_capacity_bytes == 0
        || plan.page_tokens <= 0 || plan.kv_planes <= 0 || plan.device_pages <= 0
        || plane.device_capacity_bytes - 1 > std::numeric_limits<uintptr_t>::max() - address) {
        return false;
    }
    const size_t row_bytes = plane.bytes_per_head_token;
    if (row_bytes % alignment != 0
        || static_cast<size_t>(plan.page_tokens) > plane.device_page_stride / row_bytes / plan.kv_planes) {
        return false;
    }
    const size_t payload_bytes = static_cast<size_t>(plan.page_tokens) * plan.kv_planes * row_bytes;
    if (plan.scratch_base < 0 || plan.scratch_base >= plan.device_pages) {
        return false;
    }
    return plane.device_capacity_bytes >= payload_bytes
           && static_cast<size_t>(plan.device_pages - plan.scratch_base - 1)
                  <= (plane.device_capacity_bytes - payload_bytes) / plane.device_page_stride;
}

#if defined(__CUDACC__)
#define RTP_QSA_HD __host__ __device__
#else
#define RTP_QSA_HD
#endif

RTP_QSA_HD inline HostGatherStatus validateHostGatherRow(const HostGatherPlan& plan,
                                                         int32_t row,
                                                         bool live_resolved_row = false) {
    const auto& descriptor = plan.rows[row];
    if (descriptor.generation != plan.expected_generations[row]) {
        return HostGatherStatus::STALE;
    }
    if (descriptor.count == 0 && !live_resolved_row) {
        return HostGatherStatus::EMPTY;
    }
    if (descriptor.generation == 0 || descriptor.count < 0 || descriptor.count > plan.atoms_per_row) {
        return HostGatherStatus::INVALID;
    }
    return HostGatherStatus::READY;
}

RTP_QSA_HD inline HostGatherStatus validateHostGatherSourcePage(const HostGatherPlan& plan,
                                                                int32_t row,
                                                                int32_t logical_page,
                                                                const HostGatherPlane& kv,
                                                                const HostGatherPlane& scale) {
    if (logical_page < 0 || logical_page >= plan.page_columns) {
        return HostGatherStatus::INVALID;
    }
    const auto& source = plan.pages[static_cast<size_t>(row) * plan.page_columns + logical_page];
    if (source.directory_generation != plan.expected_generations[row] || source.generation == 0) {
        return HostGatherStatus::STALE;
    }
    const auto address = reinterpret_cast<uintptr_t>(source.mapped_record);
    if (address == 0 || address % 16 != 0) {
        return HostGatherStatus::INVALID;
    }
    const auto planeRows = static_cast<size_t>(plan.page_tokens) * plan.kv_planes;
    if (kv.host_offset > source.payload_bytes
        || planeRows > (source.payload_bytes - kv.host_offset) / kv.bytes_per_head_token
        || (scale.device_base && (scale.host_offset > source.payload_bytes
                                  || planeRows > (source.payload_bytes - scale.host_offset) / scale.bytes_per_head_token))) {
        return HostGatherStatus::INVALID;
    }
    return HostGatherStatus::READY;
}

RTP_QSA_HD inline HostGatherStatus validateHostGatherAtom(const HostGatherPlan& plan,
                                                          int32_t row,
                                                          const HostGatherAtom& atom,
                                                          const HostGatherPlane& kv,
                                                          const HostGatherPlane& scale) {
    const int32_t page = atom.token / plan.page_tokens;
    if (atom.token < 0 || atom.token % plan.atom_tokens != 0 || page >= plan.page_columns
        || static_cast<int64_t>(atom.token) + plan.atom_tokens > plan.rows[row].visible_tokens
        || atom.device_page <= plan.scratch_base || atom.device_page >= plan.device_pages || atom.device_token < 0
        || atom.device_token % plan.atom_tokens != 0 || atom.device_token > plan.page_tokens - plan.atom_tokens) {
        return HostGatherStatus::INVALID;
    }
    const auto& source = plan.pages[static_cast<size_t>(row) * plan.page_columns + page];
    if (source.directory_generation != plan.expected_generations[row] || atom.page_generation == 0
        || source.generation != atom.page_generation) {
        return HostGatherStatus::STALE;
    }
    return validateHostGatherSourcePage(plan, row, page, kv, scale);
}

RTP_QSA_HD inline bool hotCacheSlotMatches(uint64_t slot_addr,
                                           uint64_t slot_generation,
                                           int32_t slot_atom_in_page,
                                           const HostGatherPage& source,
                                           int32_t expected_atom_in_page) {
    return slot_addr != 0
           && slot_addr == static_cast<uint64_t>(reinterpret_cast<uintptr_t>(source.mapped_record))
           && slot_generation != 0 && slot_generation == source.generation
           && slot_atom_in_page == expected_atom_in_page;
}

RTP_QSA_HD inline uint64_t hostGatherAtomBytes(const HostGatherPlan& plan,
                                               const HostGatherPlane& kv,
                                               const HostGatherPlane& scale) {
    const uint64_t row_bytes = static_cast<uint64_t>(kv.bytes_per_head_token)
                               + (scale.device_base ? static_cast<uint64_t>(scale.bytes_per_head_token) : 0ULL);
    return static_cast<uint64_t>(plan.atom_tokens) * static_cast<uint64_t>(plan.kv_planes) * row_bytes;
}

RTP_QSA_HD inline size_t hostGatherOffset(const HostGatherPlan& plan,
                                          const HostGatherPlane& plane,
                                          int32_t head_plane,
                                          int32_t token) {
    return (static_cast<size_t>(head_plane) * plan.page_tokens + token % plan.page_tokens)
           * plane.bytes_per_head_token;
}

RTP_QSA_HD inline int32_t hostGatherLocator(int32_t physical_page, int32_t token, int32_t page_tokens) {
    return physical_page * page_tokens + token % page_tokens;
}

RTP_QSA_HD inline int32_t hostGatherAtomSlot(int32_t token, int32_t atom_tokens) {
    return token / atom_tokens;
}

RTP_QSA_HD inline HostGatherStatus resolveHostGatherLiveness(const HostGatherPlan& plan,
                                                             const HostGatherResolve& resolve,
                                                             int32_t row) {
    const auto& input = resolve.input_rows[row];
    if (input.generation != plan.expected_generations[row]) {
        return HostGatherStatus::STALE;
    }
    if (input.count == 0) {
        return HostGatherStatus::EMPTY;
    }
    if (input.count < 0 || input.count > resolve.queries_per_row || input.generation == 0
        || input.visible_tokens < 0 || int64_t{input.visible_tokens} > int64_t{plan.page_columns} * plan.page_tokens) {
        return HostGatherStatus::INVALID;
    }
    return HostGatherStatus::READY;
}

// These are the slots in the packed selection, excluding the appended count.
RTP_QSA_HD inline int32_t hostGatherSelectedCount(const HostGatherResolve& resolve, size_t query) {
    return resolve.selected_has_count ? resolve.selected[query * resolve.selected_stride + resolve.selected_width] :
                                        resolve.selected_width;
}

RTP_QSA_HD inline bool permitsHostGatherRead(HostGatherStatus status) {
    return status == HostGatherStatus::READY;
}

RTP_QSA_HD inline int32_t resolvedHostGatherLocator(const HostGatherPlan& plan,
                                                    const HostGatherResolve& resolve,
                                                    int32_t row,
                                                    int32_t row_query,
                                                    int32_t col) {
    if (!permitsHostGatherRead(plan.status[row]) || row_query >= resolve.input_rows[row].count) {
        return -1;
    }
    const auto query = static_cast<size_t>(row) * resolve.queries_per_row + row_query;
    if (col >= hostGatherSelectedCount(resolve, query)) {
        return -1;
    }
    const auto token = resolve.selected[query * resolve.selected_stride + col];
    if (token < 0) {
        return -1;
    }
    const auto page = resolve.device_table[static_cast<size_t>(row) * plan.page_columns + token / plan.page_tokens];
    if (page > 0) {
        return hostGatherLocator(page, token, plan.page_tokens);
    }
    const auto dir_width = plan.page_columns * (plan.page_tokens / plan.atom_tokens);
    const auto slot = resolve.directory[static_cast<size_t>(row) * dir_width + hostGatherAtomSlot(token, plan.atom_tokens)];
    const auto& atom = resolve.resolved_atoms[static_cast<size_t>(row) * plan.atoms_per_row + slot];
    return hostGatherLocator(atom.device_page, atom.device_token + token % plan.atom_tokens, plan.page_tokens);
}

// Plan for once-per-layer batched Host prefix page staging during eager continuation prefill.
// Missing Host prefix pages (col < prefix_pages[row] && device_table[row, col] <= 0) are
// validated fail-closed, assigned unique staging slots 0..staging_capacity-1 (virtual ID
// resident_pages + 1 + slot), and copied ONCE via 16B vectorized warp transfers.
struct PrefillHostStagePlan {
    const int32_t*        device_table;          // [batch, page_columns]
    const HostGatherPage* pages;                 // [batch, page_columns]
    const uint64_t*       expected_generations;  // [batch]
    const int32_t*        prefix_pages;          // [batch]
    int32_t*              row_errors;            // [batch] sticky 0=OK, 2=STALE, 3=INVALID
    int32_t*              patched_table;         // [batch, page_columns]
    int32_t*              staging_counter;       // [1] reset to 0 before staging
    int32_t*              stage_jobs;            // [staging_capacity, 3]: (row, col, slot)
    uint64_t*             counters;              // optional [4]: resident_hits, hot_hits, host_misses, host_miss_bytes
    int32_t               batch;
    int32_t               page_columns;
    int32_t               page_tokens;
    int32_t               atom_tokens;
    int32_t               resident_pages;
    int32_t               staging_capacity;
    int32_t               kv_planes;             // 2 * local KV heads
};

RTP_QSA_HD inline HostGatherStatus validatePrefillHostSourcePage(const HostGatherPage& source,
                                                                 uint64_t expected_generation,
                                                                 int32_t page_tokens,
                                                                 int32_t kv_planes,
                                                                 const HostGatherPlane& kv,
                                                                 const HostGatherPlane& scale) {
    if (expected_generation == 0 || source.directory_generation != expected_generation || source.generation == 0) {
        return HostGatherStatus::STALE;
    }
    const auto address = reinterpret_cast<uintptr_t>(source.mapped_record);
    if (address == 0 || address % 16 != 0) {
        return HostGatherStatus::INVALID;
    }
    const auto plane_rows = static_cast<size_t>(page_tokens) * static_cast<size_t>(kv_planes);
    if (kv.host_offset > source.payload_bytes
        || plane_rows > (source.payload_bytes - kv.host_offset) / kv.bytes_per_head_token
        || (scale.device_base && (scale.host_offset > source.payload_bytes
                                  || plane_rows
                                         > (source.payload_bytes - scale.host_offset) / scale.bytes_per_head_token))) {
        return HostGatherStatus::INVALID;
    }
    return HostGatherStatus::READY;
}

#undef RTP_QSA_HD

// CPU reference implementation of one row's persistent hot-cache LRU step,
// sharing the exact structs and validation contract used by the CUDA kernel.
// Used by host-side unit tests without requiring a GPU.
void resolveHotCacheRowCpu(const HostGatherPlan& plan,
                           const HostGatherResolve& resolve,
                           const HostGatherPlane& kv,
                           const HostGatherPlane& scale,
                           int32_t row,
                           bool validate_only = false);

// Launch geometry comes from the bucket. Each live atom has a unique
// destination, assigned by its resolver before calling this function. The
// optional FP32 scale plane uses the same K/V, head and token ordering.
cudaError_t gatherHostAtoms(const HostGatherPlan& plan,
                            const HostGatherPlane& kv,
                            const HostGatherPlane& scale,
                            cudaStream_t stream);

// Converts selected logical tokens to direct physical token locators using a
// persistent per-request-slot, per-layer GPU hot-atom cache with exact LRU
// eviction and compact miss-only transfers. Invalid rows emit only -1 locators,
// with their status preserved for the writer/commit path.
cudaError_t resolveAndGatherHostAtoms(HostGatherPlan plan,
                                      const HostGatherResolve& resolve,
                                      const HostGatherPlane& kv,
                                      const HostGatherPlane& scale,
                                      cudaStream_t stream,
                                      bool validate_only = false);

// CPU reference implementation of stagePrefillHostPages for host-side unit tests.
bool stagePrefillHostPagesCpu(const PrefillHostStagePlan& plan,
                              const HostGatherPlane& kv,
                              const HostGatherPlane& scale);

// Validates and stages all missing Host prefix pages for a continuation prefill
// batch/chunk in two zero-sync GPU kernels (plan + vectorized full-page warp copy).
cudaError_t stagePrefillHostPages(const PrefillHostStagePlan& plan,
                                  const HostGatherPlane& kv,
                                  const HostGatherPlane& scale,
                                  cudaStream_t stream);

}  // namespace rtp_llm::qsa
