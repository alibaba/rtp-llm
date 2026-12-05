#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <cuda_runtime_api.h>

#include "rtp_llm/models_py/bindings/core/QsaHostPageRecord.h"

namespace rtp_llm::qsa {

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
    int32_t               scratch_base = 0; // Virtual ID of scratch page zero.

};

// The reader supplies packed query selections and leased scratch pages. Both
// the input descriptors and output workspace have the CUDA Graph bucket shape.
// rows[k].count is the number of live queries for request k.
struct HostGatherResolve {
    const HostGatherRow* input_rows;
    const int32_t*       selected;
    const int32_t*       visible_lengths;
    const int32_t*       device_table;
    const int32_t*       hot_pages;
    HostGatherRow*      resolved_rows;
    HostGatherAtom*     resolved_atoms;
    int32_t*           directory;
    int32_t*           locators;
    int32_t            queries_per_row;
    int32_t            selected_width;
    int32_t            selected_stride;
    int32_t            hot_pages_per_row;
    bool               selected_has_count;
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

#undef RTP_QSA_HD

// Launch geometry comes from the bucket. Each live atom has a unique
// destination, assigned by its resolver before calling this function. The
// optional FP32 scale plane uses the same K/V, head and token ordering.
cudaError_t gatherHostAtoms(const HostGatherPlan& plan,
                            const HostGatherPlane& kv,
                            const HostGatherPlane& scale,
                            cudaStream_t stream);

// Converts selected logical tokens to direct physical token locators. Host
// atoms are deduplicated across each request's queries and staged into the
// caller's disjoint scratch pages. Invalid rows emit only -1 locators, with
// their status preserved for the writer/commit path.
cudaError_t resolveAndGatherHostAtoms(HostGatherPlan plan,
                                      const HostGatherResolve& resolve,
                                      const HostGatherPlane& kv,
                                      const HostGatherPlane& scale,
                                      cudaStream_t stream,
                                      bool validate_only = false);

}  // namespace rtp_llm::qsa
