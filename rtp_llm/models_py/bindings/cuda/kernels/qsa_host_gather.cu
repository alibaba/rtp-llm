#include "rtp_llm/models_py/bindings/cuda/kernels/qsa_host_gather.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace rtp_llm::qsa {
namespace {

constexpr int kValidateThreads  = 128;
constexpr int kResolveThreads   = 256;
constexpr int kResolveWarps     = kResolveThreads / 32;
constexpr int kCopyThreads      = 256;
constexpr int kCopyWarps        = kCopyThreads / 32;
constexpr int kCopyBlocksPerRow = 4;
constexpr int kSmemHashMax      = 4096;  // 4096 * 2 * 4B = 32 KiB <= 48 KiB default SMEM

constexpr int32_t kHashEmpty       = -1;
constexpr int32_t kHashResident    = -2;
constexpr int32_t kHashHostPending = -1;

constexpr uint8_t kSlotEvictable = 0;
constexpr uint8_t kSlotActive    = 1;
constexpr uint8_t kSlotEmpty     = 2;

__device__ __forceinline__ uint32_t hashAtom(int32_t logical_atom, uint32_t mask) {
    return (static_cast<uint32_t>(logical_atom) * 2654435761u) & mask;
}

__global__ void validateRows(HostGatherPlan plan, HostGatherPlane kv, HostGatherPlane scale, bool resolved) {
    const int32_t row = blockIdx.x;
    if (resolved && plan.status[row] != HostGatherStatus::READY) {
        return;
    }
    const auto status = validateHostGatherRow(plan, row, resolved);
    if (status != HostGatherStatus::READY) {
        if (threadIdx.x == 0) {
            plan.status[row] = status;
        }
        return;
    }

    __shared__ int invalid_status;
    if (threadIdx.x == 0) {
        invalid_status = static_cast<int>(HostGatherStatus::READY);
    }
    __syncthreads();
    const auto* atoms = plan.atoms + static_cast<size_t>(row) * plan.atoms_per_row;
    for (int32_t i = threadIdx.x; i < plan.rows[row].count; i += blockDim.x) {
        const auto result = validateHostGatherAtom(plan, row, atoms[i], kv, scale);
        if (result != HostGatherStatus::READY) {
            atomicMax(&invalid_status, static_cast<int>(result));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        plan.status[row] = static_cast<HostGatherStatus>(invalid_status);
    }
}

template<class Unit>
__device__ __forceinline__ void copyPlaneWarp(const HostGatherPlan& plan,
                                              const HostGatherPlane& plane,
                                              const uint8_t* record,
                                              const HostGatherAtom& atom,
                                              int lane) {
    const auto* source = record + plane.host_offset;
    auto* dest = plane.device_base
                 + static_cast<size_t>(atom.device_page - plan.scratch_base) * plane.device_page_stride;
    const size_t units_per_head =
        static_cast<size_t>(plan.atom_tokens) * plane.bytes_per_head_token / sizeof(Unit);
    const size_t total_units = static_cast<size_t>(plan.kv_planes) * units_per_head;
    for (size_t unit = static_cast<size_t>(lane); unit < total_units; unit += 32) {
        const auto head     = static_cast<int32_t>(unit / units_per_head);
        const auto offset   = unit % units_per_head;
        const auto src_base = hostGatherOffset(plan, plane, head, atom.token);
        const auto dst_base = hostGatherOffset(plan, plane, head, atom.device_token);
        const auto* src_ptr = reinterpret_cast<const Unit*>(source + src_base) + offset;
        auto*       dst_ptr = reinterpret_cast<Unit*>(dest + dst_base) + offset;
        __stcg(dst_ptr, __ldcg(src_ptr));
    }
}

// Compact miss-only transfer kernel. Launches a small fixed CUDA-Graph-safe
// grid regardless of hot-cache capacity; exits immediately on rows with zero
// misses (100% resident or 100% hot-cache hit).
__global__ void copyMissAtoms(HostGatherPlan plan, HostGatherPlane kv, HostGatherPlane scale) {
    const int32_t warp_id    = threadIdx.x / 32;
    const int32_t lane       = threadIdx.x % 32;
    const int32_t col_start  = blockIdx.y * kCopyWarps + warp_id;
    const int32_t col_stride = gridDim.y * kCopyWarps;
    for (int32_t row = blockIdx.x; row < plan.batch; row += gridDim.x) {
        if (!permitsHostGatherRead(plan.status[row])) {
            continue;
        }
        const int32_t miss_count = plan.rows[row].count;
        if (miss_count <= 0) {
            continue;
        }
        const auto* atoms     = plan.atoms + static_cast<size_t>(row) * plan.atoms_per_row;
        const auto* row_pages = plan.pages + static_cast<size_t>(row) * plan.page_columns;
        for (int32_t col = col_start; col < miss_count; col += col_stride) {
            const auto& atom = atoms[col];
            const auto* page = row_pages[atom.token / plan.page_tokens].mapped_record;
            copyPlaneWarp<uint4>(plan, kv, page, atom, lane);
            if (scale.device_base != nullptr) {
                copyPlaneWarp<uint32_t>(plan, scale, page, atom, lane);
            }
        }
    }
}

// Single-CTA per-row persistent hot-cache resolver:
//   Phase 0: liveness & empty-row invalidation
//   Phase 1: selection + host page validation + hash dedup (resident vs host)
//   Phase 2: persistent hot-slot content-key match & stale invalidation
//   Phase 3: 3-way exact LRU compaction (empty/stale -> oldest evictable -> hits)
//            + compact miss-list emission
//   Phase 4: fused direct physical locator write + zero-sync uint64[4] counters
__global__ void resolveHotRows(HostGatherPlan plan,
                               HostGatherResolve resolve,
                               HostGatherPlane kv,
                               HostGatherPlane scale,
                               bool validate_only) {
    const int32_t row             = blockIdx.x;
    const int32_t tid             = threadIdx.x;
    const int32_t warp_id         = tid / 32;
    const int32_t lane_id         = tid % 32;
    const unsigned int lanes_prev = (1u << lane_id) - 1u;

    const auto& input            = resolve.input_rows[row];
    auto&       output           = resolve.resolved_rows[row];
    const int32_t atoms_per_page = plan.page_tokens / plan.atom_tokens;
    const int32_t hot_atoms      = resolve.hot_cache.hot_atoms;
    const int32_t max_slots      = resolve.hot_cache.max_slots > 0 ? resolve.hot_cache.max_slots : plan.batch;
    const int32_t cache_slot     = resolve.cache_slots != nullptr ? resolve.cache_slots[row] : row;
    const bool    valid_slot     = cache_slot >= 0 && cache_slot < max_slots;
    const size_t  row_offset     = static_cast<size_t>(row);
    const size_t  slot_offset    = valid_slot ? static_cast<size_t>(cache_slot) : size_t{0};
    const size_t  hot_offset     = slot_offset * static_cast<size_t>(hot_atoms);
    const size_t  step_offset    = row_offset * static_cast<size_t>(hot_atoms);
    const int32_t total_locators = resolve.queries_per_row * resolve.selected_width;
    const size_t  first_query    = row_offset * static_cast<size_t>(resolve.queries_per_row);

    uint64_t* row_hot_addr         = resolve.hot_cache.slot_addr + hot_offset;
    uint64_t* row_hot_gen          = resolve.hot_cache.slot_generation + hot_offset;
    int32_t*  row_hot_atom_in_page = resolve.hot_cache.slot_atom_in_page + hot_offset;
    int32_t*  row_hot_logical      = resolve.hot_cache.slot_logical_atom + hot_offset;
    int16_t*  row_lru              = resolve.hot_cache.lru_slots + hot_offset;
    int32_t*  row_unique_host      = resolve.unique_host_atoms + step_offset;
    int16_t*  row_lru_tmp          = resolve.lru_scratch + step_offset;
    uint8_t*  row_slot_flags       = resolve.slot_flags + step_offset;
    int32_t*  row_locators         = resolve.locators + first_query * static_cast<size_t>(resolve.selected_width);
    const int32_t* pages           = resolve.device_table + row_offset * static_cast<size_t>(plan.page_columns);
    const int32_t* hot_pages       = resolve.hot_pages + slot_offset * static_cast<size_t>(resolve.hot_pages_per_row);
    HostGatherAtom* atoms          = resolve.resolved_atoms + row_offset * static_cast<size_t>(plan.atoms_per_row);

    __shared__ int s_initial_status;
    __shared__ int s_invalid_status;
    __shared__ int s_resident_atoms;
    __shared__ int s_host_atoms;
    __shared__ int s_hot_hits;
    __shared__ int s_empty_slots;
    __shared__ int s_evict_slots;
    __shared__ int s_miss_count;
    __shared__ int s_miss_cursor;
    __shared__ int s_warp_empty[kResolveWarps];
    __shared__ int s_warp_evict[kResolveWarps];
    __shared__ int s_warp_hit[kResolveWarps];
    __shared__ int s_chunk_empty;
    __shared__ int s_chunk_evict;
    __shared__ int s_chunk_hit;
    __shared__ int s_base_empty;
    __shared__ int s_base_evict;
    __shared__ int s_base_hit;

    if (tid == 0) {
        output = {input.generation, input.visible_tokens, 0};
        auto liveness = resolveHostGatherLiveness(plan, resolve, row);
        if (liveness == HostGatherStatus::READY && !valid_slot) {
            liveness = HostGatherStatus::INVALID;
        }
        plan.status[row] = liveness;
        s_initial_status = static_cast<int>(liveness);
        s_invalid_status = static_cast<int>(liveness);
        s_resident_atoms = 0;
        s_host_atoms     = 0;
        s_hot_hits       = 0;
        s_empty_slots    = 0;
        s_evict_slots    = 0;
        s_miss_count     = 0;
        s_miss_cursor    = 0;
    }
    __syncthreads();

    const auto liveness = static_cast<HostGatherStatus>(s_initial_status);
    if (liveness != HostGatherStatus::READY) {
        // In 1:1 row==slot mode, released/padded rows reset their persistent
        // hot-cache tags so a future request reusing this row starts cleanly.
        // With stable cache_slots indirection, empty/padded rows carry slot=-1
        // and must never clear another live request's slot.
        if (liveness == HostGatherStatus::EMPTY && !validate_only && resolve.cache_slots == nullptr && valid_slot) {
            for (int32_t s = tid; s < hot_atoms; s += blockDim.x) {
                row_hot_addr[s]         = 0;
                row_hot_gen[s]          = 0;
                row_hot_atom_in_page[s] = -1;
                row_hot_logical[s]      = -1;
                row_lru[s]              = static_cast<int16_t>(s);
            }
        }
        if (!validate_only) {
            for (int32_t i = tid; i < total_locators; i += blockDim.x) {
                row_locators[i] = -1;
            }
        }
        return;
    }

    // Validate destination hot pages before touching persistent state.
    for (int32_t p = tid; p < resolve.hot_pages_per_row; p += blockDim.x) {
        const int32_t hp = hot_pages[p];
        if (hp <= plan.scratch_base || hp >= plan.device_pages) {
            atomicMax(&s_invalid_status, static_cast<int>(HostGatherStatus::INVALID));
        }
    }

    extern __shared__ int32_t smem_hash[];
    const int32_t  hash_cap  = resolve.hash_capacity;
    const uint32_t hash_mask = static_cast<uint32_t>(hash_cap - 1);
    int32_t*       hash_keys = (hash_cap <= kSmemHashMax)
                                   ? smem_hash
                                   : (resolve.hash_keys + row_offset * static_cast<size_t>(hash_cap));
    int32_t*       hash_vals = (hash_cap <= kSmemHashMax)
                                   ? (smem_hash + hash_cap)
                                   : (resolve.hash_vals + row_offset * static_cast<size_t>(hash_cap));
    for (int32_t i = tid; i < hash_cap; i += blockDim.x) {
        hash_keys[i] = kHashEmpty;
        hash_vals[i] = kHashHostPending;
    }
    __syncthreads();

    // Phase 1: validate selected tokens, validate accessed host pages, and
    // deduplicate resident and host atoms in the open-addressing hash table.
    const int32_t live_entries   = input.count * resolve.selected_width;
    const int32_t resident_pages = plan.scratch_base > 0 ? plan.scratch_base : plan.device_pages;
    for (int32_t i = tid; i < live_entries; i += blockDim.x) {
        const size_t  query = first_query + static_cast<size_t>(i / resolve.selected_width);
        const int32_t count = hostGatherSelectedCount(resolve, query);
        if (count < 0 || count > resolve.selected_width) {
            atomicMax(&s_invalid_status, static_cast<int>(HostGatherStatus::INVALID));
            continue;
        }
        const int32_t col = i % resolve.selected_width;
        if (col >= count) {
            continue;
        }
        const int32_t token = resolve.selected[query * static_cast<size_t>(resolve.selected_stride) + col];
        if (token == -1) {
            continue;
        }
        const int32_t visible_tokens = resolve.visible_lengths[query];
        if (token < 0 || token >= visible_tokens || token >= input.visible_tokens) {
            atomicMax(&s_invalid_status, static_cast<int>(HostGatherStatus::INVALID));
            continue;
        }
        const int32_t logical_page = token / plan.page_tokens;
        const int32_t device_page  = pages[logical_page];
        const bool    is_resident  = (device_page > 0 && device_page < resident_pages);
        const int32_t logical_atom = hostGatherAtomSlot(token, plan.atom_tokens);
        if (!is_resident) {
            if (device_page < -1 || device_page >= resident_pages
                || static_cast<int64_t>(logical_atom) * plan.atom_tokens + plan.atom_tokens > input.visible_tokens) {
                atomicMax(&s_invalid_status, static_cast<int>(HostGatherStatus::INVALID));
                continue;
            }
            const auto page_status = validateHostGatherSourcePage(plan, row, logical_page, kv, scale);
            if (page_status != HostGatherStatus::READY) {
                atomicMax(&s_invalid_status, static_cast<int>(page_status));
                continue;
            }
        }
        uint32_t h        = hashAtom(logical_atom, hash_mask);
        bool     inserted = false;
        for (int32_t probe = 0; probe < hash_cap; ++probe) {
            const int32_t old = atomicCAS(&hash_keys[h], kHashEmpty, logical_atom);
            if (old == kHashEmpty) {
                if (is_resident) {
                    hash_vals[h] = kHashResident;
                    atomicAdd(&s_resident_atoms, 1);
                } else {
                    const int32_t idx = atomicAdd(&s_host_atoms, 1);
                    if (idx < hot_atoms) {
                        row_unique_host[idx] = logical_atom;
                    } else {
                        atomicMax(&s_invalid_status, static_cast<int>(HostGatherStatus::INVALID));
                    }
                }
                inserted = true;
                break;
            }
            if (old == logical_atom) {
                inserted = true;
                break;
            }
            h = (h + 1u) & hash_mask;
        }
        if (!inserted) {
            atomicMax(&s_invalid_status, static_cast<int>(HostGatherStatus::INVALID));
        }
    }
    __syncthreads();

    if (static_cast<HostGatherStatus>(s_invalid_status) != HostGatherStatus::READY) {
        if (tid == 0) {
            plan.status[row] = static_cast<HostGatherStatus>(s_invalid_status);
        }
        if (!validate_only) {
            for (int32_t i = tid; i < total_locators; i += blockDim.x) {
                row_locators[i] = -1;
            }
        }
        return;
    }
    if (validate_only) {
        if (tid == 0) {
            plan.status[row] = HostGatherStatus::READY;
        }
        return;
    }

    const int32_t host_atoms = s_host_atoms;
    if (host_atoms == 0) {
        // 100% resident hits: skip hot-cache lookup, LRU update, and copies.
        for (int32_t i = tid; i < total_locators; i += blockDim.x) {
            const int32_t q   = i / resolve.selected_width;
            const int32_t c   = i % resolve.selected_width;
            int32_t       loc = -1;
            if (q < input.count) {
                const size_t query = first_query + static_cast<size_t>(q);
                if (c < hostGatherSelectedCount(resolve, query)) {
                    const int32_t token = resolve.selected[query * static_cast<size_t>(resolve.selected_stride) + c];
                    if (token >= 0) {
                        loc = hostGatherLocator(pages[token / plan.page_tokens], token, plan.page_tokens);
                    }
                }
            }
            row_locators[i] = loc;
        }
        if (tid == 0) {
            plan.status[row] = HostGatherStatus::READY;
            output.count     = 0;
            if (resolve.hot_cache.counters != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&resolve.hot_cache.counters[kCounterResidentHits]),
                          static_cast<unsigned long long>(s_resident_atoms));
            }
        }
        return;
    }

    // Phase 2: scan persistent hot slots to classify Active hits vs Empty/Stale
    // vs Valid-Evictable. Stale slots whose page generation/address changed are
    // invalidated immediately so they are reclaimed before any valid slot.
    for (int32_t s = tid; s < hot_atoms; s += blockDim.x) {
        const uint64_t addr    = row_hot_addr[s];
        const int32_t  logical = row_hot_logical[s];
        if (addr == 0 || logical < 0) {
            row_slot_flags[s] = kSlotEmpty;
            atomicAdd(&s_empty_slots, 1);
            continue;
        }
        uint32_t h       = hashAtom(logical, hash_mask);
        int32_t  found_h = -1;
        for (int32_t probe = 0; probe < hash_cap; ++probe) {
            const int32_t key = hash_keys[h];
            if (key == logical) {
                found_h = static_cast<int32_t>(h);
                break;
            }
            if (key == kHashEmpty) {
                break;
            }
            h = (h + 1u) & hash_mask;
        }
        const int32_t logical_page = logical / atoms_per_page;
        const int32_t atom_in_page = logical % atoms_per_page;
        if (found_h >= 0 && hash_vals[found_h] != kHashResident) {
            const auto& source = plan.pages[row_offset * static_cast<size_t>(plan.page_columns) + logical_page];
            if (hotCacheSlotMatches(addr, row_hot_gen[s], row_hot_atom_in_page[s], source, atom_in_page)
                && atomicCAS(&hash_vals[found_h], kHashHostPending, s) == kHashHostPending) {
                row_slot_flags[s] = kSlotActive;
                atomicAdd(&s_hot_hits, 1);
                continue;
            }
            // Generation/address mismatch for a currently requested atom -> invalidate.
            row_hot_addr[s]         = 0;
            row_hot_gen[s]          = 0;
            row_hot_atom_in_page[s] = -1;
            row_hot_logical[s]      = -1;
            row_slot_flags[s]       = kSlotEmpty;
            atomicAdd(&s_empty_slots, 1);
            continue;
        }
        // Proactive invalidation if the directory for this logical page moved
        // to a new host address or bumped generation.
        if (logical_page < plan.page_columns) {
            const auto& source = plan.pages[row_offset * static_cast<size_t>(plan.page_columns) + logical_page];
            if (source.directory_generation == plan.expected_generations[row]
                && source.mapped_record != nullptr
                && (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(source.mapped_record)) != addr
                    || source.generation != row_hot_gen[s])) {
                row_hot_addr[s]         = 0;
                row_hot_gen[s]          = 0;
                row_hot_atom_in_page[s] = -1;
                row_hot_logical[s]      = -1;
                row_slot_flags[s]       = kSlotEmpty;
                atomicAdd(&s_empty_slots, 1);
                continue;
            }
        }
        row_slot_flags[s] = kSlotEvictable;
        atomicAdd(&s_evict_slots, 1);
    }
    __syncthreads();

    // Phase 3a: 3-way stable compaction of row_lru into row_lru_tmp:
    //   [0 .. s_empty_slots)                     : empty / invalidated slots
    //   [s_empty_slots .. s_empty+s_evict)       : valid non-active slots in exact LRU order
    //   [s_empty+s_evict .. hot_atoms)           : active hit slots (never evicted)
    if (tid == 0) {
        s_miss_count = host_atoms - s_hot_hits;
        s_base_empty = 0;
        s_base_evict = s_empty_slots;
        s_base_hit   = s_empty_slots + s_evict_slots;
    }
    __syncthreads();

    for (int32_t base = 0; base < hot_atoms; base += blockDim.x) {
        const int32_t pos       = base + tid;
        const bool    valid_pos = pos < hot_atoms;
        const int16_t slot      = valid_pos ? row_lru[pos] : int16_t(-1);
        const uint8_t flag      = (valid_pos && slot >= 0 && slot < hot_atoms) ? row_slot_flags[slot] : uint8_t(255);

        const unsigned int m_empty = __ballot_sync(0xFFFFFFFFu, flag == kSlotEmpty);
        const unsigned int m_evict = __ballot_sync(0xFFFFFFFFu, flag == kSlotEvictable);
        const unsigned int m_hit   = __ballot_sync(0xFFFFFFFFu, flag == kSlotActive);
        if (lane_id == 0) {
            s_warp_empty[warp_id] = __popc(m_empty);
            s_warp_evict[warp_id] = __popc(m_evict);
            s_warp_hit[warp_id]   = __popc(m_hit);
        }
        __syncthreads();

        if (tid == 0) {
            int acc_empty = 0;
            int acc_evict = 0;
            int acc_hit   = 0;
            for (int w = 0; w < kResolveWarps; ++w) {
                const int ce    = s_warp_empty[w];
                const int cv    = s_warp_evict[w];
                const int ch    = s_warp_hit[w];
                s_warp_empty[w] = acc_empty;
                s_warp_evict[w] = acc_evict;
                s_warp_hit[w]   = acc_hit;
                acc_empty += ce;
                acc_evict += cv;
                acc_hit += ch;
            }
            s_chunk_empty = acc_empty;
            s_chunk_evict = acc_evict;
            s_chunk_hit   = acc_hit;
        }
        __syncthreads();

        if (flag == kSlotEmpty) {
            const int dst   = s_base_empty + s_warp_empty[warp_id] + __popc(m_empty & lanes_prev);
            row_lru_tmp[dst] = slot;
        } else if (flag == kSlotEvictable) {
            const int dst   = s_base_evict + s_warp_evict[warp_id] + __popc(m_evict & lanes_prev);
            row_lru_tmp[dst] = slot;
        } else if (flag == kSlotActive) {
            const int dst   = s_base_hit + s_warp_hit[warp_id] + __popc(m_hit & lanes_prev);
            row_lru_tmp[dst] = slot;
        }
        __syncthreads();

        if (tid == 0) {
            s_base_empty += s_chunk_empty;
            s_base_evict += s_chunk_evict;
            s_base_hit += s_chunk_hit;
        }
        __syncthreads();
    }

    // Phase 3b: assign misses to the oldest non-active victim slots
    // row_lru_tmp[0 .. miss_count), update tags, emit compact miss list, and
    // write back the updated exact-LRU ring.
    const int32_t miss_count = s_miss_count;
    if (miss_count > 0) {
        for (int32_t i = tid; i < host_atoms; i += blockDim.x) {
            const int32_t logical_atom = row_unique_host[i];
            uint32_t      h            = hashAtom(logical_atom, hash_mask);
            while (hash_keys[h] != logical_atom) {
                h = (h + 1u) & hash_mask;
            }
            if (hash_vals[h] != kHashHostPending) {
                continue;  // Hot-cache hit.
            }
            const int32_t m            = atomicAdd(&s_miss_cursor, 1);
            const int32_t victim_slot  = static_cast<int32_t>(row_lru_tmp[m]);
            const int32_t logical_page = logical_atom / atoms_per_page;
            const int32_t atom_in_page = logical_atom % atoms_per_page;
            const auto&   source       = plan.pages[row_offset * static_cast<size_t>(plan.page_columns) + logical_page];
            row_hot_addr[victim_slot]         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(source.mapped_record));
            row_hot_gen[victim_slot]          = source.generation;
            row_hot_atom_in_page[victim_slot] = atom_in_page;
            row_hot_logical[victim_slot]      = logical_atom;
            hash_vals[h]                      = victim_slot;
            const int32_t hot_page            = hot_pages[victim_slot / atoms_per_page];
            const int32_t hot_token           = (victim_slot % atoms_per_page) * plan.atom_tokens;
            atoms[m] = {source.generation, logical_atom * plan.atom_tokens, hot_page, hot_token};
        }
    }

    const int32_t total_evictable     = s_empty_slots + s_evict_slots;
    const int32_t remaining_evictable = total_evictable - miss_count;
    for (int32_t i = tid; i < hot_atoms; i += blockDim.x) {
        if (i < remaining_evictable) {
            row_lru[i] = row_lru_tmp[miss_count + i];
        } else if (i < total_evictable) {
            row_lru[i] = row_lru_tmp[i - remaining_evictable];
        } else {
            row_lru[i] = row_lru_tmp[i];
        }
    }
    __syncthreads();

    // Phase 4: emit direct physical token locators and update zero-sync counters.
    for (int32_t i = tid; i < total_locators; i += blockDim.x) {
        const int32_t q   = i / resolve.selected_width;
        const int32_t c   = i % resolve.selected_width;
        int32_t       loc = -1;
        if (q < input.count) {
            const size_t query = first_query + static_cast<size_t>(q);
            if (c < hostGatherSelectedCount(resolve, query)) {
                const int32_t token = resolve.selected[query * static_cast<size_t>(resolve.selected_stride) + c];
                if (token >= 0) {
                    const int32_t device_page = pages[token / plan.page_tokens];
                    if (device_page > 0) {
                        loc = hostGatherLocator(device_page, token, plan.page_tokens);
                    } else {
                        const int32_t logical_atom = hostGatherAtomSlot(token, plan.atom_tokens);
                        uint32_t      h            = hashAtom(logical_atom, hash_mask);
                        while (hash_keys[h] != logical_atom) {
                            h = (h + 1u) & hash_mask;
                        }
                        const int32_t slot      = hash_vals[h];
                        const int32_t hot_page  = hot_pages[slot / atoms_per_page];
                        const int32_t hot_token = (slot % atoms_per_page) * plan.atom_tokens + (token % plan.atom_tokens);
                        loc = hostGatherLocator(hot_page, hot_token, plan.page_tokens);
                    }
                }
            }
        }
        row_locators[i] = loc;
    }

    if (tid == 0) {
        plan.status[row] = HostGatherStatus::READY;
        output.count     = miss_count;
        if (resolve.hot_cache.counters != nullptr) {
            const uint64_t atom_bytes = hostGatherAtomBytes(plan, kv, scale);
            atomicAdd(reinterpret_cast<unsigned long long*>(&resolve.hot_cache.counters[kCounterResidentHits]),
                      static_cast<unsigned long long>(s_resident_atoms));
            atomicAdd(reinterpret_cast<unsigned long long*>(&resolve.hot_cache.counters[kCounterHotCacheHits]),
                      static_cast<unsigned long long>(s_hot_hits));
            atomicAdd(reinterpret_cast<unsigned long long*>(&resolve.hot_cache.counters[kCounterHostMisses]),
                      static_cast<unsigned long long>(miss_count));
            atomicAdd(reinterpret_cast<unsigned long long*>(&resolve.hot_cache.counters[kCounterHostMissBytes]),
                      static_cast<unsigned long long>(miss_count) * atom_bytes);
        }
    }
}

bool validGather(const HostGatherPlan& plan, const HostGatherPlane& kv, const HostGatherPlane& scale) {
    return plan.rows && plan.expected_generations && plan.pages && plan.atoms && plan.status && plan.batch > 0
           && plan.page_columns > 0 && plan.atoms_per_row > 0 && plan.atoms_per_row <= 32767 && plan.page_tokens > 0
           && plan.atom_tokens > 0 && plan.page_tokens % plan.atom_tokens == 0 && plan.device_pages > 1
           && plan.kv_planes > 0 && validHostGatherPlane(kv, plan, sizeof(uint4))
           && (!scale.device_base || validHostGatherPlane(scale, plan, sizeof(uint32_t)));
}

bool isPowerOfTwo(int32_t x) {
    return x > 0 && (x & (x - 1)) == 0;
}

cudaError_t launchCompactCopy(const HostGatherPlan& plan,
                              const HostGatherPlane& kv,
                              const HostGatherPlane& scale,
                              cudaStream_t stream) {
    const int32_t grid_x = plan.batch < 32 ? plan.batch : 32;
    const int32_t grid_y = plan.atoms_per_row < kCopyWarps ? 1 : kCopyBlocksPerRow;
    copyMissAtoms<<<dim3(grid_x, grid_y), kCopyThreads, 0, stream>>>(plan, kv, scale);
    return cudaGetLastError();
}

}  // namespace

void resolveHotCacheRowCpu(const HostGatherPlan& plan,
                           const HostGatherResolve& resolve,
                           const HostGatherPlane& kv,
                           const HostGatherPlane& scale,
                           int32_t row,
                           bool validate_only) {
    const auto&   input          = resolve.input_rows[row];
    auto&         output         = resolve.resolved_rows[row];
    const int32_t atoms_per_page = plan.page_tokens / plan.atom_tokens;
    const int32_t hot_atoms      = resolve.hot_cache.hot_atoms;
    const int32_t max_slots      = resolve.hot_cache.max_slots > 0 ? resolve.hot_cache.max_slots : plan.batch;
    const int32_t cache_slot     = resolve.cache_slots != nullptr ? resolve.cache_slots[row] : row;
    const bool    valid_slot     = cache_slot >= 0 && cache_slot < max_slots;
    const size_t  row_offset     = static_cast<size_t>(row);
    const size_t  slot_offset    = valid_slot ? static_cast<size_t>(cache_slot) : size_t{0};
    const size_t  hot_offset     = slot_offset * static_cast<size_t>(hot_atoms);
    const int32_t total_locators = resolve.queries_per_row * resolve.selected_width;
    const size_t  first_query    = row_offset * static_cast<size_t>(resolve.queries_per_row);

    uint64_t*       row_hot_addr         = resolve.hot_cache.slot_addr + hot_offset;
    uint64_t*       row_hot_gen          = resolve.hot_cache.slot_generation + hot_offset;
    int32_t*        row_hot_atom_in_page = resolve.hot_cache.slot_atom_in_page + hot_offset;
    int32_t*        row_hot_logical      = resolve.hot_cache.slot_logical_atom + hot_offset;
    int16_t*        row_lru              = resolve.hot_cache.lru_slots + hot_offset;
    int32_t*        row_locators         = resolve.locators + first_query * static_cast<size_t>(resolve.selected_width);
    const int32_t*  pages                = resolve.device_table + row_offset * static_cast<size_t>(plan.page_columns);
    const int32_t*  hot_pages            = resolve.hot_pages + slot_offset * static_cast<size_t>(resolve.hot_pages_per_row);
    HostGatherAtom* atoms                = resolve.resolved_atoms + row_offset * static_cast<size_t>(plan.atoms_per_row);

    output          = {input.generation, input.visible_tokens, 0};
    auto row_status = resolveHostGatherLiveness(plan, resolve, row);
    if (row_status == HostGatherStatus::READY && !valid_slot) {
        row_status = HostGatherStatus::INVALID;
    }
    plan.status[row] = row_status;
    if (row_status != HostGatherStatus::READY) {
        if (row_status == HostGatherStatus::EMPTY && !validate_only && resolve.cache_slots == nullptr && valid_slot) {
            for (int32_t s = 0; s < hot_atoms; ++s) {
                row_hot_addr[s]         = 0;
                row_hot_gen[s]          = 0;
                row_hot_atom_in_page[s] = -1;
                row_hot_logical[s]      = -1;
                row_lru[s]              = static_cast<int16_t>(s);
            }
        }
        if (!validate_only) {
            for (int32_t i = 0; i < total_locators; ++i) {
                row_locators[i] = -1;
            }
        }
        return;
    }

    int invalid_status = static_cast<int>(HostGatherStatus::READY);
    for (int32_t p = 0; p < resolve.hot_pages_per_row; ++p) {
        if (hot_pages[p] <= plan.scratch_base || hot_pages[p] >= plan.device_pages) {
            invalid_status = std::max(invalid_status, static_cast<int>(HostGatherStatus::INVALID));
        }
    }

    std::unordered_map<int32_t, int32_t> atom_map;
    std::vector<int32_t>                 unique_host;
    int32_t                              resident_atoms = 0;
    const int32_t                        resident_pages = plan.scratch_base > 0 ? plan.scratch_base : plan.device_pages;
    const int32_t                        live_entries   = input.count * resolve.selected_width;
    for (int32_t i = 0; i < live_entries; ++i) {
        const size_t  query = first_query + static_cast<size_t>(i / resolve.selected_width);
        const int32_t count = hostGatherSelectedCount(resolve, query);
        if (count < 0 || count > resolve.selected_width) {
            invalid_status = std::max(invalid_status, static_cast<int>(HostGatherStatus::INVALID));
            continue;
        }
        const int32_t col = i % resolve.selected_width;
        if (col >= count) {
            continue;
        }
        const int32_t token = resolve.selected[query * static_cast<size_t>(resolve.selected_stride) + col];
        if (token == -1) {
            continue;
        }
        const int32_t visible_tokens = resolve.visible_lengths[query];
        if (token < 0 || token >= visible_tokens || token >= input.visible_tokens) {
            invalid_status = std::max(invalid_status, static_cast<int>(HostGatherStatus::INVALID));
            continue;
        }
        const int32_t logical_page = token / plan.page_tokens;
        const int32_t device_page  = pages[logical_page];
        const bool    is_resident  = (device_page > 0 && device_page < resident_pages);
        const int32_t logical_atom = hostGatherAtomSlot(token, plan.atom_tokens);
        if (!is_resident) {
            if (device_page < -1 || device_page >= resident_pages
                || static_cast<int64_t>(logical_atom) * plan.atom_tokens + plan.atom_tokens > input.visible_tokens) {
                invalid_status = std::max(invalid_status, static_cast<int>(HostGatherStatus::INVALID));
                continue;
            }
            const auto page_status = validateHostGatherSourcePage(plan, row, logical_page, kv, scale);
            if (page_status != HostGatherStatus::READY) {
                invalid_status = std::max(invalid_status, static_cast<int>(page_status));
                continue;
            }
        }
        if (atom_map.find(logical_atom) == atom_map.end()) {
            if (is_resident) {
                atom_map[logical_atom] = kHashResident;
                ++resident_atoms;
            } else {
                atom_map[logical_atom] = kHashHostPending;
                if (static_cast<int32_t>(unique_host.size()) < hot_atoms) {
                    unique_host.push_back(logical_atom);
                } else {
                    invalid_status = std::max(invalid_status, static_cast<int>(HostGatherStatus::INVALID));
                }
            }
        }
    }

    if (static_cast<HostGatherStatus>(invalid_status) != HostGatherStatus::READY) {
        plan.status[row] = static_cast<HostGatherStatus>(invalid_status);
        if (!validate_only) {
            for (int32_t i = 0; i < total_locators; ++i) {
                row_locators[i] = -1;
            }
        }
        return;
    }
    if (validate_only) {
        plan.status[row] = HostGatherStatus::READY;
        return;
    }

    if (unique_host.empty()) {
        for (int32_t i = 0; i < total_locators; ++i) {
            const int32_t q   = i / resolve.selected_width;
            const int32_t c   = i % resolve.selected_width;
            int32_t       loc = -1;
            if (q < input.count) {
                const size_t query = first_query + static_cast<size_t>(q);
                if (c < hostGatherSelectedCount(resolve, query)) {
                    const int32_t token = resolve.selected[query * static_cast<size_t>(resolve.selected_stride) + c];
                    if (token >= 0) {
                        loc = hostGatherLocator(pages[token / plan.page_tokens], token, plan.page_tokens);
                    }
                }
            }
            row_locators[i] = loc;
        }
        plan.status[row] = HostGatherStatus::READY;
        output.count     = 0;
        if (resolve.hot_cache.counters != nullptr) {
            resolve.hot_cache.counters[kCounterResidentHits] += static_cast<uint64_t>(resident_atoms);
        }
        return;
    }

    std::vector<uint8_t> flags(hot_atoms, kSlotEvictable);
    int32_t              hot_hits = 0;
    for (int32_t s = 0; s < hot_atoms; ++s) {
        const uint64_t addr    = row_hot_addr[s];
        const int32_t  logical = row_hot_logical[s];
        if (addr == 0 || logical < 0) {
            flags[s] = kSlotEmpty;
            continue;
        }
        const int32_t logical_page = logical / atoms_per_page;
        const int32_t atom_in_page = logical % atoms_per_page;
        auto          it           = atom_map.find(logical);
        if (it != atom_map.end() && it->second != kHashResident) {
            const auto& source = plan.pages[row_offset * static_cast<size_t>(plan.page_columns) + logical_page];
            if (hotCacheSlotMatches(addr, row_hot_gen[s], row_hot_atom_in_page[s], source, atom_in_page)
                && it->second == kHashHostPending) {
                it->second = s;
                flags[s]   = kSlotActive;
                ++hot_hits;
                continue;
            }
            row_hot_addr[s]         = 0;
            row_hot_gen[s]          = 0;
            row_hot_atom_in_page[s] = -1;
            row_hot_logical[s]      = -1;
            flags[s]                = kSlotEmpty;
            continue;
        }
        if (logical_page < plan.page_columns) {
            const auto& source = plan.pages[row_offset * static_cast<size_t>(plan.page_columns) + logical_page];
            if (source.directory_generation == plan.expected_generations[row]
                && source.mapped_record != nullptr
                && (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(source.mapped_record)) != addr
                    || source.generation != row_hot_gen[s])) {
                row_hot_addr[s]         = 0;
                row_hot_gen[s]          = 0;
                row_hot_atom_in_page[s] = -1;
                row_hot_logical[s]      = -1;
                flags[s]                = kSlotEmpty;
                continue;
            }
        }
        flags[s] = kSlotEvictable;
    }

    std::vector<int16_t> empty_list;
    std::vector<int16_t> evict_list;
    std::vector<int16_t> hit_list;
    for (int32_t i = 0; i < hot_atoms; ++i) {
        const int16_t slot = row_lru[i];
        if (flags[slot] == kSlotEmpty) {
            empty_list.push_back(slot);
        } else if (flags[slot] == kSlotEvictable) {
            evict_list.push_back(slot);
        } else {
            hit_list.push_back(slot);
        }
    }
    std::vector<int16_t> lru_tmp;
    lru_tmp.reserve(hot_atoms);
    lru_tmp.insert(lru_tmp.end(), empty_list.begin(), empty_list.end());
    lru_tmp.insert(lru_tmp.end(), evict_list.begin(), evict_list.end());
    lru_tmp.insert(lru_tmp.end(), hit_list.begin(), hit_list.end());

    const int32_t miss_count = static_cast<int32_t>(unique_host.size()) - hot_hits;
    int32_t       m          = 0;
    for (const int32_t logical_atom : unique_host) {
        if (atom_map[logical_atom] != kHashHostPending) {
            continue;
        }
        const int32_t victim_slot  = static_cast<int32_t>(lru_tmp[m]);
        const int32_t logical_page = logical_atom / atoms_per_page;
        const int32_t atom_in_page = logical_atom % atoms_per_page;
        const auto&   source       = plan.pages[row_offset * static_cast<size_t>(plan.page_columns) + logical_page];
        row_hot_addr[victim_slot]         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(source.mapped_record));
        row_hot_gen[victim_slot]          = source.generation;
        row_hot_atom_in_page[victim_slot] = atom_in_page;
        row_hot_logical[victim_slot]      = logical_atom;
        atom_map[logical_atom]            = victim_slot;
        const int32_t hot_page            = hot_pages[victim_slot / atoms_per_page];
        const int32_t hot_token           = (victim_slot % atoms_per_page) * plan.atom_tokens;
        atoms[m] = {source.generation, logical_atom * plan.atom_tokens, hot_page, hot_token};
        ++m;
    }

    const int32_t total_evictable     = static_cast<int32_t>(empty_list.size() + evict_list.size());
    const int32_t remaining_evictable = total_evictable - miss_count;
    for (int32_t i = 0; i < hot_atoms; ++i) {
        if (i < remaining_evictable) {
            row_lru[i] = lru_tmp[miss_count + i];
        } else if (i < total_evictable) {
            row_lru[i] = lru_tmp[i - remaining_evictable];
        } else {
            row_lru[i] = lru_tmp[i];
        }
    }

    for (int32_t i = 0; i < total_locators; ++i) {
        const int32_t q   = i / resolve.selected_width;
        const int32_t c   = i % resolve.selected_width;
        int32_t       loc = -1;
        if (q < input.count) {
            const size_t query = first_query + static_cast<size_t>(q);
            if (c < hostGatherSelectedCount(resolve, query)) {
                const int32_t token = resolve.selected[query * static_cast<size_t>(resolve.selected_stride) + c];
                if (token >= 0) {
                    const int32_t device_page = pages[token / plan.page_tokens];
                    if (device_page > 0) {
                        loc = hostGatherLocator(device_page, token, plan.page_tokens);
                    } else {
                        const int32_t logical_atom = hostGatherAtomSlot(token, plan.atom_tokens);
                        const int32_t slot         = atom_map[logical_atom];
                        const int32_t hot_page     = hot_pages[slot / atoms_per_page];
                        const int32_t hot_token =
                            (slot % atoms_per_page) * plan.atom_tokens + (token % plan.atom_tokens);
                        loc = hostGatherLocator(hot_page, hot_token, plan.page_tokens);
                    }
                }
            }
        }
        row_locators[i] = loc;
    }

    plan.status[row] = HostGatherStatus::READY;
    output.count     = miss_count;
    if (resolve.hot_cache.counters != nullptr) {
        const uint64_t atom_bytes = hostGatherAtomBytes(plan, kv, scale);
        resolve.hot_cache.counters[kCounterResidentHits] += static_cast<uint64_t>(resident_atoms);
        resolve.hot_cache.counters[kCounterHotCacheHits] += static_cast<uint64_t>(hot_hits);
        resolve.hot_cache.counters[kCounterHostMisses] += static_cast<uint64_t>(miss_count);
        resolve.hot_cache.counters[kCounterHostMissBytes] += static_cast<uint64_t>(miss_count) * atom_bytes;
    }
}

cudaError_t gatherHostAtoms(const HostGatherPlan& plan,
                            const HostGatherPlane& kv,
                            const HostGatherPlane& scale,
                            cudaStream_t stream) {
    if (plan.batch == 0) {
        return cudaSuccess;
    }
    if (!validGather(plan, kv, scale)) {
        return cudaErrorInvalidValue;
    }
    validateRows<<<plan.batch, kValidateThreads, 0, stream>>>(plan, kv, scale, false);
    const auto validation = cudaGetLastError();
    if (validation != cudaSuccess) {
        return validation;
    }
    return launchCompactCopy(plan, kv, scale, stream);
}

cudaError_t resolveAndGatherHostAtoms(HostGatherPlan plan,
                                      const HostGatherResolve& resolve,
                                      const HostGatherPlane& kv,
                                      const HostGatherPlane& scale,
                                      cudaStream_t stream,
                                      bool validate_only) {
    if (plan.batch == 0) {
        return cudaSuccess;
    }
    plan.rows  = resolve.resolved_rows;
    plan.atoms = resolve.resolved_atoms;
    constexpr auto max_index = std::numeric_limits<int32_t>::max();
    const int32_t  hot_atoms = resolve.hot_cache.hot_atoms;
    const int32_t  max_slots = resolve.hot_cache.max_slots > 0 ? resolve.hot_cache.max_slots : plan.batch;
    const bool     valid_hot = resolve.hot_cache.slot_addr && resolve.hot_cache.slot_generation
                           && resolve.hot_cache.slot_atom_in_page && resolve.hot_cache.slot_logical_atom
                           && resolve.hot_cache.lru_slots && hot_atoms > 0 && max_slots > 0
                           && (resolve.cache_slots != nullptr || max_slots >= plan.batch)
                           && hot_atoms == resolve.hot_pages_per_row * (plan.page_tokens / plan.atom_tokens)
                           && hot_atoms <= plan.atoms_per_row && hot_atoms <= 32767 && resolve.unique_host_atoms
                           && resolve.lru_scratch && resolve.slot_flags && isPowerOfTwo(resolve.hash_capacity)
                           && (resolve.hash_capacity <= kSmemHashMax || (resolve.hash_keys && resolve.hash_vals));
    if (!validGather(plan, kv, scale) || !valid_hot || !resolve.input_rows || !resolve.selected
        || !resolve.visible_lengths || !resolve.device_table || !resolve.hot_pages || !resolve.locators
        || resolve.queries_per_row <= 0 || resolve.selected_width <= 0 || resolve.selected_stride < resolve.selected_width
        || (resolve.selected_has_count && resolve.selected_stride == resolve.selected_width)
        || resolve.hot_pages_per_row <= 0 || plan.page_columns > (max_index - kResolveThreads) / plan.page_tokens
        || plan.device_pages > max_index / plan.page_tokens
        || resolve.queries_per_row > (max_index - kResolveThreads) / resolve.selected_width) {
        return cudaErrorInvalidValue;
    }
    const size_t smem_bytes =
        resolve.hash_capacity <= kSmemHashMax ? static_cast<size_t>(resolve.hash_capacity) * 2 * sizeof(int32_t) : 0;
    resolveHotRows<<<plan.batch, kResolveThreads, smem_bytes, stream>>>(plan, resolve, kv, scale, validate_only);
    auto status = cudaGetLastError();
    if (status != cudaSuccess || validate_only) {
        return status;
    }
    return launchCompactCopy(plan, kv, scale, stream);
}

namespace {

bool validPrefillStage(const PrefillHostStagePlan& plan, const HostGatherPlane& kv, const HostGatherPlane& scale) {
    constexpr auto max_i32 = std::numeric_limits<int32_t>::max();
    if (plan.batch < 0 || plan.page_columns <= 0 || plan.page_tokens <= 0 || plan.atom_tokens <= 0
        || plan.page_tokens % plan.atom_tokens != 0 || plan.resident_pages <= 0 || plan.staging_capacity <= 0
        || plan.kv_planes <= 0 || !plan.device_table || !plan.pages || !plan.expected_generations || !plan.prefix_pages
        || !plan.row_errors || !plan.patched_table || !plan.staging_counter || !plan.stage_jobs
        || plan.staging_capacity > max_i32 - 1 - plan.resident_pages
        || plan.resident_pages + 1 + plan.staging_capacity > max_i32 / plan.page_tokens) {
        return false;
    }
    HostGatherPlan geometry{};
    geometry.page_tokens  = plan.page_tokens;
    geometry.kv_planes    = plan.kv_planes;
    geometry.scratch_base = plan.resident_pages;
    geometry.device_pages = plan.resident_pages + 1 + plan.staging_capacity;
    return validHostGatherPlane(kv, geometry, 16)
           && (!scale.device_base || validHostGatherPlane(scale, geometry, 4));
}

template<class Unit>
__device__ __forceinline__ void copyFullPageWarp(int32_t kv_planes,
                                                 int32_t page_tokens,
                                                 const HostGatherPlane& plane,
                                                 const uint8_t* record,
                                                 int32_t slot,
                                                 int lane) {
    const auto* source = reinterpret_cast<const Unit*>(record + plane.host_offset);
    auto*       dest =
        reinterpret_cast<Unit*>(plane.device_base + static_cast<size_t>(1 + slot) * plane.device_page_stride);
    const size_t total_units =
        static_cast<size_t>(kv_planes) * static_cast<size_t>(page_tokens) * plane.bytes_per_head_token / sizeof(Unit);
    for (size_t u = static_cast<size_t>(lane); u < total_units; u += 32) {
        __stcg(dest + u, __ldcg(source + u));
    }
}

__global__ void planPrefillHostStages(PrefillHostStagePlan plan, HostGatherPlane kv, HostGatherPlane scale) {
    const int32_t row = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t C   = plan.page_columns;
    const size_t  row_base = static_cast<size_t>(row) * static_cast<size_t>(C);

    const int32_t  init_err     = plan.row_errors[row];
    const int32_t  pref_pages   = plan.prefix_pages[row];
    const uint64_t expected_gen = plan.expected_generations[row];

    __shared__ int s_row_err;
    __shared__ int s_resident_pages;
    __shared__ int s_staged_pages;
    if (tid == 0) {
        int err = init_err;
        if (pref_pages < 0 || pref_pages > C) {
            err = max(err, static_cast<int>(HostGatherStatus::INVALID));
        }
        s_row_err        = err;
        s_resident_pages = 0;
        s_staged_pages   = 0;
    }
    __syncthreads();

    if (s_row_err != 0) {
        if (tid == 0 && s_row_err != init_err) {
            atomicMax(&plan.row_errors[row], s_row_err);
        }
        for (int32_t col = tid; col < C; col += blockDim.x) {
            plan.patched_table[row_base + col] = 0;
        }
        return;
    }

    // Pass 1: fail-closed validation before claiming any staging slots.
    for (int32_t col = tid; col < C; col += blockDim.x) {
        const int32_t dev = plan.device_table[row_base + col];
        if (dev < -1 || dev >= plan.resident_pages) {
            atomicMax(&s_row_err, static_cast<int>(HostGatherStatus::INVALID));
            continue;
        }
        if (col < pref_pages && dev <= 0) {
            const auto st = validatePrefillHostSourcePage(
                plan.pages[row_base + col], expected_gen, plan.page_tokens, plan.kv_planes, kv, scale);
            if (st != HostGatherStatus::READY) {
                atomicMax(&s_row_err, static_cast<int>(st));
            }
        }
    }
    __syncthreads();

    if (s_row_err != 0) {
        if (tid == 0) {
            atomicMax(&plan.row_errors[row], s_row_err);
        }
        for (int32_t col = tid; col < C; col += blockDim.x) {
            plan.patched_table[row_base + col] = 0;
        }
        return;
    }

    // Pass 2: claim unique staging slots for missing Host pages and emit patched block table.
    for (int32_t col = tid; col < C; col += blockDim.x) {
        const int32_t dev = plan.device_table[row_base + col];
        if (col < pref_pages && dev <= 0) {
            const int32_t slot = atomicAdd(plan.staging_counter, 1);
            if (slot >= 0 && slot < plan.staging_capacity) {
                const size_t job_idx        = static_cast<size_t>(slot) * 3u;
                plan.stage_jobs[job_idx]    = row;
                plan.stage_jobs[job_idx + 1] = col;
                plan.stage_jobs[job_idx + 2] = slot;
                plan.patched_table[row_base + col] = plan.resident_pages + 1 + slot;
                atomicAdd(&s_staged_pages, 1);
            } else {
                atomicMax(&s_row_err, static_cast<int>(HostGatherStatus::INVALID));
                plan.patched_table[row_base + col] = 0;
            }
        } else {
            plan.patched_table[row_base + col] = (dev > 0) ? dev : 0;
            if (col < pref_pages && dev > 0) {
                atomicAdd(&s_resident_pages, 1);
            }
        }
    }
    __syncthreads();

    if (s_row_err != 0) {
        if (tid == 0) {
            atomicMax(&plan.row_errors[row], s_row_err);
        }
        for (int32_t col = tid; col < C; col += blockDim.x) {
            plan.patched_table[row_base + col] = 0;
        }
        return;
    }

    if (tid == 0 && plan.counters != nullptr) {
        const uint64_t atoms_per_page = static_cast<uint64_t>(plan.page_tokens / plan.atom_tokens);
        const uint64_t row_bytes = static_cast<uint64_t>(kv.bytes_per_head_token)
                                   + (scale.device_base ? static_cast<uint64_t>(scale.bytes_per_head_token) : 0ULL);
        const uint64_t page_bytes =
            static_cast<uint64_t>(plan.page_tokens) * static_cast<uint64_t>(plan.kv_planes) * row_bytes;
        if (s_resident_pages > 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&plan.counters[kCounterResidentHits]),
                      static_cast<unsigned long long>(static_cast<uint64_t>(s_resident_pages) * atoms_per_page));
        }
        if (s_staged_pages > 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&plan.counters[kCounterHostMisses]),
                      static_cast<unsigned long long>(static_cast<uint64_t>(s_staged_pages) * atoms_per_page));
            atomicAdd(reinterpret_cast<unsigned long long*>(&plan.counters[kCounterHostMissBytes]),
                      static_cast<unsigned long long>(static_cast<uint64_t>(s_staged_pages) * page_bytes));
        }
    }
}

__global__ void copyStagedPrefillPages(PrefillHostStagePlan plan, HostGatherPlane kv, HostGatherPlane scale) {
    const int32_t total_jobs = min(*plan.staging_counter, plan.staging_capacity);
    if (total_jobs <= 0) {
        return;
    }
    const int32_t warp_id      = threadIdx.x / 32;
    const int32_t lane         = threadIdx.x % 32;
    const int32_t global_warp  = blockIdx.x * kCopyWarps + warp_id;
    const int32_t total_warps  = gridDim.x * kCopyWarps;
    const size_t  page_columns = static_cast<size_t>(plan.page_columns);

    for (int32_t job = global_warp; job < total_jobs; job += total_warps) {
        const size_t  job_idx = static_cast<size_t>(job) * 3u;
        const int32_t row     = plan.stage_jobs[job_idx];
        const int32_t col     = plan.stage_jobs[job_idx + 1];
        const int32_t slot    = plan.stage_jobs[job_idx + 2];
        if (row < 0 || row >= plan.batch || plan.row_errors[row] != 0 || slot < 0 || slot >= plan.staging_capacity) {
            continue;
        }
        const auto* record = plan.pages[static_cast<size_t>(row) * page_columns + static_cast<size_t>(col)].mapped_record;
        copyFullPageWarp<uint4>(plan.kv_planes, plan.page_tokens, kv, record, slot, lane);
        if (scale.device_base != nullptr) {
            copyFullPageWarp<uint32_t>(plan.kv_planes, plan.page_tokens, scale, record, slot, lane);
        }
    }
}

}  // namespace

bool stagePrefillHostPagesCpu(const PrefillHostStagePlan& plan,
                              const HostGatherPlane& kv,
                              const HostGatherPlane& scale) {
    if (plan.batch == 0) {
        return true;
    }
    if (!validPrefillStage(plan, kv, scale)) {
        return false;
    }
    *plan.staging_counter = 0;
    const int32_t  C              = plan.page_columns;
    const uint64_t atoms_per_page = static_cast<uint64_t>(plan.page_tokens / plan.atom_tokens);
    const size_t   kv_page_bytes =
        static_cast<size_t>(plan.kv_planes) * static_cast<size_t>(plan.page_tokens) * kv.bytes_per_head_token;
    const size_t scale_page_bytes =
        scale.device_base
            ? static_cast<size_t>(plan.kv_planes) * static_cast<size_t>(plan.page_tokens) * scale.bytes_per_head_token
            : size_t{0};

    for (int32_t row = 0; row < plan.batch; ++row) {
        const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(C);
        int32_t      row_err  = plan.row_errors[row];
        const int32_t pref    = plan.prefix_pages[row];
        if (pref < 0 || pref > C) {
            row_err = std::max(row_err, static_cast<int32_t>(HostGatherStatus::INVALID));
        }
        if (row_err == 0) {
            for (int32_t col = 0; col < C; ++col) {
                const int32_t dev = plan.device_table[row_base + col];
                if (dev < -1 || dev >= plan.resident_pages) {
                    row_err = std::max(row_err, static_cast<int32_t>(HostGatherStatus::INVALID));
                } else if (col < pref && dev <= 0) {
                    const auto st = validatePrefillHostSourcePage(plan.pages[row_base + col],
                                                                  plan.expected_generations[row],
                                                                  plan.page_tokens,
                                                                  plan.kv_planes,
                                                                  kv,
                                                                  scale);
                    if (st != HostGatherStatus::READY) {
                        row_err = std::max(row_err, static_cast<int32_t>(st));
                    }
                }
            }
        }
        if (row_err != 0) {
            plan.row_errors[row] = std::max(plan.row_errors[row], row_err);
            std::fill_n(plan.patched_table + row_base, C, 0);
            continue;
        }

        int32_t resident_count = 0;
        int32_t staged_count   = 0;
        for (int32_t col = 0; col < C; ++col) {
            const int32_t dev = plan.device_table[row_base + col];
            if (col < pref && dev <= 0) {
                const int32_t slot = (*plan.staging_counter)++;
                if (slot >= 0 && slot < plan.staging_capacity) {
                    const size_t job_idx         = static_cast<size_t>(slot) * 3u;
                    plan.stage_jobs[job_idx]     = row;
                    plan.stage_jobs[job_idx + 1] = col;
                    plan.stage_jobs[job_idx + 2] = slot;
                    plan.patched_table[row_base + col] = plan.resident_pages + 1 + slot;
                    ++staged_count;
                } else {
                    row_err = std::max(row_err, static_cast<int32_t>(HostGatherStatus::INVALID));
                    plan.patched_table[row_base + col] = 0;
                }
            } else {
                plan.patched_table[row_base + col] = (dev > 0) ? dev : 0;
                if (col < pref && dev > 0) {
                    ++resident_count;
                }
            }
        }
        if (row_err != 0) {
            plan.row_errors[row] = std::max(plan.row_errors[row], row_err);
            std::fill_n(plan.patched_table + row_base, C, 0);
            continue;
        }
        if (plan.counters != nullptr) {
            plan.counters[kCounterResidentHits] += static_cast<uint64_t>(resident_count) * atoms_per_page;
            plan.counters[kCounterHostMisses] += static_cast<uint64_t>(staged_count) * atoms_per_page;
            plan.counters[kCounterHostMissBytes] +=
                static_cast<uint64_t>(staged_count) * static_cast<uint64_t>(kv_page_bytes + scale_page_bytes);
        }
    }

    const int32_t total_jobs = std::min(*plan.staging_counter, plan.staging_capacity);
    for (int32_t job = 0; job < total_jobs; ++job) {
        const size_t  job_idx = static_cast<size_t>(job) * 3u;
        const int32_t row     = plan.stage_jobs[job_idx];
        const int32_t col     = plan.stage_jobs[job_idx + 1];
        const int32_t slot    = plan.stage_jobs[job_idx + 2];
        if (row < 0 || row >= plan.batch || plan.row_errors[row] != 0 || slot < 0 || slot >= plan.staging_capacity) {
            continue;
        }
        const auto* record =
            plan.pages[static_cast<size_t>(row) * static_cast<size_t>(C) + static_cast<size_t>(col)].mapped_record;
        std::memcpy(kv.device_base + static_cast<size_t>(1 + slot) * kv.device_page_stride,
                    record + kv.host_offset,
                    kv_page_bytes);
        if (scale.device_base != nullptr) {
            std::memcpy(scale.device_base + static_cast<size_t>(1 + slot) * scale.device_page_stride,
                        record + scale.host_offset,
                        scale_page_bytes);
        }
    }
    return true;
}

cudaError_t stagePrefillHostPages(const PrefillHostStagePlan& plan,
                                  const HostGatherPlane& kv,
                                  const HostGatherPlane& scale,
                                  cudaStream_t stream) {
    if (plan.batch == 0) {
        return cudaSuccess;
    }
    if (!validPrefillStage(plan, kv, scale)) {
        return cudaErrorInvalidValue;
    }
    auto err = cudaMemsetAsync(plan.staging_counter, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) {
        return err;
    }
    planPrefillHostStages<<<plan.batch, kResolveThreads, 0, stream>>>(plan, kv, scale);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    const int64_t raw_blocks = (static_cast<int64_t>(plan.staging_capacity) + kCopyWarps - 1) / kCopyWarps;
    const int     grid_blocks = static_cast<int>(std::min<int64_t>(std::max<int64_t>(1, raw_blocks), 128));
    copyStagedPrefillPages<<<grid_blocks, kCopyThreads, 0, stream>>>(plan, kv, scale);
    return cudaGetLastError();
}

}  // namespace rtp_llm::qsa
