#include "rtp_llm/models_py/bindings/cuda/kernels/qsa_host_gather.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <limits>

namespace rtp_llm::qsa {
namespace {

constexpr int kThreads = 128;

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
__device__ void copyPlane(const HostGatherPlan& plan,
                          const HostGatherPlane& plane,
                          const uint8_t* record,
                          const HostGatherAtom& atom) {
    const auto* source = record + plane.host_offset;
    auto* dest = plane.device_base + static_cast<size_t>(atom.device_page - plan.scratch_base) * plane.device_page_stride;
    const size_t units_per_head = static_cast<size_t>(plan.atom_tokens) * plane.bytes_per_head_token / sizeof(Unit);
    for (size_t unit = threadIdx.x; unit < plan.kv_planes * units_per_head; unit += blockDim.x) {
        const auto head = static_cast<int32_t>(unit / units_per_head);
        const auto offset = unit % units_per_head;
        const auto src_base = hostGatherOffset(plan, plane, head, atom.token);
        const auto dst_base = hostGatherOffset(plan, plane, head, atom.device_token);
        reinterpret_cast<Unit*>(dest + dst_base)[offset] = reinterpret_cast<const Unit*>(source + src_base)[offset];
    }
}

__global__ void copyAtoms(HostGatherPlan plan, HostGatherPlane kv, HostGatherPlane scale) {
    const int32_t row = blockIdx.x;
    const int32_t col = blockIdx.y;
    if (!permitsHostGatherRead(plan.status[row]) || col >= plan.rows[row].count) {
        return;
    }
    const auto& atom = plan.atoms[static_cast<size_t>(row) * plan.atoms_per_row + col];
    const auto* page = plan.pages[static_cast<size_t>(row) * plan.page_columns + atom.token / plan.page_tokens]
                           .mapped_record;
    copyPlane<uint4>(plan, kv, page, atom);
    if (scale.device_base != nullptr) {
        copyPlane<uint32_t>(plan, scale, page, atom);
    }
}

__global__ void resolveRows(HostGatherPlan plan, HostGatherResolve resolve) {
    const int32_t row = blockIdx.x;
    const auto &input = resolve.input_rows[row];
    auto &output = resolve.resolved_rows[row];
    const int32_t atoms_per_page = plan.page_tokens / plan.atom_tokens;
    const int32_t directory_width = plan.page_columns * atoms_per_page;
    if (threadIdx.x == 0) {
        output = {input.generation, input.visible_tokens, 0};
        plan.status[row] = resolveHostGatherLiveness(plan, resolve, row);
    }
    __syncthreads();
    if (plan.status[row] != HostGatherStatus::READY) {
        return;
    }
    const size_t row_offset = static_cast<size_t>(row);
    const auto* pages = resolve.device_table + row_offset * plan.page_columns;
    const auto* hot_pages = resolve.hot_pages + row_offset * resolve.hot_pages_per_row;
    auto* directory = resolve.directory + row_offset * directory_width;
    auto* atoms = resolve.resolved_atoms + row_offset * plan.atoms_per_row;
    const size_t first_query = row_offset * resolve.queries_per_row;
    for (int32_t i = threadIdx.x; i < directory_width; i += blockDim.x) {
        directory[i] = -1;
    }
    __syncthreads();

    __shared__ int invalid_status;
    if (threadIdx.x == 0) {
        invalid_status = static_cast<int>(HostGatherStatus::READY);
    }
    __syncthreads();
    const int32_t live_entries = input.count * resolve.selected_width;
    const auto resident_pages = plan.scratch_base > 0 ? plan.scratch_base : plan.device_pages;
    for (int32_t i = threadIdx.x; i < live_entries; i += blockDim.x) {
        const size_t query = first_query + i / resolve.selected_width;
        const auto count = hostGatherSelectedCount(resolve, query);
        if (count < 0 || count > resolve.selected_width) {
            atomicMax(&invalid_status, static_cast<int>(HostGatherStatus::INVALID));
            continue;
        }
        const auto col = i % resolve.selected_width;
        if (col >= count) {
            continue;
        }
        const int32_t token = resolve.selected[query * resolve.selected_stride + col];
        if (token == -1) {
            continue;
        }
        const int32_t visible_tokens = resolve.visible_lengths[query];
        if (token < 0 || token >= visible_tokens || token >= input.visible_tokens) {
            atomicMax(&invalid_status, static_cast<int>(HostGatherStatus::INVALID));
            continue;
        }
        const int32_t logical_page = token / plan.page_tokens;
        const int32_t device_page = pages[logical_page];
        if (device_page > 0 && device_page < resident_pages) {
            continue;
        }
        if (device_page < -1 || device_page >= resident_pages) {
            atomicMax(&invalid_status, static_cast<int>(HostGatherStatus::INVALID));
            continue;
        }
        const auto& source = plan.pages[row_offset * plan.page_columns + logical_page];
        // The producer stamps the page directory with the generation of the
        // held row lease. A refreshed row cannot authorize an old directory.
        if (source.directory_generation != plan.expected_generations[row]) {
            atomicMax(&invalid_status, static_cast<int>(HostGatherStatus::STALE));
            continue;
        }
        const int32_t logical_atom = hostGatherAtomSlot(token, plan.atom_tokens);
        if (atomicCAS(directory + logical_atom, -1, -2) != -1) {
            continue;
        }
        const int32_t slot = atomicAdd(&output.count, 1);
        const int32_t page = slot / atoms_per_page;
        if (slot >= plan.atoms_per_row || page >= resolve.hot_pages_per_row) {
            atomicMax(&invalid_status, static_cast<int>(HostGatherStatus::INVALID));
            continue;
        }
        atoms[slot] = {source.generation, logical_atom * plan.atom_tokens, hot_pages[page],
                       slot % atoms_per_page * plan.atom_tokens};
        atomicExch(directory + logical_atom, slot);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        plan.status[row] = static_cast<HostGatherStatus>(invalid_status);
    }
}

__global__ void writeLocators(HostGatherPlan plan, HostGatherResolve resolve) {
    const int32_t row = blockIdx.x;
    const auto first_query = static_cast<size_t>(row) * resolve.queries_per_row;
    const int32_t entries = resolve.queries_per_row * resolve.selected_width;
    for (int32_t i = threadIdx.x; i < entries; i += blockDim.x) {
        const auto query = i / resolve.selected_width;
        const auto col = i % resolve.selected_width;
        resolve.locators[(first_query + query) * resolve.selected_width + col] =
            resolvedHostGatherLocator(plan, resolve, row, query, col);
    }
}

bool validGather(const HostGatherPlan& plan, const HostGatherPlane& kv, const HostGatherPlane& scale) {
    return plan.rows && plan.expected_generations && plan.pages && plan.atoms && plan.status && plan.batch > 0
           && plan.page_columns > 0 && plan.atoms_per_row > 0 && plan.atoms_per_row <= 65535 && plan.page_tokens > 0
           && plan.atom_tokens > 0 && plan.page_tokens % plan.atom_tokens == 0 && plan.device_pages > 1
           && plan.kv_planes > 0 && validHostGatherPlane(kv, plan, sizeof(uint4))
           && (!scale.device_base || validHostGatherPlane(scale, plan, sizeof(uint32_t)));
}

cudaError_t launchGather(const HostGatherPlan& plan, const HostGatherPlane& kv, const HostGatherPlane& scale,
                        cudaStream_t stream, bool resolved) {
    validateRows<<<plan.batch, kThreads, 0, stream>>>(plan, kv, scale, resolved);
    const auto validation = cudaGetLastError();
    if (validation != cudaSuccess) {
        return validation;
    }
    copyAtoms<<<dim3(plan.batch, plan.atoms_per_row), kThreads, 0, stream>>>(plan, kv, scale);
    return cudaGetLastError();
}

}  // namespace

cudaError_t gatherHostAtoms(const HostGatherPlan& plan,
                            const HostGatherPlane& kv,
                            const HostGatherPlane& scale,
                            cudaStream_t stream) {
    if (plan.batch == 0) {
        return cudaSuccess;
    }
    return validGather(plan, kv, scale) ? launchGather(plan, kv, scale, stream, false) : cudaErrorInvalidValue;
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
    plan.rows = resolve.resolved_rows;
    plan.atoms = resolve.resolved_atoms;
    constexpr auto max_index = std::numeric_limits<int32_t>::max();
    if (!validGather(plan, kv, scale) || !resolve.input_rows || !resolve.selected || !resolve.visible_lengths
        || !resolve.device_table || !resolve.hot_pages || !resolve.directory || !resolve.locators
        || resolve.queries_per_row <= 0 || resolve.selected_width <= 0 || resolve.selected_stride < resolve.selected_width
        || (resolve.selected_has_count && resolve.selected_stride == resolve.selected_width)
        || resolve.hot_pages_per_row <= 0 || plan.page_columns > (max_index - kThreads) / plan.page_tokens
        || plan.device_pages > max_index / plan.page_tokens
        || resolve.queries_per_row > (max_index - kThreads) / resolve.selected_width) {
        return cudaErrorInvalidValue;
    }
    resolveRows<<<plan.batch, kThreads, 0, stream>>>(plan, resolve);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }
    if (validate_only) {
        validateRows<<<plan.batch, kThreads, 0, stream>>>(plan, kv, scale, true);
        return cudaGetLastError();
    }
    status = launchGather(plan, kv, scale, stream, true);
    if (status != cudaSuccess) {
        return status;
    }
    writeLocators<<<plan.batch, kThreads, 0, stream>>>(plan, resolve);
    return cudaGetLastError();
}

}  // namespace rtp_llm::qsa
