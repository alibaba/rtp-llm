#include "rtp_llm/cpp/models/logits_processor/ConstraintTreeCsr.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <array>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>

#include "rtp_llm/cpp/utils/DevicePin.h"
#if USING_CUDA || USING_ROCM
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#endif
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace {

constexpr char     kMagic[]       = {'R', 'T', 'P', 'C', 'S', 'R', '0', '1'};
constexpr uint32_t kFormatVersion = 1;
constexpr uint32_t kHeaderSize    = 48;
constexpr int32_t  kTerminalState = -1;

uint32_t readU32(const char* data) {
    return static_cast<uint32_t>(static_cast<unsigned char>(data[0]))
           | (static_cast<uint32_t>(static_cast<unsigned char>(data[1])) << 8)
           | (static_cast<uint32_t>(static_cast<unsigned char>(data[2])) << 16)
           | (static_cast<uint32_t>(static_cast<unsigned char>(data[3])) << 24);
}

uint64_t readU64(const char* data) {
    return static_cast<uint64_t>(readU32(data)) | (static_cast<uint64_t>(readU32(data + 4)) << 32);
}

int32_t readI32(const char* data) {
    return static_cast<int32_t>(readU32(data));
}

struct WireHeader {
    uint32_t    header_size = kHeaderSize;
    std::string mapping_fingerprint;
    std::string content_sha256;
    uint64_t    version;
    int32_t     start_token_id;
    int32_t     end_token_id;
    uint32_t    state_count;
    uint32_t    edge_count;
    uint64_t    sid_count;
};

bool parseHeader(std::string_view artifact, WireHeader& header, std::string& error, bool validate_length) {
    if (artifact.size() < kHeaderSize) {
        error = "CSR artifact is shorter than its header";
        return false;
    }
    if (std::memcmp(artifact.data(), kMagic, sizeof(kMagic)) != 0) {
        error = "CSR artifact has invalid magic";
        return false;
    }
    const auto format_version = readU32(artifact.data() + 8);
    header.header_size        = readU32(artifact.data() + 12);
    if (!((format_version == kFormatVersion && header.header_size == kHeaderSize)
          || (format_version == 2 && header.header_size == 176))
        || artifact.size() < header.header_size) {
        error = "unsupported CSR artifact format";
        return false;
    }
    if (format_version == 2) {
        header.mapping_fingerprint = std::string(artifact.substr(48, 64));
        header.content_sha256      = std::string(artifact.substr(112, 64));
        const auto is_hex          = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
        if (!std::all_of(header.mapping_fingerprint.begin(), header.mapping_fingerprint.end(), is_hex)
            || !std::all_of(header.content_sha256.begin(), header.content_sha256.end(), is_hex)) {
            error = "CSR fingerprints must be lowercase SHA-256 hex";
            return false;
        }
    }

    header.version        = readU64(artifact.data() + 16);
    header.start_token_id = readI32(artifact.data() + 24);
    header.end_token_id   = readI32(artifact.data() + 28);
    header.state_count    = readU32(artifact.data() + 32);
    header.edge_count     = readU32(artifact.data() + 36);
    header.sid_count      = readU64(artifact.data() + 40);
    if (header.version == 0 || header.start_token_id < 0 || header.end_token_id < 0
        || header.start_token_id == header.end_token_id || header.state_count == 0 || header.edge_count == 0
        || header.sid_count == 0 || header.state_count > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())
        || header.edge_count > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())
        || header.sid_count > header.edge_count) {
        error = "CSR artifact header contains invalid tokens, counts, or version";
        return false;
    }

    const uint64_t element_count =
        static_cast<uint64_t>(header.state_count) + 1 + 2 * static_cast<uint64_t>(header.edge_count);
    if (element_count > (std::numeric_limits<uint64_t>::max() - kHeaderSize) / sizeof(int32_t)) {
        error = "CSR artifact size overflows uint64";
        return false;
    }
    const uint64_t expected_size = header.header_size + element_count * sizeof(int32_t);
    if (validate_length && expected_size != artifact.size()) {
        error = "CSR artifact length does not match its header";
        return false;
    }
    return true;
}

void readVector(std::istream& input, std::vector<int32_t>& values) {
    std::array<char, 64 * 1024> block;
    for (size_t offset = 0; offset < values.size();) {
        const size_t count = std::min(values.size() - offset, block.size() / sizeof(int32_t));
        if (!input.read(block.data(), count * sizeof(int32_t))) {
            throw std::runtime_error("truncated CSR array");
        }
        for (size_t i = 0; i < count; ++i) {
            values[offset + i] = readI32(block.data() + i * sizeof(int32_t));
        }
        offset += count;
    }
}

bool readHeader(std::istream& input, uint64_t length, WireHeader& header, std::string& error) {
    std::array<char, 176> bytes;
    if (!input.read(bytes.data(), kHeaderSize)) {
        error = "truncated CSR header";
        return false;
    }
    uint32_t header_size = readU32(bytes.data() + 12);
    if (header_size != kHeaderSize && header_size != bytes.size()) {
        error = "unsupported CSR header size";
        return false;
    }
    if (header_size > kHeaderSize && !input.read(bytes.data() + kHeaderSize, header_size - kHeaderSize)) {
        error = "truncated CSR header";
        return false;
    }
    if (!parseHeader(std::string_view(bytes.data(), header_size), header, error, false)) {
        return false;
    }
    uint64_t expected = header_size + 4ULL * (static_cast<uint64_t>(header.state_count) + 1 + 2ULL * header.edge_count);
    if (expected != length) {
        error = "CSR artifact length does not match its header";
        return false;
    }
    return true;
}

std::string validateSnapshot(const ConstraintTreeCsrSnapshot& snapshot) {
    const auto& row_ptr    = snapshot.rowPtr();
    const auto& col_idx    = snapshot.colIdx();
    const auto& next_state = snapshot.nextState();
    if (row_ptr.size() < 2 || col_idx.empty() || col_idx.size() != next_state.size()) {
        return "CSR arrays must not be empty and edge arrays must have equal lengths";
    }
    if (row_ptr.front() != 0 || row_ptr.back() != static_cast<int32_t>(col_idx.size())) {
        return "CSR row_ptr boundaries are invalid";
    }

    uint64_t      terminal_edges = 0;
    const int32_t state_count    = static_cast<int32_t>(snapshot.stateCount());
    for (int32_t state = 0; state < state_count; ++state) {
        const int32_t begin = row_ptr[state];
        const int32_t end   = row_ptr[state + 1];
        if (begin < 0 || end <= begin || end > static_cast<int32_t>(col_idx.size())) {
            return "CSR row_ptr must be increasing and every state must have an outgoing edge";
        }
        int32_t previous_token = -1;
        for (int32_t edge = begin; edge < end; ++edge) {
            const int32_t token = col_idx[edge];
            const int32_t next  = next_state[edge];
            if (token < 0 || token <= previous_token || token == snapshot.startTokenId()) {
                return "CSR candidate rows must contain sorted unique non-negative token ids";
            }
            if (token == snapshot.endTokenId()) {
                if (next != kTerminalState) {
                    return "CSR end-token edge must point to the terminal state";
                }
                terminal_edges++;
            } else if (next < 0 || next >= state_count) {
                return "CSR non-terminal edge points to an invalid state";
            }
            previous_token = token;
        }
    }
    if (terminal_edges != snapshot.sidCount()) {
        return "CSR terminal edge count does not match sid_count";
    }
    return {};
}

torch::Tensor upload(const std::vector<int32_t>& values, int device_id) {
    auto host =
        torch::from_blob(const_cast<int32_t*>(values.data()), {static_cast<int64_t>(values.size())}, torch::kInt32);
    return host.to(torch::Device(torch::kCUDA, device_id));
}

}  // namespace

int32_t ConstraintTreeCsrSnapshot::transition(int32_t state, int32_t token) const {
    if (state < 0 || static_cast<size_t>(state + 1) >= row_ptr_.size()) {
        return INVALID_TRANSITION;
    }
    const auto begin = col_idx_.begin() + row_ptr_[state];
    const auto end   = col_idx_.begin() + row_ptr_[state + 1];
    const auto found = std::lower_bound(begin, end, token);
    if (found == end || *found != token) {
        return INVALID_TRANSITION;
    }
    return next_state_[static_cast<size_t>(found - col_idx_.begin())];
}

const char* constraintTreeCsrUpdateCodeName(ConstraintTreeCsrUpdateCode code) {
    switch (code) {
        case ConstraintTreeCsrUpdateCode::UPDATED:
            return "updated";
        case ConstraintTreeCsrUpdateCode::ALREADY_CURRENT:
            return "already_current";
        case ConstraintTreeCsrUpdateCode::STALE_VERSION:
            return "stale_version";
        case ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT:
            return "invalid_artifact";
        case ConstraintTreeCsrUpdateCode::DEVICE_ERROR:
            return "device_error";
        case ConstraintTreeCsrUpdateCode::RESOURCE_ERROR:
            return "resource_error";
    }
    return "unknown";
}

std::shared_ptr<ConstraintTreeCsrManager> ConstraintTreeCsrManager::instance() {
    static auto singleton = std::shared_ptr<ConstraintTreeCsrManager>(new ConstraintTreeCsrManager());
    return singleton;
}

ConstraintTreeCsrSnapshotPtr ConstraintTreeCsrManager::snapshot() const {
    return std::atomic_load_explicit(&snapshot_, std::memory_order_acquire);
}

uint64_t ConstraintTreeCsrManager::currentVersion() const {
    const auto current = snapshot();
    return current ? current->version() : 0;
}

ConstraintTreeCsrUpdateResult ConstraintTreeCsrManager::peekVersion(const std::string& artifact,
                                                                    uint64_t&          version,
                                                                    std::string*       mapping_fingerprint,
                                                                    std::string*       content_sha256) {
    WireHeader  header{};
    std::string error;
    if (!parseHeader(artifact, header, error, true)) {
        return {ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT, 0, std::move(error)};
    }
    version = header.version;
    if (mapping_fingerprint) {
        *mapping_fingerprint = header.mapping_fingerprint;
    }
    if (content_sha256) {
        *content_sha256 = header.content_sha256;
    }
    return {ConstraintTreeCsrUpdateCode::UPDATED, version, "CSR header is valid"};
}

ConstraintTreeCsrUpdateResult ConstraintTreeCsrManager::updateFromBinary(
    const std::string& artifact, int device_id, const std::string& expected_mapping_fingerprint) {
    class ViewBuffer: public std::streambuf {
    public:
        explicit ViewBuffer(const std::string& value) {
            auto* begin = const_cast<char*>(value.data());
            setg(begin, begin, begin + value.size());
        }
    } buffer(artifact);
    std::istream input(&buffer);
    return updateFromStream(input, artifact.size(), device_id, expected_mapping_fingerprint);
}

ConstraintTreeCsrUpdateResult ConstraintTreeCsrManager::peekFile(const std::string& path,
                                                                 uint64_t&          version,
                                                                 std::string*       mapping_fingerprint,
                                                                 std::string*       content_sha256) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        return {ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT, 0, "cannot open CSR file"};
    }
    auto length = input.tellg();
    if (length < 0) {
        return {ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT, 0, "cannot size CSR file"};
    }
    input.seekg(0);
    WireHeader  header{};
    std::string error;
    if (!readHeader(input, static_cast<uint64_t>(length), header, error)) {
        return {ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT, 0, error};
    }
    version = header.version;
    if (mapping_fingerprint) {
        *mapping_fingerprint = header.mapping_fingerprint;
    }
    if (content_sha256) {
        *content_sha256 = header.content_sha256;
    }
    return {ConstraintTreeCsrUpdateCode::UPDATED, version, "CSR file header is valid"};
}

ConstraintTreeCsrUpdateResult ConstraintTreeCsrManager::updateFromFile(
    const std::string& path, int device_id, const std::string& expected_mapping_fingerprint) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        return {ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT, currentVersion(), "cannot open CSR file"};
    }
    auto length = input.tellg();
    if (length < 0) {
        return {ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT, currentVersion(), "cannot size CSR file"};
    }
    input.seekg(0);
    return updateFromStream(input, static_cast<uint64_t>(length), device_id, expected_mapping_fingerprint);
}

ConstraintTreeCsrUpdateResult ConstraintTreeCsrManager::updateFromStream(
    std::istream& input, uint64_t length, int device_id, const std::string& expected_mapping_fingerprint) {
    WireHeader  header{};
    std::string error;
    if (!readHeader(input, length, header, error)) {
        return {ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT, currentVersion(), std::move(error)};
    }
    if (header.mapping_fingerprint != expected_mapping_fingerprint) {
        return {
            ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT, currentVersion(), "Worker SID mapping fingerprint mismatch"};
    }

    const auto active = snapshot();
    if (active && header.version < active->version()) {
        return {ConstraintTreeCsrUpdateCode::STALE_VERSION, active->version(), "a newer CSR tree is already active"};
    }
    if (active && header.version == active->version()) {
        if (header.mapping_fingerprint != active->mappingFingerprint()
            || header.content_sha256 != active->contentSha256()) {
            return {ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT,
                    active->version(),
                    "same CSR version has different content or mapping"};
        }
        return {ConstraintTreeCsrUpdateCode::ALREADY_CURRENT, active->version(), "CSR tree version is already active"};
    }

    std::shared_ptr<ConstraintTreeCsrSnapshot> next;
    try {
        next                       = std::make_shared<ConstraintTreeCsrSnapshot>();
        next->version_             = header.version;
        next->mapping_fingerprint_ = header.mapping_fingerprint;
        next->content_sha256_      = header.content_sha256;
        next->start_token_id_      = header.start_token_id;
        next->end_token_id_        = header.end_token_id;
        next->sid_count_           = header.sid_count;
        next->row_ptr_.resize(static_cast<size_t>(header.state_count) + 1);
        next->col_idx_.resize(header.edge_count);
        next->next_state_.resize(header.edge_count);
        readVector(input, next->row_ptr_);
        readVector(input, next->col_idx_);
        readVector(input, next->next_state_);
    } catch (const std::bad_alloc&) {
        return {
            ConstraintTreeCsrUpdateCode::RESOURCE_ERROR, currentVersion(), "insufficient host memory for CSR snapshot"};
    } catch (const std::exception& e) {
        return {ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT, currentVersion(), e.what()};
    }

    error = validateSnapshot(*next);
    if (!error.empty()) {
        return {ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT, currentVersion(), std::move(error)};
    }

    for (size_t state = 0; state < next->stateCount(); ++state) {
        const auto begin = next->row_ptr_[state];
        if (next->row_ptr_[state + 1] == begin + 1 && next->col_idx_[begin] == next->end_token_id_) {
            next->terminal_mask_state_ = static_cast<int32_t>(state);
            break;
        }
    }
    if (next->terminal_mask_state_ < 0) {
        return {
            ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT, currentVersion(), "CSR trie must have an EOS-only leaf row"};
    }

    if (device_id >= 0) {
        try {
            setCurrentThreadDeviceIfNeeded(device_id);
            next->device_row_ptr_ = upload(next->row_ptr_, device_id);
            next->device_col_idx_ = upload(next->col_idx_, device_id);
            // State transitions run on the host, so next_state intentionally
            // stays in host memory. Do not spend one extra int32 per edge in VRAM.
            // Do not publish until both immutable GPU mask buffers are ready.
#if USING_CUDA || USING_ROCM
            cuda_graph::graphGetCurrentStream().synchronize();
#endif
        } catch (const std::exception& e) {
            return {ConstraintTreeCsrUpdateCode::DEVICE_ERROR,
                    currentVersion(),
                    std::string("failed to upload CSR buffers: ") + e.what()};
        }
    }

    std::lock_guard<std::mutex> lock(update_mutex_);
    const auto                  current = snapshot();
    if (current && header.version < current->version()) {
        return {ConstraintTreeCsrUpdateCode::STALE_VERSION, current->version(), "a newer CSR tree is already active"};
    }
    if (current && header.version == current->version()) {
        if (header.mapping_fingerprint != current->mappingFingerprint()
            || header.content_sha256 != current->contentSha256()) {
            return {ConstraintTreeCsrUpdateCode::INVALID_ARTIFACT,
                    current->version(),
                    "same CSR version has different content or mapping"};
        }
        return {ConstraintTreeCsrUpdateCode::ALREADY_CURRENT, current->version(), "CSR tree version is already active"};
    }
    const auto activated = ConstraintTreeCsrSnapshotPtr(std::move(next));
    std::atomic_store_explicit(&snapshot_, activated, std::memory_order_release);
    RTP_LLM_LOG_INFO(
        "activated CSR constraint tree version=[%llu], states=[%zu], edges=[%zu], sids=[%llu], device=[%d]",
        static_cast<unsigned long long>(header.version),
        activated->stateCount(),
        activated->edgeCount(),
        static_cast<unsigned long long>(header.sid_count),
        device_id >= 0);
    return {ConstraintTreeCsrUpdateCode::UPDATED, header.version, "CSR tree activated"};
}

}  // namespace rtp_llm
