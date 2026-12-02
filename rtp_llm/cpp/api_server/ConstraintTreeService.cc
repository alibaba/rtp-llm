#include "rtp_llm/cpp/api_server/ConstraintTreeService.h"

#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <array>
#include <cstring>
#include <cstdlib>
#include <cerrno>
#include <filesystem>
#include <limits>
#include <unistd.h>

#include "autil/legacy/jsonizable.h"
#include "rtp_llm/cpp/utils/DevicePin.h"
#include "rtp_llm/cpp/models/logits_processor/ConstraintTreeCsr.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace {

class ConstraintTreeUpdateResponse: public autil::legacy::Jsonizable {
public:
    std::string status;
    uint64_t    version           = 0;
    uint64_t    requested_version = 0;
    std::string message;
    bool        initialized    = false;
    uint64_t    prefix_count   = 0;
    uint64_t    edge_count     = 0;
    uint64_t    received_bytes = 0;
    std::string mapping_fingerprint;
    std::string content_sha256;

    void Jsonize(autil::legacy::Jsonizable::JsonWrapper& json) override {
        json.Jsonize("status", status, status);
        json.Jsonize("version", version, version);
        json.Jsonize("requested_version", requested_version, requested_version);
        json.Jsonize("message", message, message);
        json.Jsonize("initialized", initialized, initialized);
        json.Jsonize("prefix_count", prefix_count, prefix_count);
        json.Jsonize("edge_count", edge_count, edge_count);
        json.Jsonize("received_bytes", received_bytes, received_bytes);
        json.Jsonize("mapping_fingerprint", mapping_fingerprint, mapping_fingerprint);
        json.Jsonize("content_sha256", content_sha256, content_sha256);
    }
};

void prepareJsonResponse(const std::unique_ptr<http_server::HttpResponseWriter>& writer) {
    writer->SetWriteType(http_server::HttpResponseWriter::WriteType::Normal);
    writer->AddHeader("Content-Type", "application/json");
}

ConstraintTreeUpdateResponse makeResponse(std::string status, uint64_t requested_version, std::string message) {
    const auto snapshot = ConstraintTreeCsrManager::instance()->snapshot();

    ConstraintTreeUpdateResponse response;
    response.status              = std::move(status);
    response.requested_version   = requested_version;
    response.message             = std::move(message);
    response.initialized         = snapshot != nullptr;
    response.version             = snapshot ? snapshot->version() : 0;
    response.prefix_count        = snapshot ? snapshot->stateCount() : 0;
    response.edge_count          = snapshot ? snapshot->edgeCount() : 0;
    response.mapping_fingerprint = snapshot ? snapshot->mappingFingerprint() : "";
    response.content_sha256      = snapshot ? snapshot->contentSha256() : "";
    return response;
}

}  // namespace

ConstraintTreeService::ConstraintTreeService(int device_id, std::string mapping_json):
    latest_requested_version_(ConstraintTreeCsrManager::instance()->currentVersion()),
    mapping_json_(std::move(mapping_json)),
    device_id_(device_id) {
    // Tokenizer access happened before this service was created. HTTP/background
    // threads only read an immutable manifest and never acquire the Python GIL.
    class MappingStatus: public autil::legacy::Jsonizable {
    public:
        std::string mapping_fingerprint;
        int         vocab_size = 0, start_token_id = 0, end_token_id = 0;
        void        Jsonize(autil::legacy::Jsonizable::JsonWrapper& json) override {
            json.Jsonize("mapping_fingerprint", mapping_fingerprint, mapping_fingerprint);
            json.Jsonize("vocab_size", vocab_size, vocab_size);
            json.Jsonize("start_token_id", start_token_id, start_token_id);
            json.Jsonize("end_token_id", end_token_id, end_token_id);
        }
    } mapping;
    autil::legacy::FromJsonString(mapping, mapping_json_);
    mapping_fingerprint_ = mapping.mapping_fingerprint;
    mapping_status_json_ = autil::legacy::ToJsonString(mapping, true);
    update_thread_       = std::thread([this]() { updateLoop(); });
}

void ConstraintTreeService::constraintTreeMapping(const std::unique_ptr<http_server::HttpResponseWriter>& writer,
                                                  bool                                                    full) {
    prepareJsonResponse(writer);
    if (mapping_fingerprint_.empty()) {
        writer->SetStatus(503, "Service Unavailable");
        writer->Write("{\"error\":\"Worker has no SID codebook mapping\"}");
        return;
    }
    writer->Write(full ? mapping_json_ : mapping_status_json_);
}

ConstraintTreeService::~ConstraintTreeService() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        clearUpload();
        pending_update_.reset();
    }
    condition_.notify_one();
    if (update_thread_.joinable()) {
        update_thread_.join();
    }
}

void ConstraintTreeService::updateConstraintTree(const std::unique_ptr<http_server::HttpResponseWriter>& writer,
                                                 const http_server::HttpRequest&                         request) {
    prepareJsonResponse(writer);
    std::string body              = request.GetBody();
    uint64_t    requested_version = 0;
    std::string requested_mapping, requested_content;
    const auto  header_result =
        ConstraintTreeCsrManager::peekVersion(body, requested_version, &requested_mapping, &requested_content);
    if (!header_result.ok()) {
        writer->SetStatus(400, "Bad Request");
        writer->Write(autil::legacy::ToJsonString(makeResponse("invalid_request", 0, header_result.message), true));
        return;
    }
    if (requested_mapping != mapping_fingerprint_) {
        writer->SetStatus(409, "Conflict");
        writer->Write(autil::legacy::ToJsonString(
            makeResponse("mapping_mismatch", requested_version, "Worker SID mapping fingerprint mismatch"), true));
        return;
    }

    const auto     active         = ConstraintTreeCsrManager::instance()->snapshot();
    const uint64_t active_version = active ? active->version() : 0;
    std::string    response_status;
    std::string    response_message;
    int            response_code = 200;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (requested_version < active_version || requested_version < latest_requested_version_) {
            response_status  = "stale_version";
            response_message = "a newer tree version is active or already queued";
            response_code    = 409;
        } else if (requested_version == latest_requested_version_ && !latest_requested_content_sha256_.empty()
                   && requested_content != latest_requested_content_sha256_) {
            response_status  = "version_conflict";
            response_message = "same version has different content";
            response_code    = 409;
        } else if (requested_version == active_version) {
            const bool same = active && active->mappingFingerprint() == requested_mapping
                              && active->contentSha256() == requested_content;
            response_status  = same ? "already_current" : "version_conflict";
            response_message = same ? "tree version is already active" : "same version has different content";
            response_code    = same ? 200 : 409;
        } else if (requested_version == latest_requested_version_
                   && (update_state_ == "queued" || update_state_ == "loading")) {
            const bool same = latest_requested_content_sha256_ == requested_content;
            response_status = same ? "already_accepted" : "version_conflict";
            response_message =
                same ? "tree version is already queued or loading" : "same version has different content";
            response_code = same ? 200 : 409;
        } else {
            latest_requested_version_        = requested_version;
            latest_requested_content_sha256_ = requested_content;
            pending_update_                  = PendingUpdate{requested_version, std::move(body), "", nullptr};
            update_state_                    = "queued";
            update_message_                  = "tree update queued";
            response_status                  = "accepted";
            response_message                 = "tree update accepted for background loading";
        }
    }

    if (response_code != 200) {
        writer->SetStatus(response_code, "Conflict");
    }
    writer->Write(
        autil::legacy::ToJsonString(makeResponse(response_status, requested_version, response_message), true));
    if (response_status == "accepted") {
        condition_.notify_one();
    }
}

void ConstraintTreeService::clearUpload() {
    if (upload_) {
        upload_.reset();
    }
}

void ConstraintTreeService::updateConstraintTreeChunk(const std::unique_ptr<http_server::HttpResponseWriter>& writer,
                                                      const http_server::HttpRequest&                         request) {
    prepareJsonResponse(writer);
    const auto body = request.GetBody();
    const auto u32  = [](const char* p) {
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            value |= static_cast<uint32_t>(static_cast<unsigned char>(p[i])) << (8 * i);
        }
        return value;
    };
    const auto u64 = [&u32](const char* p) {
        return static_cast<uint64_t>(u32(p)) | (static_cast<uint64_t>(u32(p + 4)) << 32);
    };
    uint64_t version = 0;
    auto     respond = [&](int code, const std::string& state, const std::string& message, uint64_t received = 0) {
        if (code != 200) {
            writer->SetStatus(code, code == 400 ? "Bad Request" : "Conflict");
        }
        auto response           = makeResponse(state, version, message);
        response.received_bytes = received;
        writer->Write(autil::legacy::ToJsonString(response, true));
    };
    constexpr size_t header_size = 176;
    constexpr size_t max_chunk   = 16 * 1024 * 1024;
    if (body.size() < header_size || body.size() > header_size + max_chunk
        || std::memcmp(body.data(), "RTPCSC01", 8) != 0 || u32(body.data() + 8) != 1
        || u32(body.data() + 12) != header_size) {
        respond(400, "invalid_request", "invalid CSR chunk envelope");
        return;
    }
    version                 = u64(body.data() + 16);
    const uint64_t    total = u64(body.data() + 24), offset = u64(body.data() + 32);
    const uint32_t    count = u32(body.data() + 40), expected_crc = u32(body.data() + 44);
    const std::string mapping = body.substr(48, 64), content = body.substr(112, 64);
    const uint64_t    max_total = 176ULL + 4ULL * (3ULL * std::numeric_limits<int32_t>::max() + 1);
    auto              hex       = [](const std::string& value) {
        for (char c : value) {
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
                return false;
            }
        }
        return true;
    };
    if (!version || total < header_size || total > max_total || count == 0 || count != body.size() - header_size
        || offset > total || count > total - offset || !hex(mapping) || !hex(content)) {
        respond(400, "invalid_request", "invalid CSR chunk bounds or identity");
        return;
    }
    if (mapping != mapping_fingerprint_) {
        respond(409, "mapping_mismatch", "Worker SID mapping fingerprint mismatch");
        return;
    }
    static const auto crc_table = [] {
        std::array<uint32_t, 256> table{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t value = i;
            for (int bit = 0; bit < 8; ++bit) {
                value = (value >> 1) ^ ((value & 1) ? 0xedb88320U : 0);
            }
            table[i] = value;
        }
        return table;
    }();
    uint32_t crc = 0xffffffffU;
    for (size_t i = header_size; i < body.size(); ++i) {
        crc = (crc >> 8) ^ crc_table[(crc ^ static_cast<unsigned char>(body[i])) & 255];
    }
    if ((crc ^ 0xffffffffU) != expected_crc) {
        respond(400, "invalid_request", "CSR chunk checksum mismatch");
        return;
    }

    bool accepted = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto                  active = ConstraintTreeCsrManager::instance()->snapshot();
        if (stopping_ || version < latest_requested_version_ || (active && version < active->version())) {
            respond(409, "stale_version", "a newer CSR version is active or requested");
            return;
        }
        if (version == latest_requested_version_ && !latest_requested_content_sha256_.empty()
            && content != latest_requested_content_sha256_) {
            respond(409, "version_conflict", "same version has different content");
            return;
        }
        if (active && version == active->version()) {
            if (active->contentSha256() != content || active->mappingFingerprint() != mapping) {
                respond(409, "version_conflict", "same version has different content or mapping");
                return;
            }
            respond(200, "already_current", "tree already active", total);
            return;
        }
        if (version == latest_requested_version_ && (update_state_ == "queued" || update_state_ == "loading")) {
            respond(200, "already_accepted", "tree is queued or loading", total);
            return;
        }
        if (upload_ && upload_->version > version) {
            respond(409, "stale_version", "a newer upload is in progress");
            return;
        }
        if (upload_ && upload_->version == version
            && (upload_->total != total || upload_->mapping != mapping || upload_->content != content)) {
            respond(409, "version_conflict", "upload identity changed");
            return;
        }
        try {
            if (!upload_ || upload_->version != version) {
                if (offset != 0) {
                    respond(200, "uploading", "restart upload at offset zero", 0);
                    return;
                }
                clearUpload();
                const char*       configured = std::getenv("CONSTRAINT_TREE_CACHE_DIR");
                const std::string directory  = configured ? configured : "/tmp/rtp-constraint-tree";
                std::filesystem::create_directories(directory);
                std::string path = directory + "/upload-XXXXXX";
                int         fd   = ::mkstemp(path.data());
                if (fd < 0) {
                    throw std::runtime_error("cannot create CSR staging file");
                }
                // No named multi-GiB file survives SIGKILL/OOM. The pending
                // loader retains the descriptor and reopens it through procfs.
                if (::unlink(path.c_str()) != 0) {
                    ::close(fd);
                    throw std::runtime_error("cannot unlink CSR staging file");
                }
                auto descriptor = std::shared_ptr<int>(new int(fd), [](int* value) {
                    ::close(*value);
                    delete value;
                });
                upload_         = Upload{version,
                                 total,
                                 0,
                                 mapping,
                                 content,
                                 "/proc/self/fd/" + std::to_string(fd),
                                 fd,
                                 std::move(descriptor)};
            }
            auto& upload = *upload_;
            if (offset > upload.received) {
                respond(200, "uploading", "resume at received_bytes", upload.received);
                return;
            }
            if (offset < upload.received) {
                if (count > upload.received - offset) {
                    respond(409, "invalid_request", "overlapping CSR chunk");
                    return;
                }
                std::array<char, 64 * 1024> previous;
                size_t                      compared = 0;
                while (compared < count) {
                    const size_t amount = std::min(previous.size(), static_cast<size_t>(count) - compared);
                    const auto   n = ::pread(upload.fd, previous.data(), amount, static_cast<off_t>(offset + compared));
                    if (n < 0 && errno == EINTR) {
                        continue;
                    }
                    if (n <= 0 || std::memcmp(previous.data(), body.data() + header_size + compared, n) != 0) {
                        respond(409, "version_conflict", "retried CSR chunk has different bytes");
                        return;
                    }
                    compared += static_cast<size_t>(n);
                }
            } else {
                size_t written = 0;
                while (written < count) {
                    const auto n = ::pwrite(upload.fd,
                                            body.data() + header_size + written,
                                            count - written,
                                            static_cast<off_t>(offset + written));
                    if (n < 0 && errno == EINTR) {
                        continue;
                    }
                    if (n <= 0) {
                        throw std::runtime_error("cannot write CSR staging file (check free disk space)");
                    }
                    written += static_cast<size_t>(n);
                }
                upload.received += count;
            }
            if (upload.received != total) {
                respond(200, "uploading", "CSR chunk stored", upload.received);
                return;
            }
            uint64_t    file_version = 0;
            std::string file_mapping, file_content;
            auto header = ConstraintTreeCsrManager::peekFile(upload.path, file_version, &file_mapping, &file_content);
            if (!header.ok() || file_version != version || file_mapping != mapping || file_content != content) {
                clearUpload();
                respond(400, "invalid_request", "assembled CSR header or identity is invalid");
                return;
            }
            pending_update_ = PendingUpdate{version, "", upload.path, upload.file_descriptor};
            upload_.reset();
            latest_requested_version_        = version;
            latest_requested_content_sha256_ = content;
            update_state_                    = "queued";
            update_message_                  = "assembled CSR file queued for validation and loading";
            accepted                         = true;
            respond(200, "accepted", update_message_, total);
        } catch (const std::exception& e) {
            clearUpload();
            respond(500, "resource_error", e.what());
            return;
        }
    }
    if (accepted) {
        condition_.notify_one();
    }
}

void ConstraintTreeService::constraintTreeStatus(const std::unique_ptr<http_server::HttpResponseWriter>& writer,
                                                 const http_server::HttpRequest&) {
    prepareJsonResponse(writer);
    std::string status;
    std::string message;
    uint64_t    requested_version;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        status            = update_state_;
        message           = update_message_;
        requested_version = latest_requested_version_;
    }
    if (status == "idle" && ConstraintTreeCsrManager::instance()->snapshot()) {
        status  = "ready";
        message = "constraint tree is ready";
    }
    writer->Write(autil::legacy::ToJsonString(makeResponse(status, requested_version, message), true));
}

void ConstraintTreeService::updateLoop() {
    while (true) {
        PendingUpdate update;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            condition_.wait(lock, [this]() { return stopping_ || pending_update_.has_value(); });
            if (stopping_) {
                return;
            }
            update = std::move(*pending_update_);
            pending_update_.reset();
            update_state_   = "loading";
            update_message_ = "parsing and loading constraint tree snapshot";
        }

        ConstraintTreeCsrUpdateResult result;
        try {
            // The loader owns a dedicated thread. CUDA/ROCm device selection and
            // the framework's current stream are thread-local, so initialize them
            // here before allocating or copying device buffers.
            if (device_id_ >= 0) {
                setCurrentThreadDeviceIfNeeded(device_id_);
            }
            result = update.file_path.empty() ? ConstraintTreeCsrManager::instance()->updateFromBinary(
                                                    update.body, device_id_, mapping_fingerprint_) :
                                                ConstraintTreeCsrManager::instance()->updateFromFile(
                                                    update.file_path, device_id_, mapping_fingerprint_);
        } catch (const std::exception& e) {
            result = {ConstraintTreeCsrUpdateCode::RESOURCE_ERROR,
                      ConstraintTreeCsrManager::instance()->currentVersion(),
                      std::string("unexpected CSR load failure: ") + e.what()};
        } catch (...) {
            result = {ConstraintTreeCsrUpdateCode::RESOURCE_ERROR,
                      ConstraintTreeCsrManager::instance()->currentVersion(),
                      "unexpected non-standard CSR load failure"};
        }
        update.body.clear();
        update.body.shrink_to_fit();
        update.file_descriptor.reset();

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (pending_update_.has_value()) {
                update_state_   = "queued";
                update_message_ = "a newer tree update is queued";
            } else if (result.ok()) {
                update_state_   = "ready";
                update_message_ = result.message;
            } else if (result.code == ConstraintTreeCsrUpdateCode::STALE_VERSION) {
                update_state_   = "stale_version";
                update_message_ = result.message;
            } else {
                update_state_   = "failed";
                update_message_ = result.message;
            }
        }
        RTP_LLM_LOG_INFO(
            "constraint tree background update finished requested_version=[%llu], active_version=[%llu], status=[%s]",
            static_cast<unsigned long long>(update.version),
            static_cast<unsigned long long>(result.current_version),
            constraintTreeCsrUpdateCodeName(result.code));
    }
}

}  // namespace rtp_llm
