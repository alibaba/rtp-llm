#include "autil/Log.h"
#include "rtp_llm/cpp/cache/BlockInfo.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferBackendConfig.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferBackendFactory.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/Types.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcKVCacheSender.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

#if USING_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstdint>
#include <cstring>
#include <future>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

uint64_t expectedKvWord(size_t block_idx, size_t word_idx) {
    return 0x5A00000000000000ULL ^ (static_cast<uint64_t>(block_idx) * 0x9E3779B97F4A7C15ULL)
           ^ (static_cast<uint64_t>(word_idx) * 0xBF58476D1CE4E5B9ULL);
}

uint64_t expectedLinearWord(size_t word_idx) {
    return 0xA500000000000000ULL ^ (static_cast<uint64_t>(word_idx) * 0x94D049BB133111EBULL);
}

bool writeAll(int fd, const std::string& msg) {
    size_t sent = 0;
    while (sent < msg.size()) {
        ssize_t n = write(fd, msg.data() + sent, msg.size() - sent);
        if (n <= 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool readLineFd(int fd, std::string* out) {
    out->clear();
    char ch = 0;
    while (true) {
        ssize_t n = read(fd, &ch, 1);
        if (n <= 0) {
            return !out->empty();
        }
        if (ch == '\n') {
            return true;
        }
        out->push_back(ch);
    }
}

}  // namespace

int main(int argc, char** argv) {
    rtp_llm::initKmonitorFactory();
    int    device         = 0;
    size_t kv_blocks      = 16;
    size_t kv_block_bytes = 4096;
    size_t linear_bytes   = 8192;
    int    ctl_rd_fd      = -1;
    int    ctl_wr_fd      = -1;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const std::string val = argv[i + 1];
        if (key == "--device") {
            device = std::stoi(val);
        } else if (key == "--kv_blocks") {
            kv_blocks = static_cast<size_t>(std::stoull(val));
        } else if (key == "--kv_block_bytes") {
            kv_block_bytes = static_cast<size_t>(std::stoull(val));
        } else if (key == "--linear_bytes") {
            linear_bytes = static_cast<size_t>(std::stoull(val));
        } else if (key == "--ctl_rd_fd") {
            ctl_rd_fd = std::stoi(val);
        } else if (key == "--ctl_wr_fd") {
            ctl_wr_fd = std::stoi(val);
        }
    }

    if (ctl_rd_fd < 0 || ctl_wr_fd < 0) {
        std::cerr << "missing --ctl_rd_fd / --ctl_wr_fd\n";
        return 2;
    }

#if !USING_CUDA
    std::cerr << "cuda_ipc_peer_helper built without USING_CUDA\n";
    rtp_llm::stopKmonitorFactory();
    return 1;
#else
    if (cudaSetDevice(device) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) {
        std::cerr << "cudaSetDevice failed for device=" << device << "\n";
        return 3;
    }

    const size_t kv_pool_bytes = kv_blocks * kv_block_bytes;
    void*        kv_pool_dev   = nullptr;
    void*        lin_pool_dev  = nullptr;
    if (cudaMalloc(&kv_pool_dev, kv_pool_bytes) != cudaSuccess
        || cudaMalloc(&lin_pool_dev, linear_bytes) != cudaSuccess) {
        std::cerr << "cudaMalloc failed\n";
        return 4;
    }

    // Populate deterministic test patterns for all Full KV blocks + Linear (SSM+Conv) tail block.
    std::vector<uint64_t> kv_host(kv_pool_bytes / sizeof(uint64_t));
    const size_t          words_per_kv = kv_block_bytes / sizeof(uint64_t);
    for (size_t b = 0; b < kv_blocks; ++b) {
        for (size_t w = 0; w < words_per_kv; ++w) {
            kv_host[b * words_per_kv + w] = expectedKvWord(b, w);
        }
    }
    std::vector<uint64_t> lin_host(linear_bytes / sizeof(uint64_t));
    for (size_t w = 0; w < lin_host.size(); ++w) {
        lin_host[w] = expectedLinearWord(w);
    }

    if (cudaMemcpy(kv_pool_dev, kv_host.data(), kv_pool_bytes, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemcpy(lin_pool_dev, lin_host.data(), linear_bytes, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaDeviceSynchronize() != cudaSuccess) {
        std::cerr << "cudaMemcpy H2D failed\n";
        return 5;
    }

    rtp_llm::transfer::TransferBackendConfig cfg;
    cfg.cache_store_cuda_ipc_mode = true;
    cfg.messager_io_thread_count  = 2;
    auto pair = rtp_llm::transfer::createTransferBackend(
        rtp_llm::transfer::TransferBackend::kCudaIpc, cfg, rtp_llm::transfer::TransferBackendRole::kSender);
    auto* ipc_sender = dynamic_cast<rtp_llm::transfer::cuda_ipc::CudaIpcKVCacheSender*>(pair.sender.get());
    if (!pair.sender || !ipc_sender) {
        std::cerr << "createTransferBackend(kCudaIpc) failed\n";
        return 6;
    }

    rtp_llm::BlockInfo kv_reg{true, device, 0, kv_pool_dev, kv_pool_bytes};
    rtp_llm::BlockInfo lin_reg{true, device, 0, lin_pool_dev, linear_bytes};
    if (!pair.sender->regMem(kv_reg, kv_block_bytes) || !pair.sender->regMem(lin_reg, linear_bytes)) {
        std::cerr << "regMem failed\n";
        return 7;
    }

    const auto exported = ipc_sender->exportPoolHandles();
    {
        std::ostringstream oss;
        oss << "READY " << exported.size() << " " << getpid() << "\n";
        if (!writeAll(ctl_wr_fd, oss.str())) {
            return 8;
        }
    }

    std::string line;
    while (readLineFd(ctl_rd_fd, &line)) {
        if (line == "EXIT") {
            break;
        }
        std::istringstream iss(line);
        std::string        cmd;
        std::string        unique_key;
        std::string        ip;
        uint32_t           port = 0;
        iss >> cmd >> unique_key >> ip >> port;
        if (cmd != "GO" || unique_key.empty() || ip.empty() || port == 0) {
            writeAll(ctl_wr_fd, "DONE -1 0\n");
            continue;
        }

        rtp_llm::transfer::SendRequest req;
        req.ip          = ip;
        req.port        = port;
        req.unique_key  = unique_key;
        req.deadline_ms = rtp_llm::currentTimeMs() + 30000;
        req.timeout_ms  = 30000;

        for (size_t b = 0; b < kv_blocks; ++b) {
            auto kbi = std::make_shared<rtp_llm::transfer::KeyBlockInfo>();
            kbi->cache_key = static_cast<int64_t>(b);
            void* ptr      = static_cast<char*>(kv_pool_dev) + b * kv_block_bytes;
            kbi->blocks.push_back(rtp_llm::BlockInfo{true, device, 0, ptr, kv_block_bytes});
            req.block_info[static_cast<int64_t>(b)] = kbi;
        }
        // Append the 1 Linear tail block (SSM + Conv contiguous state block).
        {
            auto kbi       = std::make_shared<rtp_llm::transfer::KeyBlockInfo>();
            kbi->cache_key = static_cast<int64_t>(kv_blocks);
            kbi->blocks.push_back(rtp_llm::BlockInfo{true, device, 0, lin_pool_dev, linear_bytes});
            req.block_info[static_cast<int64_t>(kv_blocks)] = kbi;
        }

        const int64_t                       t0   = rtp_llm::currentTimeUs();
        rtp_llm::transfer::TransferErrorCode code = rtp_llm::transfer::TransferErrorCode::UNKNOWN;
        std::promise<void>                   done_promise;
        auto                                 fut = done_promise.get_future();
        pair.sender->send(req, [&](rtp_llm::transfer::TransferErrorCode ec, const std::string& msg) {
            if (ec != rtp_llm::transfer::TransferErrorCode::OK) {
                std::cerr << "sender error: " << msg << "\n";
            }
            code = ec;
            done_promise.set_value();
        });
        fut.wait();
        const int64_t elapsed_us = rtp_llm::currentTimeUs() - t0;

        std::ostringstream resp;
        resp << "DONE " << static_cast<int>(code) << " " << elapsed_us << "\n";
        if (!writeAll(ctl_wr_fd, resp.str())) {
            break;
        }
    }

    pair.sender.reset();
    (void)cudaFree(kv_pool_dev);
    (void)cudaFree(lin_pool_dev);
    writeAll(ctl_wr_fd, "BYE\n");
    rtp_llm::stopKmonitorFactory();
    return 0;
#endif
}
