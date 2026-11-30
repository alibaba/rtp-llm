#include <gtest/gtest.h>

#include "autil/NetUtil.h"
#include "rtp_llm/cpp/cache/BlockInfo.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferBackendConfig.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferBackendFactory.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/Types.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcKVCacheReceiver.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcKVCacheSender.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcRegionManager.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

#if USING_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace rtp_llm {
namespace transfer {
namespace cuda_ipc {
namespace {

uint64_t expectedKvWord(size_t block_idx, size_t word_idx) {
    return 0x5A00000000000000ULL ^ (static_cast<uint64_t>(block_idx) * 0x9E3779B97F4A7C15ULL)
           ^ (static_cast<uint64_t>(word_idx) * 0xBF58476D1CE4E5B9ULL);
}

uint64_t expectedLinearWord(size_t word_idx) {
    return 0xA500000000000000ULL ^ (static_cast<uint64_t>(word_idx) * 0x94D049BB133111EBULL);
}

bool fileExistsAndExecutable(const std::string& path) {
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & S_IXUSR);
}

std::string findPeerHelperBinary() {
    std::vector<std::string> candidates;
    char                     exe_buf[4096] = {};
    const ssize_t            len           = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (len > 0) {
        std::string exe_path(exe_buf, static_cast<size_t>(len));
        const auto  slash = exe_path.rfind('/');
        if (slash != std::string::npos) {
            candidates.push_back(exe_path.substr(0, slash + 1) + "cuda_ipc_peer_helper");
        }
        candidates.push_back(
            exe_path + ".runfiles/rtp_llm/rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/test/cuda_ipc_peer_helper");
        candidates.push_back(exe_path
                             + ".runfiles/__main__/rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/test/"
                               "cuda_ipc_peer_helper");
    }
    if (const char* srcdir = std::getenv("TEST_SRCDIR")) {
        const std::string s(srcdir);
        candidates.push_back(
            s + "/rtp_llm/rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/test/cuda_ipc_peer_helper");
        candidates.push_back(
            s + "/__main__/rtp_llm/rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/test/cuda_ipc_peer_helper");
        candidates.push_back(
            s + "/_main/rtp_llm/rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/test/cuda_ipc_peer_helper");
    }
    for (const auto& path : candidates) {
        if (fileExistsAndExecutable(path)) {
            return path;
        }
    }
    return "";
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

TransferErrorCode syncSend(IKVCacheSender& sender, const SendRequest& req, std::string* err_out = nullptr) {
    TransferErrorCode  code = TransferErrorCode::UNKNOWN;
    std::string        msg;
    std::promise<void> p;
    auto               fut = p.get_future();
    sender.send(req, [&](TransferErrorCode ec, const std::string& err_msg) {
        code = ec;
        msg  = err_msg;
        p.set_value();
    });
    EXPECT_EQ(fut.wait_for(std::chrono::seconds(15)), std::future_status::ready);
    if (err_out) {
        *err_out = msg;
    }
    return code;
}

}  // namespace

TEST(CudaIpcSenderReceiverTest, LocalRegionExportAndDeduplication) {
#if !USING_CUDA
    GTEST_SKIP() << "Built without USING_CUDA";
#else
    if (!CudaIpcRegionManager::isCudaAvailable()) {
        GTEST_SKIP() << "No CUDA device available";
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    void* kv_pool     = nullptr;
    void* linear_pool = nullptr;
    ASSERT_EQ(cudaMalloc(&kv_pool, 64 * 1024), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&linear_pool, 16 * 1024), cudaSuccess);

    CudaIpcRegionManager mgr;
    // Register multiple layer sub-slices inside the same cudaMalloc pool;
    // must deduplicate down to 2 base regions (1 KV pool + 1 Linear pool).
    EXPECT_TRUE(mgr.registerBuffer(kv_pool, 32 * 1024, 0, true));
    EXPECT_TRUE(mgr.registerBuffer(static_cast<char*>(kv_pool) + 32 * 1024, 32 * 1024, 0, true));
    EXPECT_TRUE(mgr.registerBuffer(linear_pool, 8 * 1024, 0, true));
    EXPECT_TRUE(mgr.registerBuffer(static_cast<char*>(linear_pool) + 8 * 1024, 8 * 1024, 0, true));

    EXPECT_EQ(mgr.localRegionCount(), 2u);
    const auto exported = mgr.exportAllRegions();
    ASSERT_EQ(exported.size(), 2u);
    for (const auto& h : exported) {
        EXPECT_TRUE(h.has_ipc_handle);
        EXPECT_EQ(h.pid, static_cast<uint64_t>(getpid()));
        EXPECT_FALSE(h.host_id.empty());
    }

    CudaIpcPoolHandle found{};
    ASSERT_TRUE(mgr.getOrRegisterRegion(static_cast<char*>(kv_pool) + 16 * 1024, 4096, 0, true, &found));
    EXPECT_EQ(found.base_addr, reinterpret_cast<uint64_t>(kv_pool));
    EXPECT_GE(found.region_size, 64u * 1024u);

    ASSERT_EQ(cudaFree(kv_pool), cudaSuccess);
    ASSERT_EQ(cudaFree(linear_pool), cudaSuccess);
#endif
}

TEST(CudaIpcSenderReceiverTest, SameProcessHybridKvPlusLinearTransferByteExact) {
#if !USING_CUDA
    GTEST_SKIP() << "Built without USING_CUDA";
#else
    if (!CudaIpcRegionManager::isCudaAvailable()) {
        GTEST_SKIP() << "No CUDA device available";
    }
    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    const int src_dev = 0;
    int       dst_dev = 0;
    if (device_count >= 2) {
        int can_access = 0;
        if (cudaDeviceCanAccessPeer(&can_access, 1, 0) == cudaSuccess && can_access == 1) {
            dst_dev = 1;
        }
    }

    const size_t kv_blocks      = 16;
    const size_t kv_block_bytes = 4096;
    const size_t linear_bytes   = 8192;
    const size_t kv_pool_bytes  = kv_blocks * kv_block_bytes;

    ASSERT_EQ(cudaSetDevice(src_dev), cudaSuccess);
    void* src_kv_pool     = nullptr;
    void* src_linear_pool = nullptr;
    ASSERT_EQ(cudaMalloc(&src_kv_pool, kv_pool_bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&src_linear_pool, linear_bytes), cudaSuccess);

    std::vector<uint64_t> src_kv_host(kv_pool_bytes / sizeof(uint64_t));
    for (size_t b = 0; b < kv_blocks; ++b) {
        for (size_t w = 0; w < kv_block_bytes / sizeof(uint64_t); ++w) {
            src_kv_host[b * (kv_block_bytes / sizeof(uint64_t)) + w] = expectedKvWord(b, w);
        }
    }
    std::vector<uint64_t> src_lin_host(linear_bytes / sizeof(uint64_t));
    for (size_t w = 0; w < src_lin_host.size(); ++w) {
        src_lin_host[w] = expectedLinearWord(w);
    }
    ASSERT_EQ(cudaMemcpy(src_kv_pool, src_kv_host.data(), kv_pool_bytes, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(src_linear_pool, src_lin_host.data(), linear_bytes, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    ASSERT_EQ(cudaSetDevice(dst_dev), cudaSuccess);
    void* dst_kv_pool     = nullptr;
    void* dst_linear_pool = nullptr;
    ASSERT_EQ(cudaMalloc(&dst_kv_pool, kv_pool_bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dst_linear_pool, linear_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(dst_kv_pool, 0, kv_pool_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(dst_linear_pool, 0, linear_bytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const uint32_t        port = autil::NetUtil::randomPort();
    TransferBackendConfig sender_cfg;
    sender_cfg.cache_store_cuda_ipc_mode = true;
    sender_cfg.messager_io_thread_count  = 2;
    auto sender_pair =
        createTransferBackend(TransferBackend::kCudaIpc, sender_cfg, TransferBackendRole::kSender);
    ASSERT_NE(sender_pair.sender, nullptr);

    TransferBackendConfig recv_cfg;
    recv_cfg.cache_store_cuda_ipc_mode = true;
    recv_cfg.cache_store_listen_port   = port;
    recv_cfg.messager_io_thread_count  = 2;
    recv_cfg.messager_worker_thread_count = 4;
    auto recv_pair =
        createTransferBackend(TransferBackend::kCudaIpc, recv_cfg, TransferBackendRole::kReceiver);
    ASSERT_NE(recv_pair.receiver, nullptr);
    auto* ipc_recv = dynamic_cast<CudaIpcKVCacheReceiver*>(recv_pair.receiver.get());
    ASSERT_NE(ipc_recv, nullptr);

    ASSERT_TRUE(sender_pair.sender->regMem(BlockInfo{true, src_dev, 0, src_kv_pool, kv_pool_bytes}, kv_block_bytes));
    ASSERT_TRUE(
        sender_pair.sender->regMem(BlockInfo{true, src_dev, 0, src_linear_pool, linear_bytes}, linear_bytes));
    ASSERT_TRUE(recv_pair.receiver->regMem(BlockInfo{true, dst_dev, 0, dst_kv_pool, kv_pool_bytes}, kv_block_bytes));
    ASSERT_TRUE(
        recv_pair.receiver->regMem(BlockInfo{true, dst_dev, 0, dst_linear_pool, linear_bytes}, linear_bytes));

    KeyBlockInfoMap src_map;
    KeyBlockInfoMap dst_map;
    for (size_t b = 0; b < kv_blocks; ++b) {
        auto s_kbi       = std::make_shared<KeyBlockInfo>();
        s_kbi->cache_key = static_cast<int64_t>(b);
        s_kbi->blocks.push_back(
            BlockInfo{true, src_dev, 0, static_cast<char*>(src_kv_pool) + b * kv_block_bytes, kv_block_bytes});
        src_map[static_cast<int64_t>(b)] = s_kbi;

        auto d_kbi       = std::make_shared<KeyBlockInfo>();
        d_kbi->cache_key = static_cast<int64_t>(b);
        d_kbi->blocks.push_back(
            BlockInfo{true, dst_dev, 0, static_cast<char*>(dst_kv_pool) + b * kv_block_bytes, kv_block_bytes});
        dst_map[static_cast<int64_t>(b)] = d_kbi;
    }
    // Linear tail block (SSM + Conv) at key = kv_blocks.
    {
        auto s_kbi       = std::make_shared<KeyBlockInfo>();
        s_kbi->cache_key = static_cast<int64_t>(kv_blocks);
        s_kbi->blocks.push_back(BlockInfo{true, src_dev, 0, src_linear_pool, linear_bytes});
        src_map[static_cast<int64_t>(kv_blocks)] = s_kbi;

        auto d_kbi       = std::make_shared<KeyBlockInfo>();
        d_kbi->cache_key = static_cast<int64_t>(kv_blocks);
        d_kbi->blocks.push_back(BlockInfo{true, dst_dev, 0, dst_linear_pool, linear_bytes});
        dst_map[static_cast<int64_t>(kv_blocks)] = d_kbi;
    }

    const int64_t deadline = currentTimeMs() + 15000;
    RecvRequest   rreq{"same_proc_ipc_hybrid", dst_map, deadline, {}};
    auto          recv_task = recv_pair.receiver->recv(rreq);
    ASSERT_NE(recv_task, nullptr);

    SendRequest sreq{"127.0.0.1", port, "same_proc_ipc_hybrid", src_map, deadline, 15000};
    std::string err_msg;
    ASSERT_EQ(syncSend(*sender_pair.sender, sreq, &err_msg), TransferErrorCode::OK) << err_msg;
    ASSERT_TRUE(recv_task->done());
    EXPECT_TRUE(recv_task->success());
    // Same process uses direct peer/D2D cudaMemcpyPeerAsync without cudaIpcOpenMemHandle.
    EXPECT_EQ(ipc_recv->regionManager()->openedPeerMappingCount(), 0u);

    std::vector<uint64_t> got_kv_host(kv_pool_bytes / sizeof(uint64_t), 0);
    std::vector<uint64_t> got_lin_host(linear_bytes / sizeof(uint64_t), 0);
    ASSERT_EQ(cudaSetDevice(dst_dev), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_kv_host.data(), dst_kv_pool, kv_pool_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_lin_host.data(), dst_linear_pool, linear_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(std::memcmp(got_kv_host.data(), src_kv_host.data(), kv_pool_bytes), 0);
    EXPECT_EQ(std::memcmp(got_lin_host.data(), src_lin_host.data(), linear_bytes), 0);

    recv_pair.receiver.reset();
    sender_pair.sender.reset();
    ASSERT_EQ(cudaSetDevice(src_dev), cudaSuccess);
    cudaFree(src_kv_pool);
    cudaFree(src_linear_pool);
    ASSERT_EQ(cudaSetDevice(dst_dev), cudaSuccess);
    cudaFree(dst_kv_pool);
    cudaFree(dst_linear_pool);
#endif
}

TEST(CudaIpcSenderReceiverTest, MultiProcessCudaIpcTransferAndByteExactness) {
#if !USING_CUDA
    GTEST_SKIP() << "Built without USING_CUDA";
#else
    if (!CudaIpcRegionManager::isCudaAvailable()) {
        GTEST_SKIP() << "No CUDA device available";
    }
    const std::string helper_bin = findPeerHelperBinary();
    ASSERT_FALSE(helper_bin.empty()) << "Failed to locate cuda_ipc_peer_helper binary";

    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    int dst_dev = 0;
    if (device_count >= 2) {
        int can_access = 0;
        if (cudaDeviceCanAccessPeer(&can_access, 1, 0) == cudaSuccess && can_access == 1) {
            dst_dev = 1;
        }
    }

    const size_t   kv_blocks      = 128;
    const size_t   kv_block_bytes = 4096;
    const size_t   linear_bytes   = 8192;
    const size_t   kv_pool_bytes  = kv_blocks * kv_block_bytes;
    const uint32_t port           = autil::NetUtil::randomPort();

    int p2c[2]{-1, -1};
    int c2p[2]{-1, -1};
    ASSERT_EQ(pipe(p2c), 0);
    ASSERT_EQ(pipe(c2p), 0);

    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        close(p2c[1]);
        close(c2p[0]);
        std::string rd_fd_str = std::to_string(p2c[0]);
        std::string wr_fd_str = std::to_string(c2p[1]);
        std::string kv_b_str  = std::to_string(kv_blocks);
        std::string kv_s_str  = std::to_string(kv_block_bytes);
        std::string lin_s_str = std::to_string(linear_bytes);
        std::vector<char*> argv_exec;
        argv_exec.push_back(const_cast<char*>(helper_bin.c_str()));
        argv_exec.push_back(const_cast<char*>("--device"));
        argv_exec.push_back(const_cast<char*>("0"));
        argv_exec.push_back(const_cast<char*>("--kv_blocks"));
        argv_exec.push_back(const_cast<char*>(kv_b_str.c_str()));
        argv_exec.push_back(const_cast<char*>("--kv_block_bytes"));
        argv_exec.push_back(const_cast<char*>(kv_s_str.c_str()));
        argv_exec.push_back(const_cast<char*>("--linear_bytes"));
        argv_exec.push_back(const_cast<char*>(lin_s_str.c_str()));
        argv_exec.push_back(const_cast<char*>("--ctl_rd_fd"));
        argv_exec.push_back(const_cast<char*>(rd_fd_str.c_str()));
        argv_exec.push_back(const_cast<char*>("--ctl_wr_fd"));
        argv_exec.push_back(const_cast<char*>(wr_fd_str.c_str()));
        argv_exec.push_back(nullptr);
        execv(helper_bin.c_str(), argv_exec.data());
        _exit(127);
    }

    close(p2c[0]);
    close(c2p[1]);

    std::string ready_line;
    ASSERT_TRUE(readLineFd(c2p[0], &ready_line));
    std::string tag;
    size_t      exported_regions = 0;
    uint64_t    child_pid        = 0;
    {
        std::istringstream iss(ready_line);
        iss >> tag >> exported_regions >> child_pid;
    }
    ASSERT_EQ(tag, "READY");
    EXPECT_EQ(exported_regions, 2u);
    EXPECT_NE(child_pid, static_cast<uint64_t>(getpid()));

    ASSERT_EQ(cudaSetDevice(dst_dev), cudaSuccess);
    void* dst_kv_pool     = nullptr;
    void* dst_linear_pool = nullptr;
    ASSERT_EQ(cudaMalloc(&dst_kv_pool, kv_pool_bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dst_linear_pool, linear_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(dst_kv_pool, 0, kv_pool_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(dst_linear_pool, 0, linear_bytes), cudaSuccess);

    TransferBackendConfig recv_cfg;
    recv_cfg.cache_store_cuda_ipc_mode    = true;
    recv_cfg.cache_store_listen_port      = port;
    recv_cfg.messager_io_thread_count     = 2;
    recv_cfg.messager_worker_thread_count = 4;
    auto recv_pair =
        createTransferBackend(TransferBackend::kCudaIpc, recv_cfg, TransferBackendRole::kReceiver);
    ASSERT_NE(recv_pair.receiver, nullptr);
    auto* ipc_recv = dynamic_cast<CudaIpcKVCacheReceiver*>(recv_pair.receiver.get());
    ASSERT_NE(ipc_recv, nullptr);
    ASSERT_TRUE(recv_pair.receiver->regMem(BlockInfo{true, dst_dev, 0, dst_kv_pool, kv_pool_bytes}, kv_block_bytes));
    ASSERT_TRUE(
        recv_pair.receiver->regMem(BlockInfo{true, dst_dev, 0, dst_linear_pool, linear_bytes}, linear_bytes));

    KeyBlockInfoMap dst_map;
    for (size_t b = 0; b < kv_blocks; ++b) {
        auto kbi       = std::make_shared<KeyBlockInfo>();
        kbi->cache_key = static_cast<int64_t>(b);
        kbi->blocks.push_back(
            BlockInfo{true, dst_dev, 0, static_cast<char*>(dst_kv_pool) + b * kv_block_bytes, kv_block_bytes});
        dst_map[static_cast<int64_t>(b)] = kbi;
    }
    {
        auto kbi       = std::make_shared<KeyBlockInfo>();
        kbi->cache_key = static_cast<int64_t>(kv_blocks);
        kbi->blocks.push_back(BlockInfo{true, dst_dev, 0, dst_linear_pool, linear_bytes});
        dst_map[static_cast<int64_t>(kv_blocks)] = kbi;
    }

    size_t first_round_mappings = 0;
    for (int round = 0; round < 2; ++round) {
        ASSERT_EQ(cudaMemset(dst_kv_pool, 0, kv_pool_bytes), cudaSuccess);
        ASSERT_EQ(cudaMemset(dst_linear_pool, 0, linear_bytes), cudaSuccess);

        const std::string key = "multi_proc_round_" + std::to_string(round);
        auto              task = recv_pair.receiver->recv(RecvRequest{key, dst_map, currentTimeMs() + 30000, {}});
        ASSERT_NE(task, nullptr);

        std::ostringstream go;
        go << "GO " << key << " 127.0.0.1 " << port << "\n";
        ASSERT_TRUE(writeAll(p2c[1], go.str()));

        std::string done_line;
        ASSERT_TRUE(readLineFd(c2p[0], &done_line));
        std::string d_tag;
        int         err_int    = -1;
        int64_t     elapsed_us = 0;
        {
            std::istringstream iss(done_line);
            iss >> d_tag >> err_int >> elapsed_us;
        }
        ASSERT_EQ(d_tag, "DONE");
        EXPECT_EQ(err_int, static_cast<int>(TransferErrorCode::OK));
        EXPECT_TRUE(task->done());
        EXPECT_TRUE(task->success());

        if (round == 0) {
            first_round_mappings = ipc_recv->regionManager()->openedPeerMappingCount();
            if (dst_dev != 0) {
                EXPECT_EQ(first_round_mappings, 2u);
            }
        } else {
            // Second transfer must reuse cached peer IPC handles rather than re-opening.
            EXPECT_EQ(ipc_recv->regionManager()->openedPeerMappingCount(), first_round_mappings);
        }

        std::vector<uint64_t> got_kv(kv_pool_bytes / sizeof(uint64_t), 0);
        std::vector<uint64_t> got_lin(linear_bytes / sizeof(uint64_t), 0);
        ASSERT_EQ(cudaMemcpy(got_kv.data(), dst_kv_pool, kv_pool_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(got_lin.data(), dst_linear_pool, linear_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        for (size_t b = 0; b < kv_blocks; ++b) {
            for (size_t w = 0; w < kv_block_bytes / sizeof(uint64_t); ++w) {
                ASSERT_EQ(got_kv[b * (kv_block_bytes / sizeof(uint64_t)) + w], expectedKvWord(b, w))
                    << "round=" << round << " kv_block=" << b << " word=" << w;
            }
        }
        for (size_t w = 0; w < got_lin.size(); ++w) {
            ASSERT_EQ(got_lin[w], expectedLinearWord(w)) << "round=" << round << " linear_word=" << w;
        }
    }

    // Close receiver BEFORE signalling child to cudaFree its exported pools.
    recv_pair.receiver.reset();
    ASSERT_TRUE(writeAll(p2c[1], "EXIT\n"));
    std::string bye_line;
    EXPECT_TRUE(readLineFd(c2p[0], &bye_line));
    close(p2c[1]);
    close(c2p[0]);

    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    EXPECT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);

    cudaFree(dst_kv_pool);
    cudaFree(dst_linear_pool);
#endif
}

TEST(CudaIpcSenderReceiverTest, PeerFallbackUsesTcpAndCompletesByteExact) {
#if !USING_CUDA
    GTEST_SKIP() << "Built without USING_CUDA";
#else
    if (!CudaIpcRegionManager::isCudaAvailable()) {
        GTEST_SKIP() << "No CUDA device available";
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    const size_t bytes = 8192;
    void*        src   = nullptr;
    void*        dst   = nullptr;
    ASSERT_EQ(cudaMalloc(&src, bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dst, bytes), cudaSuccess);

    std::vector<uint64_t> src_host(bytes / sizeof(uint64_t));
    for (size_t i = 0; i < src_host.size(); ++i) {
        src_host[i] = 0xCAFE000000000000ULL ^ i;
    }
    ASSERT_EQ(cudaMemcpy(src, src_host.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(dst, 0, bytes), cudaSuccess);

    const uint32_t        port = autil::NetUtil::randomPort();
    TransferBackendConfig cfg;
    cfg.cache_store_cuda_ipc_mode    = true;
    cfg.cache_store_listen_port      = port;
    cfg.messager_io_thread_count     = 2;
    cfg.messager_worker_thread_count = 4;

    auto sender_pair = createTransferBackend(TransferBackend::kCudaIpc, cfg, TransferBackendRole::kSender);
    auto recv_pair   = createTransferBackend(TransferBackend::kCudaIpc, cfg, TransferBackendRole::kReceiver);
    ASSERT_NE(sender_pair.sender, nullptr);
    ASSERT_NE(recv_pair.receiver, nullptr);

    auto* ipc_sender = dynamic_cast<CudaIpcKVCacheSender*>(sender_pair.sender.get());
    auto* ipc_recv   = dynamic_cast<CudaIpcKVCacheReceiver*>(recv_pair.receiver.get());
    ASSERT_NE(ipc_sender, nullptr);
    ASSERT_NE(ipc_recv, nullptr);

    // Simulate a peer known to be cross-host / non-P2P capable -> delegates to TcpKVCacheSender -> TcpTransferService.
    ipc_sender->markPeerRequiresFallback("127.0.0.1", port);

    KeyBlockInfoMap src_map;
    auto            s_kbi = std::make_shared<KeyBlockInfo>();
    s_kbi->cache_key      = 7;
    s_kbi->blocks.push_back(BlockInfo{true, 0, 0, src, bytes});
    src_map[7] = s_kbi;

    KeyBlockInfoMap dst_map;
    auto            d_kbi = std::make_shared<KeyBlockInfo>();
    d_kbi->cache_key      = 7;
    d_kbi->blocks.push_back(BlockInfo{true, 0, 0, dst, bytes});
    dst_map[7] = d_kbi;

    const int64_t deadline  = currentTimeMs() + 10000;
    auto          recv_task = recv_pair.receiver->recv(RecvRequest{"fallback_key", dst_map, deadline, {}});
    ASSERT_NE(recv_task, nullptr);

    SendRequest sreq{"127.0.0.1", port, "fallback_key", src_map, deadline, 10000};
    ASSERT_EQ(syncSend(*sender_pair.sender, sreq), TransferErrorCode::OK);
    ASSERT_TRUE(recv_task->done());
    EXPECT_TRUE(recv_task->success());
    EXPECT_EQ(ipc_recv->regionManager()->openedPeerMappingCount(), 0u);

    std::vector<uint64_t> dst_host(bytes / sizeof(uint64_t), 0);
    ASSERT_EQ(cudaMemcpy(dst_host.data(), dst, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(std::memcmp(dst_host.data(), src_host.data(), bytes), 0);

    recv_pair.receiver.reset();
    sender_pair.sender.reset();
    cudaFree(src);
    cudaFree(dst);
#endif
}

TEST(CudaIpcSenderReceiverTest, SamePidDifferentInstanceDoesNotBypassIpcOpen) {
#if !USING_CUDA
    GTEST_SKIP() << "Built without USING_CUDA";
#else
    if (!CudaIpcRegionManager::isCudaAvailable()) {
        GTEST_SKIP() << "No CUDA device available";
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    void*        ptr   = nullptr;
    const size_t bytes = 4096;
    ASSERT_EQ(cudaMalloc(&ptr, bytes), cudaSuccess);

    CudaIpcRegionManager   mgr;
    RemoteRegionDescriptor desc;
    desc.region_id      = reinterpret_cast<uint64_t>(ptr);
    desc.device_index   = 0;
    desc.region_size    = bytes;
    desc.has_ipc_handle = false;

    void*       mapped  = nullptr;
    int         src_dev = -1;
    std::string err;
    // Different non-zero instance ID with identical pid must never take raw-ptr bypass.
    EXPECT_EQ(
        mgr.resolvePeerRegionPointer(mgr.localInstanceId() ^ 1ULL, mgr.localPid(), 0, desc, &mapped, &src_dev, &err),
        PeerResolveStatus::kPeerUnsupported);
    // Zero instance ID must also fail closed rather than aliasing raw pointer.
    EXPECT_EQ(mgr.resolvePeerRegionPointer(0ULL, mgr.localPid(), 0, desc, &mapped, &src_dev, &err),
              PeerResolveStatus::kPeerUnsupported);

    cudaFree(ptr);
#endif
}

TEST(CudaIpcSenderReceiverTest, VerifiedIpcPeerFallsBackOnSubsequentUnsupportedTransfer) {
#if !USING_CUDA
    GTEST_SKIP() << "Built without USING_CUDA";
#else
    if (!CudaIpcRegionManager::isCudaAvailable()) {
        GTEST_SKIP() << "No CUDA device available";
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    const size_t bytes = 8192;
    void*        src   = nullptr;
    void*        dst   = nullptr;
    ASSERT_EQ(cudaMalloc(&src, bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dst, bytes), cudaSuccess);

    std::vector<uint64_t> src_host(bytes / sizeof(uint64_t));
    for (size_t i = 0; i < src_host.size(); ++i) {
        src_host[i] = 0xF00D000000000000ULL ^ i;
    }
    ASSERT_EQ(cudaMemcpy(src, src_host.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(dst, 0, bytes), cudaSuccess);

    const uint32_t        port = autil::NetUtil::randomPort();
    TransferBackendConfig cfg;
    cfg.cache_store_cuda_ipc_mode    = true;
    cfg.cache_store_listen_port      = port;
    cfg.messager_io_thread_count     = 2;
    cfg.messager_worker_thread_count = 4;

    auto sender_pair = createTransferBackend(TransferBackend::kCudaIpc, cfg, TransferBackendRole::kSender);
    auto recv_pair   = createTransferBackend(TransferBackend::kCudaIpc, cfg, TransferBackendRole::kReceiver);
    ASSERT_NE(sender_pair.sender, nullptr);
    ASSERT_NE(recv_pair.receiver, nullptr);

    KeyBlockInfoMap src_map;
    auto            s_kbi = std::make_shared<KeyBlockInfo>();
    s_kbi->cache_key      = 11;
    s_kbi->blocks.push_back(BlockInfo{true, 0, 0, src, bytes});
    src_map[11] = s_kbi;

    KeyBlockInfoMap dst_map;
    auto            d_kbi = std::make_shared<KeyBlockInfo>();
    d_kbi->cache_key      = 11;
    d_kbi->blocks.push_back(BlockInfo{true, 0, 0, dst, bytes});
    dst_map[11] = d_kbi;

    // Round 1: CUDA -> CUDA verifies peer in verified_ipc_peers via same-process IPC path.
    const int64_t deadline1 = currentTimeMs() + 10000;
    auto          recv1     = recv_pair.receiver->recv(RecvRequest{"verified_round1", dst_map, deadline1, {}});
    ASSERT_NE(recv1, nullptr);
    SendRequest sreq1{"127.0.0.1", port, "verified_round1", src_map, deadline1, 10000};
    ASSERT_EQ(syncSend(*sender_pair.sender, sreq1), TransferErrorCode::OK);
    ASSERT_TRUE(recv1->done());
    EXPECT_TRUE(recv1->success());

    // Round 2: receiver registers host destination buffer -> peer returns PEER_UNSUPPORTED -> must fall back to TCP.
    std::vector<uint64_t> dst_host_buf(bytes / sizeof(uint64_t), 0);
    KeyBlockInfoMap       dst_host_map;
    auto                  d_host_kbi = std::make_shared<KeyBlockInfo>();
    d_host_kbi->cache_key            = 11;
    d_host_kbi->blocks.push_back(BlockInfo{false, -1, 0, dst_host_buf.data(), bytes});
    dst_host_map[11] = d_host_kbi;

    const int64_t deadline2 = currentTimeMs() + 10000;
    auto          recv2     = recv_pair.receiver->recv(RecvRequest{"verified_round2_fb", dst_host_map, deadline2, {}});
    ASSERT_NE(recv2, nullptr);
    SendRequest sreq2{"127.0.0.1", port, "verified_round2_fb", src_map, deadline2, 10000};
    ASSERT_EQ(syncSend(*sender_pair.sender, sreq2), TransferErrorCode::OK);
    ASSERT_TRUE(recv2->done());
    EXPECT_TRUE(recv2->success());
    EXPECT_EQ(std::memcmp(dst_host_buf.data(), src_host.data(), bytes), 0);

    recv_pair.receiver.reset();
    sender_pair.sender.reset();
    cudaFree(src);
    cudaFree(dst);
#endif
}

}  // namespace cuda_ipc
}  // namespace transfer
}  // namespace rtp_llm
