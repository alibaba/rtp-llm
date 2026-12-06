/*
 * Copyright (c) 2022-2023, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <arpa/inet.h>
#include <atomic>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "rtp_llm/cpp/utils/Logger.h"
#include "autil/NetUtil.h"

namespace rtp_llm {

namespace {

struct CachedLogLevelEnv {
    bool        has_value;
    std::string value;
};

const bool kUseConsoleAppender = autil::EnvUtil::getEnv("FT_SERVER_TEST", 0) == 1;

// One immutable override covers every Logger, including lazy instances created
// after restore. The constructor-cached IP remains the normal-startup fallback.
// Publication is a single atomic pointer swap, so the logging path never takes
// a reference count; the storage keeps every published string alive for the
// process lifetime (restores are rare and bounded).
std::mutex                                      runtime_ip_mutex;
std::vector<std::unique_ptr<const std::string>> runtime_ip_storage;
std::atomic<const std::string*>                 runtime_ip{nullptr};

const CachedLogLevelEnv kLogLevelEnv = []() {
    const char* env = std::getenv("LOG_LEVEL");
    return CachedLogLevelEnv{env != nullptr, env ? env : ""};
}();

void warmupLoggers() {
    Logger::getEngineLogger();
    Logger::getAccessLogger();
    Logger::getQueryAccessLogger();
    Logger::getStackTraceLogger();
}

}  // namespace

void Logger::refreshRuntimeIdentity(const std::string& ip) {
    in_addr ipv4;
    in6_addr ipv6;
    if (ip.find('\0') != std::string::npos
        || (inet_pton(AF_INET, ip.c_str(), &ipv4) != 1 && inet_pton(AF_INET6, ip.c_str(), &ipv6) != 1)) {
        throw std::invalid_argument("SCR logger runtime IP must be a numeric IP address");
    }
    std::lock_guard<std::mutex> lock(runtime_ip_mutex);
    runtime_ip_storage.push_back(std::make_unique<const std::string>(ip));
    runtime_ip.store(runtime_ip_storage.back().get(), std::memory_order_release);
}

std::string Logger::runtimeIp() const {
    const auto* current = runtime_ip.load(std::memory_order_acquire);
    return current ? *current : ip_;
}

bool initLogger(std::string log_file_path) {
    std::cerr << "initLogger log_file_path: " << log_file_path << std::endl;
    if (log_file_path == "") {
        std::string alog_conf_full_path = std::filesystem::current_path().string() + "/rtp_llm/config/alog.conf";
        bool        exist               = std::filesystem::exists(alog_conf_full_path);
        if (!exist) {
            AUTIL_ROOT_LOG_CONFIG();
            AUTIL_ROOT_LOG_SETLEVEL(INFO);
            warmupLoggers();
            return true;
        }
        log_file_path = alog_conf_full_path;
    }

    bool exist = std::filesystem::exists(log_file_path);

    if (exist) {
        try {
            alog::Configurator::configureLogger(log_file_path.c_str());
        } catch (std::exception& e) {
            std::cerr << "Failed to configure logger. Logger config file [" << log_file_path << "], errorMsg ["
                      << e.what() << "]." << std::endl;
            return false;
        }
    } else {
        std::cerr << "log config file [" << log_file_path << "] doesn't exist. errorCode: [" << std::endl;
        return false;
    }

    warmupLoggers();
    return true;
}

Logger::Logger(const std::string& submodule_name) {
    if (kUseConsoleAppender) {
        logger_ = alog::Logger::getLogger("console");
    } else {
        logger_ = alog::Logger::getLogger(submodule_name.c_str());
    }
    if (logger_ == nullptr) {
        throw std::runtime_error("getLogger should not be nullptr");
    }
    if (kLogLevelEnv.has_value) {
        uint32_t log_level = getLevelfromstr(kLogLevelEnv.value);
        logger_->setLevel(log_level);
        base_log_level_ = logger_->getLevel();
    }
    auto success = autil::NetUtil::GetDefaultIp(ip_);
    if (!success) {
        printf("Logger failed to get default ip\n");
    }
}

void Logger::setBaseLevel(const uint32_t base_level) {
    base_log_level_ = base_level;
    logger_->setLevel(base_log_level_);
    log(alog::LOG_LEVEL_INFO,
        __FILE__,
        __LINE__,
        __PRETTY_FUNCTION__,
        "Set logger level to: [%s]",
        getLevelName(base_level).c_str());
}

uint32_t Logger::getLevelfromstr(const std::string& level_name) {
    std::map<std::string, uint32_t> name_to_level = {
        {"TRACE", alog::LOG_LEVEL_TRACE1},
        {"DEBUG", alog::LOG_LEVEL_DEBUG},
        {"INFO", alog::LOG_LEVEL_INFO},
        {"WARNING", alog::LOG_LEVEL_WARN},
        {"ERROR", alog::LOG_LEVEL_ERROR},
    };
    auto level = name_to_level.find(level_name);
    if (level != name_to_level.end()) {
        return level->second;
    }
    throw std::runtime_error("[WARNING] Invalid logger level for env: LOG_LEVEL with value: " + level_name);
}

}  // namespace rtp_llm
