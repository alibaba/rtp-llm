#pragma once

#include <string>
#include <utility>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace rtp_llm {

enum class ErrorCode {
    NONE_ERROR                   = 0,
    CONCURRENCY_LIMIT_ERROR      = 409,
    LONG_PROMPT_ERROR            = 511,
    UNKNOWN_ERROR                = 514,
    MALLOC_FAILED                = 602,
    GENERATE_TIMEOUT             = 603,
    ERROR_GENERATE_CONFIG_FORMAT = 604,
    INVALID_PARAMS               = 605,
    EXECUTION_EXCEPTION          = 606,
    EXCEEDS_KV_CACHE_MAX_LEN     = 607,

    // grammar / structured-output errors (608-613)
    GRAMMAR_PARSER_REJECTED_TOKEN     = 608,
    GRAMMAR_NON_EOS_AFTER_TERMINAL    = 609,
    GRAMMAR_BITMASK_BUFFER_TOO_SMALL  = 610,
    GRAMMAR_VOCAB_EXCEEDS_MODEL_VOCAB = 611,
    GRAMMAR_EOS_OUT_OF_VOCAB          = 612,
    GRAMMAR_VERIFY_EXCEPTION          = 613,

    // multimodal error
    MM_LONG_PROMPT_ERROR          = 901,
    MM_WRONG_FORMAT_ERROR         = 902,
    MM_PROCESS_ERROR              = 903,
    MM_EMPTY_ENGINE_ERROR         = 904,
    MM_NOT_SUPPORTED_ERROR        = 905,
    MM_DOWNLOAD_FAILED            = 906,
    MM_REMOTE_RPC_FAILED          = 907,
    UNSAFE_INPUT_CONTENT          = 908,
    UNSAFE_OUTPUT_CONTENT         = 909,
    MM_IMAGE_PIXEL_LIMIT_EXCEEDED = 910,

    // Codes starting from 8000 are historically retry-oriented. Individual
    // domains may explicitly classify lower codes through their retry policy.
    CANCELLED              = 8100,
    OUT_OF_VOCAB_RANGE     = 8101,
    OUTPUT_QUEUE_FULL      = 8102,
    OUTPUT_QUEUE_IS_EMPTY  = 8103,
    FINISHED               = 8104,
    OUTPUT_QUEUE_NO_UPDATE = 8105,
    // Retryable grammar resource failure. 8105 is already occupied by OUTPUT_QUEUE_NO_UPDATE.
    GRAMMAR_COMPILE_OVERLOADED = 8106,
    // Transient strict capture admission rejection, before any reservation or publication is possible.
    HIDDEN_STATE_CAPTURE_BACKPRESSURE = 8107,

    // rpc error
    GET_HOST_FAILED                       = 8200,
    GET_CONNECTION_FAILED                 = 8201,
    CONNECT_FAILED                        = 8202,
    CONNECT_TIMEOUT                       = 8203,
    DEADLINE_EXCEEDED                     = 8204,
    CONNECTION_RESET_BY_PEER              = 8205,
    REMOTE_ALLOCATE_RESOURCE_WRITE_FAILED = 8206,
    REMOTE_ALLOCATE_RESOURCE_READ_FAILED  = 8207,
    REMOTE_LOAD_KV_CACHE_FAILED           = 8208,
    REMOTE_GENERATE_FAILED                = 8209,
    RPC_FINISH_FAILED                     = 8210,
    DECODE_MALLOC_FAILED                  = 8211,
    LOAD_KV_CACHE_FAILED                  = 8212,
    WAIT_TO_RUN_TIMEOUT                   = 8213,
    KEEP_ALIVE_TIMEOUT                    = 8214,
    // Broadcast failed or returned no valid completion result; remote I/O may still be running.
    TRANSFER_COMPLETION_UNKNOWN = 8215,

    // cache store error
    LOAD_CACHE_TIMEOUT                   = 8300,
    CACHE_STORE_PUSH_ITEM_FAILED         = 8301,
    CACHE_STORE_LOAD_CONNECT_FAILED      = 8302,
    CACHE_STORE_LOAD_SEND_REQUEST_FAILED = 8303,
    CACHE_STORE_CALL_PREFILL_TIMEOUT     = 8304,
    CACHE_STORE_LOAD_RDMA_CONNECT_FAILED = 8305,
    CACHE_STORE_LOAD_RDMA_WRITE_FAILED   = 8306,
    CACHE_STORE_LOAD_BUFFER_TIMEOUT      = 8307,
    CACHE_STORE_LOAD_UNKNOWN_ERROR       = 8308,
    CACHE_STORE_STORE_FAILED             = 8309,

    // p2p connector error
    P2P_CONNECTOR_CALL_PREFILL_FAILED                 = 8310,
    P2P_CONNECTOR_LOAD_FROM_PREFILL_FAILED            = 8311,
    P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED        = 8312,
    P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED    = 8313,
    P2P_CONNECTOR_SCHEDULER_FILL_RESPONSE_FAILED      = 8314,
    P2P_CONNECTOR_WORKER_ASYMMETRIC_TP_FAILED         = 8315,
    P2P_CONNECTOR_WORKER_HANDLE_READ_TIMEOUT          = 8316,
    P2P_CONNECTOR_WORKER_HANDLE_READ_CANCELLED        = 8317,
    P2P_CONNECTOR_WORKER_HANDLE_READ_TRANSFER_FAILED  = 8318,
    P2P_CONNECTOR_WORKER_READ_TRANSFER_RDMA_FAILED    = 8319,
    P2P_CONNECTOR_WORKER_READ_BUFFER_MISMATCH         = 8320,
    P2P_CONNECTOR_WORKER_HANDLE_READ_TRANSFER_TIMEOUT = 8321,
    P2P_CONNECTOR_WORKER_READ_FAILED                  = 8322,
    P2P_CONNECTOR_WORKER_READ_CANCELLED               = 8323,
    P2P_CONNECTOR_WORKER_READ_TIMEOUT                 = 8324,
    P2P_CONNECTOR_WORKER_READ_TRANSFER_NOT_DONE       = 8325,

    P2P_CONNECTOR_TRANSFER_BUILD_REQUEST_FAILED = 8326,
    P2P_CONNECTOR_TRANSFER_CONNECTION_FAILED    = 8327,
    P2P_CONNECTOR_TRANSFER_RPC_FAILED           = 8328,
    P2P_CONNECTOR_TRANSFER_NOT_INITIALIZED      = 8329,
    P2P_CONNECTOR_TRANSFER_QUEUE_REJECTED       = 8330,
    P2P_CONNECTOR_TRANSFER_COPY_FAILED          = 8331,
    P2P_CONNECTOR_TRANSFER_CONTEXT_DESTROYED    = 8332,

    // load balance error
    GET_PART_NODE_STATUS_FAILED = 8400,
    GET_ALL_NODE_STATUS_FAILED  = 8401,

    // AutoTPM Cancel: victim of priority preemption.
    // Maps to HTTP 429 / gRPC RESOURCE_EXHAUSTED upstream.
    PRIORITY_PREEMPTED = 8429,
};

inline std::string ErrorCodeToString(ErrorCode code) {
    switch (code) {
        case ErrorCode::NONE_ERROR:
            return "NONE_ERROR";
        case ErrorCode::CONCURRENCY_LIMIT_ERROR:
            return "CONCURRENCY_LIMIT_ERROR";
        case ErrorCode::LONG_PROMPT_ERROR:
            return "LONG_PROMPT_ERROR";
        case ErrorCode::UNKNOWN_ERROR:
            return "UNKNOWN_ERROR";
        case ErrorCode::MALLOC_FAILED:
            return "MALLOC_FAILED";
        case ErrorCode::GENERATE_TIMEOUT:
            return "GENERATE_TIMEOUT";
        case ErrorCode::ERROR_GENERATE_CONFIG_FORMAT:
            return "ERROR_GENERATE_CONFIG_FORMAT";
        case ErrorCode::INVALID_PARAMS:
            return "INVALID_PARAMS";
        case ErrorCode::EXECUTION_EXCEPTION:
            return "EXECUTION_EXCEPTION";
        case ErrorCode::CANCELLED:
            return "CANCELLED";
        case ErrorCode::OUT_OF_VOCAB_RANGE:
            return "OUT_OF_VOCAB_RANGE";
        case ErrorCode::OUTPUT_QUEUE_FULL:
            return "OUTPUT_QUEUE_FULL";
        case ErrorCode::OUTPUT_QUEUE_IS_EMPTY:
            return "OUTPUT_QUEUE_IS_EMPTY";
        case ErrorCode::FINISHED:
            return "FINISHED";
        case ErrorCode::OUTPUT_QUEUE_NO_UPDATE:
            return "OUTPUT_QUEUE_NO_UPDATE";
        case ErrorCode::GRAMMAR_COMPILE_OVERLOADED:
            return "GRAMMAR_COMPILE_OVERLOADED";
        case ErrorCode::HIDDEN_STATE_CAPTURE_BACKPRESSURE:
            return "HIDDEN_STATE_CAPTURE_BACKPRESSURE";
        case ErrorCode::EXCEEDS_KV_CACHE_MAX_LEN:
            return "EXCEEDS_KV_CACHE_MAX_LEN";
        case ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN:
            return "GRAMMAR_PARSER_REJECTED_TOKEN";
        case ErrorCode::GRAMMAR_NON_EOS_AFTER_TERMINAL:
            return "GRAMMAR_NON_EOS_AFTER_TERMINAL";
        case ErrorCode::GRAMMAR_BITMASK_BUFFER_TOO_SMALL:
            return "GRAMMAR_BITMASK_BUFFER_TOO_SMALL";
        case ErrorCode::GRAMMAR_VOCAB_EXCEEDS_MODEL_VOCAB:
            return "GRAMMAR_VOCAB_EXCEEDS_MODEL_VOCAB";
        case ErrorCode::GRAMMAR_EOS_OUT_OF_VOCAB:
            return "GRAMMAR_EOS_OUT_OF_VOCAB";
        case ErrorCode::GRAMMAR_VERIFY_EXCEPTION:
            return "GRAMMAR_VERIFY_EXCEPTION";
        case ErrorCode::GET_HOST_FAILED:
            return "GET_HOST_FAILED";
        case ErrorCode::GET_CONNECTION_FAILED:
            return "GET_CONNECTION_FAILED";
        case ErrorCode::CONNECT_FAILED:
            return "CONNECT_FAILED";
        case ErrorCode::CONNECT_TIMEOUT:
            return "CONNECT_TIMEOUT";
        case ErrorCode::DEADLINE_EXCEEDED:
            return "DEADLINE_EXCEEDED";
        case ErrorCode::CONNECTION_RESET_BY_PEER:
            return "CONNECTION_RESET_BY_PEER";
        case ErrorCode::REMOTE_ALLOCATE_RESOURCE_WRITE_FAILED:
            return "REMOTE_ALLOCATE_RESOURCE_WRITE_FAILED";
        case ErrorCode::REMOTE_ALLOCATE_RESOURCE_READ_FAILED:
            return "REMOTE_ALLOCATE_RESOURCE_READ_FAILED";
        case ErrorCode::REMOTE_LOAD_KV_CACHE_FAILED:
            return "REMOTE_LOAD_KV_CACHE_FAILED";
        case ErrorCode::WAIT_TO_RUN_TIMEOUT:
            return "WAIT_TO_RUN_TIMEOUT";
        case ErrorCode::KEEP_ALIVE_TIMEOUT:
            return "KEEP_ALIVE_TIMEOUT";
        case ErrorCode::REMOTE_GENERATE_FAILED:
            return "REMOTE_GENERATE_FAILED";
        case ErrorCode::RPC_FINISH_FAILED:
            return "RPC_FINISH_FAILED";
        case ErrorCode::TRANSFER_COMPLETION_UNKNOWN:
            return "TRANSFER_COMPLETION_UNKNOWN";
        case ErrorCode::DECODE_MALLOC_FAILED:
            return "DECODE_MALLOC_FAILED";
        case ErrorCode::LOAD_KV_CACHE_FAILED:
            return "LOAD_KV_CACHE_FAILED";
        case ErrorCode::LOAD_CACHE_TIMEOUT:
            return "LOAD_CACHE_TIMEOUT";
        case ErrorCode::CACHE_STORE_PUSH_ITEM_FAILED:
            return "CACHE_STORE_PUSH_ITEM_FAILED";
        case ErrorCode::CACHE_STORE_LOAD_CONNECT_FAILED:
            return "CACHE_STORE_LOAD_CONNECT_FAILED";
        case ErrorCode::CACHE_STORE_LOAD_SEND_REQUEST_FAILED:
            return "CACHE_STORE_LOAD_SEND_REQUEST_FAILED";
        case ErrorCode::CACHE_STORE_CALL_PREFILL_TIMEOUT:
            return "CACHE_STORE_CALL_PREFILL_TIMEOUT";
        case ErrorCode::CACHE_STORE_LOAD_RDMA_CONNECT_FAILED:
            return "CACHE_STORE_LOAD_RDMA_CONNECT_FAILED";
        case ErrorCode::CACHE_STORE_LOAD_RDMA_WRITE_FAILED:
            return "CACHE_STORE_LOAD_RDMA_WRITE_FAILED";
        case ErrorCode::CACHE_STORE_LOAD_BUFFER_TIMEOUT:
            return "CACHE_STORE_LOAD_BUFFER_TIMEOUT";
        case ErrorCode::CACHE_STORE_LOAD_UNKNOWN_ERROR:
            return "CACHE_STORE_LOAD_UNKNOWN_ERROR";
        case ErrorCode::CACHE_STORE_STORE_FAILED:
            return "CACHE_STORE_STORE_FAILED";
        case ErrorCode::P2P_CONNECTOR_CALL_PREFILL_FAILED:
            return "P2P_CONNECTOR_CALL_PREFILL_FAILED";
        case ErrorCode::P2P_CONNECTOR_LOAD_FROM_PREFILL_FAILED:
            return "P2P_CONNECTOR_LOAD_FROM_PREFILL_FAILED";
        case ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED:
            return "P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED";
        case ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED:
            return "P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED";
        case ErrorCode::P2P_CONNECTOR_SCHEDULER_FILL_RESPONSE_FAILED:
            return "P2P_CONNECTOR_SCHEDULER_FILL_RESPONSE_FAILED";
        case ErrorCode::P2P_CONNECTOR_WORKER_ASYMMETRIC_TP_FAILED:
            return "P2P_CONNECTOR_WORKER_ASYMMETRIC_TP_FAILED";
        case ErrorCode::P2P_CONNECTOR_WORKER_HANDLE_READ_TIMEOUT:
            return "P2P_CONNECTOR_WORKER_HANDLE_READ_TIMEOUT";
        case ErrorCode::P2P_CONNECTOR_WORKER_HANDLE_READ_CANCELLED:
            return "P2P_CONNECTOR_WORKER_HANDLE_READ_CANCELLED";
        case ErrorCode::P2P_CONNECTOR_WORKER_HANDLE_READ_TRANSFER_FAILED:
            return "P2P_CONNECTOR_WORKER_HANDLE_READ_TRANSFER_FAILED";
        case ErrorCode::P2P_CONNECTOR_WORKER_READ_TRANSFER_RDMA_FAILED:
            return "P2P_CONNECTOR_WORKER_READ_TRANSFER_RDMA_FAILED";
        case ErrorCode::P2P_CONNECTOR_WORKER_READ_BUFFER_MISMATCH:
            return "P2P_CONNECTOR_WORKER_READ_BUFFER_MISMATCH";
        case ErrorCode::P2P_CONNECTOR_WORKER_HANDLE_READ_TRANSFER_TIMEOUT:
            return "P2P_CONNECTOR_WORKER_HANDLE_READ_TRANSFER_TIMEOUT";
        case ErrorCode::P2P_CONNECTOR_WORKER_READ_FAILED:
            return "P2P_CONNECTOR_WORKER_READ_FAILED";
        case ErrorCode::P2P_CONNECTOR_WORKER_READ_CANCELLED:
            return "P2P_CONNECTOR_WORKER_READ_CANCELLED";
        case ErrorCode::P2P_CONNECTOR_WORKER_READ_TIMEOUT:
            return "P2P_CONNECTOR_WORKER_READ_TIMEOUT";
        case ErrorCode::P2P_CONNECTOR_WORKER_READ_TRANSFER_NOT_DONE:
            return "P2P_CONNECTOR_WORKER_READ_TRANSFER_NOT_DONE";
        case ErrorCode::MM_LONG_PROMPT_ERROR:
            return "MM_LONG_PROMPT_ERROR";
        case ErrorCode::MM_WRONG_FORMAT_ERROR:
            return "MM_WRONG_FORMAT_ERROR";
        case ErrorCode::MM_PROCESS_ERROR:
            return "MM_PROCESS_ERROR";
        case ErrorCode::MM_EMPTY_ENGINE_ERROR:
            return "MM_EMPTY_ENGINE_ERROR";
        case ErrorCode::MM_NOT_SUPPORTED_ERROR:
            return "MM_NOT_SUPPORTED_ERROR";
        case ErrorCode::MM_DOWNLOAD_FAILED:
            return "MM_DOWNLOAD_FAILED";
        case ErrorCode::UNSAFE_INPUT_CONTENT:
            return "UNSAFE_INPUT_CONTENT";
        case ErrorCode::UNSAFE_OUTPUT_CONTENT:
            return "UNSAFE_OUTPUT_CONTENT";
        case ErrorCode::MM_IMAGE_PIXEL_LIMIT_EXCEEDED:
            return "MM_IMAGE_PIXEL_LIMIT_EXCEEDED";
        case ErrorCode::MM_REMOTE_RPC_FAILED:
            return "MM_REMOTE_RPC_FAILED";
        case ErrorCode::P2P_CONNECTOR_TRANSFER_BUILD_REQUEST_FAILED:
            return "P2P_CONNECTOR_TRANSFER_BUILD_REQUEST_FAILED";
        case ErrorCode::P2P_CONNECTOR_TRANSFER_CONNECTION_FAILED:
            return "P2P_CONNECTOR_TRANSFER_CONNECTION_FAILED";
        case ErrorCode::P2P_CONNECTOR_TRANSFER_RPC_FAILED:
            return "P2P_CONNECTOR_TRANSFER_RPC_FAILED";
        case ErrorCode::P2P_CONNECTOR_TRANSFER_NOT_INITIALIZED:
            return "P2P_CONNECTOR_TRANSFER_NOT_INITIALIZED";
        case ErrorCode::P2P_CONNECTOR_TRANSFER_QUEUE_REJECTED:
            return "P2P_CONNECTOR_TRANSFER_QUEUE_REJECTED";
        case ErrorCode::P2P_CONNECTOR_TRANSFER_COPY_FAILED:
            return "P2P_CONNECTOR_TRANSFER_COPY_FAILED";
        case ErrorCode::P2P_CONNECTOR_TRANSFER_CONTEXT_DESTROYED:
            return "P2P_CONNECTOR_TRANSFER_CONTEXT_DESTROYED";
        case ErrorCode::GET_PART_NODE_STATUS_FAILED:
            return "GET_PART_NODE_STATUS_FAILED";
        case ErrorCode::GET_ALL_NODE_STATUS_FAILED:
            return "GET_ALL_NODE_STATUS_FAILED";
        case ErrorCode::PRIORITY_PREEMPTED:
            return "PRIORITY_PREEMPTED";
        default:
            return "Error: Unrecognized ErrorCode";
    }
}

class ErrorInfo {
public:
    ErrorInfo() {}
    ErrorInfo(ErrorCode code, const std::string& message): code_(code), message_(message) {}
    ErrorInfo(ErrorCode code, std::string&& message): code_(code), message_(std::move(message)) {}
    ErrorInfo(const ErrorInfo& other)            = default;
    ErrorInfo(ErrorInfo&& other)                 = default;
    ErrorInfo& operator=(const ErrorInfo& other) = default;
    ErrorInfo& operator=(ErrorInfo&& other)      = default;

    const std::string& ToString() const {
        return message_;
    }

    static ErrorInfo OkStatus() {
        return ErrorInfo(ErrorCode::NONE_ERROR, "");
    }

    bool ok() const {
        return code_ == ErrorCode::NONE_ERROR;
    }

    bool hasError() const {
        return !ok();
    }

    ErrorCode code() const {
        return code_;
    }

    void setErrorCode(ErrorCode ec) {
        code_ = ec;
    }

private:
    ErrorCode   code_ = ErrorCode::NONE_ERROR;
    std::string message_;
};

// Captures one failure. Ordering is local to this process, never a remote timestamp.
class FirstError {
public:
    struct Snapshot {
        ErrorInfo error;
        uint64_t  order{0};
    };

    bool record(const ErrorInfo& error) {
        if (error.ok())
            return false;
        std::lock_guard<std::mutex> lock(mutex_);
        if (value_.order != 0)
            return false;
        value_.error.setErrorCode(error.code());
        value_.order = next_order_.fetch_add(1, std::memory_order_relaxed);
        try {
            value_.error = error;
        } catch (...) {
            // Preserve the first code/order when diagnostic string copying fails.
        }
        return true;
    }
    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            return value_;
        } catch (...) {
            Snapshot fallback;
            fallback.error.setErrorCode(value_.error.code());
            fallback.order = value_.order;
            return fallback;
        }
    }
    static Snapshot earlier(const Snapshot& a, const Snapshot& b) {
        return a.order != 0 && (b.order == 0 || a.order < b.order) ? a : b;
    }

private:
    inline static std::atomic<uint64_t> next_order_{1};
    mutable std::mutex                  mutex_;
    Snapshot                            value_;
};

template<typename T>
class ErrorResult {
public:
    ErrorResult(ErrorCode code, std::string message): status_(code, message) {}

    ErrorResult(ErrorInfo status): status_(status) {}

    ErrorResult(T&& value): value_(std::move(value)) {}

    bool ok() const {
        return status_.ok();
    }

    const ErrorInfo& status() const {
        return status_;
    }

    const T& value() const {
        return value_;
    }

    T& value() {
        return value_;
    }

    void setStatus(const ErrorInfo& new_status) {
        status_ = new_status;
    }

private:
    ErrorInfo status_;
    T         value_;
};

}  // namespace rtp_llm
