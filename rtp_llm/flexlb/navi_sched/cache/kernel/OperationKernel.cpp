#include <atomic>

#include "navi/engine/Kernel.h"
#include "resource/StoreR.h"

namespace navi_sched {
namespace cache {
class StreamKernel : public navi::Kernel {
public:
    ~StreamKernel() override {
        if (_store && _session) { _store->endSession(_session, _capacity); }
    }
    void def(navi::KernelDefBuilder &builder) const override {
        builder.name("navi_sched.cache.stream_k")
            .input("request", OPERATION_TYPE_ID, navi::IT_OPTIONAL)
            .output("reply", OPERATION_TYPE_ID);
    }
    navi::ErrorCode init(navi::KernelInitContext &ctx) override {
        static std::atomic<uint64_t> nextSession{1};
        _session = nextSession.fetch_add(1, std::memory_order_relaxed);
        _capacity = ctx.createAsyncPipe(navi::AS_INDEPENDENT);
        if (!_capacity || !_store) { return navi::EC_INIT_SUB_GRAPH; }
        _store->subscribeCapacity(_capacity);
        return navi::EC_NONE;
    }
    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override {
        navi::DataPtr input;
        bool eof = false;
        ctx.getInput(0, input, eof);
        if (input) {
            auto request = std::dynamic_pointer_cast<OperationData>(input);
            if (!request) { return navi::EC_ABORT; }
            try {
                return ctx.setOutput(0, _store->execute(*request, _session), false) ? navi::EC_NONE : navi::EC_ABORT;
            } catch (...) { return navi::EC_ABORT; }
        }
        if (eof) { return ctx.setOutput(0, nullptr, true) ? navi::EC_NONE : navi::EC_ABORT; }
        navi::DataPtr capacity;
        _capacity->getData(capacity, eof);
        if (capacity && !ctx.setOutput(0, capacity, false)) { return navi::EC_ABORT; }
        return navi::EC_NONE;
    }
private:
    navi::AsyncPipePtr _capacity;
    uint64_t _session = 0;
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(StoreR, _store);
};
REGISTER_KERNEL(StreamKernel);
} // namespace cache
} // namespace navi_sched
