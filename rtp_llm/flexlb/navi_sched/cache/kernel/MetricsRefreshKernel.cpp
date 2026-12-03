#include "common/Metrics.h"
#include "resource/StoreR.h"
#include "kmonitor/client/MetricsReporterR.h"
#include "navi/engine/AsyncPipe.h"
#include "navi/engine/Kernel.h"

namespace navi_sched {
namespace cache {

class MetricsRefreshKernel : public navi::Kernel {
public:
    void def(navi::KernelDefBuilder &builder) const override {
        builder.name("navi_sched.cache.metrics_refresh_k").output("closed", "");
    }

    navi::ErrorCode init(navi::KernelInitContext &ctx) override {
        // KMonitor recycles QPS tag sets after 20 untouched sampling intervals.
        // FATAL metrics have a one-second sampling interval.
        _timer = ctx.createAsyncPipe(navi::AS_INDEPENDENT);
        return _timer && ctx.registerPeriodicPipe(_timer, 5000, -1)
            ? navi::EC_NONE : navi::EC_INIT_SUB_GRAPH;
    }

    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override {
        navi::DataPtr data;
        bool eof = false;
        _timer->getData(data, eof);
        if (eof) {
            return ctx.setOutput(0, nullptr, true) ? navi::EC_NONE : navi::EC_ABORT;
        }
        refreshIdleRates(_reporter->getReporter());
        return navi::EC_NONE;
    }

private:
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(kmonitor::MetricsReporterR, _reporter);
    navi::AsyncPipePtr _timer;
};

class StoreMaintenanceKernel : public navi::Kernel {
public:
    void def(navi::KernelDefBuilder &builder) const override {
        builder.name("navi_sched.cache.store_maintenance_k").output("closed", "");
    }
    navi::ErrorCode init(navi::KernelInitContext &ctx) override {
        _timer = ctx.createAsyncPipe(navi::AS_INDEPENDENT);
        return _timer && ctx.registerPeriodicPipe(_timer, 1000, -1)
            ? navi::EC_NONE : navi::EC_INIT_SUB_GRAPH;
    }
    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override {
        navi::DataPtr data;
        bool eof = false;
        _timer->getData(data, eof);
        if (eof) { return ctx.setOutput(0, nullptr, true) ? navi::EC_NONE : navi::EC_ABORT; }
        _store->maintain();
        return navi::EC_NONE;
    }
private:
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(StoreR, _store);
    navi::AsyncPipePtr _timer;
};

REGISTER_KERNEL(StoreMaintenanceKernel);
REGISTER_KERNEL(MetricsRefreshKernel);
} // namespace cache
} // namespace navi_sched
