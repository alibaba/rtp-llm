#include "rtp_llm/cpp/normal_engine/AgreedDpDecodeCoordinator.h"

#include <memory>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace rtp_llm {
namespace py = pybind11;

PYBIND11_MODULE(libagreed_dp_decode_coordinator_test_bindings, m) {
    py::enum_<DecodeExecutionMode>(m, "Mode")
        .value("EAGER", DecodeExecutionMode::EAGER)
        .value("GRAPH", DecodeExecutionMode::GRAPH);
    py::enum_<DecodeExecutionPhase>(m, "Phase")
        .value("TARGET", DecodeExecutionPhase::TARGET)
        .value("TARGET_VERIFY", DecodeExecutionPhase::TARGET_VERIFY)
        .value("MTP_DRAFT", DecodeExecutionPhase::MTP_DRAFT)
        .value("MTP_COMMIT", DecodeExecutionPhase::MTP_COMMIT)
        .value("DSPARK_PROPOSAL", DecodeExecutionPhase::DSPARK_PROPOSAL)
        .value("DSPARK_COMMIT", DecodeExecutionPhase::DSPARK_COMMIT);
    py::enum_<DecodeReplicaRound>(m, "Round")
        .value("IDLE", DecodeReplicaRound::IDLE)
        .value("EXECUTE", DecodeReplicaRound::EXECUTE)
        .value("PAUSED", DecodeReplicaRound::PAUSED)
        .value("STOP", DecodeReplicaRound::STOP)
        .value("INVALID", DecodeReplicaRound::INVALID);
    py::class_<DecodeExecution>(m, "DecodeExecution")
        .def_readonly("mode", &DecodeExecution::mode)
        .def_readonly("phase", &DecodeExecution::phase)
        .def_readonly("bucket", &DecodeExecution::bucket)
        .def_readonly("token_width", &DecodeExecution::token_width);
    py::class_<AgreedDpDecodeCoordinator>(m, "Coordinator")
        .def(py::init([](int world_size, std::vector<int> capture_buckets, int timeout_seconds) {
                 return std::make_unique<AgreedDpDecodeCoordinator>(
                     world_size, std::move(capture_buckets), timeout_seconds);
             }),
             py::arg("world_size"),
             py::arg("capture_buckets"),
             py::arg("timeout_seconds") = 0,
             py::call_guard<py::gil_scoped_release>())
        .def("verify_captured_catalog", &AgreedDpDecodeCoordinator::verifyCapturedCatalog)
        .def("begin_round", &AgreedDpDecodeCoordinator::beginRound)
        .def("agree_scheduled_requests", &AgreedDpDecodeCoordinator::agreeScheduledRequests)
        .def("resolve_execution", &AgreedDpDecodeCoordinator::resolveExecution)
        .def("agree_speculative_status", &AgreedDpDecodeCoordinator::agreeSpeculativeStatus);
}

}  // namespace rtp_llm
