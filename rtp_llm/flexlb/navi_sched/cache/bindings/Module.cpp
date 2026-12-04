#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "autil/MemUtil.h"
#include "common/Prefix.h"
#include "data/OperationData.h"
#include "graph/Runtime.h"
#include "resource/MigrationR.h"
#include "storage/MemoryStore.h"

namespace py = pybind11;
using namespace navi_sched;
using namespace navi_sched::cache;

PYBIND11_MODULE(_navi_sched_cache_core, m) {
    m.def("_container_memory_bytes", &autil::MemUtil::getMachineTotalMem);
    py::class_<NaviSchedCacheKey>(m, "NaviSchedCacheKey")
        .def(py::init<>())
        .def(py::init<const NaviSchedCacheKey &>())
        .def_readwrite("version", &NaviSchedCacheKey::version)
        .def_readwrite("tenant_id", &NaviSchedCacheKey::tenantId)
        .def_readwrite("namespace_name", &NaviSchedCacheKey::namespaceName)
        .def_readwrite("key", &NaviSchedCacheKey::key)
        .def_readwrite("attributes", &NaviSchedCacheKey::attributes)
        .def_readwrite("file_path", &NaviSchedCacheKey::filePath)
        .def("hash", &NaviSchedCacheKey::hash)
        .def("encode", [](const NaviSchedCacheKey &key) { return py::bytes(key.encode()); });
    m.def("_file_key_hash", &fileKeyHash);
    py::class_<Chunk>(m, "_Chunk")
        .def(py::init<>())
        .def_readwrite("version", &Chunk::version)
        .def_readwrite("key_hash", &Chunk::keyHash)
        .def_readwrite("generation", &Chunk::generation)
        .def_readwrite("attempt_id", &Chunk::attemptId)
        .def_readwrite("index", &Chunk::index)
        .def_readwrite("offset", &Chunk::offset)
        .def_readwrite("length", &Chunk::length)
        .def_readwrite("previous_hash", &Chunk::previousHash)
        .def_readwrite("content_hash", &Chunk::contentHash)
        .def_readwrite("chain_hash", &Chunk::chainHash)
        .def("calculate_hash", &Chunk::calculateHash);
    py::class_<ChunkData>(m, "_ChunkData")
        .def(py::init<>())
        .def_readwrite("chunk", &ChunkData::chunk)
        .def_property("data", [](const ChunkData &v) { return py::bytes(v.bytes); },
                      [](ChunkData &v, py::bytes bytes) { v.bytes = bytes; });
    py::class_<Prefix>(m, "_Prefix")
        .def_readonly("generation", &Prefix::generation)
        .def_readonly("last_hash", &Prefix::lastHash)
        .def_readonly("chunk_count", &Prefix::chunkCount)
        .def_property_readonly("data", [](const Prefix &v) { return py::bytes(v.bytes); });
    py::enum_<Action>(m, "_Action")
        .value("PUT", Action::PUT).value("LIST", Action::LIST)
        .value("GET", Action::GET).value("DELETE_GENERATION", Action::DELETE_GENERATION)
        .value("RESERVE", Action::RESERVE).value("CAPACITY", Action::CAPACITY)
        .value("LIST_FILES", Action::LIST_FILES).value("DELETE_FILES", Action::DELETE_FILES);
    m.attr("_STATUS_FULL") = py::int_(static_cast<uint32_t>(StoreResult::FULL));
    py::class_<PrefixCollector>(m, "_PrefixCollector")
        .def(py::init<const NaviSchedCacheKey &>())
        .def("add_reply", [](PrefixCollector &collector, const OperationData &request,
                              const std::shared_ptr<OperationData> &reply) {
            return reply && request.action == Action::GET && reply->action == Action::GET &&
                reply->status == 0 && reply->keyHash == request.keyHash &&
                reply->chunk.chainHash == request.recordId &&
                reply->chunk.generation == request.generation &&
                collector.add(reply->chunk, reply->bytes);
        }, py::call_guard<py::gil_scoped_release>())
        .def("finish", &PrefixCollector::finish, py::call_guard<py::gil_scoped_release>());
    py::class_<FileInfo>(m, "_FileInfo")
        .def_readonly("file_path", &FileInfo::filePath)
        .def_readonly("key_hash", &FileInfo::keyHash)
        .def_readonly("generation", &FileInfo::generation)
        .def_readonly("chunk_count", &FileInfo::chunkCount)
        .def_readonly("total_bytes", &FileInfo::totalBytes);
    py::class_<OperationData, std::shared_ptr<OperationData>>(m, "_Operation")
        .def(py::init<>())
        .def_readwrite("version", &OperationData::version)
        .def_readwrite("parent_hash", &OperationData::parentHash)
        .def_readwrite("file_path", &OperationData::filePath)
        .def_readwrite("group_generation", &OperationData::groupGeneration)
        .def_readonly("files", &OperationData::files)
        .def_readwrite("action", &OperationData::action)
        .def_readwrite("status", &OperationData::status)
        .def_readwrite("key_hash", &OperationData::keyHash)
        .def_readwrite("generation", &OperationData::generation)
        .def_readwrite("record_id", &OperationData::recordId)
        .def_readwrite("chunk", &OperationData::chunk)
        .def_readwrite("chunks", &OperationData::chunks)
        .def_property("data", [](const OperationData &v) { return py::bytes(v.bytes); },
                      [](OperationData &v, py::bytes bytes) { v.bytes = bytes; });
    py::class_<Node>(m, "_Node")
        .def(py::init<>()).def_readwrite("host", &Node::host)
        .def_readwrite("port", &Node::port).def_readwrite("biz", &Node::biz)
        .def_readonly("available_bytes", &Node::availableBytes);
    py::class_<MigrationOptions>(m, "_MigrationOptions")
        .def(py::init<>())
        .def_readwrite("enabled", &MigrationOptions::enabled)
        .def_readwrite("rpc_timeout_ms", &MigrationOptions::rpcTimeoutMs)
        .def_readwrite("max_chunks", &MigrationOptions::maxChunks)
        .def_readwrite("max_bytes", &MigrationOptions::maxBytes)
        .def_readwrite("per_target_chunks", &MigrationOptions::perTargetChunks)
        .def_readwrite("per_target_bytes", &MigrationOptions::perTargetBytes)
        .def_readwrite("max_targets", &MigrationOptions::maxTargets)
        .def_readwrite("max_pending_deletes", &MigrationOptions::maxPendingDeletes)
        .def_readwrite("max_delete_bytes", &MigrationOptions::maxDeleteBytes);
    py::class_<Runtime>(m, "_Runtime")
        .def(py::init<>())
        .def("configure_migration", &Runtime::configureMigration)
        .def("drain", &Runtime::drain, py::call_guard<py::gil_scoped_release>())
        .def("start", &Runtime::start, py::arg("name"), py::arg("biz"), py::arg("config"),
             py::arg("port"), py::arg("http_port") = 0, py::call_guard<py::gil_scoped_release>())
        .def("close", &Runtime::stop, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("port", &Runtime::port)
        .def("nodes", &Runtime::nodes, py::call_guard<py::gil_scoped_release>())
        .def("wait_nodes", &Runtime::waitNodes, py::call_guard<py::gil_scoped_release>())
        .def("connection_stats", &Runtime::connectionStats, py::call_guard<py::gil_scoped_release>())
        .def("discovery_stats", &Runtime::discoveryStats, py::call_guard<py::gil_scoped_release>())
        .def("call", &Runtime::call, py::call_guard<py::gil_scoped_release>())
        .def("report_client_operation", &Runtime::reportClientOperation)
        .def("report_client_keys", &Runtime::reportClientKeys)
        .def("report_client_read_success", &Runtime::reportClientReadSuccess);

    m.def("_sha256", [](py::bytes bytes) {
        const std::string input = bytes;
        py::gil_scoped_release release;
        return sha256(input);
    });
    m.def("_prefix_root", &prefixRoot);
    m.def("_assemble_prefix", &assemblePrefix, py::call_guard<py::gil_scoped_release>());
}
