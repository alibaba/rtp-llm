#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <fstream>
#include <sstream>

#include "http_server/HttpServer.h"
#include "rtp_llm/cpp/api_server/ConstraintTreeService.h"
#include "rtp_llm/cpp/api_server/common/HealthService.h"
#include "rtp_llm/cpp/models/logits_processor/ConstraintTreeCsr.h"

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "usage: constraint_tree_test_server <port> [mapping_json_file]" << std::endl;
        return 2;
    }

    const int port = std::atoi(argv[1]);
    if (port <= 0 || port > 65535) {
        std::cerr << "port must be between 1 and 65535" << std::endl;
        return 2;
    }

    std::string mapping_json = "{}";
    if (argc == 3) {
        std::ifstream input(argv[2]);
        if (!input) {
            return 2;
        }
        std::ostringstream contents;
        contents << input.rdbuf();
        mapping_json = contents.str();
    }
    auto service = std::make_shared<rtp_llm::ConstraintTreeService>(-1, mapping_json);
    auto server  = std::make_shared<http_server::HttpServer>(nullptr, 2, 50, std::numeric_limits<int>::max());
    auto health  = std::make_shared<rtp_llm::HealthService>(
        [] { return rtp_llm::ConstraintTreeCsrManager::instance()->snapshot() != nullptr; });
    if (!rtp_llm::registerHealthServiceStatic(*server, health)) {
        return 1;
    }
    if (!server->RegisterRoute(
            "POST",
            "/update_constraint_tree",
            [service](std::unique_ptr<http_server::HttpResponseWriter> writer,
                      const http_server::HttpRequest& request) { service->updateConstraintTree(writer, request); })
        || !server->RegisterRoute(
            "POST",
            "/update_constraint_tree_chunk",
            [service](std::unique_ptr<http_server::HttpResponseWriter> writer,
                      const http_server::HttpRequest& request) { service->updateConstraintTreeChunk(writer, request); })
        || !server->RegisterRoute(
            "GET",
            "/constraint_tree_status",
            [service](std::unique_ptr<http_server::HttpResponseWriter> writer,
                      const http_server::HttpRequest& request) { service->constraintTreeStatus(writer, request); })
        || !server->RegisterRoute(
            "GET",
            "/constraint_tree_mapping",
            [service](std::unique_ptr<http_server::HttpResponseWriter> writer, const http_server::HttpRequest&) {
                service->constraintTreeMapping(writer, true);
            })
        || !server->RegisterRoute(
            "GET",
            "/constraint_tree_mapping_status",
            [service](std::unique_ptr<http_server::HttpResponseWriter> writer, const http_server::HttpRequest&) {
                service->constraintTreeMapping(writer, false);
            })
        || !server->Start("tcp:127.0.0.1:" + std::to_string(port))) {
        std::cerr << "failed to start constraint-tree test server" << std::endl;
        return 1;
    }

    std::cout << "READY " << port << std::endl;
    std::string ignored;
    std::getline(std::cin, ignored);
    server->Stop();
    return 0;
}
