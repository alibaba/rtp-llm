#pragma once

#include "autil/DataBuffer.h"
#include "common/Prefix.h"
#include "navi/engine/Data.h"

namespace navi_sched {
namespace cache {

extern const std::string OPERATION_TYPE_ID;
extern const std::string REQUEST_DATA_NAME;
enum class Action : uint32_t { PUT = 0, LIST = 1, GET = 2, DELETE_GENERATION = 3, RESERVE = 4, CAPACITY = 5 };

class OperationData : public navi::Data {
public:
    OperationData();
    void serialize(autil::DataBuffer &buffer) const;
    void deserialize(autil::DataBuffer &buffer);
    std::string encode() const;
    static std::shared_ptr<OperationData> decode(const std::string &bytes);

    uint32_t version = 2;
    Action action = Action::LIST;
    uint32_t status = 0;
    uint64_t requestId = 0;
    int64_t availableBytes = -1;
    std::string keyHash;
    std::string generation;
    std::string recordId;
    Chunk chunk;
    std::string bytes;
    std::vector<Chunk> chunks;
};

void writeChunk(autil::DataBuffer &buffer, const Chunk &chunk);
void readChunk(autil::DataBuffer &buffer, Chunk &chunk);
} // namespace cache
} // namespace navi_sched
