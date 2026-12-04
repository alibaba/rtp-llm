#include <stdexcept>

#include "data/OperationData.h"
#include "navi/engine/Type.h"

namespace navi_sched {
namespace cache {
const std::string OPERATION_TYPE_ID = "NaviSchedCacheOperationType";
const std::string REQUEST_DATA_NAME = "navi_sched.cache.request";

void writeChunk(autil::DataBuffer &buffer, const Chunk &c) {
    buffer.write(c.version);
    buffer.write(c.keyHash);
    buffer.write(c.generation);
    buffer.write(c.attemptId);
    buffer.write(c.index);
    buffer.write(c.offset);
    buffer.write(c.length);
    buffer.write(c.previousHash);
    buffer.write(c.contentHash);
    buffer.write(c.chainHash);
}

void readChunk(autil::DataBuffer &buffer, Chunk &c) {
    buffer.read(c.version);
    buffer.read(c.keyHash);
    buffer.read(c.generation);
    buffer.read(c.attemptId);
    buffer.read(c.index);
    buffer.read(c.offset);
    buffer.read(c.length);
    buffer.read(c.previousHash);
    buffer.read(c.contentHash);
    buffer.read(c.chainHash);
}

OperationData::OperationData() : navi::Data(OPERATION_TYPE_ID) {}

void OperationData::serialize(autil::DataBuffer &buffer) const {
    buffer.write(version);
    buffer.write(static_cast<uint32_t>(action));
    buffer.write(status);
    buffer.write(requestId);
    buffer.write(availableBytes);
    buffer.write(keyHash);
    buffer.write(generation);
    buffer.write(recordId);
    writeChunk(buffer, chunk);
    buffer.write(bytes);
    buffer.write(static_cast<uint32_t>(chunks.size()));
    for (const auto &value : chunks) { writeChunk(buffer, value); }
    if (version == 3 || version == 4) {
        buffer.write(parentHash);
        buffer.write(filePath);
        buffer.write(groupGeneration);
        buffer.write(static_cast<uint32_t>(files.size()));
        for (const auto &file : files) {
            buffer.write(file.filePath); buffer.write(file.keyHash); buffer.write(file.generation);
            buffer.write(file.chunkCount); buffer.write(file.totalBytes);
        }
    }
    if (version == 4) {
        buffer.write(sourceVersion); buffer.write(remainingTtlUs); buffer.write(nodeId);
    }
}

void OperationData::deserialize(autil::DataBuffer &buffer) {
    uint32_t operation = 0;
    uint32_t count = 0;
    buffer.read(version);
    buffer.read(operation);
    if ((version != 2 && version != 3 && version != 4)
        || operation > static_cast<uint32_t>(version == 4 ? Action::HAS_CHUNK
                                                       : version == 3 ? Action::DELETE_FILES : Action::CAPACITY)) {
        throw std::invalid_argument("unsupported cache operation");
    }
    action = static_cast<Action>(operation);
    buffer.read(status);
    buffer.read(requestId);
    buffer.read(availableBytes);
    buffer.read(keyHash);
    buffer.read(generation);
    buffer.read(recordId);
    readChunk(buffer, chunk);
    buffer.read(bytes);
    buffer.read(count);
    if (count > 16384 || bytes.size() > 8 * 1024 * 1024) {
        throw std::invalid_argument("cache operation exceeds wire limit");
    }
    chunks.resize(count);
    for (auto &value : chunks) { readChunk(buffer, value); }
    if (version == 3 || version == 4) {
        buffer.read(parentHash); buffer.read(filePath); buffer.read(groupGeneration);
        buffer.read(count);
        if (count > 16384 || filePath.size() > 4096 || groupGeneration.size() > 256) {
            throw std::invalid_argument("file operation exceeds wire limit");
        }
        files.resize(count);
        for (auto &file : files) {
            buffer.read(file.filePath); buffer.read(file.keyHash); buffer.read(file.generation);
            buffer.read(file.chunkCount); buffer.read(file.totalBytes);
            if (file.filePath.size() > 4096 || file.keyHash.size() != 64 || file.generation.size() > 256) {
                throw std::invalid_argument("invalid file metadata");
            }
        }
    }
    if (version == 4) {
        buffer.read(sourceVersion); buffer.read(remainingTtlUs); buffer.read(nodeId);
        if ((sourceVersion != 2 && sourceVersion != 3) || remainingTtlUs < 0 || nodeId.size() > 64) {
            throw std::invalid_argument("invalid migration identity or lifetime");
        }
    }
}

std::string OperationData::encode() const {
    autil::DataBuffer buffer;
    serialize(buffer);
    return std::string(buffer.getData(), buffer.getDataLen());
}

std::shared_ptr<OperationData> OperationData::decode(const std::string &bytes) {
    autil::DataBuffer buffer(const_cast<char *>(bytes.data()), bytes.size());
    auto result = std::make_shared<OperationData>();
    result->deserialize(buffer);
    if (buffer.getDataLen() != 0) { throw std::invalid_argument("trailing cache operation bytes"); }
    return result;
}

class OperationType : public navi::Type {
public:
    OperationType() : navi::Type(NAVI_TYPE_PARAM, OPERATION_TYPE_ID) {}
    navi::TypeErrorCode serialize(navi::TypeContext &ctx, const navi::DataPtr &data) const override {
        auto *operation = dynamic_cast<OperationData *>(data.get());
        if (!operation) { return navi::TEC_TYPE_MISMATCH; }
        operation->serialize(ctx.getDataBuffer());
        return navi::TEC_NONE;
    }
    navi::TypeErrorCode deserialize(navi::TypeContext &ctx, navi::DataPtr &data) const override {
        auto operation = std::make_shared<OperationData>();
        try { operation->deserialize(ctx.getDataBuffer()); }
        catch (...) { return navi::TEC_TYPE_MISMATCH; }
        data = operation;
        return navi::TEC_NONE;
    }
};
REGISTER_TYPE(OperationType);
} // namespace cache
} // namespace navi_sched
