#pragma once

#include "aios/navi_sched/common/NaviSchedCommon.h"
#include <autil/DataBuffer.h>

namespace navi_sched {

class BlockHashUtil {
public:
    static constexpr int64_t BLOCK_SIZE = 256;
    static const NaviSchedBlockHashes &get(const NaviSchedBlockHashesConstPtr &hashes);
    static size_t size(const NaviSchedBlockHashesConstPtr &hashes);
    static bool validTokenBlocks(int64_t tokenCount, int64_t blockSize,
                                 const NaviSchedBlockHashesConstPtr &hashes);
    static size_t getMatchableBlockCount(
        int64_t tokenCount, int64_t blockSize,
        const NaviSchedBlockHashesConstPtr &hashes);
    // Callers that already hold the hash vector need not reload its shared owner.
    static size_t getMatchableBlockCountForHashCount(
        int64_t tokenCount, int64_t blockSize, size_t hashCount)
    {
        if (tokenCount <= 0 || blockSize <= 0 || tokenCount % blockSize != 0 ||
            hashCount != static_cast<size_t>(tokenCount / blockSize) || hashCount == 0) {
            return hashCount;
        }
        return hashCount - 1;
    }
    static void write(autil::DataBuffer &dataBuffer,
                      const NaviSchedBlockHashesConstPtr &hashes);
    static void read(autil::DataBuffer &dataBuffer, NaviSchedBlockHashesConstPtr &hashes);
};

}
