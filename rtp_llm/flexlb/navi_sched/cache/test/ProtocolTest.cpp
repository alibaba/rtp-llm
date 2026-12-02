#include <stdexcept>

#include "common/Prefix.h"
#include "unittest/unittest.h"

namespace navi_sched {
namespace cache {

TEST(CacheProtocolTest, KeyIdentityAndEncoding) {
    NaviSchedCacheKey a;
    a.tenantId = "tenant";
    a.namespaceName = "video";
    a.key = "input";
    a.attributes = {{"model", "v1"}, {"input", "v2"}};
    auto b = a;
    b.attributes.clear();
    b.attributes.emplace("input", "v2");
    b.attributes.emplace("model", "v1");
    EXPECT_EQ(a.encode(), b.encode());
    EXPECT_EQ(a.hash(), b.hash());
    b.tenantId = "other";
    EXPECT_NE(a.hash(), b.hash());
    b = a;
    b.namespaceName = "other";
    EXPECT_NE(a.hash(), b.hash());
    b = a;
    b.attributes["model"] = "v2";
    EXPECT_NE(a.hash(), b.hash());
    b = a;
    b.version = 2;
    EXPECT_THROW(b.hash(), std::invalid_argument);
    a.namespaceName = "ab";
    a.key = "c";
    b = a;
    b.namespaceName = "a";
    b.key = "bc";
    EXPECT_NE(a.hash(), b.hash());
    EXPECT_EQ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", sha256("abc"));
    NaviSchedCacheKey vector;
    vector.tenantId = "t";
    vector.namespaceName = "n";
    vector.key = "k";
    EXPECT_EQ("d083dd187ccfac72d369bb5922c2ceeaa78fca0b48632e9df0a2834abd25932d", vector.hash());
}

} // namespace cache
} // namespace navi_sched
