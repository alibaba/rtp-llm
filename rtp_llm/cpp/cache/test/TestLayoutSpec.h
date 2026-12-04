#pragma once

#include <unordered_set>

#include "rtp_llm/cpp/cache/CacheConfig.h"

namespace rtp_llm::test {

// Explicit layouts for tests of buffer strides and transfer boundaries.
struct TestLayoutSpec: KVCacheSpec {
    TestLayoutSpec(const KVCacheSpec& source, size_t kv_stride, size_t scale_stride):
        KVCacheSpec(source),
        elems(source.block_size()),
        k_elems(source.k_block_size()),
        v_elems(source.v_block_size()),
        kv_bytes(kv_stride),
        k_bytes(source.k_block_size_bytes()),
        v_bytes(source.v_block_size_bytes()),
        payload(source.block_payload_bytes()),
        k_payload(source.k_block_payload_bytes()),
        v_payload(source.v_block_payload_bytes()),
        scale_bytes(scale_stride),
        k_scale_bytes(source.k_scale_block_size_bytes()),
        v_scale_bytes(source.v_scale_block_size_bytes()),
        dtype(source.memoryLayoutDType()) {}

    size_t block_size() const override {
        return elems;
    }
    size_t k_block_size() const override {
        return k_elems;
    }
    size_t v_block_size() const override {
        return v_elems;
    }
    size_t block_size_bytes() const override {
        return kv_bytes;
    }
    size_t k_block_size_bytes() const override {
        return k_bytes;
    }
    size_t v_block_size_bytes() const override {
        return v_bytes;
    }
    size_t block_payload_bytes() const override {
        return payload;
    }
    size_t k_block_payload_bytes() const override {
        return k_payload;
    }
    size_t v_block_payload_bytes() const override {
        return v_payload;
    }
    size_t scale_block_size_bytes() const override {
        return scale_bytes;
    }
    size_t k_scale_block_size_bytes() const override {
        return k_scale_bytes;
    }
    size_t v_scale_block_size_bytes() const override {
        return v_scale_bytes;
    }
    DataType memoryLayoutDType() const override {
        return dtype;
    }
    KVCacheSpecPtr clone() const override {
        return std::make_shared<TestLayoutSpec>(*this);
    }
    std::string debugString(size_t indent = 0) const override {
        return commonDebugString(indent);
    }

    size_t   elems, k_elems, v_elems;
    size_t   kv_bytes, k_bytes, v_bytes;
    size_t   payload, k_payload, v_payload;
    size_t   scale_bytes, k_scale_bytes, v_scale_bytes;
    DataType dtype;
};

inline void setGroupLayout(GroupBase& group, size_t kv_stride, size_t scale_stride) {
    RTP_LLM_CHECK(group.spec != nullptr);
    if (group.spec->block_size_bytes() == kv_stride && group.spec->scale_block_size_bytes() == scale_stride) {
        return;
    }
    group.spec = std::make_shared<TestLayoutSpec>(*group.spec, kv_stride, scale_stride);
}

inline void applyGroupBlockLayout(CacheConfig&                    config,
                                  const std::vector<std::string>& group_tags,
                                  const std::vector<uint32_t>&    block_nums,
                                  const std::vector<size_t>&      kv_strides,
                                  const std::vector<size_t>&      scale_strides) {
    const auto count = config.groups().size();
    RTP_LLM_CHECK(group_tags.size() == count && block_nums.size() == count && kv_strides.size() == count
                  && scale_strides.size() == count);
    PPBlockNumOverrides overrides;
    for (size_t row = 0; row < count; ++row) {
        const auto& group = config.group(group_tags[row]);
        RTP_LLM_CHECK(group.kvBlockStrideBytes() == kv_strides[row]);
        RTP_LLM_CHECK(group.kvScaleStrideBytes() == scale_strides[row]);
        RTP_LLM_CHECK(overrides.emplace(group_tags[row], block_nums[row]).second);
    }
    config.finalizeBlockNums(1, RuntimeConfig{}, &overrides);
}

inline void setGroupBlockLayout(CacheConfig&                    config,
                                const std::vector<std::string>& group_tags,
                                const std::vector<uint32_t>&    block_nums,
                                const std::vector<size_t>&      kv_strides,
                                const std::vector<size_t>&      scale_strides) {
    auto groups = config.moduleTopology(0).groups();
    RTP_LLM_CHECK(groups.size() == group_tags.size());
    RTP_LLM_CHECK(groups.size() == block_nums.size());
    RTP_LLM_CHECK(groups.size() == kv_strides.size());
    RTP_LLM_CHECK(groups.size() == scale_strides.size());
    std::unordered_set<std::string> seen_tags;
    for (size_t row = 0; row < groups.size(); ++row) {
        RTP_LLM_CHECK(seen_tags.emplace(group_tags[row]).second);
        auto group = std::find_if(
            groups.begin(), groups.end(), [&](const GroupBase& candidate) { return candidate.tag == group_tags[row]; });
        RTP_LLM_CHECK(group != groups.end());
        setGroupLayout(*group, kv_strides[row], scale_strides[row]);
    }
    auto candidate = config;
    candidate.setTopology(std::move(groups), config.moduleTopology(0).layers());
    test::applyGroupBlockLayout(candidate, group_tags, block_nums, kv_strides, scale_strides);
    config = std::move(candidate);
}

}  // namespace rtp_llm::test
