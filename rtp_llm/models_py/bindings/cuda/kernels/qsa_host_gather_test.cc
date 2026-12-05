#include <gtest/gtest.h>

#include <array>

#include "rtp_llm/models_py/bindings/cuda/kernels/qsa_host_gather.h"

namespace rtp_llm::qsa {
namespace {

constexpr int kPageTokens = 128;
constexpr int kKvPlanes = 8;
constexpr size_t kPayloadBytes = kPageTokens * kKvPlanes * (256 + 4);
alignas(16) const std::array<uint8_t, kPayloadBytes> host_record{};
alignas(16) std::array<uint8_t, 3 * kPayloadBytes> device_storage{};

TEST(QsaHostGatherContractTest, ReplayRowsValidateGenerationBeforeReadingAnyPage) {
    std::array<HostGatherRow, 3> rows{{{17, 128, 1}, {82, 128, 1}, {0, 0, 0}}};
    const std::array<uint64_t, 3> expected{{18, 82, 0}};
    const std::array<HostGatherPage, 3> pages{{{nullptr, 23, 0, 17}, {host_record.data(), 7, kPayloadBytes, 82}, {}}};
    const std::array<HostGatherAtom, 3> atoms{{{23, 8, 1, 4}, {7, 4, 1, 4}, {}}};
    std::array<HostGatherStatus, 3> status{};
    const HostGatherPlane kv{device_storage.data(), 0, kPageTokens * kKvPlanes * 256, 256, device_storage.size()};
    const HostGatherPlane scale{device_storage.data(), kv.device_page_stride, kPageTokens * kKvPlanes * 4, 4, device_storage.size()};
    HostGatherPlan plan{rows.data(), expected.data(), pages.data(), atoms.data(), status.data(),
                        3, 1, 1, kPageTokens, 4, 2, kKvPlanes};

    EXPECT_EQ(validateHostGatherRow(plan, 0), HostGatherStatus::STALE);
    EXPECT_EQ(validateHostGatherRow(plan, 1), HostGatherStatus::READY);
    EXPECT_EQ(validateHostGatherRow(plan, 2), HostGatherStatus::EMPTY);
    EXPECT_EQ(validateHostGatherAtom(plan, 1, atoms[1], kv, scale), HostGatherStatus::READY);

    auto stale_page = atoms[1];
    stale_page.page_generation--;
    EXPECT_EQ(validateHostGatherAtom(plan, 1, stale_page, kv, scale), HostGatherStatus::STALE);
    auto out_of_range = atoms[1];
    out_of_range.token = kPageTokens;
    EXPECT_EQ(validateHostGatherAtom(plan, 1, out_of_range, kv, scale), HostGatherStatus::INVALID);

    // The same buffers are updated in place on the next replay.
    rows[1] = {0, 0, 0};
    EXPECT_EQ(validateHostGatherRow(plan, 1), HostGatherStatus::STALE);
}

TEST(QsaHostGatherContractTest, LogicalTokensCrossUint16BoundaryWithIndependentScalePlane) {
    constexpr int kColumns = 2049;
    const HostGatherRow row{1, 262148, 2};
    const uint64_t expected = 1;
    std::array<HostGatherPage, kColumns> pages{};
    pages[2047] = {host_record.data(), 5, kPayloadBytes, 1};
    pages[2048] = {host_record.data(), 6, kPayloadBytes, 1};
    const std::array<HostGatherAtom, 2> atoms{{{5, 262140, 1, 0}, {6, 262144, 1, 4}}};
    HostGatherStatus status{};
    const HostGatherPlane kv{device_storage.data(), 0, kPageTokens * kKvPlanes * 256, 256, device_storage.size()};
    const HostGatherPlane scale{device_storage.data(), kv.device_page_stride, kPageTokens * kKvPlanes * 4, 4, device_storage.size()};
    HostGatherPlan plan{&row, &expected, pages.data(), atoms.data(), &status,
                        1, kColumns, 2, kPageTokens, 4, 2, kKvPlanes};

    EXPECT_EQ(hostGatherAtomSlot(atoms[0].token, 4), 65535);
    EXPECT_EQ(hostGatherAtomSlot(atoms[1].token, 4), 65536);
    EXPECT_EQ(validateHostGatherAtom(plan, 0, atoms[0], kv, scale), HostGatherStatus::READY);
    EXPECT_EQ(validateHostGatherAtom(plan, 0, atoms[1], kv, scale), HostGatherStatus::READY);
    EXPECT_EQ(hostGatherOffset(plan, kv, 7, atoms[0].token), 261120u);
    EXPECT_EQ(hostGatherOffset(plan, kv, 7, atoms[1].token), 229376u);
    EXPECT_EQ(hostGatherOffset(plan, scale, 7, atoms[0].token), 4080u);
    EXPECT_EQ(hostGatherOffset(plan, scale, 7, atoms[1].token), 3584u);
    pages[2048].payload_bytes -= 4;
    EXPECT_EQ(validateHostGatherAtom(plan, 0, atoms[1], kv, scale), HostGatherStatus::INVALID);
}

TEST(QsaHostGatherContractTest, DeviceOnlyHostMissAndPaddingKeepDistinctReplayStatus) {
    std::array<HostGatherRow, 3> input{{{19, 128, 1}, {32, 128, 1}, {0, 0, 0}}};
    std::array<HostGatherRow, 3> resolved{{{19, 128, 0}, {32, 128, 1}, {0, 0, 0}}};
    std::array<uint64_t, 3> generations{{19, 32, 0}};
    std::array<HostGatherPage, 3> pages{{{}, {host_record.data(), 7, kPayloadBytes, 32}, {}}};
    std::array<HostGatherAtom, 3> atoms{{{}, {7, 0, 2, 4}, {}}};
    std::array<HostGatherStatus, 3> status{};
    const std::array<int32_t, 3> tables{{1, 0, 0}};
    // Two candidate slots per query and one trailing count. Deliberately
    // leave old data after the count so a missing mask changes the result.
    const std::array<int32_t, 9> selected{{0, 120, 1, 3, 124, 1, 3, 3, 0}};
    std::array<int32_t, 96> directory{};
    const HostGatherPlane kv{device_storage.data(), 0, kPageTokens * kKvPlanes * 256, 256, device_storage.size()};
    const HostGatherPlane scale{};
    const HostGatherPlan plan{resolved.data(), generations.data(), pages.data(), atoms.data(), status.data(),
                              3, 1, 1, kPageTokens, 4, 3, kKvPlanes};
    HostGatherResolve resolve{};
    resolve.input_rows = input.data();
    resolve.selected = selected.data();
    resolve.device_table = tables.data();
    resolve.directory = directory.data();
    resolve.resolved_atoms = atoms.data();
    resolve.queries_per_row = 1;
    resolve.selected_width = 2;
    resolve.selected_stride = 3;
    resolve.selected_has_count = true;

    for (int row = 0; row < 3; ++row) {
        status[row] = resolveHostGatherLiveness(plan, resolve, row);
        if (status[row] == HostGatherStatus::READY) {
            status[row] = validateHostGatherRow(plan, row, true);
        }
    }
    EXPECT_EQ(status, (std::array{HostGatherStatus::READY, HostGatherStatus::READY, HostGatherStatus::EMPTY}));
    EXPECT_EQ(validateHostGatherAtom(plan, 1, atoms[1], kv, scale), HostGatherStatus::READY);
    directory[32] = 0;
    // The first atom slot in row 1 points at its first resolved atom.
    EXPECT_EQ(resolvedHostGatherLocator(plan, resolve, 0, 0, 0), 128);
    EXPECT_EQ(resolvedHostGatherLocator(plan, resolve, 1, 0, 0), 263);
    EXPECT_EQ(resolvedHostGatherLocator(plan, resolve, 1, 0, 1), -1);
    EXPECT_EQ(resolvedHostGatherLocator(plan, resolve, 2, 0, 0), -1);

    // Model a replay that updated the row and expected lease but failed to
    // replace the directory. Its old address must never reach the copy path.
    input[1].generation = resolved[1].generation = generations[1] = 33;
    EXPECT_EQ(resolveHostGatherLiveness(plan, resolve, 1), HostGatherStatus::READY);
    pages[1].mapped_record = reinterpret_cast<const uint8_t*>(uintptr_t{16});
    status[1] = validateHostGatherAtom(plan, 1, atoms[1], kv, scale);
    EXPECT_EQ(status[1], HostGatherStatus::STALE);
    EXPECT_FALSE(permitsHostGatherRead(status[1]));
    EXPECT_EQ(resolvedHostGatherLocator(plan, resolve, 1, 0, 0), -1);
    EXPECT_EQ(resolvedHostGatherLocator(plan, resolve, 1, 0, 1), -1);
    EXPECT_EQ(resolvedHostGatherLocator(plan, resolve, 0, 0, 0), 128);
}

TEST(QsaHostGatherContractTest, RejectsOverflowAndLastPageOverrunForBothPlanes) {
    HostGatherPlan plan{};
    plan.device_pages = 3;
    plan.page_tokens = kPageTokens;
    plan.kv_planes = kKvPlanes;

    alignas(16) std::array<uint8_t, 3 * kPayloadBytes> storage{};
    const size_t kv_bytes = kPageTokens * kKvPlanes * 256;
    const size_t scale_bytes = kPageTokens * kKvPlanes * sizeof(float);
    HostGatherPlane kv{storage.data(), 0, kv_bytes, 256, 3 * kv_bytes};
    HostGatherPlane scale{storage.data(), kv_bytes, scale_bytes, 4, 3 * scale_bytes};
    EXPECT_TRUE(validHostGatherPlane(kv, plan, 16));
    EXPECT_TRUE(validHostGatherPlane(scale, plan, 4));

    --kv.device_capacity_bytes;
    --scale.device_capacity_bytes;
    EXPECT_FALSE(validHostGatherPlane(kv, plan, 16));
    EXPECT_FALSE(validHostGatherPlane(scale, plan, 4));

    if constexpr (sizeof(size_t) >= sizeof(uint64_t)) {
        kv.device_page_stride = uint64_t{1} << 63;
        scale.device_page_stride = kv.device_page_stride;
        EXPECT_FALSE(validHostGatherPlane(kv, plan, 16));
        EXPECT_FALSE(validHostGatherPlane(scale, plan, 4));
    }
}

TEST(QsaHostGatherContractTest, ScratchAllocationUsesItsOwnBoundsAndVirtualLocatorRange) {
    HostGatherPlan plan{};
    plan.device_pages = 4099;
    plan.scratch_base = 4096;
    plan.page_tokens = kPageTokens;
    plan.kv_planes = kKvPlanes;
    const size_t pitch = kPageTokens * kKvPlanes * 256;
    HostGatherPlane scratch{device_storage.data(), 0, pitch, 256, 3 * pitch};
    EXPECT_TRUE(validHostGatherPlane(scratch, plan, 16));
    scratch.device_capacity_bytes -= 1;
    EXPECT_FALSE(validHostGatherPlane(scratch, plan, 16));

    const HostGatherRow row{17, 128, 1};
    const uint64_t expected = 17;
    const HostGatherPage page{host_record.data(), 8, kPayloadBytes, 17};
    plan.rows = &row;
    plan.expected_generations = &expected;
    plan.pages = &page;
    plan.page_columns = 1;
    plan.atom_tokens = 4;
    const HostGatherPlane scale{};
    EXPECT_EQ(validateHostGatherAtom(plan, 0, {8, 0, 4097, 4}, scratch, scale), HostGatherStatus::READY);
    EXPECT_EQ(validateHostGatherAtom(plan, 0, {8, 0, 4096, 4}, scratch, scale), HostGatherStatus::INVALID);
    EXPECT_EQ(validateHostGatherAtom(plan, 0, {8, 0, 5, 4}, scratch, scale), HostGatherStatus::INVALID);
    EXPECT_EQ(validateHostGatherAtom(plan, 0, {8, 0, 4099, 4}, scratch, scale), HostGatherStatus::INVALID);
}

}  // namespace
}  // namespace rtp_llm::qsa
