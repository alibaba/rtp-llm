#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <numeric>
#include <unordered_set>
#include <vector>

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

struct HotCacheHarness {
    static constexpr int32_t kAtomTokens    = 4;
    static constexpr int32_t kAtomsPerPage  = kPageTokens / kAtomTokens;
    static constexpr int32_t kResidentPages = 64;

    int32_t batch;
    int32_t columns;
    int32_t queries;
    int32_t width;
    int32_t hot_pages_per_row;
    int32_t hot_atoms;

    std::vector<HostGatherRow>    input_rows;
    std::vector<HostGatherRow>    resolved_rows;
    std::vector<uint64_t>         expected_generations;
    std::vector<HostGatherPage>   pages;
    std::vector<HostGatherAtom>   resolved_atoms;
    std::vector<HostGatherStatus> status;
    std::vector<int32_t>          device_table;
    std::vector<int32_t>          hot_pages;
    std::vector<int32_t>          visible_lengths;
    std::vector<int32_t>          selected;
    std::vector<int32_t>          locators;

    std::vector<uint64_t> slot_addr;
    std::vector<uint64_t> slot_generation;
    std::vector<int32_t>  slot_atom_in_page;
    std::vector<int32_t>  slot_logical_atom;
    std::vector<int16_t>  lru_slots;
    std::array<uint64_t, kHostGatherCounterCount> counters{};

    std::vector<uint8_t> scratch_storage;

    HotCacheHarness(int32_t b, int32_t cols, int32_t q, int32_t w, int32_t hp):
        batch(b),
        columns(cols),
        queries(q),
        width(w),
        hot_pages_per_row(hp),
        hot_atoms(hp * kAtomsPerPage),
        input_rows(b),
        resolved_rows(b),
        expected_generations(b, 1),
        pages(static_cast<size_t>(b) * cols),
        resolved_atoms(static_cast<size_t>(b) * hot_atoms),
        status(b, HostGatherStatus::EMPTY),
        device_table(static_cast<size_t>(b) * cols, 0),
        hot_pages(static_cast<size_t>(b) * hp),
        visible_lengths(static_cast<size_t>(b) * q, cols * kPageTokens),
        selected(static_cast<size_t>(b) * q * w, -1),
        locators(static_cast<size_t>(b) * q * w, -1),
        slot_addr(static_cast<size_t>(b) * hot_atoms, 0),
        slot_generation(static_cast<size_t>(b) * hot_atoms, 0),
        slot_atom_in_page(static_cast<size_t>(b) * hot_atoms, -1),
        slot_logical_atom(static_cast<size_t>(b) * hot_atoms, -1),
        lru_slots(static_cast<size_t>(b) * hot_atoms, 0),
        scratch_storage((1 + static_cast<size_t>(b) * hp) * kPageTokens * kKvPlanes * 256, 0) {
        for (int32_t r = 0; r < batch; ++r) {
            for (int32_t p = 0; p < hp; ++p) {
                hot_pages[static_cast<size_t>(r) * hp + p] = kResidentPages + 1 + r * hp + p;
            }
            for (int32_t s = 0; s < hot_atoms; ++s) {
                lru_slots[static_cast<size_t>(r) * hot_atoms + s] = static_cast<int16_t>(s);
            }
            for (int32_t c = 0; c < columns; ++c) {
                // Distinct 16B-aligned synthetic mapped addresses per (row, col).
                const auto fake_addr = reinterpret_cast<const uint8_t*>(
                    uintptr_t{0x100000} + static_cast<uintptr_t>(r * columns + c) * 4096u);
                pages[static_cast<size_t>(r) * columns + c] = {
                    fake_addr, static_cast<uint64_t>(100 + r * columns + c), kPayloadBytes, expected_generations[r]};
            }
            input_rows[r] = {expected_generations[r], columns * kPageTokens, queries};
        }
    }

    void setStepGeneration(int32_t row, uint64_t dir_gen) {
        expected_generations[row] = dir_gen;
        input_rows[row].generation = dir_gen;
        for (int32_t c = 0; c < columns; ++c) {
            pages[static_cast<size_t>(row) * columns + c].directory_generation = dir_gen;
        }
    }

    void setSelectedAtoms(int32_t row, const std::vector<int32_t>& atom_ids) {
        auto* dst = selected.data() + static_cast<size_t>(row) * queries * width;
        std::fill(dst, dst + queries * width, -1);
        int32_t pos = 0;
        for (int32_t atom : atom_ids) {
            for (int32_t t = 0; t < kAtomTokens && pos < width; ++t) {
                dst[pos++] = atom * kAtomTokens + t;
            }
        }
    }

    void runStep(int32_t row, bool validate_only = false, const int32_t* cache_slots_ptr = nullptr,
                 int32_t max_slots_override = 0) {
        const int32_t effective_slots = max_slots_override > 0 ? max_slots_override : batch;
        const size_t  kv_stride       = static_cast<size_t>(kPageTokens) * kKvPlanes * 256;
        HostGatherPlane kv{scratch_storage.data(), 0, kv_stride, 256, scratch_storage.size()};
        HostGatherPlane scale{};
        HostGatherPlan  plan{resolved_rows.data(),
                             expected_generations.data(),
                             pages.data(),
                             resolved_atoms.data(),
                             status.data(),
                             batch,
                             columns,
                             hot_atoms,
                             kPageTokens,
                             kAtomTokens,
                             kResidentPages + 1 + effective_slots * hot_pages_per_row,
                             kKvPlanes,
                             kResidentPages};
        HostGatherResolve resolve{};
        resolve.input_rows        = input_rows.data();
        resolve.selected          = selected.data();
        resolve.visible_lengths   = visible_lengths.data();
        resolve.device_table      = device_table.data();
        resolve.hot_pages         = hot_pages.data();
        resolve.resolved_rows     = resolved_rows.data();
        resolve.resolved_atoms    = resolved_atoms.data();
        resolve.locators          = locators.data();
        resolve.queries_per_row   = queries;
        resolve.selected_width    = width;
        resolve.selected_stride   = width;
        resolve.hot_pages_per_row = hot_pages_per_row;
        resolve.selected_has_count = false;
        resolve.hot_cache         = {slot_addr.data(),
                                     slot_generation.data(),
                                     slot_atom_in_page.data(),
                                     slot_logical_atom.data(),
                                     lru_slots.data(),
                                     counters.data(),
                                     hot_atoms,
                                     effective_slots};
        resolve.cache_slots       = cache_slots_ptr;
        resolveHotCacheRowCpu(plan, resolve, kv, scale, row, validate_only);
    }
};

TEST(QsaHostGatherContractTest, PersistentHotCacheMultiStepNinetyPercentOverlapAndGenerationBump) {
    // 8 host pages (256 logical atoms), 4 hot pages (128 hot slots), K=60 atoms per step.
    HotCacheHarness h(/*b=*/1, /*cols=*/8, /*q=*/1, /*w=*/240, /*hp=*/4);
    const uint64_t  atom_bytes = uint64_t{4} * kKvPlanes * 256;

    // Step 1: cold populate 60 atoms [0..59].
    std::vector<int32_t> step1(60);
    std::iota(step1.begin(), step1.end(), 0);
    h.setSelectedAtoms(0, step1);
    h.setStepGeneration(0, 1);
    h.runStep(0);
    EXPECT_EQ(h.status[0], HostGatherStatus::READY);
    EXPECT_EQ(h.resolved_rows[0].count, 60);
    EXPECT_EQ(h.counters[kCounterResidentHits], 0u);
    EXPECT_EQ(h.counters[kCounterHotCacheHits], 0u);
    EXPECT_EQ(h.counters[kCounterHostMisses], 60u);
    EXPECT_EQ(h.counters[kCounterHostMissBytes], 60u * atom_bytes);
    const std::vector<int32_t> step1_locators = h.locators;

    // Step 2: new per-forward directory generation (as PyWrappedModel does every step),
    // 90% overlap: 54 atoms from [0..53] + 6 new atoms [60..65].
    std::vector<int32_t> step2;
    for (int32_t a = 0; a < 54; ++a) step2.push_back(a);
    for (int32_t a = 60; a < 66; ++a) step2.push_back(a);
    h.counters.fill(0);
    h.setSelectedAtoms(0, step2);
    h.setStepGeneration(0, 2);
    h.runStep(0);
    EXPECT_EQ(h.status[0], HostGatherStatus::READY);
    EXPECT_EQ(h.resolved_rows[0].count, 6);
    EXPECT_EQ(h.counters[kCounterResidentHits], 0u);
    EXPECT_EQ(h.counters[kCounterHotCacheHits], 54u);
    EXPECT_EQ(h.counters[kCounterHostMisses], 6u);
    EXPECT_EQ(h.counters[kCounterHostMissBytes], 6u * atom_bytes);
    EXPECT_EQ(h.counters[kCounterResidentHits] + h.counters[kCounterHotCacheHits] + h.counters[kCounterHostMisses], 60u);
    // All 54 hot hits reuse the exact GPU hot-slot physical locators populated in Step 1.
    for (int32_t i = 0; i < 54 * 4; ++i) {
        EXPECT_EQ(h.locators[i], step1_locators[i]);
    }

    // Step 3: host page lease generation bumps (simulating host page reallocation / rlClearCache).
    // Must invalidate cleanly with ZERO stale hits.
    for (auto& page : h.pages) {
        page.generation += 1000;
    }
    h.counters.fill(0);
    h.setStepGeneration(0, 3);
    h.runStep(0);
    EXPECT_EQ(h.status[0], HostGatherStatus::READY);
    EXPECT_EQ(h.resolved_rows[0].count, 60);
    EXPECT_EQ(h.counters[kCounterHotCacheHits], 0u);
    EXPECT_EQ(h.counters[kCounterHostMisses], 60u);
    EXPECT_EQ(h.counters[kCounterHostMissBytes], 60u * atom_bytes);
}

TEST(QsaHostGatherContractTest, LruEvictsOldestUnusedAndNeverEvictsActiveAtom) {
    // Tight hot cache: 1 hot page = 32 hot atoms.
    HotCacheHarness h(/*b=*/1, /*cols=*/4, /*q=*/1, /*w=*/128, /*hp=*/1);

    // Step 1: fill all 32 slots with atoms [0..31].
    std::vector<int32_t> s1(32);
    std::iota(s1.begin(), s1.end(), 0);
    h.setSelectedAtoms(0, s1);
    h.setStepGeneration(0, 10);
    h.runStep(0);
    EXPECT_EQ(h.resolved_rows[0].count, 32);

    // Step 2: touch atoms [0..15] so they move to MRU, leaving [16..31] as the oldest LRU slots.
    std::vector<int32_t> s2(16);
    std::iota(s2.begin(), s2.end(), 0);
    h.counters.fill(0);
    h.setSelectedAtoms(0, s2);
    h.setStepGeneration(0, 11);
    h.runStep(0);
    EXPECT_EQ(h.counters[kCounterHotCacheHits], 16u);
    EXPECT_EQ(h.counters[kCounterHostMisses], 0u);

    // Step 3: request active [0..15] + 16 brand new atoms [32..47].
    // Must keep ALL of [0..15] (zero active evictions!) and evict ONLY [16..31].
    std::vector<int32_t> s3;
    for (int32_t a = 0; a < 16; ++a) s3.push_back(a);
    for (int32_t a = 32; a < 48; ++a) s3.push_back(a);
    h.counters.fill(0);
    h.setSelectedAtoms(0, s3);
    h.setStepGeneration(0, 12);
    h.runStep(0);
    EXPECT_EQ(h.status[0], HostGatherStatus::READY);
    EXPECT_EQ(h.counters[kCounterHotCacheHits], 16u);
    EXPECT_EQ(h.counters[kCounterHostMisses], 16u);
    EXPECT_EQ(h.resolved_rows[0].count, 16);

    // Every selected token in Step 3 maps to a distinct physical hot locator.
    std::unordered_set<int32_t> unique_locs(h.locators.begin(), h.locators.end());
    EXPECT_EQ(unique_locs.size(), 128u);
    EXPECT_EQ(unique_locs.count(-1), 0u);

    // Confirm [0..15] and [32..47] are resident in hot cache (100% hit on Step 4),
    // while [16..31] were evicted.
    h.counters.fill(0);
    h.setStepGeneration(0, 13);
    h.runStep(0);
    EXPECT_EQ(h.counters[kCounterHotCacheHits], 32u);
    EXPECT_EQ(h.counters[kCounterHostMisses], 0u);
}

TEST(QsaHostGatherContractTest, MixedResidentHostExactCountersAndEmptyReleaseReset) {
    // 4 pages: page 0 is GPU-resident (device_page=5), pages 1..3 are on Host.
    HotCacheHarness h(/*b=*/1, /*cols=*/4, /*q=*/1, /*w=*/160, /*hp=*/2);
    h.device_table[0] = 5;  // Page 0 resident on GPU (atoms 0..31).

    // Select 10 resident atoms [0..9] + 20 host atoms [32..51] = 30 total atoms.
    std::vector<int32_t> sel;
    for (int32_t a = 0; a < 10; ++a) sel.push_back(a);
    for (int32_t a = 32; a < 52; ++a) sel.push_back(a);
    h.setSelectedAtoms(0, sel);
    h.setStepGeneration(0, 20);
    h.runStep(0);
    EXPECT_EQ(h.counters[kCounterResidentHits], 10u);
    EXPECT_EQ(h.counters[kCounterHotCacheHits], 0u);
    EXPECT_EQ(h.counters[kCounterHostMisses], 20u);
    EXPECT_EQ(h.counters[kCounterResidentHits] + h.counters[kCounterHotCacheHits] + h.counters[kCounterHostMisses], 30u);

    // Step 2: same selection -> 10 resident + 20 hot hits + 0 misses.
    h.counters.fill(0);
    h.setStepGeneration(0, 21);
    h.runStep(0);
    EXPECT_EQ(h.counters[kCounterResidentHits], 10u);
    EXPECT_EQ(h.counters[kCounterHotCacheHits], 20u);
    EXPECT_EQ(h.counters[kCounterHostMisses], 0u);
    EXPECT_EQ(h.counters[kCounterResidentHits] + h.counters[kCounterHotCacheHits] + h.counters[kCounterHostMisses], 30u);

    // Step 3: row becomes EMPTY (released/padded slot) -> resets persistent tags.
    h.input_rows[0].count = 0;
    h.setStepGeneration(0, 22);
    h.runStep(0);
    EXPECT_EQ(h.status[0], HostGatherStatus::EMPTY);
    for (int32_t loc : h.locators) {
        EXPECT_EQ(loc, -1);
    }
    for (uint64_t addr : h.slot_addr) {
        EXPECT_EQ(addr, 0u);
    }

    // Step 4: slot re-acquired -> must miss cleanly (0 stale hits).
    h.counters.fill(0);
    h.input_rows[0].count = 1;
    h.setStepGeneration(0, 23);
    h.runStep(0);
    EXPECT_EQ(h.status[0], HostGatherStatus::READY);
    EXPECT_EQ(h.counters[kCounterResidentHits], 10u);
    EXPECT_EQ(h.counters[kCounterHotCacheHits], 0u);
    EXPECT_EQ(h.counters[kCounterHostMisses], 20u);
}

TEST(QsaHostGatherContractTest, ContinuousBatchingChurnRetainsSurvivorHotCacheViaStableSlots) {
    // 3 concurrent requests [A, B, C], each with 8 host pages (256 atoms), 4 hot pages (128 hot slots).
    HotCacheHarness h(/*b=*/3, /*cols=*/8, /*q=*/1, /*w=*/240, /*hp=*/4);
    const std::vector<HostGatherPage> orig_pages = h.pages;

    std::vector<int32_t> req_atoms(60);
    std::iota(req_atoms.begin(), req_atoms.end(), 0);
    const std::array<int32_t, 3> step1_slots = {0, 1, 2};
    for (int32_t r = 0; r < 3; ++r) {
        h.setSelectedAtoms(r, req_atoms);
        h.setStepGeneration(r, static_cast<uint64_t>(10 + r));
        h.runStep(r, false, step1_slots.data(), /*max_slots=*/3);
        EXPECT_EQ(h.status[r], HostGatherStatus::READY);
        EXPECT_EQ(h.resolved_rows[r].count, 60);
    }
    const std::vector<int32_t> b_step1_locators(h.locators.begin() + 240, h.locators.begin() + 480);
    const std::vector<int32_t> c_step1_locators(h.locators.begin() + 480, h.locators.begin() + 720);

    // Step 2: request A finishes; NormalModelInputGatherer packs survivors [B, C]
    // into batch rows [0, 1] while row 2 is EMPTY/padded (slot = -1).
    // Copy B's host page descriptors to row 0 and C's to row 1.
    std::copy_n(orig_pages.data() + 1 * 8, 8, h.pages.data() + 0 * 8);
    std::copy_n(orig_pages.data() + 2 * 8, 8, h.pages.data() + 1 * 8);
    // Survivors request 56 overlapping atoms [0..55] + 4 new atoms [60..63] (93.3% overlap).
    std::vector<int32_t> step2_atoms;
    for (int32_t a = 0; a < 56; ++a) step2_atoms.push_back(a);
    for (int32_t a = 60; a < 64; ++a) step2_atoms.push_back(a);

    const std::array<int32_t, 3> step2_slots = {1, 2, -1};
    h.counters.fill(0);
    for (int32_t r = 0; r < 2; ++r) {
        h.setSelectedAtoms(r, step2_atoms);
        h.setStepGeneration(r, static_cast<uint64_t>(20 + r));
        h.runStep(r, false, step2_slots.data(), /*max_slots=*/3);
        EXPECT_EQ(h.status[r], HostGatherStatus::READY);
        EXPECT_EQ(h.resolved_rows[r].count, 4);
    }
    // Padded row 2 with slot=-1 must NOT wipe B's or C's hot slots.
    h.input_rows[2].count = 0;
    h.setStepGeneration(2, 0);
    h.runStep(2, false, step2_slots.data(), /*max_slots=*/3);
    EXPECT_EQ(h.status[2], HostGatherStatus::EMPTY);

    // Survivors B and C retained 56/60 = 93.3% hot-cache hit rate (112 hits / 120 host atoms).
    EXPECT_EQ(h.counters[kCounterHotCacheHits], 112u);
    EXPECT_EQ(h.counters[kCounterHostMisses], 8u);
    for (int32_t i = 0; i < 56 * 4; ++i) {
        EXPECT_EQ(h.locators[i], b_step1_locators[i]);
        EXPECT_EQ(h.locators[240 + i], c_step1_locators[i]);
    }
    // Verify padded row 2 left slot 1 and slot 2 intact on Step 3 (100% hit on [0..55]).
    h.counters.fill(0);
    for (int32_t r = 0; r < 2; ++r) {
        h.setStepGeneration(r, static_cast<uint64_t>(30 + r));
        h.runStep(r, false, step2_slots.data(), /*max_slots=*/3);
        EXPECT_EQ(h.status[r], HostGatherStatus::READY);
        EXPECT_EQ(h.resolved_rows[r].count, 0);
    }
    EXPECT_EQ(h.counters[kCounterHotCacheHits], 120u);
    EXPECT_EQ(h.counters[kCounterHostMisses], 0u);
}

TEST(QsaHostGatherContractTest, InvalidDestinationHotPagesAndOutOfRangeSlotFailClosed) {
    HotCacheHarness h(/*b=*/1, /*cols=*/4, /*q=*/1, /*w=*/16, /*hp=*/2);
    h.setSelectedAtoms(0, {0, 1, 2, 3});
    h.setStepGeneration(0, 50);

    // Case 1: hot_pages <= scratch_base -> INVALID and all -1 locators.
    h.hot_pages[0] = HotCacheHarness::kResidentPages;
    h.runStep(0);
    EXPECT_EQ(h.status[0], HostGatherStatus::INVALID);
    EXPECT_EQ(h.resolved_rows[0].count, 0);
    for (int32_t loc : h.locators) {
        EXPECT_EQ(loc, -1);
    }

    // Case 2: hot_pages >= device_pages -> INVALID and all -1 locators.
    h.hot_pages[0] = HotCacheHarness::kResidentPages + 1 + 2;
    h.setStepGeneration(0, 51);
    h.runStep(0);
    EXPECT_EQ(h.status[0], HostGatherStatus::INVALID);
    for (int32_t loc : h.locators) {
        EXPECT_EQ(loc, -1);
    }

    // Case 3: live row with out-of-range cache_slot (-1 or >= max_slots) -> INVALID fail-closed.
    h.hot_pages[0] = HotCacheHarness::kResidentPages + 1;
    const int32_t bad_neg = -1;
    h.setStepGeneration(0, 52);
    h.runStep(0, false, &bad_neg, /*max_slots=*/1);
    EXPECT_EQ(h.status[0], HostGatherStatus::INVALID);
    for (int32_t loc : h.locators) {
        EXPECT_EQ(loc, -1);
    }
    const int32_t bad_oob = 1;
    h.setStepGeneration(0, 53);
    h.runStep(0, false, &bad_oob, /*max_slots=*/1);
    EXPECT_EQ(h.status[0], HostGatherStatus::INVALID);
    for (int32_t loc : h.locators) {
        EXPECT_EQ(loc, -1);
    }
}

TEST(QsaHostGatherContractTest, StagePrefillHostPagesStagesOnceCopiesBitExactAndFailsClosed) {
    constexpr int32_t kBatch         = 3;
    constexpr int32_t kCols          = 5;
    constexpr int32_t kPageTokens    = 16;
    constexpr int32_t kAtomTokens    = 4;
    constexpr int32_t kKvPlanes      = 2;
    constexpr int32_t kKvRowBytes    = 16;  // 16B aligned
    constexpr int32_t kScaleRowBytes = 4;
    constexpr int32_t kResidentPages = 100;
    constexpr int32_t kStagingCap    = 6;
    constexpr size_t  kKvPageBytes   = static_cast<size_t>(kKvPlanes) * kPageTokens * kKvRowBytes;
    constexpr size_t  kScaleBytes    = static_cast<size_t>(kKvPlanes) * kPageTokens * kScaleRowBytes;
    constexpr size_t  kRecordBytes   = kKvPageBytes + kScaleBytes;

    // 16B aligned host records (1 per (row, col)) and staging buffers (1 dummy + kStagingCap).
    alignas(16) std::array<uint8_t, kBatch * kCols * kRecordBytes> host_mem{};
    for (int32_t r = 0; r < kBatch; ++r) {
        for (int32_t c = 0; c < kCols; ++c) {
            uint8_t* rec = host_mem.data() + static_cast<size_t>(r * kCols + c) * kRecordBytes;
            for (size_t b = 0; b < kKvPageBytes; ++b) {
                rec[b] = static_cast<uint8_t>((r * 53 + c * 17 + b) & 0xFF);
            }
            for (size_t b = 0; b < kScaleBytes; ++b) {
                rec[kKvPageBytes + b] = static_cast<uint8_t>((0xA0 + r * 7 + c * 3 + b) & 0xFF);
            }
        }
    }
    alignas(16) std::array<uint8_t, (1 + kStagingCap) * kKvPageBytes> staging_kv{};
    alignas(16) std::array<uint8_t, (1 + kStagingCap) * kScaleBytes>  staging_scale{};
    staging_kv.fill(0xEE);
    staging_scale.fill(0xDD);

    // Row 0: mixed prefix_pages=4 -> col 0 resident (11), cols 1,2 host, col 3 resident (12), col 4 active write (13).
    // Row 1: stale host page at col 1 -> must fail closed (row_errors[1] == STALE, patched[1,:] == 0).
    // Row 2: all-host prefix_pages=2 -> cols 0,1 host, col 2 active write (21).
    std::vector<int32_t> device_table{
        11, 0,  0,  12, 13,
        0,  0,  20, 0,  0,
        0,  0,  21, 0,  0,
    };
    std::vector<uint64_t> expected_gens{101, 102, 103};
    std::vector<int32_t>  prefix_pages{4, 2, 2};
    std::vector<int32_t>  row_errors{0, 0, 0};
    std::vector<int32_t>  patched_table(kBatch * kCols, -1);
    std::vector<int32_t>  stage_jobs(kStagingCap * 3, -1);
    int32_t               staging_counter = -1;
    std::array<uint64_t, kHostGatherCounterCount> counters{};

    std::vector<HostGatherPage> pages(kBatch * kCols);
    for (int32_t r = 0; r < kBatch; ++r) {
        for (int32_t c = 0; c < kCols; ++c) {
            auto& p = pages[static_cast<size_t>(r * kCols + c)];
            p.mapped_record        = host_mem.data() + static_cast<size_t>(r * kCols + c) * kRecordBytes;
            p.generation           = static_cast<uint64_t>(1000 + r * kCols + c);
            p.payload_bytes        = kRecordBytes;
            p.directory_generation = expected_gens[r];
        }
    }
    // Corrupt Row 1 col 1 directory_generation -> STALE!
    pages[1 * kCols + 1].directory_generation = 9999;

    HostGatherPlane kv_plane{staging_kv.data(), 0, kKvPageBytes, kKvRowBytes, staging_kv.size()};
    HostGatherPlane scale_plane{staging_scale.data(), kKvPageBytes, kScaleBytes, kScaleRowBytes, staging_scale.size()};
    PrefillHostStagePlan plan{};
    plan.device_table         = device_table.data();
    plan.pages                = pages.data();
    plan.expected_generations = expected_gens.data();
    plan.prefix_pages         = prefix_pages.data();
    plan.row_errors           = row_errors.data();
    plan.patched_table        = patched_table.data();
    plan.staging_counter      = &staging_counter;
    plan.stage_jobs           = stage_jobs.data();
    plan.counters             = counters.data();
    plan.batch                = kBatch;
    plan.page_columns         = kCols;
    plan.page_tokens          = kPageTokens;
    plan.atom_tokens          = kAtomTokens;
    plan.resident_pages       = kResidentPages;
    plan.staging_capacity     = kStagingCap;
    plan.kv_planes            = kKvPlanes;

    ASSERT_TRUE(stagePrefillHostPagesCpu(plan, kv_plane, scale_plane));
    EXPECT_EQ(row_errors[0], 0);
    EXPECT_EQ(row_errors[1], static_cast<int32_t>(HostGatherStatus::STALE));
    EXPECT_EQ(row_errors[2], 0);
    // Exactly 4 missing pages staged (Row 0 cols 1,2 + Row 2 cols 0,1); Row 1 consumed 0 slots.
    EXPECT_EQ(staging_counter, 4);

    // Row 0 patched table preserves resident cols 0,3,4 and stages cols 1,2 into virtual slots 101,102.
    EXPECT_EQ(patched_table[0], 11);
    EXPECT_EQ(patched_table[1], kResidentPages + 1);
    EXPECT_EQ(patched_table[2], kResidentPages + 2);
    EXPECT_EQ(patched_table[3], 12);
    EXPECT_EQ(patched_table[4], 13);
    // Row 1 fail-closed: all zeros.
    for (int32_t c = 0; c < kCols; ++c) {
        EXPECT_EQ(patched_table[1 * kCols + c], 0);
    }
    // Row 2 stages cols 0,1 into virtual slots 103,104 and preserves active write col 2.
    EXPECT_EQ(patched_table[2 * kCols + 0], kResidentPages + 3);
    EXPECT_EQ(patched_table[2 * kCols + 1], kResidentPages + 4);
    EXPECT_EQ(patched_table[2 * kCols + 2], 21);
    EXPECT_EQ(patched_table[2 * kCols + 3], 0);

    // Bit-exact verification of every staged KV + scale page, and dummy slot 0 untouched.
    for (size_t b = 0; b < kKvPageBytes; ++b) {
        EXPECT_EQ(staging_kv[b], 0xEE);
    }
    const std::array<std::pair<int32_t, int32_t>, 4> expected_sources{{{0, 1}, {0, 2}, {2, 0}, {2, 1}}};
    for (int32_t slot = 0; slot < 4; ++slot) {
        const auto [r, c] = expected_sources[slot];
        const uint8_t* src = host_mem.data() + static_cast<size_t>(r * kCols + c) * kRecordBytes;
        const uint8_t* dst_kv = staging_kv.data() + static_cast<size_t>(1 + slot) * kKvPageBytes;
        const uint8_t* dst_sc = staging_scale.data() + static_cast<size_t>(1 + slot) * kScaleBytes;
        EXPECT_EQ(std::memcmp(src, dst_kv, kKvPageBytes), 0);
        EXPECT_EQ(std::memcmp(src + kKvPageBytes, dst_sc, kScaleBytes), 0);
    }
    // Counters: 2 resident prefix pages (Row 0 cols 0,3) = 8 atoms; 4 staged pages = 16 atoms.
    EXPECT_EQ(counters[kCounterResidentHits], 8u);
    EXPECT_EQ(counters[kCounterHostMisses], 16u);
    EXPECT_EQ(counters[kCounterHostMissBytes], 4u * kRecordBytes);

    // Overflow test: staging_capacity=1 fails Row 0 closed when 2 pages are missing.
    row_errors.assign(kBatch, 0);
    patched_table.assign(kBatch * kCols, -1);
    plan.batch            = 1;
    plan.staging_capacity = 1;
    ASSERT_TRUE(stagePrefillHostPagesCpu(plan, kv_plane, scale_plane));
    EXPECT_EQ(row_errors[0], static_cast<int32_t>(HostGatherStatus::INVALID));
    for (int32_t c = 0; c < kCols; ++c) {
        EXPECT_EQ(patched_table[c], 0);
    }
}

}  // namespace
}  // namespace rtp_llm::qsa
