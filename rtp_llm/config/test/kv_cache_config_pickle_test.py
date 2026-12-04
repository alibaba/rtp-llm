import pickle
from unittest import TestCase, main

from rtp_llm.config.test.kv_cache_event_test_values import KV_CACHE_EVENT_FIELD_VALUES
from rtp_llm.ops import (
    CacheOffloadPolicy,
    DataType,
    KVCacheConfig,
    KVCacheSpecDesc,
    LinearAttentionConfig,
    TpCacheTransferMode,
)

BASE_EVENT_FIELD_VALUES = {
    name: value
    for name, value in KV_CACHE_EVENT_FIELD_VALUES.items()
    if name != "kv_cache_event_snapshot_interval_ms"
}
EVENT_PICKLE_FIELDS = tuple(BASE_EVENT_FIELD_VALUES)


def _version_twenty_two_state(config):
    state = config.__getstate__()
    # The former host-placement option was between pool counts and scan interval.
    # Drop the v24 tail reclaim flag so older states keep their mainline shapes.
    return (state[0], 22, *state[2:53], True, *state[53:79])


def _version_twenty_state(config):
    state = _version_twenty_two_state(config)
    return (
        state[0],
        20,
        *state[2:72],
        # FULL watermarks
        0.90,
        0.95,
        0.94,
        0.97,
        0.96,
        0.98,
        *state[72:75],
        # KVCM backend and replica count
        2,
        3,
        state[75],
        # CRC slots, async transfer, disk read and write threads
        3,
        False,
        3,
        5,
        state[76],
        # Frozen abort bounds
        0.35,
        0.45,
        state[77],
        # Frozen recovery interval and query timeout
        2500,
        750,
        *state[78:],
    )


class LinearAttentionConfigBindingsTest(TestCase):
    def test_reclaim_capability_defaults_off_with_previous_constructor(self):
        config = LinearAttentionConfig(
            4, 128, 16, 48, 128, DataType.TYPE_FP32, DataType.TYPE_BF16
        )
        self.assertFalse(config.supports_history_state_reclaim)
        self.assertEqual(config.ssm_state_dtype, DataType.TYPE_FP32)

    def test_model_can_declare_reclaim_capability(self):
        config = LinearAttentionConfig(supports_history_state_reclaim=True)
        self.assertTrue(config.supports_history_state_reclaim)
        config.supports_history_state_reclaim = False
        self.assertFalse(config.supports_history_state_reclaim)


class KVCacheConfigPickleTest(TestCase):
    def test_eviction_config_round_trip_and_v25_defaults(self):
        config = KVCacheConfig()
        config.host_cache_evict_max_pending_bytes = 123
        config.block_tree_last_tier_evict_strategy = "watermark"
        config.device_cache_evict_max_pending_bytes = 456
        config.memory_cache_max_descriptors_per_transfer_batch = 3
        state = config.__getstate__()
        self.assertEqual(state[81:83], ("watermark", 456))
        self.assertEqual(pickle.loads(pickle.dumps(config)).__getstate__(), state)
        previous = KVCacheConfig.__new__(KVCacheConfig)
        previous.__setstate__((state[0], 25, *state[2:81]))
        self.assertEqual(previous.host_cache_evict_max_pending_bytes, 123)
        self.assertEqual(previous.__getstate__()[81:83], ("on_demand", 0))
        self.assertEqual(previous.memory_cache_max_descriptors_per_transfer_batch, 3)
        for version, limits in ((26, (0, 5)), (27, (3, 5, 7)), (28, ())):
            with self.subTest(version=version):
                previous = KVCacheConfig.__new__(KVCacheConfig)
                previous.__setstate__((state[0], version, *state[2:83], *limits))
                self.assertEqual(previous.__getstate__(), state)

    def test_v28_pickle_uses_offload_defaults(self):
        config = KVCacheConfig()
        config.enable_sparse_kv_offload = True
        config.sparse_kv_offload_policy = "lru"
        config.block_tree_last_tier_evict_strategy = "watermark"
        state = config.__getstate__()
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__((state[0], 28, *state[2:83]))
        self.assertFalse(restored.enable_sparse_kv_offload)
        self.assertEqual(restored.sparse_kv_offload_policy, "rr")
        self.assertEqual(restored.block_tree_last_tier_evict_strategy, "watermark")

    def test_pool_block_weights_binding_defaults_empty_and_preserves_raw_json(self):
        config = KVCacheConfig()
        self.assertEqual(config.kv_cache_pool_block_weights, "")
        raw = '{"full": 8, "linear": 1, "draft-linear": 2}'
        config.kv_cache_pool_block_weights = raw
        self.assertEqual(config.kv_cache_pool_block_weights, raw)
        self.assertIn(f"kv_cache_pool_block_weights: {raw}\n", config.to_string())

    def test_pool_block_weights_round_trip_preserves_other_cache_policies(self):
        config = KVCacheConfig()
        config.kv_cache_pool_block_weights = '{"full":7,"linear":2}'
        config.enable_linear_cache_reclaim = True
        config.reserve_block_ratio = 9
        config.kv_cache_event_instance_group = "weighted-pools"
        state = config.__getstate__()
        self.assertEqual(state[:2], ("KVCacheConfig", 30))
        self.assertEqual(len(state), 90)
        self.assertEqual(state[80], config.kv_cache_pool_block_weights)
        self.assertTrue(state[79])

        restored = pickle.loads(pickle.dumps(config))
        self.assertEqual(restored.__getstate__(), state)
        self.assertEqual(
            restored.kv_cache_pool_block_weights, config.kv_cache_pool_block_weights
        )
        self.assertTrue(restored.enable_linear_cache_reclaim)
        self.assertEqual(restored.reserve_block_ratio, 9)
        self.assertEqual(restored.kv_cache_event_instance_group, "weighted-pools")

    def test_staging_overrides_round_trip_and_v25_inherits_the_shared_count(self):
        config = KVCacheConfig()
        config.disk_cache_staging_block_count = 16
        config.disk_cache_full_staging_block_count = 3
        config.disk_cache_linear_staging_block_count = 7
        config.block_tree_last_tier_evict_strategy = "watermark"
        config.device_cache_evict_max_pending_bytes = 456
        state = config.__getstate__()
        self.assertEqual(state[81:86], ("watermark", 456, 3, None, 7))
        self.assertEqual(pickle.loads(pickle.dumps(config)).__getstate__(), state)
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__((state[0], 25, *state[2:81]))
        self.assertEqual(restored.disk_cache_staging_block_count, 16)
        self.assertEqual(restored.__getstate__()[83:86], (None, None, None))

        # The staging branch wrote a distinct v26 layout with 84 entries.
        staging_only = KVCacheConfig.__new__(KVCacheConfig)
        staging_only.__setstate__((state[0], 26, *state[2:81], 3, 5, 7))
        self.assertEqual(staging_only.__getstate__()[81:86], ("on_demand", 0, 3, 5, 7))

    def test_v30_combines_both_v29_layouts(self):
        config = KVCacheConfig()
        config.disk_cache_full_staging_block_count = 3
        config.disk_cache_swa_staging_block_count = 5
        config.disk_cache_linear_staging_block_count = 7
        config.enable_sparse_kv_offload = True
        config.sparse_kv_offload_host_mb_per_rank = 512
        config.sparse_kv_offload_hot_rows = 128
        config.sparse_kv_offload_policy = "lru"
        state = config.__getstate__()
        staging = (3, 5, 7)
        offload = (True, 512, 128, "lru")
        self.assertEqual(state[83:], staging + offload)
        self.assertEqual(pickle.loads(pickle.dumps(config)).__getstate__(), state)

        defaults = KVCacheConfig().__getstate__()
        for tail, expected_tail in (
            (staging, staging + defaults[86:]),
            (offload, defaults[83:86] + offload),
        ):
            with self.subTest(tail=tail):
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__((state[0], 29, *state[2:83], *tail))
                self.assertEqual(restored.__getstate__(), state[:83] + expected_tail)

    def test_version_nine_state_keeps_reclaim_and_defaults_pool_weights_empty(self):
        config = KVCacheConfig()
        config.enable_linear_cache_reclaim = True
        config.kv_cache_pool_block_weights = '{"full":8,"linear":1}'
        state = config.__getstate__()
        # Historical v9 branch state: mainline v8 layout (rebuilt through
        # the v22 helper) plus the reclaim flag at index 70.
        v22_state = _version_twenty_two_state(config)
        previous = (v22_state[0], 9, *v22_state[2:70], state[79])
        original = tuple(list(previous))
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(previous, original)
        self.assertTrue(restored.enable_linear_cache_reclaim)
        self.assertEqual(restored.kv_cache_pool_block_weights, "")

    def test_linear_cache_reclaim_defaults_off_and_round_trips(self):
        config = KVCacheConfig()
        self.assertFalse(config.enable_linear_cache_reclaim)
        config.enable_linear_cache_reclaim = True
        restored = pickle.loads(pickle.dumps(config))
        self.assertTrue(restored.enable_linear_cache_reclaim)

    def test_previous_event_state_defaults_linear_reclaim_off(self):
        config = KVCacheConfig()
        config.enable_linear_cache_reclaim = True
        # Older layouts carry a retired host-placement flag at index 53, so
        # build the legacy shape through the v22 helper before truncating.
        v22_state = _version_twenty_two_state(config)
        previous = (v22_state[0], 7, *v22_state[2:69])
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertFalse(restored.enable_linear_cache_reclaim)

    def test_event_fields_round_trip_with_block_tree_configuration(self):
        config = KVCacheConfig()
        config.block_tree_task_pool_size = 6
        config.block_tree_transfer_worker_count = 7
        config.host_cache_evict_max_pending_bytes = 80 * 1024 * 1024
        config.enable_disk_cache = True
        config.disk_cache_paths = "/tmp/cache"
        for name, value in BASE_EVENT_FIELD_VALUES.items():
            setattr(config, name, value)
        for enable_crc in (False, True):
            with self.subTest(enable_crc=enable_crc):
                config.enable_crc = enable_crc
                config.enable_linear_cache_reclaim = True
                config.kv_cache_pool_block_weights = '{"full":7,"linear":2}'
                state = config.__getstate__()
                v22_state = _version_twenty_two_state(config)
                self.assertEqual(len(state), 90)
                self.assertEqual(state[:2], ("KVCacheConfig", 30))
                self.assertEqual(state[63:68], tuple(BASE_EVENT_FIELD_VALUES.values()))
                self.assertIs(state[68], enable_crc)
                self.assertEqual(state[77], 6)
                # v24 appends the reclaim flag and v25 the pool weights after
                # main's v23 fields.
                self.assertTrue(state[79])
                self.assertEqual(state[80], '{"full":7,"linear":2}')
                self.assertEqual(state[86:], (False, 0, 2048, "rr"))
                # Restoring fields must not mutate the supplied tuple.
                original_state = tuple(list(state))
                direct = KVCacheConfig.__new__(KVCacheConfig)
                direct.__setstate__(state)
                self.assertEqual(state, original_state)
                self.assertEqual(direct.__getstate__(), original_state)
                restored = pickle.loads(pickle.dumps(config))
                self.assertIs(restored.enable_crc, enable_crc)
                self.assertEqual(restored.block_tree_task_pool_size, 6)
                self.assertTrue(restored.enable_linear_cache_reclaim)
                self.assertEqual(
                    restored.kv_cache_pool_block_weights, '{"full":7,"linear":2}'
                )
                self.assertEqual(restored.block_tree_transfer_worker_count, 7)
                self.assertEqual(
                    restored.host_cache_evict_max_pending_bytes, 80 * 1024 * 1024
                )
                self.assertTrue(restored.enable_disk_cache)
                self.assertEqual(restored.disk_cache_paths, "/tmp/cache")
                for name, value in BASE_EVENT_FIELD_VALUES.items():
                    self.assertEqual(getattr(restored, name), value, name)
                self.assertIn(f"enable_crc: {int(enable_crc)}\n", restored.to_string())
                self.assertIn("block_tree_task_pool_size: 6\n", restored.to_string())
                # A mainline version-8 state (crc tail, no reclaim / pool weights)
                # must still decode with crc preserved and reclaim defaulted off;
                # build it through the v22 helper to restore the retired flag at 53.
                crc_only = (v22_state[0], 8, *v22_state[2:70])
                restored_crc_only = KVCacheConfig.__new__(KVCacheConfig)
                restored_crc_only.__setstate__(crc_only)
                self.assertIs(restored_crc_only.enable_crc, enable_crc)
                self.assertFalse(restored_crc_only.enable_linear_cache_reclaim)
                self.assertEqual(restored_crc_only.kv_cache_pool_block_weights, "")

    def test_previous_versions_use_default_pending_budget(self):
        source = KVCacheConfig()
        source.host_cache_evict_max_pending_bytes = 80 * 1024 * 1024
        state = _version_twenty_state(source)
        for version, size in (
            (6, 64),
            (7, 69),
            (8, 70),
            (9, 72),
            (10, 78),
            (11, 80),
            (12, 84),
            (13, 88),
            (14, 89),
            (15, 90),
            (16, 91),
        ):
            with self.subTest(version=version):
                previous = (state[0], version, *state[2:size])
                original_state = tuple(list(previous))
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__(previous)
                self.assertEqual(previous, original_state)
                self.assertEqual(
                    restored.host_cache_evict_max_pending_bytes, 100 * 1024 * 1024
                )
                self.assertFalse(restored.enable_linear_cache_reclaim)

    def test_version_seven_preserves_events_and_enables_crc_by_default(self):
        source = KVCacheConfig()
        source.enable_crc = False
        for name, value in BASE_EVENT_FIELD_VALUES.items():
            setattr(source, name, value)
        state = _version_twenty_two_state(source)
        previous = (state[0], 7, *state[2:69])
        original_state = tuple(list(previous))
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(previous, original_state)
        self.assertTrue(restored.enable_crc)
        for name, value in BASE_EVENT_FIELD_VALUES.items():
            self.assertEqual(getattr(restored, name), value, name)

    def test_previous_block_tree_state_uses_event_defaults(self):
        source = KVCacheConfig()
        source.enable_crc = False
        source.dsv4_fixed_pool_blocks = 17
        source.block_tree_transfer_worker_count = 7
        state = _version_twenty_two_state(source)
        previous = (state[0], 6, *state[2:64])
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(restored.dsv4_fixed_pool_blocks, 17)
        self.assertEqual(restored.block_tree_transfer_worker_count, 7)
        self.assertTrue(restored.enable_crc)
        defaults = KVCacheConfig()
        self.assertEqual(restored.kv_cache_pool_block_weights, "")
        for name in EVENT_PICKLE_FIELDS:
            self.assertEqual(getattr(restored, name), getattr(defaults, name), name)

    def test_version_twelve_preserves_snapshot_and_task_timeout(self):
        source = KVCacheConfig()
        source.enable_crc = False
        source.block_tree_transfer_worker_count = 7
        source.kvcm_task_timeout_ms = 23000
        source.kv_cache_event_snapshot_interval_ms = 45000
        state = _version_twenty_state(source)
        previous = (state[0], 12, *state[2:84])
        original = tuple(list(previous))
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(previous, original)
        self.assertEqual(restored.__getstate__()[:75], source.__getstate__()[:75])

    def test_legacy_states_ignore_retired_options(self):
        source = KVCacheConfig()
        source.memory_cache_swa_block_ratio = 0.5
        source.dsv41_decoder_swa_pool_blocks = 512
        source.kvcm_task_timeout_ms = 23000
        source.kv_cache_event_snapshot_interval_ms = 45000
        source.host_to_disk_timeout_ms = 5000
        source.host_cache_evict_max_pending_bytes = 80 * 1024 * 1024
        source.block_tree_task_pool_size = 6
        source.block_tree_frozen_force_release_timeout_ms = 120000

        state = source.__getstate__()
        v22_state = _version_twenty_two_state(source)
        for previous in (
            _version_twenty_state(source),
            (state[0], 21, *v22_state[2:77], 0.35, 0.45, *v22_state[77:]),
        ):
            with self.subTest(version=previous[1]):
                original = tuple(list(previous))
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__(previous)
                self.assertEqual(previous, original)
                self.assertEqual(restored.__getstate__(), state)
                self.assertFalse(
                    hasattr(restored, "block_pool_frozen_abort_lower_ratio")
                )
                self.assertFalse(
                    hasattr(restored, "block_pool_frozen_abort_upper_ratio")
                )

    def test_version_twenty_two_ignores_fixed_pool_host_placement(self):
        config = KVCacheConfig()
        config.dsv4_fixed_pool_blocks = 512
        config.dsv4_hca_state_pool_blocks = 256
        config.block_tree_full_prefix_scan_interval_ms = 1500
        config.block_tree_transfer_worker_count = 5
        config.block_tree_frozen_force_release_timeout_ms = 120000

        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(_version_twenty_two_state(config))
        self.assertEqual(restored.__getstate__(), config.__getstate__())

    def test_disk_timeout_defaults_and_overrides_survive_worker_round_trips(self):
        self.assertEqual(KVCacheConfig().disk_to_device_timeout_ms, 3000)
        self.assertEqual(KVCacheConfig().host_to_disk_timeout_ms, 3000)
        config = KVCacheConfig()
        config.disk_to_device_timeout_ms = 200
        config.host_to_disk_timeout_ms = 45000
        config.kvcm_task_timeout_ms = 23000
        for _ in range(2):
            config = pickle.loads(pickle.dumps(config))
            self.assertEqual(config.disk_to_device_timeout_ms, 200)
            self.assertEqual(config.host_to_disk_timeout_ms, 45000)
            self.assertEqual(config.kvcm_task_timeout_ms, 23000)

    def test_older_versions_use_default_host_to_disk_timeout(self):
        source = KVCacheConfig()
        source.disk_to_device_timeout_ms = 4321
        source.host_to_disk_timeout_ms = 45000
        source.kvcm_task_timeout_ms = 23000
        state = _version_twenty_state(source)
        for version, size in ((12, 84), (13, 88)):
            with self.subTest(version=version):
                previous = (state[0], version, *state[2:size])
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__(previous)
                self.assertEqual(restored.disk_to_device_timeout_ms, 4321)
                self.assertEqual(restored.host_to_disk_timeout_ms, 3000)
                self.assertEqual(restored.kvcm_task_timeout_ms, 23000)

    def test_tail_and_pool_configuration_survives_worker_round_trips(self):
        config = KVCacheConfig()
        config.reuse_cache_tail_blocks = 13
        config.linear_pool_blocks = 31
        config.swa_pool_blocks = 17
        for _ in range(2):
            config = pickle.loads(pickle.dumps(config))
            self.assertEqual(config.reuse_cache_tail_blocks, 13)
            self.assertEqual(config.linear_pool_blocks, 31)
            self.assertEqual(config.swa_pool_blocks, 17)
        self.assertFalse(hasattr(config, "linear_step"))
        self.assertFalse(hasattr(config, "linear_cache_tail_blocks"))

    def test_version_nine_uses_offload_defaults(self):
        source = KVCacheConfig()
        source.enable_crc = False
        source.reuse_cache_tail_blocks = 13
        source.linear_pool_blocks = 31
        source.swa_pool_blocks = 17
        source.enable_sparse_kv_offload = True
        source.sparse_kv_offload_host_mb_per_rank = 1024
        state = _version_twenty_two_state(source)
        previous = (state[0], 9, *state[2:72])
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(restored.reuse_cache_tail_blocks, 13)
        self.assertEqual(restored.linear_pool_blocks, 31)
        self.assertEqual(restored.swa_pool_blocks, 17)
        self.assertFalse(restored.enable_crc)
        self.assertFalse(restored.enable_sparse_kv_offload)

    def test_version_eight_uses_new_retention_defaults(self):
        source = KVCacheConfig()
        source.enable_crc = False
        source.reuse_cache_tail_blocks = 13
        state = list(_version_twenty_two_state(source)[:70])
        state[1] = 8
        state[10] = 4  # Historical checkpoint interval, not a tail count.
        previous = tuple(state)
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(previous, tuple(state))
        self.assertEqual(restored.reuse_cache_tail_blocks, 2147483647)
        self.assertEqual(restored.linear_pool_blocks, 0)
        self.assertEqual(restored.swa_pool_blocks, 0)
        self.assertFalse(restored.enable_crc)

    def test_pool_settings_round_trip_and_version10_defaults(self):
        config = KVCacheConfig()
        config.memory_cache_swa_block_ratio = 0.5
        config.dsv41_decoder_swa_pool_blocks = 512
        restored = pickle.loads(pickle.dumps(config))
        self.assertEqual(restored.memory_cache_swa_block_ratio, 0.5)
        self.assertEqual(restored.dsv41_decoder_swa_pool_blocks, 512)
        state = _version_twenty_state(config)
        previous = (state[0], 10, *state[2:78])
        legacy = KVCacheConfig.__new__(KVCacheConfig)
        legacy.__setstate__(previous)
        self.assertEqual(legacy.memory_cache_swa_block_ratio, 1.0)
        self.assertEqual(legacy.dsv41_decoder_swa_pool_blocks, 0)
        self.assertEqual(previous[1], 10)

    def test_remote_timeout_and_snapshot_fields_survive_worker_round_trips(self):
        config = KVCacheConfig()
        values = {
            "kvcm_task_timeout_ms": 12345,
            "kv_cache_event_snapshot_interval_ms": 45000,
        }
        for name, value in values.items():
            setattr(config, name, value)
        for _ in range(2):
            config = pickle.loads(pickle.dumps(config))
            for name, value in values.items():
                self.assertEqual(getattr(config, name), value, name)
        state = _version_twenty_state(config)
        legacy_state = (state[0], 11, *state[2:80])
        legacy = KVCacheConfig.__new__(KVCacheConfig)
        legacy.__setstate__(legacy_state)
        defaults = KVCacheConfig()
        for name in values:
            self.assertEqual(getattr(legacy, name), getattr(defaults, name), name)

    def test_frozen_force_release_timeout_defaults_boundaries_and_validation(self):
        name = "block_tree_frozen_force_release_timeout_ms"
        config = KVCacheConfig()
        self.assertEqual(getattr(config, name), 300000)
        for timeout in (0, 1, 120000, 1200000, 2**31 - 1):
            with self.subTest(timeout=timeout):
                setattr(config, name, timeout)
                for _ in range(2):
                    config = pickle.loads(pickle.dumps(config))
                    self.assertEqual(getattr(config, name), timeout)
                    # v25 keeps frozen timeout at index 78; the v24/v25 tail
                    # flags follow it.
                    self.assertEqual(config.__getstate__()[78], timeout)
                    self.assertIn(f"{name}: {timeout}\n", config.to_string())
        for timeout in (-1, 2**31):
            with self.subTest(timeout=timeout), self.assertRaisesRegex(
                RuntimeError, "invalid KVCacheConfig frozen recovery timing"
            ):
                state = KVCacheConfig().__getstate__()
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__((*state[:78], timeout, *state[79:]))

    def test_previous_versions_use_default_frozen_force_release_timeout(self):
        source = KVCacheConfig()
        source.block_tree_task_pool_size = 6
        source.block_tree_transfer_worker_count = 7
        source.block_tree_frozen_force_release_timeout_ms = 120000
        state = _version_twenty_state(source)
        for version, size in (
            (6, 64),
            (7, 69),
            (8, 70),
            (9, 72),
            (10, 78),
            (11, 80),
            (12, 84),
            (13, 88),
            (14, 89),
            (15, 90),
            (16, 91),
            (17, 92),
            (18, 94),
            (19, 95),
        ):
            with self.subTest(version=version):
                previous = (state[0], version, *state[2:size])
                original = tuple(list(previous))
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__(previous)
                self.assertEqual(previous, original)
                self.assertEqual(
                    restored.block_tree_frozen_force_release_timeout_ms, 300000
                )
                self.assertEqual(
                    restored.block_tree_task_pool_size, 6 if version == 19 else 4
                )
                self.assertEqual(restored.block_tree_transfer_worker_count, 7)

    def test_malformed_event_states_are_rejected(self):
        state = KVCacheConfig().__getstate__()
        for malformed in (
            state[:-1],
            state + ("extra",),
            (state[0], 99, *state[2:]),
            ("OtherConfig", *state[1:]),
        ):
            with self.subTest(state=malformed), self.assertRaisesRegex(
                RuntimeError, "invalid KVCacheConfig state"
            ):
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__(malformed)

    def test_offload_round_trip_and_previous_event_state(self):
        source = KVCacheConfig()
        source.enable_sparse_kv_offload = True
        source.sparse_kv_offload_host_mb_per_rank = 1024
        restored = pickle.loads(pickle.dumps(source))
        self.assertTrue(restored.enable_sparse_kv_offload)
        self.assertEqual(restored.sparse_kv_offload_host_mb_per_rank, 1024)
        state = source.__getstate__()
        previous = (state[0], 7, *_version_twenty_two_state(source)[2:69])
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        defaults = KVCacheConfig()
        self.assertEqual(
            restored.enable_sparse_kv_offload, defaults.enable_sparse_kv_offload
        )
        self.assertEqual(
            restored.sparse_kv_offload_host_mb_per_rank,
            defaults.sparse_kv_offload_host_mb_per_rank,
        )
        self.assertFalse(restored.enable_sparse_kv_offload)

    def test_offload_fields_round_trip_and_validation(self):
        source = KVCacheConfig()
        self.assertEqual(source.sparse_kv_offload_policy, "rr")
        self.assertEqual(source.sparse_kv_offload_hot_rows, 2048)
        source.sparse_kv_offload_host_mb_per_rank = 4096
        source.sparse_kv_offload_hot_rows = 4096
        source.sparse_kv_offload_policy = "lru"
        restored = pickle.loads(pickle.dumps(source))
        self.assertEqual(restored.sparse_kv_offload_host_mb_per_rank, 4096)
        self.assertEqual(restored.sparse_kv_offload_hot_rows, 4096)
        self.assertEqual(restored.sparse_kv_offload_policy, "lru")
        state = source.__getstate__()
        for bad_state in (
            (*state[:-2], 0, state[-1]),
            (*state[:-1], "invalid"),
        ):
            with self.subTest(bad_state=bad_state[-2:]), self.assertRaises(
                RuntimeError
            ):
                KVCacheConfig.__new__(KVCacheConfig).__setstate__(bad_state)

    def test_v23_state_uses_offload_defaults(self):
        config = KVCacheConfig()
        config.block_tree_task_pool_size = 6
        config.enable_sparse_kv_offload = True
        config.sparse_kv_offload_policy = "lru"
        state = config.__getstate__()
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__((state[0], 23, *state[2:79]))
        self.assertEqual(restored.block_tree_task_pool_size, 6)
        self.assertFalse(restored.enable_sparse_kv_offload)
        self.assertEqual(restored.sparse_kv_offload_policy, "rr")

    def test_descriptor_offload_round_trip_and_main_compat(self):
        desc = KVCacheSpecDesc()
        desc.tag = "default"
        desc.tp_transfer_mode = TpCacheTransferMode.REPLICATED
        policy = CacheOffloadPolicy()
        policy.enabled = True
        policy.max_selected_rows = 256
        policy.max_requests = 8
        policy.eviction_policy = "lru"
        policy.runtime_group = 7
        desc.offload = policy
        restored = pickle.loads(pickle.dumps(desc))
        self.assertEqual(restored.tag, "default")
        self.assertEqual(restored.tp_transfer_mode, TpCacheTransferMode.REPLICATED)
        self.assertTrue(restored.offload.enabled)
        self.assertEqual(restored.offload.max_selected_rows, 256)
        self.assertEqual(restored.offload.max_requests, 8)
        self.assertEqual(restored.offload.eviction_policy, "lru")
        self.assertEqual(restored.offload.runtime_group, 7)

        state = desc.__getstate__()
        self.assertEqual(len(state), 22)
        self.assertEqual(state[20], TpCacheTransferMode.REPLICATED)

        # main 21-field state (with tp_transfer_mode at index 20)
        main_21 = KVCacheSpecDesc.__new__(KVCacheSpecDesc)
        main_21.__setstate__((*state[:20], TpCacheTransferMode.MHA_HEADS))
        self.assertEqual(main_21.tp_transfer_mode, TpCacheTransferMode.MHA_HEADS)
        self.assertIsNone(main_21.offload)

        # legacy 20-field state
        legacy_20 = KVCacheSpecDesc.__new__(KVCacheSpecDesc)
        legacy_20.__setstate__(state[:20])
        self.assertEqual(legacy_20.tag, "default")
        self.assertEqual(legacy_20.tp_transfer_mode, TpCacheTransferMode.LEGACY)
        self.assertIsNone(legacy_20.offload)

        with self.assertRaises(RuntimeError):
            CacheOffloadPolicy.__new__(CacheOffloadPolicy).__setstate__(
                (True, 256, 8, "rr")
            )


if __name__ == "__main__":
    main()
