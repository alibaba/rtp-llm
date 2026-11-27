load("//:def.bzl", "copts")
load("//bazel:arch_select.bzl", "torch_deps")

cc_library(
    name = "cache_async_context",
    srcs = ["AsyncContext.cc"],
    hdrs = [
        "AsyncContext.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:error_code",
        "//rtp_llm/cpp/utils:profiling_scope",
    ],
)

# Data contracts used without an engine, device runtime or metrics client.
cc_library(
    name = "native_cache_interfaces",
    hdrs = [
        "AsyncContext.h",
        "CacheTier.h",
        "ReuseAccounting.h",
        "metrics/CachePoolMetrics.h",
    ],
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm/cpp/utils:error_code"],
)

cc_library(
    name = "cp_slot_mapper",
    srcs = ["CPSlotMapper.cc"],
    hdrs = ["CPSlotMapper.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":batch_kv_cache_resource",
        ":cache_config",
        ":cache_group_type",
        "//rtp_llm/cpp/utils:core_utils",
    ],
)

cc_library(
    name = "cache_group_type",
    hdrs = [
        "CacheGroupType.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "block_info",
    hdrs = [
        "BlockInfo.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "tp_cache_transfer_layout",
    hdrs = ["LinearTpCacheLayout.h", "MhaTpCacheLayout.h", "TpCacheTransferPlan.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "kv_cache_spec_type",
    hdrs = ["KVCacheSpecType.h"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "kv_cache_specs",
    srcs = [
        "KVCacheSpecDesc.cc",
    ],
    hdrs = [
        "KVCacheSpec.h",
        "KVCacheSpecBase.h",
        "KVCacheSpecDesc.h",
        "MHAKVCacheSpec.h",
        "LinearKVCacheSpec.h",
        "MLAKVCacheSpec.h",
        "OpaqueKVCacheSpec.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":block_info",
        ":kv_cache_spec_type",
        ":tp_cache_transfer_layout",
        ":cache_group_type",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/model_utils:model_utils",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings/core:types",
    ],
)

alias(
    name = "kv_cache_spec_desc",
    actual = ":kv_cache_specs",
    visibility = ["//visibility:public"],
)

alias(
    name = "kvcache_spec_desc",
    actual = ":kv_cache_specs",
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cache_config",
    srcs = [
        "CacheConfig.cc",
        "CacheTopology.cc",
    ],
    hdrs = [
        "CacheConfig.h",
        "CacheTopology.h",
        "LinearReplayPlan.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/cpp/cache/block_tree_cache:prefix_coverage",
        ":cache_group_type",
        ":kv_cache_specs",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings/core:types",
    ],
)

cc_library(
    name = "cache_capacity_negotiator",
    srcs = ["CacheCapacityNegotiator.cc"],
    hdrs = ["CacheCapacityNegotiator.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":batch_kv_cache_resource",
        ":cache_config",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/config:config_modules",
    ],
)

cc_library(
    name = "pp_topology_validator",
    srcs = ["PPTopologyValidator.cc"],
    hdrs = ["PPTopologyValidator.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":cache_capacity_negotiator",
        ":cache_config",
        ":cache_group_type",
        "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
    ],
)

cc_library(
    name = "cache_layout",
    hdrs = ["BufferTypes.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":cache_config",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
)

cc_library(
    name = "cache_types",
    srcs = [
        "Types.cc",
    ],
    hdrs = [
        "CacheConfig.h",
        "CacheTier.h",
        "ReuseAccounting.h",
        "Types.h",
        "WarmUpResult.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":block_info",
        ":batch_kv_cache_resource",
        ":cache_config",
        ":cache_group_type",
        ":cache_layout",
        ":kv_cache_specs",
        "//rtp_llm/cpp/cache/block_tree_cache:malloc_status",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/engine_base/stream:complete_token_ids",
        "//rtp_llm/cpp/model_utils:model_utils",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings/core:types",
    ] + torch_deps(),
)

cc_library(
    name = "recent_cache_key_window",
    srcs = ["RecentCacheKeyWindow.cc"],
    hdrs = ["RecentCacheKeyWindow.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":cache_types",
        "//rtp_llm/cpp/utils:time_util",
        "//rtp_llm/cpp/utils:core_utils",
    ],
)

cc_library(
    name = "prefill_cache_hit_metrics_reporter",
    srcs = ["PrefillCacheHitMetricsReporter.cc"],
    hdrs = ["PrefillCacheHitMetricsReporter.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":batch_kv_cache_resource",
        ":cache_types",
        ":cp_slot_mapper",
        ":recent_cache_key_window",
        "//rtp_llm/cpp/metrics",
        "//rtp_llm/cpp/utils:core_utils",
    ],
)

cc_library(
    name = "memory_layout_strategy",
    srcs = ["MemoryLayoutStrategy.cc"],
    hdrs = [
        "MemoryLayoutConfig.h",
        "MemoryLayoutStrategy.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":kv_cache_spec_type",
        ":cache_types",
    ] + torch_deps(),
)

cc_library(
    name = "device_block_pool_config_helper",
    hdrs = ["DeviceBlockPoolConfigHelper.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":cache_types",
        "//rtp_llm/cpp/cache/block_tree_cache:device_block_pool",
    ],
)

cc_library(
    name = "kv_cache_transfer_planner",
    srcs = [
        "KVCacheTransferPlanner.cc",
    ],
    hdrs = [
        "KVCacheTransferPlanner.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":cache_group_type",
    ],
)

cc_library(
    name = "single_type_cache_manager",
    srcs = [
        "FullCacheManager.cc",
        "SingleTypeCacheManager.cc",
        "LinearCacheManager.cc",
        "SWACacheManager.cc",
    ],
    hdrs = [
        "FullCacheManager.h",
        "SingleTypeCacheManager.h",
        "LinearCacheManager.h",
        "SWACacheManager.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":cache_types",
        "//rtp_llm/cpp/cache/block_tree_cache:device_block_pool",
    ],
)

cc_library(
    name = "coordinator_cache_manager_hdr",
    hdrs = [
        "CoordinatorCacheManager.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":pool_metrics",
        ":cache_types",
        ":cp_slot_mapper",
        ":single_type_cache_manager",
        "//rtp_llm/cpp/cache/block_tree_cache:device_block_pool",
        "//rtp_llm/cpp/metrics:metrics",
        "//rtp_llm/models_py/bindings/core:gpu_block_copy",
    ] + torch_deps(),
)

cc_library(
    name = "coordinator_cache_manager",
    srcs = [
        "CoordinatorCacheManager.cc",
    ],
    hdrs = [
        "CoordinatorCacheManager.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":pool_metrics",
        ":cp_slot_mapper",
        ":device_block_pool_config_helper",
        ":coordinator_cache_manager_hdr",
        ":single_type_cache_manager",
        "//rtp_llm/cpp/engine_base/stream:complete_token_ids",
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
        "//rtp_llm/models_py/bindings/core:gpu_block_copy",
    ],
)

cc_library(
    name = "block_index",
    hdrs = ["BlockIndex.h"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "batch_kv_cache_resource",
    srcs = ["KVCacheResource.cc"],
    hdrs = [
        "BatchKVCacheResource.h",
        "KVCacheResource.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":block_index",
        ":cache_config",
        ":cache_group_type",
        "//rtp_llm/cpp/utils:core_utils",
    ],
)

cc_library(
    name = "cache_core",
    srcs = [
        "CacheConfigCreator.cc",
        "KVCacheHashUtil.cc",
        "MemoryEvaluationHelper.cc",
    ],
    hdrs = [
        "CacheConfigCreator.h",
        "KVCacheHashUtil.h",
        "MemoryEvaluationHelper.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/cpp/cache/block_tree_cache:block_tree_cache_layout",
        ":batch_kv_cache_resource",
        ":cache_types",
        ":coordinator_cache_manager",
        ":prefill_cache_hit_metrics_reporter",
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/cpp/config:model_config",
        "//rtp_llm/cpp/config:rank_layout",
        "//rtp_llm/cpp/config:stage_layer_range",
        "//rtp_llm/cpp/engine_base/stream:complete_token_ids",
        "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
        "//rtp_llm/models_py/bindings/core:type_convert",
        "//rtp_llm/cpp/disaggregate/cache_store",
        "//rtp_llm/cpp/metrics",
        "//rtp_llm/cpp/model_rpc:model_rpc_pool",
        "//rtp_llm/cpp/model_rpc:rpc_error_code",
        "//rtp_llm/cpp/utils:hash_util",
        "//rtp_llm/cpp/utils:kv_cache_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@rapidjson//:rapidjson",
    ] + torch_deps() + select({
        "@//:using_cuda": [
            "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        ],
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/rocm:rocm_host_utils",
        ],
        "//conditions:default": [],
    }) + select({
        "//:using_remote_kv_cache": [
            ":storage_3fs",
        ],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "storage_3fs",
    srcs = [
    ],
    hdrs = [
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//3rdparty/3fs:hf3fs",
    ],
)

cc_library(
    name = "cache",
    srcs = [
        "KVCacheManager.cc",
    ],
    hdrs = [
        "KVCacheManager.h",
        "LinearReplayPool.h",
    ],
    copts = copts() + select({
        "//:using_remote_kv_cache": ["-DRTP_LLM_USE_REMOTE_KV_CACHE=1"],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
    deps = [
        ":pool_metrics",
        "//rtp_llm/cpp/cache/events:kv_cache_event_publisher",
        ":cache_async_context",
        ":cache_core",
        ":cp_slot_mapper",
        ":prefill_cache_hit_metrics_reporter",
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/cpp/model_rpc:broadcast_manager",
        "//rtp_llm/cpp/utils:time_util",
        "//rtp_llm/cpp/cache/connector:connector_base",
        "//rtp_llm/cpp/cache/connector/p2p:components",
        "//rtp_llm/cpp/cache/connector/p2p:connector",
        "//rtp_llm/cpp/cache/connector/p2p:layer_block_converter",
        "//rtp_llm/cpp/cache/connector/p2p/plan:transfer_plan_glue",
        ":pp_topology_validator",
        "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
        "//rtp_llm/models_py/bindings/core:type_convert",
        "//rtp_llm/models_py/bindings:op_defs",
        "//rtp_llm/cpp/utils:profiling_scope",
    ] + torch_deps() + select({
        "//:using_remote_kv_cache": [
            "//rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm:kvcm_storage_backend",
            "//rtp_llm/cpp/utils:core_utils",
        ],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "block_ref_counter",
    hdrs = ["BlockRefCounter.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm/cpp/utils:core_utils"],
)

cc_library(
    name = "pool_metrics",
    srcs = ["metrics/CachePoolMetrics.cc"],
    hdrs = ["metrics/CachePoolMetrics.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [":cache_types", "//rtp_llm/cpp/utils:core_utils"],
)
