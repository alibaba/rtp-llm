"""TPU engine-side configuration subpackage (L2)."""

from .engine_config import (
    active_engine_config, cfg_bool, cfg_bool_opt, cfg_float, cfg_int, cfg_str, cfg_value,
    project_cuda_graph_flags, project_cuda_graph_to_fragment, project_host_config_to_fragment, project_parallelism_to_fragment,
)
from .parallel_config import (
    CP_ROTATE_METHODS, DECODE_PARALLEL_MODES, PREFILL_PARALLEL_MODES,
    TpuParallelConfig, resolve_tpu_parallel_config, validate_parallelism_topology,
)
from .tpu_config import (
    TPU_ENGINE_CONFIG_ENV, TPU_WORKER_INIT_CONFIG_ENV, TPUConfig,
    apply_qwen35_mixed_scheduler_default, get_active_tpu_config, init_tpu_group_args,
    reset_active_tpu_config, set_active_tpu_config,
)
