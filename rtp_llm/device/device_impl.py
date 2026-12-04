import logging
import os
import re
from typing import Optional

import psutil
import torch

from rtp_llm.device.device_base import DeviceBase, MemInfo


def is_gfx950(arch_fallback: Optional[str] = None) -> bool:
    """Detect whether the current ROCm device is gfx950 (MI355X).

    Falls back to ``arch_fallback`` (typically the configured ``specify_gpu_arch``)
    when CUDA/ROCm is not available — e.g. CPU-only build environments. Callers
    that have no fallback string can pass ``None`` to use the ``ROCM_GFX_ARCH``
    env var instead.
    """
    try:
        prop = torch.cuda.get_device_properties(torch.cuda.current_device())
        return "gfx950" in getattr(prop, "gcnArchName", "")
    except Exception:
        if arch_fallback is not None:
            return arch_fallback == "950"
        return os.environ.get("ROCM_GFX_ARCH", "") == "950"


class CpuImpl(DeviceBase):
    def _get_mem_info(self) -> MemInfo:
        vmem = psutil.virtual_memory()
        return MemInfo(vmem.used, vmem.free)


class ArmCpuImpl(CpuImpl):
    pass


class GpuImpl(DeviceBase):
    def get_device_id(self) -> int:
        return torch.cuda.current_device()

    @property
    def specify_gpu_arch(self):
        return self.py_env_configs.runtime_config.specify_gpu_arch


class CudaImpl(GpuImpl):
    def __init__(self, *, engine_args=None):
        super().__init__(engine_args=engine_args)
        try:
            import pynvml

            pynvml.nvmlInit()
        except Exception as e:
            logging.warn(f"no nvml found: " + str(e))

        if self.py_env_configs.moe_config.moe_strategy == "nvfp4_marlin":
            if self.py_env_configs.moe_config.fp4_moe_op not in ("auto", "marlin"):
                raise ValueError("nvfp4_marlin requires FP4_MOE_OP=auto or marlin")
            self.py_env_configs.moe_config.fp4_moe_op = "marlin"
        if (
            self.py_env_configs.moe_config.fp4_moe_op == "marlin"
            and self.py_env_configs.moe_config.moe_strategy != "nvfp4_marlin"
        ):
            raise ValueError("FP4_MOE_OP=marlin requires MOE_STRATEGY=nvfp4_marlin")
        if (
            self.py_env_configs.moe_config.fp4_moe_op == "cutlass"
            and self.py_env_configs.moe_config.moe_strategy != "nvfp4_cutlass"
        ):
            raise ValueError("FP4_MOE_OP=cutlass requires MOE_STRATEGY=nvfp4_cutlass")
        if self.py_env_configs.moe_config.moe_strategy == "nvfp4_cutlass":
            if self.py_env_configs.moe_config.fp4_moe_op not in ("auto", "cutlass"):
                raise ValueError("nvfp4_cutlass requires FP4_MOE_OP=auto or cutlass")
            self.py_env_configs.moe_config.fp4_moe_op = "cutlass"
        if self.py_env_configs.moe_config.fp4_moe_op == "auto":
            self.py_env_configs.moe_config.fp4_moe_op = "trtllm"
            if (
                self.py_env_configs.moe_config.use_deepep_moe
                and self.py_env_configs.moe_config.use_deepep_low_latency
            ):
                self.py_env_configs.moe_config.fp4_moe_op = "cutedsl"

    def _get_mem_info(self) -> MemInfo:
        import pynvml

        handle = pynvml.nvmlDeviceGetHandleByIndex(
            torch.cuda._parse_visible_devices()[0]
        )
        meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return MemInfo(meminfo.used, meminfo.free)

    @property
    def arch(self) -> int:
        try:
            device = self.get_device_id()
            major, minor = torch.cuda.get_device_capability(device)
            arch = major * 10 + minor
            return arch
        except Exception as e:
            logging.warn(f"Cannot get CUDA device capability: {e}")
            return super().arch


class PpuImpl(CudaImpl):
    pass


class RocmImpl(GpuImpl):
    def __init__(self, *, engine_args=None):
        super().__init__(engine_args=engine_args)
        # arch / mem-info paths read self.rocml unconditionally, so the
        # attribute must exist even when pyrsmi is missing or smi_initialize
        # fails. Keep it None on failure; callers already null-check.
        self.rocml = None
        try:
            from pyrsmi import rocml

            rocml.smi_initialize()
            self.rocml = rocml
        except Exception as e:
            logging.warn(f"no rocm smi found: " + str(e))

    def _get_mem_info(self) -> MemInfo:
        from pyrsmi import rocml

        id = self.get_device_id()
        used = rocml.smi_get_device_memory_used(id)
        total = rocml.smi_get_device_memory_total(id)
        return MemInfo(free=total - used, used=used)

    @property
    def arch(self) -> str:
        if self.rocml:
            try:
                id = self.get_device_id()
                device_name = self.rocml.smi_get_device_name(id)
                # 从设备名称中提取架构信息（假设名称包含 gfx 版本）
                gfx_match = re.search(r"gfx(\d+)", device_name)
                if gfx_match:
                    return gfx_match.group(1)
            except Exception as e:
                logging.warn(f"Cannot get ROCm device gfx version: {e}")
        # 如果无法获取，则使用环境变量或默认值
        specify_gpu_arch = self.py_env_configs.runtime_config.specify_gpu_arch
        return "900" if specify_gpu_arch == "" else specify_gpu_arch

    def _is_gfx950(self) -> bool:
        return is_gfx950(arch_fallback=self.arch)
