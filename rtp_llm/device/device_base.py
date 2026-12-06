import logging

from rtp_llm.device.device_type import DeviceType, get_device_type


class MemInfo:
    used: int = 0
    free: int = 0

    def __init__(self, used: int, free: int):
        self.used = used
        self.free = free


class DeviceBase:
    def __init__(self, *, engine_args=None):
        from rtp_llm.config.server_config_setup import auto_configure_deepep
        from rtp_llm.server.server_args.server_args import setup_args

        self.py_env_configs = setup_args(engine_args)
        auto_configure_deepep(
            moe_config=self.py_env_configs.moe_config,
            deep_ep_config=self.py_env_configs.deep_ep_config,
            parallelism_config=self.py_env_configs.parallelism_config,
            role_type=self.py_env_configs.role_config.role_type,
        )

    def get_device_type(self) -> DeviceType:
        return get_device_type()

    def get_device_id(self) -> int:
        from rtp_llm.ops.compute_ops import get_device_id

        return get_device_id()

    def _get_mem_info(self) -> MemInfo:
        raise NotImplementedError("_get_mem_info is not implemented")

    def get_mem_info(self) -> MemInfo:
        try:
            return self._get_mem_info()
        except Exception as e:
            logging.warning(f"get_mem_info failed: {e}")
            return None
