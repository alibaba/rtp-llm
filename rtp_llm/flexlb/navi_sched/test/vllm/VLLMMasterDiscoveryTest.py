"""Device-free coverage for Client discovery through a colocated Agent."""

import ast
import os
from unittest.mock import patch
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ADAPTER = Path(__file__).resolve().parents[2] / "adapters/vllm"
spec = importlib.util.spec_from_file_location(
    "master_discovery_config", ADAPTER / "NaviSchedAdapterConfig.py"
)
config_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = config_module
spec.loader.exec_module(config_module)
Config = config_module.NaviSchedAdapterConfig


class MasterDiscoveryTest(unittest.TestCase):
    def test_no_discovery_source_uses_agent_address(self):
        config = Config.from_env(
            {
                "VLLM_NAVI_SCHED_MASTER_BIZ_NAME": "master",
                "VLLM_NAVI_SCHED_TARGET_BIZ_NAME": "agent",
            }
        )
        calls = []

        def make_client(*args, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(init=lambda: None)

        path = ADAPTER / "NaviSchedClient.py"
        tree = ast.parse(path.read_text())
        client_class = next(
            node for node in tree.body if isinstance(node, ast.ClassDef)
        )
        module = ast.Module(body=[client_class], type_ignores=[])
        namespace = {
            "os": os,
            "NaviSchedAdapterConfig": Config,
            "CoreNaviSchedClient": make_client,
            "DEFAULT_CLIENT_RUNTIME_NAME": "client",
            "NaviSchedEndpointRouter": lambda *args, **kwargs: None,
            "make_kmon_tags": lambda role: {},
        }
        exec(compile(module, str(path), "exec"), namespace)
        with patch.dict(
            os.environ,
            {
                "VLLM_NAVI_SCHED_AGENT_GIG_PORT": "7104",
                "VLLM_NAVI_SCHED_BIZ_NAME": "local_agent",
            },
        ):
            namespace["NaviSchedClient"](config)
        self.assertEqual("127.0.0.1:7104", calls[0]["local_agent_address"])
        self.assertEqual("local_agent", calls[0]["local_agent_biz_name"])
        self.assertEqual({"local_nodes": []}, calls[0]["runtime_config"])

    def test_multiple_discovery_sources_remain_invalid(self):
        with self.assertRaisesRegex(ValueError, "at most one"):
            Config(
                "master",
                "agent",
                master_addresses=("127.0.0.1:7003",),
                master_vip_domain="master.vip",
            ).validate_client()

    def test_vip_discovery_remains_valid(self):
        Config("master", "agent", master_vip_domain="master.vip").validate_client()


if __name__ == "__main__":
    unittest.main()
