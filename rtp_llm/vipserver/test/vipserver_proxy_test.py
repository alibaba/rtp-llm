import importlib
import os
import sys
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import requests


class VIPServerProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        package = types.ModuleType("rtp_llm.vipserver")
        package.__path__ = [str(Path(__file__).resolve().parents[1])]
        with patch.dict(sys.modules, {"rtp_llm.vipserver": package}):
            cls.module = importlib.import_module("rtp_llm.vipserver.vipserver_proxy")

    def setUp(self):
        patches = ExitStack()
        self.addCleanup(patches.close)
        self.http = patches.enter_context(patch.object(requests, "get"))
        patches.enter_context(
            patch.object(self.module, "get_environments", return_value={"site": "hangzhou"})
        )
        self.http.return_value = Mock(text="10.0.0.1\n10.0.0.2\n")

    def test_wos_discovery_root_full_url_and_host_port_and_existing_query(self):
        with patch.dict(os.environ, {"WOS_DISCOVERY_ROOT": "http://wos.internal:8080/vipserver/serverlist"}, clear=False):
            proxy = self.module.VIPServerProxy()
            proxy.refresh_srv_lst()
            url = self.http.call_args.args[0]
            self.assertTrue(url.startswith("http://wos.internal:8080/vipserver/serverlist?nofix=1&"))
            self.assertIn("labels=site:hangzhou,", url)
            self.assertEqual(sorted(proxy.srv_hosts), ["10.0.0.1", "10.0.0.2"])

        with patch.dict(os.environ, {"WOS_DISCOVERY_ROOT": "wos.internal:9090"}, clear=False):
            proxy = self.module.VIPServerProxy()
            proxy.refresh_srv_lst()
            url = self.http.call_args.args[0]
            self.assertTrue(url.startswith("http://wos.internal:9090/vipserver/serverlist?nofix=1&"))

        with patch.dict(os.environ, {"WOS_DISCOVERY_ROOT": "https://wos.internal/custom?cluster=tpu"}, clear=False):
            proxy = self.module.VIPServerProxy()
            proxy.refresh_srv_lst()
            url = self.http.call_args.args[0]
            self.assertTrue(url.startswith("https://wos.internal/custom?cluster=tpu&nofix=1&"))
            self.assertNotIn("??", url)
            self.assertNotIn("&&", url)

    def test_fallback_to_jmenv_when_wos_discovery_root_unset(self):
        with patch.dict(
            os.environ,
            {"WOS_DISCOVERY_ROOT": "", "com.alibaba.vipserver.jmenv": "jmenv.custom:8080"},
            clear=False,
        ):
            proxy = self.module.VIPServerProxy()
            proxy.refresh_srv_lst()
            url = self.http.call_args.args[0]
            self.assertTrue(url.startswith("http://jmenv.custom:8080/vipserver/serverlist?nofix=1&"))


if __name__ == "__main__":
    unittest.main()
