"""Verify installed native plugin discovery when Omega replaces PYTHONPATH."""
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tarfile
import tempfile
import unittest
import venv
import zipfile

PACKAGING = Path(__file__).resolve().parents[1] / 'packaging'
sys.path.insert(0, str(PACKAGING))
import build_worker_image


class WorkerImageTest(unittest.TestCase):
    def test_sdk_bootstrap_setting_and_cache_settings_preserve_exact_values(self):
        values = ['NAVI_SCHED_CACHE_REPLICAS=2',
                  'VIPCLIENT_SET_SERVERLIST_PATH=/vipserver/serverlist-ai-infra-zb?nofix=1']
        self.assertEqual({'NAVI_SCHED_CACHE_REPLICAS': '2',
                          'VIPCLIENT_SET_SERVERLIST_PATH': '/vipserver/serverlist-ai-infra-zb?nofix=1'},
                         build_worker_image.environment_settings(values))

    def test_rejects_unrelated_secret_duplicate_or_unsafe_sdk_settings(self):
        for values in [['LD_PRELOAD=private-secret'], ['VIPCLIENT_ENABLE_AUTH=1'],
                       ['NAVI_SCHED_CACHE_VIP_TOKEN=private-secret'],
                       ['VIPCLIENT_SET_SERVERLIST_PATH=https://private-secret/'],
                       ['VIPCLIENT_SET_SERVERLIST_PATH=/vipserver/serverlist?token=private-secret'],
                       ['VIPCLIENT_SET_SERVERLIST_PATH=/vipserver/serverlist\nprivate-secret'],
                       ['VIPCLIENT_SET_SERVERLIST_PATH=/vipserver/serverlist'] * 2,
                       ['NAVI_SCHED_CACHE_REPLICAS=2'] * 2]:
            with self.subTest(values=values), self.assertRaises(ValueError) as caught:
                build_worker_image.environment_settings(values)
            self.assertNotIn('private-secret', str(caught.exception))

    @unittest.skipUnless(os.environ.get('NAVI_SCHED_CACHE_TEST_WHEEL'), 'requires packaged Linux wheel')
    def test_installed_plugin_survives_pythonpath_override(self):
        self.assertEqual(sys.version_info[:2], (3, 12), 'run with the wheel CPython ABI')
        wheel = Path(os.environ['NAVI_SCHED_CACHE_TEST_WHEEL'])
        probe = ('import importlib.metadata,json,navi_sched.cache;'
                 'print(json.dumps({"package":navi_sched.cache.__file__,"plugins":'
                 '[e.name for e in importlib.metadata.entry_points('
                 'group="whitemodel.checkpoint_backends")]}))')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            interpreters = []
            destinations = []
            for name in ['omega', 'sglang']:
                prefix = root / 'opt' / name
                venv.EnvBuilder(with_pip=False).create(prefix)
                interpreters.append(prefix / 'bin/python')
                destinations.append(f'/opt/{name}/lib/python3.12/site-packages')
            old = root / 'opt/navi-cache/site-packages'
            with zipfile.ZipFile(wheel) as archive:
                archive.extractall(old)
            environment = dict(os.environ, PYTHONPATH=str(root / 'application'))
            for python in interpreters:
                broken = subprocess.run([str(python), '-c', probe], env=environment,
                                        capture_output=True, text=True, timeout=30)
                self.assertNotEqual(broken.returncode, 0)
                self.assertRegex(broken.stderr, r"No module named 'navi_sched(?:\.cache)?'")
            layer = root / 'worker.tar'
            build_worker_image.write_layer(layer, wheel, destinations, {})
            with tarfile.open(layer) as archive:
                archive.extractall(root, filter='data')
            for python, destination in zip(interpreters, destinations):
                restored = subprocess.run([str(python), '-c', probe], env=environment,
                                          capture_output=True, text=True, timeout=30)
                self.assertEqual(restored.returncode, 0, restored.stderr)
                result = json.loads(restored.stdout)
                self.assertIn('navicache', result['plugins'])
                self.assertTrue(result['package'].startswith(str(root / destination.lstrip('/'))))
                shutil.rmtree(root / destination.lstrip('/'))
                broken_again = subprocess.run([str(python), '-c', probe], env=environment,
                                              capture_output=True, text=True, timeout=30)
                self.assertNotEqual(broken_again.returncode, 0)
                self.assertRegex(broken_again.stderr, r"No module named 'navi_sched(?:\.cache)?'")

    def test_rejects_unsafe_interpreter_destinations(self):
        with tempfile.TemporaryDirectory() as temporary:
            for paths in [[], ['/tmp/../lib/python3.12/site-packages'],
                          ['opt/omega/lib/python3.12/site-packages'],
                          ['/opt/omega/lib/python3.11/site-packages'],
                          ['/opt/omega/lib/python3.12/site-packages'] * 2]:
                with self.subTest(paths=paths), self.assertRaises(ValueError):
                    build_worker_image.write_layer(Path(temporary) / 'layer.tar',
                                                   Path(temporary) / 'unused.whl', paths, {})


if __name__ == '__main__':
    unittest.main()
