"""Fail closed when key absence cannot be established from all nodes."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

path = Path(__file__).with_name('inspect_key.py')
spec = importlib.util.spec_from_file_location('cache_key_inspection',path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class KeyInspectionTest(unittest.TestCase):
    def setUp(self):
        self.key = module.NaviSchedCacheKey()
        self.key.tenant_id='test';self.key.namespace_name='inspection';self.key.key='key'
        self.client=Mock()
        self.client._config.timeout_ms=5000
        self.client._nodes.return_value=[object(),object(),object()]
        self.replies=[SimpleNamespace(status=0,key_hash=self.key.hash(),chunks=[]) for _ in range(3)]
        self.client._runtime.call.return_value=self.replies

    def test_complete_absence_uses_only_list_and_never_mutates(self):
        result=module.inspect_key(self.client,self.key,expected_nodes=3,expect='empty')
        self.assertEqual(result['chunks_per_node'],[0,0,0])
        self.assertEqual(result['key_hash'],self.key.hash())
        self.assertEqual(self.client._request.call_count,3)
        for call in self.client._request.call_args_list:
            self.assertEqual(call.args,(module.core._Action.LIST,self.key.hash()))
        self.client.get.assert_not_called();self.client.append.assert_not_called();self.client.delete.assert_not_called()

    def test_any_remaining_tail_is_present_and_prevents_empty_success(self):
        self.replies[2].chunks=[object()]
        with self.assertRaisesRegex(AssertionError,'expected state'):
            module.inspect_key(self.client,self.key,expected_nodes=3,expect='empty')
        result=module.inspect_key(self.client,self.key,expected_nodes=3,expect='present')
        self.assertEqual(result['chunks_per_node'],[0,0,1])

    def test_missing_key_cannot_count_as_positive_control(self):
        with self.assertRaises(AssertionError):
            module.inspect_key(self.client,self.key,expected_nodes=3,expect='present')

    def test_missing_reply_or_error_or_wrong_key_never_counts_as_absence(self):
        for bad in [None,SimpleNamespace(status=100,key_hash=self.key.hash(),chunks=[]),
                    SimpleNamespace(status=0,key_hash='unrelated',chunks=[])]:
            with self.subTest(bad=bad):
                self.client._runtime.call.return_value=[self.replies[0],self.replies[1],bad]
                with self.assertRaisesRegex(RuntimeError,'metadata'):
                    module.inspect_key(self.client,self.key,expected_nodes=3,expect='empty')

    def test_files_mode_checks_owner_directory_instead_of_flat_list(self):
        for reply in self.replies:
            reply.files = []
        result = module.inspect_key(self.client, self.key, expected_nodes=3, expect='empty', files=True)
        self.assertEqual([0, 0, 0], result['files_per_node'])
        self.assertEqual('files', result['inspection_mode'])
        self.assertEqual(3, self.client._root_request.call_count)
        self.replies[2].files = [object()]
        with self.assertRaises(AssertionError):
            module.inspect_key(self.client, self.key, expected_nodes=3, expect='empty', files=True)

    def test_partial_topology_never_counts_as_absence(self):
        self.client._nodes.return_value=[object(),object()]
        with self.assertRaisesRegex(RuntimeError,'node view'):
            module.inspect_key(self.client,self.key,expected_nodes=3,expect='empty')
        self.client._runtime.call.assert_not_called()


class NativeKeyInspectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_python as fixture
        cls.fixture=fixture.NativeClusterTest
        cls.fixture.setUpClass()

    @classmethod
    def tearDownClass(cls):
        cls.fixture.tearDownClass()

    def test_real_three_nodes_present_then_cold_delete_then_empty(self):
        from navi_sched.cache import NaviSchedCacheClientConfig
        config=NaviSchedCacheClientConfig(diagnostic_nodes=self.fixture.nodes,block_bytes=1024,replicas=2)
        key=module.NaviSchedCacheKey()
        key.tenant_id='inspection-native';key.namespace_name='control';key.key='before-after'
        key.attributes={'root':'isolated/inspection'}
        payload=b'complete-checkpoint-prefix'*1024
        with module.NaviSchedCacheClient(config) as writer:
            self.assertEqual(writer.append(key,payload),len(payload))
            with module.NaviSchedCacheClient(config) as inspector:
                before=module.inspect_key(inspector,key,expected_nodes=3,expect='present')
                self.assertTrue(all(count>0 for count in before['chunks_per_node']))
                with self.assertRaises(AssertionError):
                    module.inspect_key(inspector,key,expected_nodes=3,expect='empty')
            self.assertEqual(writer.get(key),payload)
        with module.NaviSchedCacheClient(config) as cold:
            cold.delete(key)
        with module.NaviSchedCacheClient(config) as inspector:
            after=module.inspect_key(inspector,key,expected_nodes=3,expect='empty')
            self.assertEqual(after['chunks_per_node'],[0,0,0])
            self.assertEqual(after['key_hash'],before['key_hash'])
            with self.assertRaises(AssertionError):
                module.inspect_key(inspector,key,expected_nodes=3,expect='present')
    def test_real_file_root_present_then_delete_is_empty(self):
        from navi_sched.cache import NaviSchedCacheClientConfig
        config = NaviSchedCacheClientConfig(diagnostic_nodes=self.fixture.nodes, block_bytes=1024, replicas=2)
        key = module.NaviSchedCacheKey()
        key.tenant_id = 'inspection-files'; key.namespace_name = 'control'; key.key = 'root'
        with module.NaviSchedCacheClient(config) as client:
            client.append_file(key, 'tensor', b'checked' * 1000)
            module.inspect_key(client, key, expected_nodes=3, expect='present', files=True)
            with self.assertRaises(AssertionError):
                module.inspect_key(client, key, expected_nodes=3, expect='empty', files=True)
            client.delete_files(key)
            module.inspect_key(client, key, expected_nodes=3, expect='empty', files=True)


if __name__ == '__main__':
    unittest.main()
