"""Persistent graph admission is server-specific and survives config round trips."""
from dataclasses import asdict
import json
import os
import unittest
from unittest.mock import patch
from navi_sched.cache.config import NaviSchedCacheClientConfig, NaviSchedCacheServerConfig, runtime_config


class SessionQueueConfigTest(unittest.TestCase):
    def test_server_defaults_and_client_queue_are_independent(self):
        with patch.dict(os.environ, {}, clear=True):
            server = NaviSchedCacheServerConfig.from_env()
            client = NaviSchedCacheClientConfig.from_env()
        server.validate()
        self.assertEqual({'thread_num': 4, 'processing_size': 8192, 'queue_size': 8192},
                         json.loads(runtime_config(server, server=True))['engine_config']['builtin_task_queue'])
        self.assertEqual({'thread_num': 4, 'processing_size': 1024, 'queue_size': 1024},
                         json.loads(runtime_config(client))['engine_config']['builtin_task_queue'])

    def test_one_environment_value_per_field_and_round_trip(self):
        with patch.dict(os.environ, {'NAVI_SCHED_CACHE_SERVER_PROCESSING_SIZE': '4096',
                                     'NAVI_SCHED_CACHE_SERVER_QUEUE_SIZE': '16384'}, clear=True):
            server = NaviSchedCacheServerConfig.from_env()
            client = NaviSchedCacheClientConfig.from_env()
        clone = NaviSchedCacheServerConfig(**json.loads(json.dumps(asdict(server))))
        clone.validate()
        self.assertEqual(asdict(server), asdict(clone))
        queue = json.loads(runtime_config(clone, server=True))['engine_config']['builtin_task_queue']
        self.assertEqual((4096, 16384, 4), (queue['processing_size'], queue['queue_size'], queue['thread_num']))
        self.assertEqual(1024, json.loads(runtime_config(client))['engine_config']['builtin_task_queue']['processing_size'])
        self.assertNotIn('processing_size', asdict(client))
        self.assertNotIn('queue_size', asdict(client))

    def test_invalid_or_unbounded_sizes_fail_before_native_start(self):
        for field in ('processing_size', 'queue_size'):
            for value in (0, -1, 1 << 31, True, 1.0, '8192'):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        NaviSchedCacheServerConfig(**{field: value}).validate()
            for value in (1, (1 << 31) - 1):
                with self.subTest(field=field, boundary=value):
                    config = NaviSchedCacheServerConfig(**{field: value})
                    config.validate()
                    self.assertEqual(value, json.loads(runtime_config(config, server=True))
                                     ['engine_config']['builtin_task_queue'][field])

    def test_environment_boundaries_and_noninteger_rejected(self):
        for suffix in ('SERVER_PROCESSING_SIZE', 'SERVER_QUEUE_SIZE'):
            for value in ('0', '-1', str(1 << 31), 'not-an-integer'):
                with self.subTest(variable=suffix, value=value), patch.dict(
                        os.environ, {'NAVI_SCHED_CACHE_' + suffix: value}, clear=True):
                    with self.assertRaises(ValueError):
                        NaviSchedCacheServerConfig.from_env().validate()


if __name__ == '__main__':
    unittest.main()
