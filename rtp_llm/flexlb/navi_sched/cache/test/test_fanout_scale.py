"""Exercise 1,000 native GIG channels against one isolated loopback server.

This checks connection/dispatch scale, not physical multi-node throughput.
"""

import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
import unittest

from test_python import _server_process
from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig, NaviSchedCacheKey
from navi_sched.cache import _navi_sched_cache_core as core


class NativeFanoutScaleTest(unittest.TestCase):
    def test_thousand_logical_endpoints_receive_one_metadata_fanout(self):
        with tempfile.TemporaryDirectory(prefix='cache-fanout-',dir=os.environ['GET_TEMP_DATA_PATH']) as directory:
            previous=Path.cwd()
            try:
                os.chdir(directory)
                self._exercise()
            finally:
                os.chdir(previous)

    def _exercise(self):
        context=multiprocessing.get_context('spawn')
        parent,child=context.Pipe()
        process=context.Process(target=_server_process,args=(child,))
        process.start()
        try:
            self.assertTrue(parent.poll(30),'Isolated server did not start')
            port=parent.recv()
            endpoints=[('127.0.'+str(index>>8)+'.'+str(index&255),port) for index in range(1,1001)]
            config=NaviSchedCacheClientConfig(diagnostic_nodes=endpoints,timeout_ms=15000,replicas=1,max_fanout=1)
            started=time.monotonic()
            with NaviSchedCacheClient(config) as client:
                peers=client._nodes()
                self.assertEqual({(node.host,node.port) for node in peers},set(endpoints))
                key=NaviSchedCacheKey()
                key.tenant_id='isolated-scale-test';key.namespace_name='metadata';key.key='missing'
                delegate=client._runtime
                observed=[]
                test=self
                class Observe:
                    def __getattr__(self,name):return getattr(delegate,name)
                    def call(self,nodes,requests,timeout):
                        test.assertEqual(len(nodes),1000)
                        test.assertTrue(all(request.action==core._Action.LIST for request in requests))
                        replies=delegate.call(nodes,requests,timeout)
                        test.assertEqual(len(replies),1000)
                        test.assertTrue(all(reply is not None and reply.status==0 and reply.key_hash==key.hash() for reply in replies))
                        observed.append(len(replies))
                        return replies
                client._runtime=Observe()
                self.assertIsNone(client.get(key))
                self.assertEqual(observed,[1000])
                print(json.dumps(dict(event='cache_logical_fanout_scale',logical_endpoints=1000,
                    physical_server_processes=1,metadata_responses=1000,dispatch_batches=1,
                    seconds=time.monotonic()-started,passed=True)),flush=True)
        finally:
            if process.is_alive():
                parent.send('stop');process.join(15)
            if process.is_alive():
                process.kill();process.join()
            parent.close()


if __name__=='__main__':
    unittest.main()
