"""Local protocol/cleanup tests; no SDK import, network, or real subprocess."""
import copy
import importlib.util
import io
import json
import os
import sys
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('resident',Path(__file__).with_name('cache_resident_pressure.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def contract():
    return dict(schema='cache-resident-pressure/v1',profile='resident_32GiB',program_sha256=m.h.file_hash(m.__file__),helper_sha256=m.h.file_hash(m.HELPER),run_id='1'*32,
                writers=8,readers=8,keys_per_writer=1024,key_bytes=4*m.MIB,replicas=2,expected_nodes=10,max_worker_rss_bytes=512*m.MIB,max_seconds=900,
                minimum_initial_available_bytes=128*m.GIB,resident_observe_seconds=30,sdk=dict(native_sha256='PENDING',client_py_sha256='PENDING',wheel_sha256='PENDING'),expected_image_digest='PENDING')


class Client:
    data={};created=[];fail=False;keep_hints=False
    def __init__(self):self._placement_nodes={};self.closed=False;self.created.append(self)
    def __enter__(self):return self
    def __exit__(self,*args):self.closed=True
    def append_file(self,key,path,data):
        if self.fail and key.endswith(':1'):raise ConnectionError('controlled failure')
        self.data[key]=self.data.get(key,b'')+data;self._placement_nodes[key]={('test',1)};return len(self.data[key])
    def get_file(self,key,path):return self.data.get(key)
    def delete_files(self,key):
        self.data.pop(key,None)
        if not self.keep_hints:self._placement_nodes.pop(key,None)
    def list_files(self,key):return ['state.bin']if key in self.data else []


class ResidentPressureTests(unittest.TestCase):
    def setUp(self):Client.data={};Client.created=[];Client.fail=False;Client.keep_hints=False
    def test_exact_contract_and_unbound_identity_fail_closed(self):
        c=contract();m.validate(c);self.assertFalse(m.bindings_ready(c))
        for key,value in [('keys_per_writer',1023),('key_bytes',8*m.MIB),('resident_observe_seconds',0),('max_worker_rss_bytes',m.GIB)]:
            wrong=copy.deepcopy(c);wrong[key]=value
            with self.assertRaises(ValueError):m.validate(wrong)
        c['program_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'program_identity'):m.validate(c)

    def run_child(self,mode,command=None):
        c=contract();c['keys_per_writer']=2
        with tempfile.TemporaryDirectory()as temp:
            args=SimpleNamespace(worker=mode,index=0,output=Path(temp)/'worker.json')
            with patch.object(m.resource,'getrusage',return_value=SimpleNamespace(ru_maxrss=100*1024)),patch.object(m.h,'load_sdk',return_value=(object(),dict(native_sha256='controlled',client_py_sha256='controlled'))),patch.object(m.h,'new_client',side_effect=lambda _:Client()),patch.object(m.h,'make_key',side_effect=lambda *a:'probe'),patch.object(m,'owned_key',side_effect=lambda sdk,c,w,i:f'{w}:{i}'),patch.object(m.h,'node_snapshot',return_value=[dict(host='test',port=1,biz='test',available_bytes=100*m.GIB)]),patch.object(m,'command_wait',side_effect=command or(lambda:'delete')):
                code=m.child(args,c)
            return code,json.loads(args.output.read_text())

    def test_same_writer_holds_sdk_until_command_then_reclaims_hints(self):
        def command():
            self.assertEqual(2,len(Client.data));self.assertFalse(Client.created[0].closed)
            # A distinct reader client can read the retained bytes before original writer deletion.
            reader=Client();self.assertIsNot(reader,Client.created[0])
            for index in range(2):m.h.verify_bytes(reader.get_file(f'0:{index}','state.bin'),m.h.payload(contract(),'resident',0,index,4*m.MIB))
            return 'delete'
        code,result=self.run_child('writer',command)
        self.assertEqual(0,code);self.assertEqual(2,result['resident_root_placement_hints']);self.assertEqual(0,result['remaining_root_placement_hints'])
        self.assertEqual(2,result['roots_verified_empty_and_miss']);self.assertEqual(4,len(result['samples_ms']['append']));self.assertFalse(Client.data)

    def test_new_reader_hashes_full_payload(self):
        c=contract()
        for index in range(2):Client.data[f'0:{index}']=m.h.payload(c,'resident',0,index,4*m.MIB)
        code,result=self.run_child('reader');self.assertEqual(0,code);self.assertEqual(8*m.MIB,result['read_bytes']);self.assertEqual(2,result['completed'])

    def test_corrupt_read_fails(self):
        Client.data['0:0']=b'wrong';code,result=self.run_child('reader');self.assertEqual(1,code);self.assertTrue(result['errors'])

    def test_append_failure_still_reclaims_all_attempted_own_roots(self):
        Client.fail=True;code,result=self.run_child('writer');self.assertEqual(1,code);self.assertEqual(2,result['roots_verified_empty_and_miss']);self.assertFalse(Client.data)

    def test_remaining_root_hints_are_a_failure(self):
        Client.keep_hints=True;code,result=self.run_child('writer');self.assertEqual(1,code);self.assertEqual(2,result['remaining_root_placement_hints'])

    def test_unknown_or_closed_command_channel_is_failure(self):
        for value in ('','other\n'):
            with patch.object(m.sys,'stdin',io.StringIO(value)):
                with self.assertRaisesRegex(RuntimeError,'controller_channel_closed'):m.command_wait()
        with patch.object(m.sys,'stdin',io.StringIO('abort\n')):self.assertEqual('abort',m.command_wait())

    def test_timeout_joins_only_passed_test_children(self):
        class Process:
            def __init__(self,pid):self.pid=pid;self.stdin=io.StringIO();self.terminated=False;self.killed=False
            def wait(self,timeout):
                if not self.killed:raise subprocess.TimeoutExpired('test-only',timeout)
                return -9
            def terminate(self):self.terminated=True
            def kill(self):self.killed=True
        children=[dict(process=Process(i+100),index=i,log=io.StringIO(),output=Path('/not-a-real-test-file'))for i in range(2)]
        values,failed,pids=m.wait_all(children,time.monotonic())
        self.assertTrue(failed);self.assertEqual([100,101],pids);self.assertEqual([],values);self.assertTrue(all(c['process'].terminated and c['process'].killed for c in children))

    def test_real_stdin_ipc_keeps_original_child_alive_until_delete(self):
        with tempfile.TemporaryDirectory()as temp:
            output=Path(temp)/'result.json';ready=Path(temp)/'ready.json'
            code="import json,os,sys;from pathlib import Path;Path(sys.argv[2]).write_text(str(os.getpid()));command=sys.stdin.readline().strip();Path(sys.argv[1]).write_text(json.dumps(dict(pid=os.getpid(),command=command)))"
            fd=os.open(Path(temp)/'child.private.log',os.O_WRONLY|os.O_CREAT,0o600);log=os.fdopen(fd,'w')
            process=subprocess.Popen([sys.executable,'-c',code,str(output),str(ready)],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,text=True)
            deadline=time.monotonic()+5
            while not ready.exists() and time.monotonic()<deadline:time.sleep(.01)
            self.assertTrue(ready.exists());self.assertIsNone(process.poll());self.assertEqual(process.pid,int(ready.read_text()))
            children=[dict(process=process,index=0,log=log,output=output)]
            m.notify(children,'delete');values,failed,killed=m.wait_all(children,deadline)
            self.assertFalse(failed);self.assertFalse(killed);self.assertEqual(dict(pid=process.pid,command='delete'),values[0])

    def test_atomic_evidence_is_private(self):
        with tempfile.TemporaryDirectory()as temp:
            path=Path(temp)/'phase.json';m.atomic(path,dict(phase='test'));self.assertEqual(0o600,path.stat().st_mode&0o777)


if __name__=='__main__':unittest.main()
