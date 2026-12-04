"""Local protocol/cleanup tests; no SDK import, network, or real subprocess."""
import copy
import contextlib
import hashlib
from dataclasses import dataclass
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


@dataclass(frozen=True)
class PublicFileInfo:
    file_path:str
    generation:str
    size_bytes:int
    chunk_count:int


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
    def list_files(self,key):return [PublicFileInfo('state.bin','controlled',len(self.data[key]),1)]if key in self.data else []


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
            with patch.object(m,'process_memory',return_value=dict(current_mm_HWM_bytes=100*1024**2,current_RSS_bytes=90*1024**2,ru_maxrss_bytes=600*1024**2)),patch.object(m.h,'load_sdk',return_value=(object(),dict(native_sha256='controlled',client_py_sha256='controlled'))),patch.object(m.h,'new_client',side_effect=lambda _:Client()),patch.object(m.h,'make_key',side_effect=lambda *a:'probe'),patch.object(m,'owned_key',side_effect=lambda sdk,c,w,i:f'{w}:{i}'),patch.object(m.h,'node_snapshot',return_value=[dict(host='test',port=1,biz='test',available_bytes=100*m.GIB)]),patch.object(m,'command_wait',side_effect=command or(lambda:'delete')):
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
        self.assertTrue(failed);self.assertEqual([100,101],pids);self.assertEqual(2,len(values));self.assertTrue(all(v['errors'][0]['reason']=='child_result_missing'for v in values));self.assertTrue(all(c['process'].terminated and c['process'].killed for c in children))

    def test_real_stdin_ipc_keeps_original_child_alive_until_delete(self):
        with tempfile.TemporaryDirectory()as temp:
            output=Path(temp)/'result.json';ready=Path(temp)/'ready.json'
            code="import json,os,sys;from pathlib import Path;Path(sys.argv[2]).write_text(str(os.getpid()));command=sys.stdin.readline().strip();Path(sys.argv[1]).write_text(json.dumps(dict(pid=os.getpid(),command=command,errors=[])))"
            fd=os.open(Path(temp)/'child.private.log',os.O_WRONLY|os.O_CREAT,0o600);log=os.fdopen(fd,'w')
            process=subprocess.Popen([sys.executable,'-c',code,str(output),str(ready)],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,text=True)
            deadline=time.monotonic()+5
            while not ready.exists() and time.monotonic()<deadline:time.sleep(.01)
            self.assertTrue(ready.exists());self.assertIsNone(process.poll());self.assertEqual(process.pid,int(ready.read_text()))
            children=[dict(process=process,index=0,log=log,output=output)]
            m.notify(children,'delete');values,failed,killed=m.wait_all(children,deadline)
            self.assertFalse(failed);self.assertFalse(killed);self.assertEqual(process.pid,values[0]['pid']);self.assertEqual('delete',values[0]['command']);self.assertEqual(0,values[0]['child_exit_code'])

    def test_64_profile_requires_exact_limits_and_checkpoint_binding(self):
        c=contract();c.update(profile='resident_64GiB',keys_per_writer=2048,minimum_initial_available_bytes=256*m.GIB,minimum_per_node_available_bytes=66*m.GIB)
        m.validate(c)
        for key,value in [('keys_per_writer',2047),('minimum_initial_available_bytes',128*m.GIB),('minimum_per_node_available_bytes',65*m.GIB)]:
            wrong=copy.deepcopy(c);wrong[key]=value
            with self.assertRaises(ValueError):m.validate(wrong)
        c['sdk'].update(native_sha256='1'*64,client_py_sha256='2'*64,wheel_sha256='3'*64)
        c['expected_image_digest']='sha256:'+'4'*64
        self.assertFalse(m.bindings_ready(c));c['sdk']['checkpoint_py_sha256']='5'*64;self.assertTrue(m.bindings_ready(c))

    def test_checkpoint_file_hash_and_actual_parent_import_are_distinguished(self):
        c=contract();c['profile']='resident_64GiB'
        with tempfile.TemporaryDirectory()as temp:
            path=Path(temp)/'checkpoint.py';path.write_text('local controlled test fixture')
            c['sdk']['checkpoint_py_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            sdk=SimpleNamespace(__file__=str(Path(temp)/'__init__.py'))
            with patch.object(m.h,'load_sdk',side_effect=lambda c:(sdk,{})),patch.object(m.importlib,'import_module',return_value=SimpleNamespace(__file__=str(path)))as imported:
                _,identity=m.load_sdk(c);self.assertEqual('installed_file_sha256',identity['checkpoint_identity_method']);self.assertFalse(imported.called)
                _,identity=m.load_sdk(c,checkpoint_import=True);self.assertEqual('direct_imported_module_sha256',identity['checkpoint_identity_method']);self.assertEqual(1,imported.call_count)
                c['sdk']['checkpoint_py_sha256']='0'*64
                with self.assertRaisesRegex(RuntimeError,'checkpoint_module_identity'):m.load_sdk(c)

    def test_cold_spi_head_cannot_fetch_payload_leaf(self):
        for bad_head in (False,True):
            state=dict(data=None,created=0,cleaned=False,closed=[])
            class Missing(Exception):pass
            class Key:
                def __init__(self,value):self.value=value
                def hash(self):return self.value
            class Backend:
                def __init__(self,*a,**k):
                    self.index=state['created'];state['created']+=1
                    self._client=SimpleNamespace(_call=lambda nodes,requests,deadline:[SimpleNamespace(data=b'metadata')for r in requests],list_files=lambda key:[],get=lambda key:None)
                def _key(self,name,metadata=False):return Key('metadata'if metadata else'root')
                def put(self,name,data):state['data']=data;return SimpleNamespace(size_bytes=len(data))
                def close(self):state['closed'].append(self.index)
                def head(self,name):
                    if state['data']is None:return None
                    self._client._call([], [SimpleNamespace(action=1,key_hash='payload'if bad_head else'metadata')],0)
                    return SimpleNamespace(size_bytes=len(state['data']))
                def get(self,name):
                    if state['data']is None:raise Missing()
                    return state['data']
                def delete(self,names):state['data']=None;return 1
                def on_session_complete(self,name):state['cleaned']=True;state['data']=None
            fake=SimpleNamespace(NaviSchedCacheCheckpointBackend=Backend,core=SimpleNamespace(_Action=SimpleNamespace(GET=1)),CheckpointNotFoundError=Missing,__file__=m.__file__)
            with patch.object(m.importlib,'import_module',return_value=fake):
                if bad_head:
                    with self.assertRaisesRegex(RuntimeError,'spi_head_payload_GET'):m.spi_smoke(contract())
                else:
                    result=m.spi_smoke(contract());self.assertEqual('PASS',result['status']);self.assertTrue(result['writer_closed_before_new_reader']);self.assertEqual(0,result['cold_head_RPC_observation']['payload_leaf_GET_requests']);self.assertGreater(result['cold_head_RPC_observation']['metadata_GET_reply_bytes'],0)
            self.assertEqual(2,state['created']);self.assertTrue(state['cleaned']);self.assertEqual([0,1],state['closed'])

    def test_current_mm_guard_ignores_inherited_ru_peak_without_raising_limit(self):
        memory=dict(current_mm_HWM_bytes=100*1024**2,current_RSS_bytes=90*1024**2,ru_maxrss_bytes=643338240)
        with patch.object(m,'process_memory',return_value=memory):m.rss_guard(contract())
        memory['current_mm_HWM_bytes']=513*1024**2
        with patch.object(m,'process_memory',return_value=memory):
            with self.assertRaisesRegex(RuntimeError,'worker_rss_limit'):m.rss_guard(contract())

    def test_broken_stdin_close_preserves_original_worker_error_and_exitcode(self):
        class Stdin:
            def close(self):raise BrokenPipeError('controlled test close')
        process=SimpleNamespace(pid=123,stdin=Stdin(),wait=lambda timeout:1)
        with tempfile.TemporaryDirectory()as temp:
            output=Path(temp)/'failed.json';m.atomic(output,dict(pid=123,errors=[dict(reason='worker_rss_limit')],samples_ms=dict(append=[],read=[],delete=[])))
            values,failed,killed=m.wait_all([dict(process=process,index=0,log=io.StringIO(),output=output)],time.monotonic()+1)
        self.assertTrue(failed);self.assertFalse(killed);self.assertEqual(1,values[0]['child_exit_code']);self.assertEqual('worker_rss_limit',values[0]['errors'][0]['reason']);self.assertEqual('BrokenPipeError',values[0]['stdin_close_error'])

    def test_known_old_namespace_uses_public_size_bytes_and_reclaims_nonempty_roots(self):
        Client.data={'0:0':b'old','0:1':b'left'}
        code,result=self.run_child('cleanup_known')
        self.assertEqual(0,code);self.assertEqual(2,result['previous_live_roots']);self.assertEqual(7,result['previous_visible_bytes'])
        self.assertEqual(2,result['roots_verified_empty_and_miss']);self.assertFalse(Client.data)

    def test_catalog_statistics_failure_does_not_skip_deletion(self):
        Client.data={'0:0':b'old','0:1':b'left'};original=Client.list_files;calls=[]
        def listing(client,key):
            calls.append(key)
            if len(calls)==1:raise AttributeError('controlled statistics failure')
            return original(client,key)
        with patch.object(Client,'list_files',listing):code,result=self.run_child('cleanup_known')
        self.assertEqual(1,code);self.assertEqual(2,result['roots_verified_empty_and_miss']);self.assertFalse(Client.data)
        self.assertEqual('previous_catalog_statistics',result['errors'][0]['stage'])

    def test_stdlib_artifact_path_requires_existing_candidate(self):
        with tempfile.TemporaryDirectory()as temp:
            root=Path(temp);output=io.StringIO()
            with contextlib.redirect_stdout(output):folder=m.artifact_folder('a'*32,[root])
            self.assertEqual(root,folder.parent);self.assertTrue((folder/'sentinel.json').exists());self.assertIn('not_yet_platform_verified',output.getvalue())

    def test_missing_ray_path_uses_explicit_stdout_primary_temp_without_ray_import(self):
        output=io.StringIO()
        with contextlib.redirect_stdout(output):folder=m.artifact_folder('b'*32,[])
        try:self.assertTrue((folder/'sentinel.json').exists());self.assertIn('stdout_report_is_primary',output.getvalue())
        finally:
            (folder/'sentinel.json').unlink();folder.rmdir()

    def test_ray_log_formula_is_stdlib_and_appends_ray_to_system_root(self):
        source=Path(m.__file__).read_text();self.assertNotIn('from ray.',source);self.assertNotIn('import ray',source)
        with tempfile.TemporaryDirectory()as temp:
            expected=Path(temp)/'ray'/'session_latest'/'logs';expected.mkdir(parents=True)
            output=io.StringIO()
            with patch.dict(m.os.environ,{'RAY_TMPDIR':temp,'TMPDIR':'/unselected'},clear=False),contextlib.redirect_stdout(output):folder=m.artifact_folder('c'*32)
            self.assertEqual(expected,folder.parent)

    def test_atomic_evidence_is_private(self):
        with tempfile.TemporaryDirectory()as temp:
            path=Path(temp)/'phase.json';m.atomic(path,dict(phase='test'));self.assertEqual(0o600,path.stat().st_mode&0o777)


if __name__=='__main__':unittest.main()
