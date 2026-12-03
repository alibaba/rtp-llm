"""Independent-process SDK compatibility for the isolated heartbeat patch.

Only normal Navi Runtime/Client requests create network traffic. The controller
supplies explicit SDK locations; no process switches an already imported SDK.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def emit(kind, **fields):
    print(kind+'='+json.dumps(fields), flush=True)


def imported_identity():
    import navi_sched.cache
    folder = Path(navi_sched.cache.__file__).parent
    return {name: hashlib.sha256((folder/name).read_bytes()).hexdigest()
            for name in ('client.py', 'checkpoint.py', '_navi_sched_cache_core.so')}


def server():
    from navi_sched.cache import _navi_sched_cache_core as core
    from navi_sched.cache.config import NaviSchedCacheServerConfig, runtime_config
    value = NaviSchedCacheServerConfig(execution_reserve_bytes=32*2**20)
    runtime = core._Runtime()
    runtime.start('isolated_mixed_sdk_server', value.server_biz,
                  runtime_config(value, server=True, container_bytes=128*2**20), 0)
    emit('READY', port=runtime.port, identity=imported_identity())
    try:
        assert sys.stdin.readline().strip() == 'stop'
    finally:
        runtime.close()


def client(ports):
    from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig, NaviSchedCacheKey
    from navi_sched.cache import _navi_sched_cache_core as core
    from navi_sched.cache.checkpoint import NaviSchedCacheCheckpointBackend
    from whitemodel.checkpoint.spi import WriteMode
    config = dict(diagnostic_nodes=[('127.0.0.1', p) for p in ports], block_bytes=4096,
                  replicas=2, timeout_ms=5000)
    root = NaviSchedCacheKey(); root.tenant_id='isolated-mixed-sdk'; root.namespace_name='heartbeat'
    root.key='request-file'; root.attributes={'seed':'42', 'case':'synthetic'}
    flat = NaviSchedCacheKey(root); flat.key='flat-request'
    cli = NaviSchedCacheClient(NaviSchedCacheClientConfig(**config))
    try:
        expected = {}
        flat_data = b'flat-first'+b'x'*9031
        cli.append(flat, flat_data[:23]); cli.append(flat, flat_data[23:])
        assert cli.get(flat)==flat_data
        for name, lengths in [('file/a.bin', (1,4097,257)), ('file/b.bin', (9000,33))]:
            parts=[bytes([i+17])*length for i,length in enumerate(lengths)]
            expected[name]=b''.join(parts)
            total=0
            for part in parts:
                total+=len(part); assert cli.append_file(root,name,part)==total
        # Observe native request metadata without replacing dispatch/networking.
        calls=[]; original=cli._call
        def observe(nodes, requests, deadline):
            calls.extend((int(r.version),r.action,r.key_hash)for r in requests)
            return original(nodes,requests,deadline)
        cli._call=observe
        info=cli.head_file(root,'file/a.bin')
        assert info.size_bytes==len(expected['file/a.bin'])
        assert not any(action==core._Action.GET for _,action,_ in calls)
        calls.clear()
        assert cli.get_file(root,'file/a.bin')==expected['file/a.bin']
        wanted=core._file_key_hash(root.hash(),'file/a.bin')
        reads={kh for version,action,kh in calls if action==core._Action.GET}
        assert reads=={wanted}
        assert cli.get_files(root)==expected
        cli.delete_files(root)
        assert cli.list_files(root)==[] and cli.get_file(root,'file/a.bin')is None
        cli.delete(flat); assert cli.get(flat)is None
        # File catalog/root owner checks use all server replies, not only SDK cache.
        requests=[cli._request(core._Action.LIST_FILES,root.hash())for _ in cli._nodes()]
        for req in requests: req.version=3;req.parent_hash=root.hash()
        replies=cli._runtime.call(cli._nodes(),requests,5000)
        assert len(replies)==len(ports) and all(r is not None and r.status==0 and not r.files for r in replies)
    finally:
        cli.close()
    backend=NaviSchedCacheCheckpointBackend('navicache://isolated-mixed-sdk/h3/heartbeat',single_writer=True,client_config=config)
    try:
        name='request/lineage/value.bin'; data=b'object-v1'*9001
        backend.put(name,data,write_mode=WriteMode.OVERWRITE)
        calls=[]; original=backend._client._call
        def observe(nodes, requests, deadline):
            calls.extend((int(r.version),r.action,r.key_hash)for r in requests)
            return original(nodes,requests,deadline)
        backend._client._call=observe
        meta=backend.head(name)
        assert meta.size_bytes==len(data) and meta.etag is None
        assert not any(version==3 and action==core._Action.GET for version,action,_ in calls)
        assert backend.get(name)==data
        backend.on_session_complete('request/lineage')
        assert backend.head(name)is None
    finally:
        backend.close()
    emit('RESULT', status='PASS', identity=imported_identity(), flat_append_read_delete=True,
         variable_file_append_hash=True, head_payload_gets=0, selected_file_only=True,
         root_delete_all_nodes_verified=len(ports), spi_head_payload_gets=0, spi_etag_is_none=True)


def tagged(process, tag):
    for line in process.stdout:
        if line.startswith(tag+'='): return json.loads(line.split('=',1)[1])
    raise RuntimeError('isolated child exited before '+tag)


def controller(config):
    config=json.loads(Path(config).read_text()); out=[]
    for pair in config['pairs']:
        servers=[]; identities=[]; ports=[]
        try:
            for i in range(3):
                env=dict(os.environ,PYTHONPATH=pair['server']+':'+config['deps'],NAVI_SCHED_CACHE_KMON_ENABLE='0')
                log=open(pair['name']+'-server-'+str(i)+'.log','w')
                proc=subprocess.Popen([sys.executable,__file__,'server'],env=env,stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE,stderr=log,text=True)
                servers.append((proc,log)); ready=tagged(proc,'READY'); ports.append(ready['port']);identities.append(ready['identity'])
            env=dict(os.environ,PYTHONPATH=pair['client']+':'+config['deps'],NAVI_SCHED_CACHE_KMON_ENABLE='0')
            log=open(pair['name']+'-client.log','w')
            proc=subprocess.Popen([sys.executable,__file__,'client',json.dumps(ports)],env=env,
                                  stdout=subprocess.PIPE,stderr=log,text=True)
            value=tagged(proc,'RESULT');assert proc.wait(timeout=30)==0;log.close()
            assert value['identity']['_navi_sched_cache_core.so']!=identities[0]['_navi_sched_cache_core.so']
            out.append(dict(name=pair['name'],server_identities=identities,client=value))
        finally:
            for proc,log in servers:
                if proc.poll()is None:
                    proc.stdin.write('stop\n');proc.stdin.flush();assert proc.wait(timeout=30)==0
                log.close()
    Path('mixed-sdk-acceptance.json').write_text(json.dumps(dict(status='PASS',pairs=out),indent=2)+'\n')
    emit('ACCEPTANCE',status='PASS',pairs=out)


if __name__=='__main__':
    if sys.argv[1]=='server':server()
    elif sys.argv[1]=='client':client(json.loads(sys.argv[2]))
    else:controller(sys.argv[2])
