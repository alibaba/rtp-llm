"""Second independent isolated quiet/own-libc experiment. Never targets production."""
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig, NaviSchedCacheKey
from navi_sched.cache import _navi_sched_cache_core as core
from navi_sched.cache.config import NaviSchedCacheServerConfig, runtime_config
from real_stream_capacity import with_logging, queue_observation

MIB=2**20
NATIVE='2bbf8f85b433a87d627cabe88c552db52a2f7235ffb1fff40c80807ece4fa65b'
BUDGET=512*MIB

def emit(tag, value):
    print(tag+'='+json.dumps(value),flush=True)

def identity():
    value=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()
    assert value==NATIVE,(value,'wrong native')
    return value

def stats(pid):
    p=Path('/proc')/str(pid);v={}
    for line in(p/'status').read_text().splitlines():
        key,_,value=line.partition(':')
        if key in ('VmRSS','VmSize','Threads'):v[key]=int(value.split()[0])
    s=(p/'stat').read_text();tail=s[s.rindex(')')+2:].split()
    sockets=set();fds=list((p/'fd').iterdir())
    for fd in fds:
        try:target=fd.readlink().as_posix()
        except FileNotFoundError:continue
        if target.startswith('socket:['):sockets.add(target[8:-1])
    states={}
    for table in('tcp','tcp6'):
        for line in(p/'net'/table).read_text().splitlines()[1:]:
            fields=line.split()
            if fields[9]in sockets:states[fields[3]]=states.get(fields[3],0)+1
    return dict(pid=pid,start_ticks=int(tail[19]),observed_epoch=time.time(),rss_kib=v['VmRSS'],vm_size_kib=v['VmSize'],threads=v['Threads'],fds=len(fds),socket_fds=len(sockets),owned_tcp_states=states)

def allocator_api():
    import ctypes
    libc=ctypes.CDLL(None)
    class Info(ctypes.Structure):
        _fields_=[(name,ctypes.c_size_t)for name in ('arena','ordblks','smblks','hblks','hblkhd','usmblks','fsmblks','uordblks','fordblks','keepcost')]
    class DlInfo(ctypes.Structure):
        _fields_=[('dli_fname',ctypes.c_char_p),('dli_fbase',ctypes.c_void_p),('dli_sname',ctypes.c_char_p),('dli_saddr',ctypes.c_void_p)]
    result={'method':'self_process_standard_libc_API','available':False,'allocator_metrics_scope':'glibc mallinfo2 only; not complete process RSS or every library allocation'}
    try:
        libc.gnu_get_libc_version.restype=ctypes.c_char_p;result['glibc_version']=libc.gnu_get_libc_version().decode('ascii')
        libc.dladdr.argtypes=[ctypes.c_void_p,ctypes.POINTER(DlInfo)];libc.dladdr.restype=ctypes.c_int
        info=DlInfo();ok=libc.dladdr(ctypes.cast(libc.malloc,ctypes.c_void_p),ctypes.byref(info));result['global_malloc_symbol_owner_basename']=Path(info.dli_fname.decode()).name if ok and info.dli_fname else None
        libc.mallinfo2.restype=Info;libc.mallinfo2.argtypes=[];libc.malloc_trim.argtypes=[ctypes.c_size_t];libc.malloc_trim.restype=ctypes.c_int
        result['available']=True
    except (AttributeError,OSError)as exc:result['unavailable_error_type']=type(exc).__name__
    def get():
        if not result['available']:return dict(result)
        value=libc.mallinfo2();return dict(result,mallinfo2_bytes={name:int(getattr(value,name))for name,_ in Info._fields_})
    def trim():
        if not result['available']or result.get('global_malloc_symbol_owner_basename')!='libc.so.6':return dict(result,trim_attempted=False)
        return dict(result,trim_attempted=True,malloc_trim_pad=0,malloc_trim_result=libc.malloc_trim(0))
    return get,trim

def server():
    identity();allocator_get,allocator_trim=allocator_api();runtime=core._Runtime();config=NaviSchedCacheServerConfig(execution_reserve_bytes=256*MIB)
    runtime.start('isolated_memory_server',config.server_biz,with_logging(runtime_config(config,server=True,container_bytes=768*MIB),'server'),0)
    emit('READY',dict(pid=os.getpid(),port=runtime.port,native_sha256=identity(),cache_budget_bytes=BUDGET,container_bytes_argument=768*MIB))
    try:
        for command in sys.stdin:
            if command.strip()=='stats':emit('STATS',dict(stats(os.getpid()),queue=queue_observation()['last_logged_inc'],allocator=allocator_get()))
            elif command.strip()=='trim':emit('TRIM',dict(allocator_trim(),process=stats(os.getpid()),allocator_after=allocator_get()))
            elif command.strip()=='stop':break
    finally:runtime.close()

def fresh_capacity(cli):
    nodes=cli._nodes();requests=[cli._request(core._Action.LIST,hashlib.sha256(b'isolated-memory-capacity').hexdigest())for _ in nodes]
    replies=cli._runtime.call(nodes,requests,10000)
    assert len(replies)==3 and all(r is not None and r.status==0 for r in replies)
    # ChannelR updates this same client's node capacity before reply dispatch.
    return {str(n.port):dict(budget_bytes=BUDGET,remaining_bytes=n.available_bytes,used_including_quota_bytes=BUDGET-n.available_bytes)for n in cli._nodes()}

def client(ports,index):
    identity();cli=NaviSchedCacheClient(NaviSchedCacheClientConfig(diagnostic_nodes=[('127.0.0.1',p)for p in ports],replicas=2,block_bytes=8*MIB,timeout_ms=20000))
    emit('READY',dict(pid=os.getpid(),index=index,native_sha256=identity()))
    root=None;expected=hashlib.sha256(bytes([17+index])*32*MIB).hexdigest()
    try:
        for raw in sys.stdin:
            cmd=json.loads(raw);action=cmd['action'];begin=time.monotonic()
            if action=='write':
                root=NaviSchedCacheKey();root.tenant_id='isolated-memory';root.namespace_name=cmd['run'];root.key=f'wave-{cmd["wave"]}-client-{index}'
                offset=0
                for length in(5,7,9,11):
                    part=bytes([17+index])*(length*MIB);offset+=len(part)
                    assert cli.append_file(root,'variable.bin',part)==offset
                    del part
                value=dict(logical_bytes=32*MIB,expected_sha256=expected)
            elif action=='read':
                data=cli.get_file(root,'variable.bin');assert data is not None and len(data)==32*MIB and hashlib.sha256(data).hexdigest()==expected
                value=dict(logical_bytes=len(data),actual_sha256=hashlib.sha256(data).hexdigest());del data;gc.collect()
            elif action=='delete':
                cli.delete_files(root);assert cli.list_files(root)==[];value=dict(deleted_logical_bytes=32*MIB)
            elif action=='capacity':value={}
            elif action=='close':
                cli.close();gc.collect();emit('RESULT',dict(action=action,elapsed_s=time.monotonic()-begin,process=stats(os.getpid())));break
            else:raise ValueError('unknown fixture command')
            value.update(action=action,elapsed_s=time.monotonic()-begin,capacity=fresh_capacity(cli),process=stats(os.getpid()))
            emit('RESULT',value)
    finally:cli.close()

def read(proc,tag):
    for line in proc.stdout:
        if line.startswith(tag+'='):return json.loads(line.split('=',1)[1])
    raise RuntimeError('fixture child exited before '+tag)

def controller():
    identity();folder=Path.cwd();servers=[];clients=[];report=dict(status='RUNNING',native_sha256=identity(),scope='3loopback Navi servers,4independent client processes; not physical cluster or production RSS attribution',limits=dict(waves=1,clients=4,logical_bytes_per_client=32*MIB,replicas=2,total_server_logical_budget_bytes=3*BUDGET,rss_stop_bytes=16*2**30,kernel_cgroup_limit_enforced=False),waves=[])
    def save(): (folder/'memory-retention-result.json').write_text(json.dumps(report,indent=2)+'\n')
    def sample(label):
        result=[]
        for p,log,ready in servers:p.stdin.write('stats\n');p.stdin.flush();result.append(read(p,'STATS'))
        process=[stats(os.getpid())]+[stats(p.pid)for p in clients if p.poll()is None]
        total=sum(x['rss_kib']for x in result+process)*1024
        value=dict(label=label,observed_epoch=time.time(),servers=result,other_processes=process,total_fixture_rss_bytes=total)
        report.setdefault('samples',[]).append(value);save();assert total<16*2**30,'fixture memory bound exceeded'
        return value
    def spawn(role,args,cwd):
        cwd.mkdir(exist_ok=True);log=(cwd/'stderr.log').open('w');p=subprocess.Popen([sys.executable,__file__,role,*args],cwd=cwd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True)
        ready=read(p,'READY');return p,log,ready
    def commands(action,**extra):
        for p in clients:p.stdin.write(json.dumps(dict(action=action,**extra))+'\n');p.stdin.flush()
        return [read(p,'RESULT')for p in clients]
    def diagnostic(ports,label):
        cli=NaviSchedCacheClient(NaviSchedCacheClientConfig(diagnostic_nodes=[('127.0.0.1',p)for p in ports],replicas=1,timeout_ms=10000))
        try:capacity=fresh_capacity(cli);snap=sample(label)
        finally:cli.close()
        return dict(capacity=capacity,snapshot=snap,extra_diagnostic_streams_per_server=1)
    try:
        for i in range(3):servers.append(spawn('server',[],folder/f'server-{i}'))
        ports=[r['port']for _,_,r in servers];report['servers']=[r for _,_,r in servers];save()
        emit('STARTED',dict(controller_pid=os.getpid(),server_pids=[p.pid for p,_,_ in servers],ports=ports))
        diagnostic(ports,'single_diagnostic_warmup');warm_deadline=time.monotonic()+30
        while True:
            warm=sample('warm_no_workload_clients')
            if all(r['owned_tcp_states'].get('01',0)==0 for r in warm['servers']):break
            assert time.monotonic()<warm_deadline,'warmup connections did not close in30s'
            time.sleep(0.1)
        baseline_sockets=[r['socket_fds']for r in warm['servers']]
        for wave in range(1):
            records=[];report['waves'].append(dict(wave=wave,stage_results=records))
            handles=[]
            for i in range(4):
                p,log,ready=spawn('client',[json.dumps(ports),str(i)],folder/f'wave-{wave}-client-{i}');clients.append(p);handles.append((p,log,ready))
            emit('PHASE',dict(wave=wave,phase='clients_started',client_pids=[p.pid for p in clients]))
            for action in('capacity','write','read','delete'):
                values=commands(action,wave=wave,run=folder.name);records.append(dict(action=action,clients=values));sample(f'wave{wave}_{action}_clients_open')
                emit('PHASE',dict(wave=wave,phase=action))
            held=sample(f'wave{wave}_deleted_clients_held_open')
            assert all(r['capacity'][str(port)]['used_including_quota_bytes']>=0 for r in records[-1]['clients']for port in ports)
            closed=time.monotonic();close_results=commands('close')
            for p,log,_ in handles:assert p.wait(timeout=30)==0;log.close()
            clients=[];release=[]
            # Fixed30s close acceptance; a fresh diagnostic admission supplies actual graph counter2.
            while time.monotonic()-closed<30:
                d=diagnostic(ports,f'wave{wave}_release_diagnostic');release.append(d)
                if all(x['queue']=={'queue':0,'processing':2}for x in d['snapshot']['servers']):break
                time.sleep(0.1)
            assert all(x['queue']=={'queue':0,'processing':2}for x in release[-1]['snapshot']['servers']),'graphs did not reap within30s'
            while time.monotonic()-closed<30:
                end=sample(f'wave{wave}_all_clients_closed')
                if all(r['socket_fds']==b and r['owned_tcp_states'].get('01',0)==0 for r,b in zip(end['servers'],baseline_sockets)):break
                time.sleep(0.1)
            report['waves'][-1].update(release_diagnostics=release,client_close_results=close_results,close_elapsed_s=time.monotonic()-closed,closed_snapshot=end)
            save();assert report['waves'][-1]['close_elapsed_s']<30 and all(r['socket_fds']==b for r,b in zip(end['servers'],baseline_sockets)),'socket release exceeded30s'
            emit('PHASE',dict(wave=wave,phase='reaped',elapsed_s=report['waves'][-1]['close_elapsed_s']))
        quiet_start=time.monotonic()
        for target in(10,30):
            remaining=quiet_start+target-time.monotonic()
            if remaining>0:time.sleep(remaining)
            snap=sample('quiet_'+str(target)+'s_no_RPC')
            report.setdefault('quiet_samples',[]).append(dict(target_seconds=target,actual_seconds=time.monotonic()-quiet_start,snapshot=snap));save()
            emit('PHASE',dict(phase='quiet_sample',target_seconds=target))
        trim_values=[]
        for p,log,_ in servers:p.stdin.write('trim\n');p.stdin.flush();trim_values.append(read(p,'TRIM'))
        report['self_server_malloc_trim']=trim_values;sample('after_self_malloc_trim_immediate');time.sleep(1);sample('after_self_malloc_trim_1s')
        report['final_capacity_diagnostic']=diagnostic(ports,'post_trim_fresh_capacity_diagnostic');save()
        report['status']='PASS';report['measurement_limits']=['Server remaining is refreshed by actual LIST replies to the same measurement client; includes reserved quota, no independent quota gauge.','Only own isolated server standard glibc mallinfo2/malloc_trim used after30s; no production process, cross-process injection or attach.','Peak RSS means largest sampled stage value, not continuous highwater; VmHWM not inferred.','Fake container_bytes controls logical cache budget only, not host cgroup enforcement.','One fixed wave plus quiet/own-trim cannot explain all production RSS or establish long-run leak bounds.'];save();emit('ACCEPTANCE',dict(status='PASS',result_file=str(folder/'memory-retention-result.json')))
    except BaseException as exc:
        report.update(status='FAILED',error_type=type(exc).__name__,error_text=str(exc)[:300]);save();raise
    finally:
        for p in clients:
            if p.poll()is None:p.terminate()
        for p,log,_ in servers:
            if p.poll()is None:
                try:p.stdin.write('stop\n');p.stdin.flush();p.wait(timeout=30)
                except Exception:p.terminate()
            log.close()

if __name__=='__main__':
    if sys.argv[1]=='server':server()
    elif sys.argv[1]=='client':client(json.loads(sys.argv[2]),int(sys.argv[3]))
    else:controller()
