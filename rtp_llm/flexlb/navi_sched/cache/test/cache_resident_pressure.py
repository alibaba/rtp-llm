"""Keep32GiB resident, cold-read/hash, then let the original writers reclaim it."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import re
import subprocess
import sys
import tempfile
import traceback
import time

HELPER=Path(__file__).with_name('cache_bounded_pressure.py')
spec=importlib.util.spec_from_file_location('bounded_pressure_helpers',HELPER)
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
MIB=h.MIB;GIB=h.GIB


def atomic(path,value):
    path=Path(path);temp=path.with_name(path.name+'.tmp')
    h.write_json(temp,value);temp.replace(path)


def validate(c):
    if c['schema']!='cache-resident-pressure/v1' or c['profile']not in ('resident_32GiB','resident_64GiB'):raise ValueError('profile')
    large=c['profile']=='resident_64GiB'
    keys=2048 if large else 1024
    if c['program_sha256']!=h.file_hash(__file__) or c['helper_sha256']!=h.file_hash(HELPER):raise ValueError('program_identity')
    if len(c['run_id'])!=32 or any(x not in '0123456789abcdef'for x in c['run_id']):raise ValueError('run_id')
    if (c['writers'],c['readers'],c['keys_per_writer'],c['key_bytes'],c['replicas'],c['expected_nodes'])!=(8,8,keys,4*MIB,2,10):raise ValueError('workload')
    if c['max_worker_rss_bytes']!=512*MIB or c['max_seconds']!=900 or c['minimum_initial_available_bytes']!=(256 if large else 128)*GIB or c['resident_observe_seconds']!=30:raise ValueError('bounds')
    if large and c.get('minimum_per_node_available_bytes')!=66*GIB:raise ValueError('per_node_headroom')
    return c


def bindings_ready(c):
    fields=['native_sha256','client_py_sha256','wheel_sha256']
    if c['profile']=='resident_64GiB':fields.append('checkpoint_py_sha256')
    return (all(len(c['sdk'].get(x,''))==64 and all(ch in '0123456789abcdef'for ch in c['sdk'][x])for x in fields)
            and c['expected_image_digest'].startswith('sha256:') and len(c['expected_image_digest'])==71)


def load_sdk(c, *, checkpoint_import=False):
    sdk,identity=h.load_sdk(c)
    if c['profile']=='resident_64GiB':
        path=Path(sdk.__file__).with_name('checkpoint.py')
        observed=h.file_hash(path)
        if observed!=c['sdk']['checkpoint_py_sha256']:raise RuntimeError('checkpoint_module_identity')
        identity.update(checkpoint_py_sha256=observed,checkpoint_identity_method='installed_file_sha256')
        if checkpoint_import:
            module=importlib.import_module('navi_sched.cache.checkpoint')
            if h.file_hash(module.__file__)!=observed:raise RuntimeError('checkpoint_import_identity')
            identity['checkpoint_identity_method']='direct_imported_module_sha256'
    return sdk,identity


def spi_smoke(c):
    """One cold SPI object in an isolated root; not a tensor/model benchmark."""
    module=importlib.import_module('navi_sched.cache.checkpoint')
    uri='navicache://navi_sched_cache_pressure/resident_spi_'+c['run_id']
    name='canary/lineage/state.bin';data=h.payload(c,'spi',0,0,128*1024+17)
    writer=module.NaviSchedCacheCheckpointBackend(uri,single_writer=True);reader=None
    result=dict(bytes=len(data),checkpoint_py_sha256=h.file_hash(module.__file__),steps=[])
    try:
        meta=writer.put(name,data)
        if meta.size_bytes!=len(data):raise RuntimeError('spi_put_size')
        result['steps'].append('put')
        writer.close();writer=None
        reader=module.NaviSchedCacheCheckpointBackend(uri,single_writer=True)
        result['writer_closed_before_new_reader']=True
        metadata_hash=reader._key(name,metadata=True).hash()
        original=reader._client._call
        observed=dict(metadata_GET_requests=0,metadata_GET_reply_bytes=0,payload_leaf_GET_requests=0)
        def head_call(nodes,requests,deadline):
            for request in requests:
                if request.action==module.core._Action.GET:
                    if request.key_hash!=metadata_hash:
                        observed['payload_leaf_GET_requests']+=1
                        raise RuntimeError('spi_head_payload_GET')
                    observed['metadata_GET_requests']+=1
            replies=original(nodes,requests,deadline)
            for request,reply in zip(requests,replies):
                if request.action==module.core._Action.GET and reply is not None:
                    observed['metadata_GET_reply_bytes']+=len(reply.data)
            return replies
        reader._client._call=head_call
        try:meta=reader.head(name)
        finally:reader._client._call=original
        if meta is None or meta.size_bytes!=len(data):raise RuntimeError('spi_head_size')
        if observed['metadata_GET_requests']<1 or not 0<observed['metadata_GET_reply_bytes']<=64*1024:raise RuntimeError('spi_head_metadata_observation')
        result['cold_head_RPC_observation']=observed;result['steps'].append('cold_head_metadata_only')
        h.verify_bytes(reader.get(name),data);result['steps'].append('cold_get_SHA256')
        if reader.delete([name])!=1 or reader.head(name)is not None:raise RuntimeError('spi_delete_head')
        try:reader.get(name)
        except module.CheckpointNotFoundError:pass
        else:raise RuntimeError('spi_delete_get')
        result['steps'].append('delete_MISS')
    finally:
        if writer is not None:writer.close()
        cleanup=reader or module.NaviSchedCacheCheckpointBackend(uri,single_writer=True)
        try:
            cleanup.on_session_complete('canary/lineage')
            root=cleanup._key(name)
            if cleanup._client.list_files(root):raise RuntimeError('spi_session_files_remaining')
            if cleanup._client.get(root)is not None or cleanup._client.get(cleanup._key(name,metadata=True))is not None:raise RuntimeError('spi_session_flat_remaining')
            result['steps'].append('session_complete_empty')
        finally:cleanup.close()
    result['status']='PASS'
    return result


def owned_key(sdk,c,writer,index):return h.make_key(sdk,c,'resident',writer,index)


def process_memory():
    """VmHWM belongs to the current Linux mm; rusage can retain a pre-exec peak."""
    text=Path('/proc/self/status').read_text()
    values={name:int(value)*1024 for name,value in re.findall(r'^(VmRSS|VmHWM):\s+(\d+) kB$',text,re.M)}
    if set(values)!={'VmRSS','VmHWM'}:raise RuntimeError('process_memory_unavailable')
    return dict(current_RSS_bytes=values['VmRSS'],current_mm_HWM_bytes=values['VmHWM'],
                ru_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                peak_scope='Linux current process mm VmHWM; ru_maxrss retained only for comparison')


def rss_guard(c):
    if process_memory()['current_mm_HWM_bytes']>c['max_worker_rss_bytes']:raise RuntimeError('worker_rss_limit')


def safe_error(error):
    value=str(error)
    return value if value in {'cache_miss','content_hash_mismatch','worker_rss_limit','append_length',
        'resident_root_hints','controller_channel_closed','foreign_cleanup_progress','cleanup_bounds',
        'checkpoint_module_identity','checkpoint_import_identity','process_memory_unavailable',
        'spi_put_size','spi_head_payload_GET','spi_head_size','spi_head_metadata_observation',
        'spi_delete_head','spi_delete_get','spi_session_files_remaining','spi_session_flat_remaining'} else type(error).__name__


def failure(error, **fields):
    frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name)for f in traceback.extract_tb(error.__traceback__)]
    return dict(reason=safe_error(error),traceback=frames,**fields)


def artifact_folder(run_id, candidates=None):
    if candidates is None:
        # Exact installed Ray2.58 formula: RAY_TMPDIR, then Linux TMPDIR,
        # otherwise /tmp; all three denote the system temp root, append /ray.
        system_temp=os.environ.get('RAY_TMPDIR',os.environ.get('TMPDIR','/tmp'))
        candidates=[Path(system_temp)/'ray'/'session_latest'/'logs']
    root=next((Path(p)for p in candidates if Path(p).is_dir()),None)
    if root is not None:
        folder=root/('navi-cache-resident-'+run_id);folder.mkdir(mode=0o700)
        exposure='existing_ray_session_logs_not_yet_platform_verified'
    else:
        folder=Path(tempfile.mkdtemp(prefix='navi-cache-resident-'+run_id+'-'))
        exposure='explicit_private_temp_stdout_report_is_primary'
    atomic(folder/'sentinel.json',dict(run_id=run_id,pid=os.getpid(),scope='test-owned-pressure-artifacts'))
    print('NAVI_CACHE_RESIDENT_ARTIFACT='+json.dumps(dict(directory_name=folder.name,exposure=exposure,sentinel='sentinel.json')),flush=True)
    return folder


def command_wait():
    value=sys.stdin.readline().strip()
    if value not in('delete','abort'):raise RuntimeError('controller_channel_closed')
    return value


def child(args,c):
    sdk,identity=load_sdk(c);began=time.monotonic();folder=args.output.parent
    result=dict(pid=os.getpid(),mode=args.worker,worker=args.index,sdk=identity,
                errors=[],samples_ms=dict(append=[],read=[],delete=[]),written_bytes=0,read_bytes=0,completed=0)
    attempted=0;deleted=0
    with h.new_client(sdk)as client:
        probe=h.make_key(sdk,c,'probe',args.index,0)
        result['nodes']=h.node_snapshot(client,probe,10)
        if args.worker=='reader':
            try:
                for index in range(c['keys_per_writer']):
                    key=owned_key(sdk,c,args.index,index)
                    expected=h.payload(c,'resident',args.index,index,c['key_bytes'])
                    tick=time.perf_counter();actual=client.get_file(key,'state.bin')
                    result['samples_ms']['read'].append((time.perf_counter()-tick)*1000)
                    h.verify_bytes(actual,expected);result['read_bytes']+=len(actual);result['completed']+=1
                    rss_guard(c)
            except Exception as error:result['errors'].append(failure(error))
        else:
            progress=folder/f'writer_{args.index}.progress.json'
            try:
                if args.worker=='writer':
                    write_started=time.monotonic()
                    for index in range(c['keys_per_writer']):
                        attempted=index+1
                        atomic(progress,dict(run_id=c['run_id'],attempted=attempted,writer=args.index))
                        data=h.payload(c,'resident',args.index,index,c['key_bytes']);key=owned_key(sdk,c,args.index,index)
                        for part,expected in((data[:2*MIB],2*MIB),(data[2*MIB:],4*MIB)):
                            tick=time.perf_counter();size=client.append_file(key,'state.bin',part)
                            result['samples_ms']['append'].append((time.perf_counter()-tick)*1000)
                            if size!=expected:raise RuntimeError('append_length')
                        result['written_bytes']+=len(data);result['completed']+=1;rss_guard(c)
                    result['write_wall_seconds']=time.monotonic()-write_started
                    result['resident_root_placement_hints']=len(client._placement_nodes)
                    if result['resident_root_placement_hints']!=c['keys_per_writer']:raise RuntimeError('resident_root_hints')
                    atomic(folder/f'writer_{args.index}.ready.json',dict(pid=os.getpid(),written_keys=result['completed'],written_bytes=result['written_bytes'],root_placement_hints=len(client._placement_nodes)))
                    if command_wait()=='abort':result['errors'].append(dict(reason='controller_abort'))
                elif args.worker=='cleanup_known':
                    attempted=c['keys_per_writer']
                    result['namespace_run_id']=c['run_id']
                    result['previous_live_roots']=0;result['previous_visible_bytes']=0
                else:
                    if not progress.exists():attempted=0
                    else:
                        old=json.loads(progress.read_text())
                        if old['run_id']!=c['run_id'] or old['writer']!=args.index:raise RuntimeError('foreign_cleanup_progress')
                        attempted=old['attempted']
                        if not 0<=attempted<=c['keys_per_writer']:raise RuntimeError('cleanup_bounds')
            except Exception as error:result['errors'].append(failure(error))
            finally:
                tick=time.monotonic()
                for index in range(attempted):
                    try:
                        key=owned_key(sdk,c,args.index,index)
                        if args.worker=='cleanup_known':
                            try:
                                infos=client.list_files(key)
                                result['previous_live_roots']+=int(bool(infos))
                                result['previous_visible_bytes']+=sum(info.size_bytes for info in infos)
                            except Exception as error:
                                result['errors'].append(dict(index=index,stage='previous_catalog_statistics',reason=safe_error(error)))
                        h.cleanup_root(client,key,result['samples_ms']['delete']);deleted+=1
                    except Exception as error:result['errors'].append(dict(index=index,cleanup_error=safe_error(error)))
                result['delete_wall_seconds']=time.monotonic()-tick
                result['roots_verified_empty_and_miss']=deleted
                result['remaining_root_placement_hints']=len(client._placement_nodes)
                if result['remaining_root_placement_hints']:result['errors'].append(dict(reason='placement_hints_remaining'))
                if deleted==attempted:progress.unlink(missing_ok=True)
        result['after_nodes']=h.node_snapshot(client,probe,10,require_headroom=False)
    result['process_memory']=process_memory()
    result['peak_rss_kib']=result['process_memory']['current_mm_HWM_bytes']/1024
    if result['peak_rss_kib']*1024>c['max_worker_rss_bytes']:result['errors'].append(dict(reason='worker_rss_limit'))
    result['wall_seconds']=time.monotonic()-began
    atomic(args.output,result)
    return int(bool(result['errors']))


def spawn(args,folder,mode,index):
    output=folder/f'{mode}_{index}.json'
    fd=os.open(folder/f'{mode}_{index}.private.log',os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
    log=os.fdopen(fd,'w')
    process=subprocess.Popen([sys.executable,__file__,'--contract',str(Path(args.contract).resolve()),'--worker',mode,'--index',str(index),'--output',str(output)],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,text=True)
    return dict(process=process,log=log,output=output,index=index,mode=mode,logpath=folder/f'{mode}_{index}.private.log')


def notify(children,command):
    for item in children:
        try:item['process'].stdin.write(command+'\n');item['process'].stdin.flush()
        except (BrokenPipeError,OSError):pass


def wait_all(children,deadline):
    codes={};pending=[]
    for item in children:
        try:codes[item['index']]=item['process'].wait(timeout=max(.01,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:pending=[x for x in children if x['index']not in codes];break
    if pending:
        for item in pending:item['process'].terminate()  # Only this test's own children.
        grace=time.monotonic()+2;alive=[]
        for item in pending:
            try:codes[item['index']]=item['process'].wait(timeout=max(.01,grace-time.monotonic()))
            except subprocess.TimeoutExpired:alive.append(item)
        for item in alive:item['process'].kill()
        grace=time.monotonic()+2
        for item in alive:codes[item['index']]=item['process'].wait(timeout=max(.01,grace-time.monotonic()))
    values=[]
    for item in children:
        close_error=None
        item['log'].close()
        try:item['process'].stdin.close()
        except (BrokenPipeError,OSError)as error:close_error=type(error).__name__
        if item['output'].exists():value=json.loads(item['output'].read_text())
        else:value=dict(pid=item['process'].pid,worker=item['index'],mode=item.get('mode','unknown'),errors=[dict(reason='child_result_missing')],samples_ms=dict(append=[],read=[],delete=[]),written_bytes=0,read_bytes=0,completed=0)
        value['child_exit_code']=codes[item['index']]
        if close_error:value['stdin_close_error']=close_error
        values.append(value)
    return values,bool(pending or any(codes.values())or any(v['errors']for v in values)or len(values)!=len(children)),[x['process'].pid for x in pending]


def group(mode,values,failed,watchdog):
    value=dict(mode=mode,workers=values,failed=failed,watchdog_test_child_pids=watchdog)
    value['sample_counts']={op:sum(len(w['samples_ms'][op])for w in values)for op in('append','read','delete')}
    value['latency_ms']={op:{name:h.percentile([x for w in values for x in w['samples_ms'][op]],q)for name,q in(('p50',.5),('p95',.95),('p99',.99))}for op in('append','read','delete')}
    return value


def phase(report,name,nodes=None):
    event=dict(phase=name,epoch_ms=int(time.time()*1000))
    if nodes is not None:event.update(node_count=len(nodes),available_bytes=sum(n['available_bytes']for n in nodes))
    report.setdefault('phases',[]).append(event)
    print('NAVI_CACHE_RESIDENT_PHASE='+json.dumps(event),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--contract',default=str(Path(__file__).with_suffix('.contract.json')))
    parser.add_argument('--plan-only',action='store_true');parser.add_argument('--worker',choices=('writer','reader','cleanup','cleanup_known'))
    parser.add_argument('--index',type=int,default=0);parser.add_argument('--output',type=Path);args=parser.parse_args()
    c=validate(json.loads(Path(args.contract).read_text()))
    if args.plan_only:
        print(json.dumps(dict(status='PLAN_ONLY_NO_CACHE_OPERATIONS',bindings_ready=bindings_ready(c),keys=c['writers']*c['keys_per_writer'],logical_resident_bytes=c['writers']*c['keys_per_writer']*c['key_bytes'],replicated_payload_resident_bytes=2*c['writers']*c['keys_per_writer']*c['key_bytes'],max_parallel_processes=16,max_individual_RSS_bytes=512*MIB)))
        return 0
    if not bindings_ready(c):raise ValueError('unbound_sdk_or_image_contract')
    if args.worker:
        if args.worker=='cleanup_known':
            old=c['cleanup_previous_run_id']
            if len(old)!=32 or any(ch not in '0123456789abcdef'for ch in old) or old==c['run_id']:raise ValueError('foreign_cleanup_run_id')
            c=dict(c,run_id=old)
        try:return child(args,c)
        except Exception as error:
            atomic(args.output,dict(pid=os.getpid(),mode=args.worker,worker=args.index,errors=[dict(reason=safe_error(error))],samples_ms=dict(append=[],read=[],delete=[]),written_bytes=0,read_bytes=0,completed=0));return 1
    try:folder=artifact_folder(c['run_id'])
    except Exception as error:
        h.emit_report(dict(status='FAILED',run_id=c['run_id'],groups=[],entry_failure=failure(error),cache_operations_started=False));return 1
    started=time.monotonic();work_deadline=started+760;cleanup_deadline=started+865
    report=dict(status='RUNNING',run_id=c['run_id'],groups=[],capacity={},cgroup_highwater_before=h.cgroup_highwater())
    writers=[];readers=[];joined_writers=False
    total_keys=c['writers']*c['keys_per_writer']
    try:
        sdk,identity=load_sdk(c,checkpoint_import=c['profile']=='resident_64GiB')
        report['controller_sdk']=identity
        if c['profile']=='resident_64GiB':report['spi_smoke']=spi_smoke(c)
        report['parent_memory_before_children']=process_memory()
        print('NAVI_CACHE_RESIDENT_PARENT_MEMORY='+json.dumps(report['parent_memory_before_children']),flush=True)
    except Exception as error:
        report.update(status='FAILED',entry_failure=failure(error));atomic(folder/'summary.json',report);h.emit_report(report);return 1
    with h.new_client(sdk)as observer:
        probe=h.make_key(sdk,c,'observer',0,0)
        try:
            if c.get('cleanup_previous_run_id'):
                cleaners=[spawn(args,folder,'cleanup_known',i)for i in range(8)]
                values,failed,killed=wait_all(cleaners,min(work_deadline,started+180))
                report['groups'].append(group('previous_namespace_cleanup',values,failed,killed))
                report['previous_namespace_cleanup']=dict(roots_checked=sum(w.get('roots_verified_empty_and_miss',0)for w in values),live_roots_before=sum(w.get('previous_live_roots',0)for w in values),visible_bytes_before=sum(w.get('previous_visible_bytes',0)for w in values))
                if failed or report['previous_namespace_cleanup']['roots_checked']!=total_keys:raise RuntimeError('previous_namespace_cleanup_failed')
                phase(report,'PREVIOUS_NAMESPACE_ALL_ROOTS_EMPTY_AND_MISS')
            before=h.node_snapshot(observer,probe,10)
            if sum(n['available_bytes']for n in before)<c['minimum_initial_available_bytes'] or any(n['available_bytes']<c.get('minimum_per_node_available_bytes',0)for n in before):raise RuntimeError('resident_headroom')
            report['capacity']['before']=before
            writers=[spawn(args,folder,'writer',i)for i in range(8)]
            while not all((folder/f'writer_{i}.ready.json').exists()for i in range(8)):
                if time.monotonic()>=work_deadline or any(w['process'].poll()is not None for w in writers):raise RuntimeError('writer_not_ready')
                time.sleep(.1)  # Test IPC only; writers remain alive with their SDKs.
            report['writers_resident']=[json.loads((folder/f'writer_{i}.ready.json').read_text())for i in range(8)]
            report['write_phase_wall_seconds']=time.monotonic()-started
            report['capacity']['resident']=h.node_snapshot(observer,probe,10,require_headroom=False)
            phase(report,'RESIDENT_OBSERVATION_START',report['capacity']['resident'])
            observe_start=time.monotonic()
            while time.monotonic()-observe_start<c['resident_observe_seconds']:
                if any(w['process'].poll()is not None for w in writers):raise RuntimeError('writer_exited_during_observation')
                time.sleep(.1)
            report['resident_observation_wall_seconds']=time.monotonic()-observe_start
            phase(report,'RESIDENT_OBSERVATION_END')
            report['writer_PIDs_during_read']=[w['process'].pid for w in writers]
            if any(w['process'].poll()is not None for w in writers):raise RuntimeError('writer_exited_before_read')
            read_start=time.monotonic();readers=[spawn(args,folder,'reader',i)for i in range(8)]
            values,failed,killed=wait_all(readers,work_deadline);readers=[]
            report['groups'].append(group('resident_readers',values,failed,killed));report['read_phase_wall_seconds']=time.monotonic()-read_start
            if failed or any(w['errors']for w in values)or sum(w['completed']for w in values)!=total_keys:raise RuntimeError('cold_read_failed')
            if any(w['process'].poll()is not None for w in writers):raise RuntimeError('writer_exited_during_read')
            report['writers_alive_after_read']=True
            report['capacity']['after_read']=h.node_snapshot(observer,probe,10,require_headroom=False)
            phase(report,'COLD_READS_ALL_HASH_VERIFIED',report['capacity']['after_read'])
            notify(writers,'delete');delete_start=time.monotonic()
            values,failed,killed=wait_all(writers,cleanup_deadline);joined_writers=True
            report['groups'].append(group('resident_writers',values,failed,killed));report['delete_phase_wall_seconds']=time.monotonic()-delete_start
            if failed or any(w['errors']for w in values)or sum(w.get('roots_verified_empty_and_miss',0)for w in values)!=total_keys:raise RuntimeError('writer_delete_failed')
            if any(w['remaining_root_placement_hints']for w in values):raise RuntimeError('writer_placement_hints_remaining')
            phase(report,'ORIGINAL_WRITERS_ALL_ROOTS_DELETED')
            report['status']='PASS'
        except Exception as error:report.update(status='FAILED',controller_failure=failure(error))
        finally:
            if readers:
                values,failed,killed=wait_all(readers,min(time.monotonic(),work_deadline));report['groups'].append(group('aborted_readers',values,failed,killed))
            if writers and not joined_writers:
                notify(writers,'abort');values,failed,killed=wait_all(writers,cleanup_deadline);report['groups'].append(group('aborted_writers',values,failed,killed))
            if report['status']!='PASS' and writers:
                cleaners=[spawn(args,folder,'cleanup',i)for i in range(8)]
                values,failed,killed=wait_all(cleaners,started+890);report['groups'].append(group('fallback_cleanup',values,failed,killed))
                report['cleanup_failed']=failed or any(w['errors']for w in values)
            try:
                report['capacity']['after']=h.node_snapshot(observer,probe,10,require_headroom=False)
                phase(report,'FINAL_CAPACITY_AFTER_CLEANUP',report['capacity']['after'])
            except Exception as error:report.update(status='FAILED',after_capacity_error=type(error).__name__)
    report['parent_memory_after']=process_memory()
    report['cgroup_highwater_after']=h.cgroup_highwater();report['wall_seconds']=time.monotonic()-started
    report['scope']=f"{total_keys*c['key_bytes']//GIB}GiB retained payload/{2*total_keys*c['key_bytes']//GIB}GiB replicas on realVIP; bounded CPU test, not full-memory/1500fleet. Shared capacity includes concurrent business; metadata/allocator are not payload. No cache/main changes."
    atomic(folder/'summary.json',report);h.emit_report(report)
    return int(report['status']!='PASS')


if __name__=='__main__':
    try:exit_code=main()
    except Exception as error:
        h.emit_report(dict(status='FAILED',run_id='unbound_entry_failure',groups=[],entry_failure=failure(error),
                           cache_operations_started='unknown_unexpected_entry_failure'))
        exit_code=1
    raise SystemExit(exit_code)
