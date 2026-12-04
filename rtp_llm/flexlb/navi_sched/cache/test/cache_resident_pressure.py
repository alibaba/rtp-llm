"""Keep32GiB resident, cold-read/hash, then let the original writers reclaim it."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HELPER=Path(__file__).with_name('cache_bounded_pressure.py')
spec=importlib.util.spec_from_file_location('bounded_pressure_helpers',HELPER)
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
MIB=h.MIB;GIB=h.GIB


def atomic(path,value):
    path=Path(path);temp=path.with_name(path.name+'.tmp')
    h.write_json(temp,value);temp.replace(path)


def validate(c):
    if c['schema']!='cache-resident-pressure/v1' or c['profile']!='resident_32GiB':raise ValueError('profile')
    if c['program_sha256']!=h.file_hash(__file__) or c['helper_sha256']!=h.file_hash(HELPER):raise ValueError('program_identity')
    if len(c['run_id'])!=32 or any(x not in '0123456789abcdef'for x in c['run_id']):raise ValueError('run_id')
    if (c['writers'],c['readers'],c['keys_per_writer'],c['key_bytes'],c['replicas'],c['expected_nodes'])!=(8,8,1024,4*MIB,2,10):raise ValueError('workload')
    if c['max_worker_rss_bytes']!=512*MIB or c['max_seconds']!=900 or c['minimum_initial_available_bytes']!=128*GIB or c['resident_observe_seconds']!=30:raise ValueError('bounds')
    return c


def bindings_ready(c):
    return (all(len(c['sdk'][x])==64 and all(ch in '0123456789abcdef'for ch in c['sdk'][x])for x in('native_sha256','client_py_sha256','wheel_sha256'))
            and c['expected_image_digest'].startswith('sha256:') and len(c['expected_image_digest'])==71)


def owned_key(sdk,c,writer,index):return h.make_key(sdk,c,'resident',writer,index)


def rss_guard(c):
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>c['max_worker_rss_bytes']:raise RuntimeError('worker_rss_limit')


def safe_error(error):
    value=str(error)
    return value if value in {'cache_miss','content_hash_mismatch','worker_rss_limit','append_length',
        'resident_root_hints','controller_channel_closed','foreign_cleanup_progress','cleanup_bounds'} else type(error).__name__


def command_wait():
    value=sys.stdin.readline().strip()
    if value not in('delete','abort'):raise RuntimeError('controller_channel_closed')
    return value


def child(args,c):
    sdk,identity=h.load_sdk(c);began=time.monotonic();folder=args.output.parent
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
            except Exception as error:result['errors'].append(dict(reason=safe_error(error)))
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
                else:
                    if not progress.exists():attempted=0
                    else:
                        old=json.loads(progress.read_text())
                        if old['run_id']!=c['run_id'] or old['writer']!=args.index:raise RuntimeError('foreign_cleanup_progress')
                        attempted=old['attempted']
                        if not 0<=attempted<=c['keys_per_writer']:raise RuntimeError('cleanup_bounds')
            except Exception as error:result['errors'].append(dict(reason=safe_error(error)))
            finally:
                tick=time.monotonic()
                for index in range(attempted):
                    try:
                        h.cleanup_root(client,owned_key(sdk,c,args.index,index),result['samples_ms']['delete']);deleted+=1
                    except Exception as error:result['errors'].append(dict(index=index,cleanup_error=safe_error(error)))
                result['delete_wall_seconds']=time.monotonic()-tick
                result['roots_verified_empty_and_miss']=deleted
                result['remaining_root_placement_hints']=len(client._placement_nodes)
                if result['remaining_root_placement_hints']:result['errors'].append(dict(reason='placement_hints_remaining'))
                if deleted==attempted:progress.unlink(missing_ok=True)
        result['after_nodes']=h.node_snapshot(client,probe,10,require_headroom=False)
    result['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if result['peak_rss_kib']*1024>c['max_worker_rss_bytes']:result['errors'].append(dict(reason='worker_rss_limit'))
    result['wall_seconds']=time.monotonic()-began
    atomic(args.output,result)
    return int(bool(result['errors']))


def spawn(args,folder,mode,index):
    output=folder/f'{mode}_{index}.json'
    fd=os.open(folder/f'{mode}_{index}.private.log',os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
    log=os.fdopen(fd,'w')
    process=subprocess.Popen([sys.executable,__file__,'--contract',str(Path(args.contract).resolve()),'--worker',mode,'--index',str(index),'--output',str(output)],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,text=True)
    return dict(process=process,log=log,output=output,index=index)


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
        item['log'].close();item['process'].stdin.close()
        if item['output'].exists():values.append(json.loads(item['output'].read_text()))
    return values,bool(pending or any(codes.values())or len(values)!=len(children)),[x['process'].pid for x in pending]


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
    parser.add_argument('--plan-only',action='store_true');parser.add_argument('--worker',choices=('writer','reader','cleanup'))
    parser.add_argument('--index',type=int,default=0);parser.add_argument('--output',type=Path);args=parser.parse_args()
    c=validate(json.loads(Path(args.contract).read_text()))
    if args.plan_only:
        print(json.dumps(dict(status='PLAN_ONLY_NO_CACHE_OPERATIONS',bindings_ready=bindings_ready(c),keys=8192,logical_resident_bytes=32*GIB,replicated_payload_resident_bytes=64*GIB,max_parallel_processes=16,max_individual_RSS_bytes=512*MIB)))
        return 0
    if not bindings_ready(c):raise ValueError('unbound_sdk_or_image_contract')
    if args.worker:
        try:return child(args,c)
        except Exception as error:
            atomic(args.output,dict(pid=os.getpid(),mode=args.worker,worker=args.index,errors=[dict(reason=safe_error(error))],samples_ms=dict(append=[],read=[],delete=[]),written_bytes=0,read_bytes=0,completed=0));return 1
    folder=Path('/tmp')/('navi-cache-resident-'+c['run_id']);folder.mkdir(mode=0o700)
    started=time.monotonic();work_deadline=started+760;cleanup_deadline=started+865
    report=dict(status='RUNNING',run_id=c['run_id'],groups=[],capacity={},cgroup_highwater_before=h.cgroup_highwater())
    writers=[];readers=[];joined_writers=False
    sdk,_=h.load_sdk(c)
    with h.new_client(sdk)as observer:
        probe=h.make_key(sdk,c,'observer',0,0)
        try:
            before=h.node_snapshot(observer,probe,10)
            if sum(n['available_bytes']for n in before)<c['minimum_initial_available_bytes']:raise RuntimeError('resident_headroom')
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
            if failed or any(w['errors']for w in values)or sum(w['completed']for w in values)!=8192:raise RuntimeError('cold_read_failed')
            if any(w['process'].poll()is not None for w in writers):raise RuntimeError('writer_exited_during_read')
            report['writers_alive_after_read']=True
            report['capacity']['after_read']=h.node_snapshot(observer,probe,10,require_headroom=False)
            phase(report,'COLD_READS_ALL_HASH_VERIFIED',report['capacity']['after_read'])
            notify(writers,'delete');delete_start=time.monotonic()
            values,failed,killed=wait_all(writers,cleanup_deadline);joined_writers=True
            report['groups'].append(group('resident_writers',values,failed,killed));report['delete_phase_wall_seconds']=time.monotonic()-delete_start
            if failed or any(w['errors']for w in values)or sum(w.get('roots_verified_empty_and_miss',0)for w in values)!=8192:raise RuntimeError('writer_delete_failed')
            if any(w['remaining_root_placement_hints']for w in values):raise RuntimeError('writer_placement_hints_remaining')
            phase(report,'ORIGINAL_WRITERS_ALL_ROOTS_DELETED')
            report['status']='PASS'
        except Exception as error:report.update(status='FAILED',error_type=type(error).__name__)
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
    report['cgroup_highwater_after']=h.cgroup_highwater();report['wall_seconds']=time.monotonic()-started
    report['scope']='32GiB retained payload/64GiB replicas on realVIP; bounded CPU test, not full-memory/1500fleet. Shared capacity includes concurrent business; metadata/allocator are not payload. No cache/main changes.'
    atomic(folder/'summary.json',report);h.emit_report(report)
    return int(report['status']!='PASS')


if __name__=='__main__':raise SystemExit(main())
