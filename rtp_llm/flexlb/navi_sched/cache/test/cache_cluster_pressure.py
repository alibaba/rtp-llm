"""Finite native VIP/GIG load; never changes storage node processes."""
import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import statistics
import time
import uuid


def worker(arguments):
    from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig, NaviSchedCacheKey
    run, index, count, size, replicas, expected_nodes, budget_gib = arguments
    config=NaviSchedCacheClientConfig.from_env()
    config.replicas=replicas
    config.timeout_ms=30000
    config.max_nodes_per_key=3
    assert not config.diagnostic_nodes
    base=hashlib.shake_256(f'{run}/{index}'.encode()).digest(size)
    timings={k:[] for k in ('append','read','delete','query')}
    errors=[]
    written=read=0
    with NaviSchedCacheClient(config) as writer, NaviSchedCacheClient(config) as reader:
        for instance in (writer,reader):
            deadline=time.monotonic()+30
            while True:
                nodes=instance._nodes()
                if len(nodes)==expected_nodes and all(
                        (budget_gib-1)*1024**3<=n.available_bytes<=budget_gib*1024**3 for n in nodes):
                    break
                assert time.monotonic()<deadline, f'GIG capacity readiness failed: {len(nodes)}'
                time.sleep(.05)
        for i in range(count):
            key=NaviSchedCacheKey()
            key.tenant_id='cache-cluster-pressure'
            key.namespace_name=run
            key.key=f'{index}/{i}'
            stamp=i.to_bytes(8,'little')
            payload=stamp+base[8:]
            start=time.perf_counter()
            try:
                half=len(payload)//2
                tick=time.perf_counter()
                assert writer.append(key,payload[:half])==half
                assert writer.append(key,payload[half:])==len(payload)
                timings['append'].append(time.perf_counter()-tick)
                written+=len(payload)
                tick=time.perf_counter()
                actual=reader.get(key)
                assert actual==payload, 'Acknowledged isolated key did not restore exact bytes'
                timings['read'].append(time.perf_counter()-tick)
                read+=len(actual)
                tick=time.perf_counter()
                reader.delete(key)
                assert writer.get(key) is None, 'Deleted generation still readable'
                timings['delete'].append(time.perf_counter()-tick)
                timings['query'].append(time.perf_counter()-start)
            except Exception as error:
                errors.append(dict(index=i,type=type(error).__name__))
                break
    import resource
    return dict(worker=index,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,timings=timings,errors=errors,written=written,read=read,completed=len(timings['query']))


def percentile(values, q):
    values=sorted(values)
    return values[min(len(values)-1,int((len(values)-1)*q))]*1000 if values else None


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--concurrency',type=int,required=True)
    p.add_argument('--queries',type=int,required=True)
    p.add_argument('--bytes',type=int,default=256*1024)
    p.add_argument('--replicas',type=int,default=2)
    p.add_argument('--nodes',type=int,default=10)
    p.add_argument('--budget-gib',type=int,default=115)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    assert args.queries>=args.concurrency>0 and args.nodes==10
    assert args.bytes>=16
    assert args.budget_gib>1
    run='pressure-'+uuid.uuid4().hex
    started=time.perf_counter()
    tasks=[(run,i,args.queries//args.concurrency+(i<args.queries%args.concurrency),args.bytes,args.replicas,args.nodes,args.budget_gib) for i in range(args.concurrency)]
    with multiprocessing.get_context('spawn').Pool(args.concurrency) as pool:
        results=pool.map(worker,tasks)
    elapsed=time.perf_counter()-started
    count=sum(r['completed'] for r in results)
    report=dict(run=run,discovery='VIPServer / GIG',concurrency=args.concurrency,requested=args.queries,
        completed=count,payload_bytes=args.bytes,replicas=args.replicas,budget_gib_per_node=args.budget_gib,wall_seconds=elapsed,
        queries_per_second=count/elapsed,
        write_payload_MiB_s=sum(r['written'] for r in results)/1024**2/elapsed,
        read_payload_MiB_s=sum(r['read'] for r in results)/1024**2/elapsed,
        errors=[dict(worker=r['worker'],**e) for r in results for e in r['errors']],
        latency_ms={k:{name:percentile([x for r in results for x in r['timings'][k]],q) for name,q in [('p50',.5),('p95',.95),('p99',.99)]} for k in ('append','read','delete','query')},
        worker_peak_rss_kib=max(r['peak_rss_kib'] for r in results),load_topology='CPU client processes colocated on one of ten storage containers; all ten nodes discovered through GIG',includes_discovery_and_startup=True,checks=['two acknowledged incremental appends','independent reader exact bytes','delete then miss'])
    args.output.write_text(json.dumps(report,indent=2))
    print('PRESSURE_RESULT='+json.dumps(report),flush=True)
    assert count==args.queries and not report['errors']


if __name__=='__main__':
    main()
