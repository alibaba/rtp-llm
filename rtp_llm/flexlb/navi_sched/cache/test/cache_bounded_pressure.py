"""Bounded SDK pressure against a real VIP; every key belongs to this run."""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

MIB = 1024 * 1024
GIB = 1024 * MIB
TENANT = "navi_sched_cache_pressure"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_contract(contract):
    if contract.get("program_sha256") != file_hash(__file__):
        raise ValueError("program_sha256_mismatch")
    if contract.get("schema") != "cache-bounded-pressure/v1":
        raise ValueError("contract_schema")
    run = contract.get("run_id", "")
    if len(run) != 32 or any(c not in "0123456789abcdef" for c in run):
        raise ValueError("isolated_run_id")
    if contract["replicas"] != 2 or contract["expected_nodes"] != 10:
        raise ValueError("cluster_shape")
    profile = contract.get("profile", "bounded_stage1")
    rss_limit = 512 * MIB if profile == "hot_50000" else 2 * GIB
    if not 0 < contract["max_worker_rss_bytes"] <= rss_limit:
        raise ValueError("worker_memory_limit")
    if not 180 <= contract["max_seconds"] <= 900:
        raise ValueError("deadline_limit")
    stages = contract["hot_stages"]
    expected = [
        (1, 256, 256 * 1024), (4, 1024, 256 * 1024),
        (8, 2048, 256 * 1024), (1, 16, 8 * MIB),
        (4, 64, 8 * MIB), (8, 128, 8 * MIB),
    ]
    if profile == "hot_50000":
        expected = [(1,500,256*1024),(4,1500,256*1024),(8,8000,256*1024),
                    (16,20000,256*1024),(32,20000,256*1024)]
    elif profile != "bounded_stage1":
        raise ValueError("unknown_profile")
    if [(s["concurrency"],s["keys"],s["bytes"])for s in stages] != expected:
        raise ValueError("bounded_hot_stages")
    if contract["cold_keys"] != 8 or contract["cold_bytes"] != 42 * MIB:
        raise ValueError("bounded_cold_stage")
    if contract["continue_bytes"] != MIB:
        raise ValueError("bounded_continuation")
    return contract


def planned_bytes(contract):
    hot = sum(s["keys"] * s["bytes"] for s in contract["hot_stages"])
    cold = contract["cold_keys"] * contract["cold_bytes"]
    continued = contract["cold_keys"] * contract["continue_bytes"]
    return dict(logical_write_bytes=hot + cold + continued,
                payload_write_bytes_with_replicas=2 * (hot + cold + continued),
                logical_read_bytes=hot + cold + cold + continued,
                maximum_live_payload_with_replicas=2 * (cold + continued),
                maximum_client_processes=max(contract["cold_keys"],max(s["concurrency"]for s in contract["hot_stages"])))


def load_sdk(contract):
    client_module = importlib.import_module("navi_sched.cache.client")
    native = importlib.import_module("navi_sched.cache._navi_sched_cache_core")
    observed = dict(client_py_sha256=file_hash(client_module.__file__),
                    native_sha256=file_hash(native.__file__))
    for field, value in observed.items():
        if value != contract["sdk"][field]:
            raise RuntimeError("installed_sdk_mismatch_" + field)
    return importlib.import_module("navi_sched.cache"), observed


def make_key(sdk, contract, stage, worker, index):
    key = sdk.NaviSchedCacheKey()
    key.tenant_id = TENANT
    key.namespace_name = "bounded_" + contract["run_id"]
    key.key = f"{stage}:{worker}:{index}"
    return key


def payload(contract, stage, worker, index, size):
    seed = f"{contract['run_id']}:{stage}:{worker}:{index}".encode()
    return hashlib.shake_256(seed).digest(size)


def new_client(sdk):
    config = sdk.NaviSchedCacheClientConfig.from_env()
    if config.diagnostic_nodes or not config.vip_domain:
        raise RuntimeError("real_vip_required")
    config.replicas = 2
    config.max_nodes_per_key = 3
    config.block_bytes = MIB
    return sdk.NaviSchedCacheClient(config)


def node_snapshot(client, probe, expected, require_headroom=True, strict=True):
    client.list_files(probe)  # Every node replies and refreshes this client's capacity.
    nodes = client._nodes()
    if strict and len(nodes) != expected:
        raise RuntimeError("unexpected_vip_node_count")
    remaining = [int(n.available_bytes) for n in nodes]
    if any(x < 0 or x > 115 * GIB for x in remaining):
        raise RuntimeError("invalid_node_capacity")
    if require_headroom and (sum(remaining) < 32 * GIB or sum(x >= 4 * GIB for x in remaining) < 3):
        raise RuntimeError("insufficient_pressure_headroom")
    return [dict(host=n.host, port=n.port, biz=n.biz, available_bytes=int(n.available_bytes)) for n in nodes]


def verify_bytes(actual, expected):
    if actual is None:
        raise RuntimeError("cache_miss")
    if len(actual) != len(expected) or hashlib.sha256(actual).digest() != hashlib.sha256(expected).digest():
        raise RuntimeError("content_hash_mismatch")


def cleanup_root(client, key, samples=None):
    started=time.perf_counter()
    client.delete_files(key)  # The return value is not a success Boolean.
    if samples is not None:samples.append((time.perf_counter()-started)*1000)
    if client.list_files(key):
        raise RuntimeError("live_files_after_delete")
    if client.get_file(key, "state.bin") is not None:
        raise RuntimeError("read_hit_after_delete")


def worker(args, contract):
    started = time.monotonic()
    sdk, identity = load_sdk(contract)
    result = dict(pid=os.getpid(),mode=args.worker,worker=args.index,
                  sdk=identity,samples_ms={"append":[],"read":[],"delete":[]},
                  errors=[],written_bytes=0,read_bytes=0,completed=0)
    with new_client(sdk) as client:
        probe = make_key(sdk,contract,"probe",args.index,0)
        result["nodes"] = node_snapshot(client,probe,contract["expected_nodes"],require_headroom=args.worker!="cleanup",strict=args.worker!="cleanup")
        if args.worker == "hot":
            reader=client
            for index in range(args.count):
                key=make_key(sdk,contract,"hot_"+str(args.stage),args.index,index)
                cleanup_verified=False
                progress=args.output.with_suffix(".progress.json")
                write_json(progress,dict(run_id=contract["run_id"],stage=args.stage,worker=args.index,index=index))
                try:
                    if time.monotonic()-started > contract["max_seconds"]:
                        raise RuntimeError("cooperative_deadline")
                    data=payload(contract,"hot_"+str(args.stage),args.index,index,args.bytes)
                    half=len(data)//2
                    tick=time.perf_counter();length=client.append_file(key,"state.bin",data[:half])
                    result["samples_ms"]["append"].append((time.perf_counter()-tick)*1000)
                    if length!=half:
                        raise RuntimeError("first_append_length")
                    tick=time.perf_counter();length=client.append_file(key,"state.bin",data[half:])
                    result["samples_ms"]["append"].append((time.perf_counter()-tick)*1000)
                    if length!=len(data):
                        raise RuntimeError("second_append_length")
                    result["written_bytes"]+=len(data)
                    tick=time.perf_counter();actual=reader.get_file(key,"state.bin")
                    result["samples_ms"]["read"].append((time.perf_counter()-tick)*1000)
                    verify_bytes(actual,data)
                    result["read_bytes"]+=len(actual)
                    cleanup_root(client,key,result["samples_ms"]["delete"])
                    cleanup_verified=True
                    progress.unlink(missing_ok=True)
                    result["completed"]+=1
                    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>contract["max_worker_rss_bytes"]:
                        raise RuntimeError("worker_rss_limit")
                except Exception as error:
                    result["errors"].append(dict(index=index,reason=str(error) if str(error) in {
                        "cache_miss","content_hash_mismatch","cooperative_deadline","worker_rss_limit",
                        "first_append_length","second_append_length","live_files_after_delete",
                        "read_hit_after_delete","cold_reader_hit_after_delete"}else type(error).__name__))
                    break
                finally:
                    if not cleanup_verified:
                        try:cleanup_root(client,key)
                        except Exception as error:result["errors"].append(dict(index=index,cleanup_error=type(error).__name__))
        else:
            key=make_key(sdk,contract,"cold",args.index,0)
            try:
                data=payload(contract,"cold",args.index,0,contract["cold_bytes"])
                if args.worker=="cold_write":
                    offset=0
                    for size in (7,3*MIB-7,11*MIB,28*MIB):
                        tick=time.perf_counter();length=client.append_file(key,"state.bin",data[offset:offset+size])
                        result["samples_ms"]["append"].append((time.perf_counter()-tick)*1000)
                        offset+=size
                        if length!=offset:raise RuntimeError("cold_append_length")
                    result["written_bytes"]=len(data)
                elif args.worker=="cold_continue":
                    tick=time.perf_counter();actual=client.get_file(key,"state.bin")
                    result["samples_ms"]["read"].append((time.perf_counter()-tick)*1000)
                    verify_bytes(actual,data);result["read_bytes"]=len(actual)
                    tail=payload(contract,"tail",args.index,0,contract["continue_bytes"])
                    tick=time.perf_counter();length=client.append_file(key,"state.bin",tail)
                    result["samples_ms"]["append"].append((time.perf_counter()-tick)*1000)
                    if length!=len(data)+len(tail):raise RuntimeError("continuation_length")
                    result["written_bytes"]=len(tail)
                    result["recovered_prefix_sha256"]=hashlib.sha256(actual).hexdigest()
                elif args.worker=="cold_verify_delete":
                    expected=data+payload(contract,"tail",args.index,0,contract["continue_bytes"])
                    tick=time.perf_counter();actual=client.get_file(key,"state.bin")
                    result["samples_ms"]["read"].append((time.perf_counter()-tick)*1000)
                    verify_bytes(actual,expected);result["read_bytes"]=len(actual)
                    cleanup_root(client,key,result["samples_ms"]["delete"])
                elif args.worker=="cleanup":
                    cleanup_root(client,key)
                    for pending in args.output.parent.glob("*.progress.json"):
                        item=json.loads(pending.read_text())
                        if item["run_id"]!=contract["run_id"]:raise RuntimeError("foreign_cleanup_progress")
                        if item["worker"]!=args.index:continue
                        if not 0<=item["stage"]<len(contract["hot_stages"]):raise RuntimeError("invalid_cleanup_stage")
                        bound=contract["hot_stages"][item["stage"]]
                        if not 0<=item["index"]<bound["keys"]:raise RuntimeError("invalid_cleanup_index")
                        cleanup_root(client,make_key(sdk,contract,"hot_"+str(item["stage"]),args.index,item["index"]))
                        pending.unlink()
                result["completed"]=1
            except Exception as error:
                result["errors"].append(dict(reason=type(error).__name__))
                try:cleanup_root(client,key)
                except Exception as cleanup_error:result["errors"].append(dict(cleanup_error=type(cleanup_error).__name__))
        result["after_nodes"]=node_snapshot(client,probe,contract["expected_nodes"],require_headroom=False,strict=args.worker!="cleanup")
    result["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["wall_seconds"]=time.monotonic()-started
    write_json(args.output,result)
    return 0 if not result["errors"]else 1


def percentile(values, fraction):
    return sorted(values)[max(0,math.ceil(len(values)*fraction)-1)] if values else None


def run_group(args,contract,folder,mode,stage,concurrency,keys=0,size=0,deadline=None):
    processes=[];start=time.monotonic()
    for index in range(concurrency):
        output=folder/f"{mode}_{stage}_{index}.json"
        command=[sys.executable,__file__,"--contract",str(Path(args.contract).resolve()),"--worker",mode,
                 "--stage",str(stage),"--index",str(index),"--count",str(keys//concurrency+(index<keys%concurrency)),
                 "--bytes",str(size),"--output",str(output)]
        logpath=folder/f"{mode}_{stage}_{index}.private.log"
        logfd=os.open(logpath,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
        log=os.fdopen(logfd,"w")
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        processes.append((process,log,output))
    results=[];failed=False;watchdog=[];codes={}
    for process,log,output in processes:
        try:codes[process.pid]=process.wait(timeout=max(0.01,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:break
    pending=[p for p,_,_ in processes if p.pid not in codes]
    if pending:
        failed=True
        for process in pending:
            watchdog.append(process.pid)
            process.terminate()  # Only Popen children created by this test driver.
        grace=time.monotonic()+2
        survivors=[]
        for process in pending:
            try:codes[process.pid]=process.wait(timeout=max(.01,grace-time.monotonic()))
            except subprocess.TimeoutExpired:survivors.append(process)
        for process in survivors:process.kill()
        grace=time.monotonic()+2
        for process in survivors:
            codes[process.pid]=process.wait(timeout=max(.01,grace-time.monotonic()))
    for process,log,output in processes:
        log.close()
        if not output.exists():
            failed=True
            continue
        value=json.loads(output.read_text());results.append(value)
        failed=failed or bool(codes[process.pid] or value["errors"])
    group=dict(mode=mode,stage=stage,wall_seconds=time.monotonic()-start,workers=results,
               requested_processes=concurrency,failed=failed,payload_bytes_per_key=size,watchdog_test_child_pids=watchdog)
    group["latency_ms"]={op:{label:percentile([x for w in results for x in w["samples_ms"][op]],q)
        for label,q in(("p50",.5),("p95",.95),("p99",.99))}for op in("append","read","delete")}
    group["sample_counts"]={op:sum(len(w["samples_ms"][op])for w in results)for op in("append","read","delete")}
    return group


def emit_report(report):
    """Send complete raw samples as small normal stdout lines, with integrity checks."""
    raw=json.dumps(report,sort_keys=True,separators=(",",":")).encode()
    compressed=gzip.compress(raw,mtime=0)
    encoded=base64.b64encode(compressed).decode()
    parts=[encoded[i:i+6000]for i in range(0,len(encoded),6000)]
    manifest=dict(schema="cache-pressure-raw/v1",run_id=report["run_id"],
                  raw_sha256=hashlib.sha256(raw).hexdigest(),raw_bytes=len(raw),
                  gzip_sha256=hashlib.sha256(compressed).hexdigest(),parts=len(parts))
    print("NAVI_CACHE_PRESSURE_RAW_MANIFEST="+json.dumps(manifest),flush=True)
    for index,part in enumerate(parts):
        frame=dict(raw_sha256=manifest["raw_sha256"],index=index,parts=len(parts),data=part)
        line="NAVI_CACHE_PRESSURE_RAW_PART="+json.dumps(frame,separators=(",",":"))
        if len(line.encode())>8192:raise RuntimeError("stdout_frame_too_large")
        print(line,flush=True)
    groups=[]
    for group in report["groups"]:
        compact={k:v for k,v in group.items()if k!="workers"}
        groups.append(compact)
        print("NAVI_CACHE_BOUNDED_PRESSURE_STAGE="+json.dumps(compact),flush=True)
    summary={k:v for k,v in report.items()if k not in("groups","final_cleanup")}
    summary.update(groups=groups,raw_report=manifest)
    print("NAVI_CACHE_BOUNDED_PRESSURE_RESULT="+json.dumps(summary),flush=True)


def cgroup_highwater():
    """Test-only standard kernel counters; never reset or infer missing values."""
    result={"scope":"Container lifetime high-water; includes pre-test setup, not isolated test peak", "counters":{}}
    for name in ("/sys/fs/cgroup/memory.peak","/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        try:
            value=Path(name).read_text().strip()
            if value.isdigit():result["counters"][name]=int(value)
        except (OSError,ValueError):pass
    result["available"]=bool(result["counters"])
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--contract",default=os.environ.get("NAVI_SCHED_CACHE_PRESSURE_CONTRACT_FILE",str(Path(__file__).with_suffix(".contract.json"))))
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--worker",choices=["hot","cold_write","cold_continue","cold_verify_delete","cleanup"])
    parser.add_argument("--stage",type=int,default=0);parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--count",type=int,default=0);parser.add_argument("--bytes",type=int,default=0)
    parser.add_argument("--output",type=Path);args=parser.parse_args()
    contract=validate_contract(json.loads(Path(args.contract).read_text()))
    if args.plan_only:
        print(json.dumps(dict(status="PLAN_ONLY_NO_CACHE_OPERATIONS",**planned_bytes(contract))))
        return 0
    if args.worker:
        try:return worker(args,contract)
        except Exception as error:
            write_json(args.output,dict(pid=os.getpid(),mode=args.worker,worker=args.index,
                errors=[dict(reason=type(error).__name__)],samples_ms={"append":[],"read":[],"delete":[]},
                written_bytes=0,read_bytes=0,completed=0))
            return 1
    folder=Path("/tmp")/("navi-cache-pressure-"+contract["run_id"]);folder.mkdir(mode=0o700)
    report=dict(status="RUNNING",run_id=contract["run_id"],planned=planned_bytes(contract),groups=[],cgroup_highwater_before=cgroup_highwater())
    started=time.monotonic()
    workload_deadline=started+contract["max_seconds"]-90
    cleanup_deadline=started+contract["max_seconds"]-35
    try:
        for index,stage in enumerate(contract["hot_stages"]):
            if time.monotonic()>=workload_deadline:raise RuntimeError("suite_deadline")
            group=run_group(args,contract,folder,"hot",index,stage["concurrency"],stage["keys"],stage["bytes"],deadline=workload_deadline)
            report["groups"].append(group)
            if group["failed"]:raise RuntimeError("hot_group_failed")
        for mode in("cold_write","cold_continue","cold_verify_delete"):
            group=run_group(args,contract,folder,mode,0,contract["cold_keys"],deadline=workload_deadline)
            report["groups"].append(group)
            if group["failed"]:raise RuntimeError("cold_group_failed")
        report["status"]="PASS"
    except Exception as error:
        report.update(status="FAILED",error_type=type(error).__name__)
    finally:
        if report["status"]!="PASS":
            try:
                report["final_cleanup"]=run_group(args,contract,folder,"cleanup",0,report["planned"]["maximum_client_processes"],deadline=cleanup_deadline)
                if report["final_cleanup"]["failed"]:report["cleanup_failed"]=True
            except Exception as error:report.update(status="FAILED",cleanup_error=type(error).__name__)
    workers=[w for group in report["groups"]for w in group["workers"]]
    report["mixed_payload_latency_ms"]={operation:{name:percentile([x for w in workers for x in w["samples_ms"][operation]],q)
        for name,q in(("p50",.5),("p95",.95),("p99",.99))}for operation in("append","read","delete")}
    report["actual_logical_write_bytes"]=sum(w["written_bytes"]for w in workers)
    report["actual_logical_read_bytes"]=sum(w["read_bytes"]for w in workers)
    if report["status"]=="PASS" and (report["actual_logical_write_bytes"]!=report["planned"]["logical_write_bytes"] or report["actual_logical_read_bytes"]!=report["planned"]["logical_read_bytes"]):
        report.update(status="FAILED",error_type="payload_totals_mismatch")
    report["measurement_scope"]={"append":"One append_file call per sample, including each hot half/cold segment", "read":"One get_file call per sample; application SHA verification outside timer", "delete":"One delete_files call per sample; metadata/MISS checks outside timer", "memory":"Per-process Linux ru_maxrss; not allocator attribution or cluster-wide physical freed bytes"}
    report["cgroup_highwater_after"]=cgroup_highwater()
    report["wall_seconds"]=time.monotonic()-started
    report["scope"]="Actual CPU byte/file SDK paths; not a GPU/H3 model,1500-client, full-memory or globalKMon-p99 acceptance. No faults or service/task changes."
    write_json(folder/"summary.json",report)
    emit_report(report)
    return 0 if report["status"]=="PASS"else 1


if __name__=="__main__":
    raise SystemExit(main())
