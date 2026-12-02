import argparse,json,os,signal,subprocess,sys,time,uuid
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--budget-gib',type=int,default=115)
args=parser.parse_args()
assert args.budget_gib>1
root=Path(__file__).resolve().parent
out=root/('cache-pressure-'+uuid.uuid4().hex);out.mkdir()
results=[]
plan=[(1,500),(4,1500),(8,8000),(16,20000),(32,20000)]
for index,(concurrency,queries) in enumerate(plan):
 if results and results[-1]['worker_peak_rss_kib']*concurrency*1024*1.3>4*1024**3:
  concurrency=min(concurrency,results[-1]['concurrency'])
 resultfile=out/(str(index)+'.json');logfile=out/(str(index)+'.private.log')
 command=[sys.executable,str(root/'cache_cluster_pressure.py'),'--concurrency',str(concurrency),'--queries',str(queries),'--bytes','262144','--nodes','10','--replicas','2','--budget-gib',str(args.budget_gib),'--output',str(resultfile)]
 with logfile.open('w') as log:
  process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  try:code=process.wait(timeout=900)
  except subprocess.TimeoutExpired:
   os.killpg(process.pid,signal.SIGTERM)
   try:process.wait(timeout=5)
   except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
   raise
 assert code==0, str(logfile)
 result=json.loads(resultfile.read_text());results.append(result)
 (out/'results.json').write_text(json.dumps(results,indent=2))
 print('PRESSURE_STAGE='+json.dumps(result),flush=True)
assert sum(x['completed'] for x in results)==50000
print('PRESSURE_SUITE_RESULT='+json.dumps(dict(status='PASS',queries=50000,results=results,output=str(out))),flush=True)
