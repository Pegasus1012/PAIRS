"""Two local four-GPU roles. Read-only resource guard; never stops other workloads."""
import argparse,concurrent.futures,fcntl,json,os,socket,subprocess,sys,time
from pathlib import Path
from common import ROOT,MOTION,read_json,write_json,seal
PY=MOTION/'baselines/legacy_mixed/envs/demo3-maniskill/bin/python'
DOOR_PY=MOTION/'baselines/legacy_mixed/envs/demo3-robosuite/bin/python'

def resource_check():
 # A successful exit with empty output is NOT evidence of a GPU (a1 has a stub).
 q=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=30)
 if q.returncode:raise RuntimeError('nvidia-smi failed: '+q.stderr)
 rows=[s.split(',') for s in q.stdout.splitlines() if s.strip()]
 if len(rows)!=4 or any(len(r)!=4 for r in rows):raise RuntimeError('This entrypoint requires four real visible GPUs; empty/stub nvidia-smi is rejected')
 occupied=[r for r in rows if float(r[2])>1024 or float(r[3])>5]
 p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=30)
 if p.returncode or p.stdout.strip() or occupied:raise RuntimeError('GPUs have active/unknown owners; leave them running and retry after they finish: '+p.stdout+repr(occupied))
 blockers=[]
 for d in Path('/proc').iterdir():
  if not d.name.isdigit() or int(d.name)==os.getpid():continue
  try:
   aa=d.joinpath('cmdline').read_bytes().split(b'\0')
   if not aa or 'python' not in Path(os.fsdecode(aa[0])).name:continue
   scripts=[os.fsdecode(a) for a in aa[1:4] if a.endswith(b'.py')]
   for s in scripts:
    if any(k in s for k in ('run_finish_node','finish_queue','completion_experiments','action_effect_experiments','experiment_repairs','run_pushcube','run_pusht','doppler','run_task.py','train_peg.py')):blockers.append({'pid':d.name,'script':s})
  except (OSError,ValueError):pass
 if blockers:raise RuntimeError('Existing experimental scheduler/worker remains active: '+repr(blockers))
 return {'host':socket.gethostname(),'gpus':rows,'checked_unix':time.time(),'processes':'no known conflicting experimental workers or GPU compute apps'}

def launch(task,stage,gpu,repeat=0):
 tag=f'{task}_{stage}_{repeat}';env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='' if task=='Door' else str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONNOUSERSITE='1',MUJOCO_GL='glx')
 cmd=[str(DOOR_PY if task=='Door' else PY),'-u',str(ROOT/'code/run_task.py'),task,'--stage',stage,'--repeat',str(repeat)]
 with (ROOT/'logs'/f'{tag}.log').open('a') as log:
  log.write('\nSTART '+time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+repr(cmd)+'\n');log.flush()
  r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
 return {'task':task,'stage':stage,'repeat':repeat,'returncode':r.returncode,'log':str(ROOT/'logs'/f'{tag}.log')}

def task(task,gpu=0):
 result=[launch(task,'development',gpu)]
 if result[-1]['returncode']!=0:return result
 if task=='Door':
  for r in range(3):result.append(launch(task,'formal',None,r))
 else:
  with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:result.extend(ex.map(lambda r:launch(task,'formal',r,r),range(3)))
 return result

def train_peg():
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='3',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONNOUSERSITE='1')
 with (ROOT/'logs/peg_base_training.log').open('a') as f:r=subprocess.run([str(PY),'-u',str(ROOT/'code/train_peg.py')],env=env,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
 return {'stage':'peg_nominal_training','returncode':r.returncode}

def wait_first_development():
 path=ROOT/'results/PickCube-v1/development/status.json'
 while True:
  if path.exists():
   s=read_json(path)
   if s.get('protocol')==seal('PickCube-v1')['sha256'] and s['status'] in ('complete','gate_rejected','failed'):return s
  print('Waiting for A PickCube development/end-to-end outcome; shared running flag is not a process-liveness claim.',flush=True);time.sleep(30)

def main():
 p=argparse.ArgumentParser();p.add_argument('node',choices=['A','B']);p.add_argument('--check-only',action='store_true');a=p.parse_args()
 lock=Path('/tmp/doppler-benchmark-expansion-four-gpus.lock').open('a+')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('An expansion role already owns this node; do not start both roles here.')
 try:resources=resource_check()
 except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:raise SystemExit(f'Resource preflight refused; no workloads started: {exc}')
 print(json.dumps(resources,indent=2),flush=True)
 if a.check_only:return
 # mkdir is atomic on the shared filesystem. Bind a role to one host without assuming old A/B labels.
 binding=ROOT/'manifests'/f'node_{a.node}_owner'
 try:binding.mkdir();write_json(binding/'owner.json',{'host':socket.gethostname()})
 except FileExistsError:
  old=read_json(binding/'owner.json')
  if old['host']!=socket.gethostname():raise SystemExit(f'Role {a.node} is bound to {old["host"]}; actual {socket.gethostname()}')
 write_json(ROOT/'manifests'/f'node_{a.node}_resources.json',resources)
 status=ROOT/f'node_{a.node}_status.json';write_json(status,{'status':'running','pid':os.getpid(),'host':socket.gethostname(),'started_unix':time.time()})
 results=[]
 try:
  if a.node=='A':
   with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    door=ex.submit(task,'Door');results+=task('PickCube-v1');results+=door.result()
  else:
   with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
    peg=ex.submit(train_peg)
    first=wait_first_development();print('First-task outcome: '+json.dumps(first),flush=True)
    results+=task('StackCube-v1');trained=peg.result();results.append(trained)
    if trained['returncode']==0:results+=task('PegInsertionSide-v1')
  write_json(status,{'status':'complete' if all(r['returncode']==0 for r in results) else 'finished_with_failures_or_rejected_gates','results':results,'finished_unix':time.time()})
 except BaseException as e:
  write_json(status,{'status':'failed','error':repr(e),'results':results,'updated_unix':time.time()});raise
 # Each node writes a separate snapshot; combined summary is a user-invoked read-only aggregation.
 print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
