"""Development-only queue, no formal evaluation and no interference with v1 workers."""
import argparse,concurrent.futures,fcntl,os,socket,subprocess,sys,time
from pathlib import Path
from common import ROOT,MOTION,read_json,write_json,seal
from resource_guard import resource_check
PY=MOTION/'baselines/legacy_mixed/envs/demo3-maniskill/bin/python'
DOOR_PY=MOTION/'baselines/legacy_mixed/envs/demo3-robosuite/bin/python'

def process(task,script,args,gpu):
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='' if task=='Door' else str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONNOUSERSITE='1',MUJOCO_GL='glx')
 cmd=[str(DOOR_PY if task=='Door' else PY),'-u',str(ROOT/'code'/script),*args]
 with (ROOT/'logs'/f'{task}_{script}.log').open('a') as log:
  log.write('\nSTART '+repr(cmd)+'\n');log.flush()
  ret=subprocess.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
 return {'task':task,'stage':script,'returncode':ret,'finished_unix':time.time()}

def develop(task,gpu):
 out=ROOT/'results'/task/'development'
 if (out/'status.json').exists():
  s=read_json(out/'status.json')
  if s.get('protocol')==seal(task)['sha256'] and s['status'] in ('complete','gate_rejected'):
   return {'task':task,'returncode':0 if s['status']=='complete' else 2,'status':s['status'],'cached':True}
 return process(task,'run_task.py',[task,'--stage','development'],gpu)

def foundation_then_develop(task,gpu):
 if task in ('PlugCharger-v1','StackPyramid-v1'):
  r=process(task,'train_demo_bc.py',[task],gpu)
 elif task=='PegInsertionSide-v1':r=process(task,'train_peg.py',[],gpu)
 else:raise ValueError(task)
 if r['returncode']:return r
 wait_pick()
 return develop(task,gpu)

def wait_pick():
 p=ROOT/'results/PickCube-v1/development/status.json'
 while True:
  if p.exists():
   s=read_json(p)
   if s.get('protocol')==seal('PickCube-v1')['sha256'] and s['status'] in ('complete','gate_rejected','failed'):return s
  print('Waiting for first PickCube end-to-end development outcome; other nominal preparation may continue.',flush=True);time.sleep(30)

def main():
 p=argparse.ArgumentParser();p.add_argument('node',choices=['A','B']);p.add_argument('--wait',action='store_true');p.add_argument('--check-only',action='store_true');a=p.parse_args()
 # Same local exclusion lock as v1: the two versions never own a node concurrently.
 lock=Path('/tmp/doppler-benchmark-expansion-four-gpus.lock').open('a+')
 state=ROOT/f'node_{a.node}_status.json'
 while True:
  try:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   resources=resource_check();break
  except (BlockingIOError,OSError,RuntimeError,subprocess.TimeoutExpired) as ex:
   fcntl.flock(lock,fcntl.LOCK_UN)
   print('WAITING FOR FREE NODE:',str(ex),flush=True)
   if not a.wait or a.check_only:raise SystemExit('No workload started')
   write_json(state,{'status':'waiting_for_resources','host':socket.gethostname(),'pid':os.getpid(),'reason':str(ex),'heartbeat_unix':time.time()});time.sleep(30)
 if a.check_only:print(resources,flush=True);return
 bind=ROOT/'manifests'/f'node_{a.node}_owner';bind.mkdir(exist_ok=True);owner=bind/'owner.json'
 if owner.exists() and read_json(owner)['host']!=socket.gethostname():raise SystemExit('Role already bound to another host')
 write_json(owner,{'host':socket.gethostname()});write_json(ROOT/'manifests'/f'node_{a.node}_resources.json',resources)
 write_json(state,{'status':'running','host':socket.gethostname(),'pid':os.getpid(),'started_unix':time.time()});results=[]
 try:
  if a.node=='A':
   with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    door=ex.submit(develop,'Door',None)
    results.append(develop('PickCube-v1',0))
    futures=[ex.submit(develop,t,g) for t,g in [('PullCube-v1',0),('LiftPegUpright-v1',1),('PokeCube-v1',2)]]
    for f in futures:results.append(f.result())
    results.append(door.result())
  else:
   with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    futures=[ex.submit(foundation_then_develop,t,g) for t,g in [('PlugCharger-v1',0),('StackPyramid-v1',1),('PegInsertionSide-v1',3)]]
    wait_pick();results.append(develop('StackCube-v1',2))
    for f in futures:results.append(f.result())
  write_json(state,{'status':'finished_development_queue','results':results,'all_passed':all(x['returncode']==0 for x in results),'formal_launched':False,'finished_unix':time.time()})
 except BaseException as ex:
  write_json(state,{'status':'failed','error':repr(ex),'results':results,'formal_launched':False});raise
if __name__=='__main__':main()
