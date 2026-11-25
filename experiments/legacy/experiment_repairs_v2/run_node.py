"""Auto-detect fixed host owner; run isolated repairs after old work is idle."""
import argparse,fcntl,importlib.util,json,os,socket,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];PY=ROOT/'envs/lewm-clean/bin/python'
spec=importlib.util.spec_from_file_location('old_guard',ROOT/'experiment_repairs_v1/run_node.py');guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
def main():
 p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
 host=socket.gethostname();owners={v:k for k,v in guard.HOSTS.items()}
 if host not in owners:raise SystemExit(f'unknown host {host}: run on one of {list(owners)}')
 node=owners[host];print(f'FIXED OWNER {node} host={host}',flush=True)
 lock=Path('/tmp/doppler-repair-four-gpus.lock').open('a+')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('another repair owns local GPUs')
 while True:
  running=guard.blockers()
  if not running:break
  if not a.wait:raise SystemExit(f'experiments still active: {running}; use --wait to queue locally')
  print(f'waiting for original experiment processes: {running}',flush=True);time.sleep(30)
 status=ROOT/f'experiment_repairs_v2/node_{node}_status.json'
 failures=[]
 tasks=[('control',[PY,ROOT/'experiment_repairs_v2/prepare.py','control'],[PY,ROOT/'action_effect_experiments_repair_v2/run.py','--stage','control','--full-wm','--out',ROOT/'sota_diagnostics_v1/action_effect_control_v7','--gpus','0','1','2','3']),('transfer',None,[PY,ROOT/'experiment_repairs_v2/transfer.py'])] if node=='A' else [('factual',[PY,ROOT/'experiment_repairs_v2/prepare.py','factual'],[PY,ROOT/'completion_experiments_repair_v2/run_pushcube.py','--out',ROOT/'sota_diagnostics_v1/pushcube_factual_v5','--gpus','0','1','2','3'])]
 if node=='A':
  tasks.append(('cases',None,[PY,ROOT/'completion_experiments_repair_v2/final_evidence.py','--stage','cases','--control',ROOT/'sota_diagnostics_v1/action_effect_control_v7','--out',ROOT/'sota_diagnostics_v1/executed_cases_v2','--gpus','0','1','2','3']))
 if node=='B':
  tasks.append(('spatial',[PY,ROOT/'experiment_repairs_v2/prepare.py','spatial'],[PY,ROOT/'completion_experiments_repair_v2/state_dependent.py','--out',ROOT/'sota_diagnostics_v1/spatial_switch_v2','--gpus','0','1','2','3']))
 for name,prepare,command in tasks:
  if name=='cases' and not (ROOT/'sota_diagnostics_v1/action_effect_control_v7/control_summary.json').exists():
   print('DEFER cases: repaired control not complete',flush=True);failures.append('cases_deferred');continue
  status.write_text(json.dumps(dict(status='running',stage=name,host=host))+'\n')
  result=subprocess.run(prepare,cwd=ROOT) if prepare else None
  if result is None or result.returncode==0:result=subprocess.run(command,cwd=ROOT)
  if result.returncode:failures.append(name)
 status.write_text(json.dumps(dict(status='failed' if failures else 'complete',failures=failures,host=host))+'\n')
 raise SystemExit(bool(failures))
if __name__=='__main__':main()
