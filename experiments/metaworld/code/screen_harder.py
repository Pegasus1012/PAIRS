"""Prespecified stronger-rotation screening; no held-out formal tests."""
import argparse,json,time,traceback
from pathlib import Path
import numpy as np
from common import ROOT,read_json,write_json,digest,config
from engines import make,prefix,finish,check_placebo
from run_task import save_trace,cached

TASKS=['drawer-open-v2','button-press-v2']
def lock(task):
 p=read_json(ROOT/'manifests/screen_protocol.json');c=config(task)
 files=list((ROOT/'code').glob('*.py'))+[ROOT/'assets'/c['checkpoint'],ROOT/'manifests/screen_protocol.json']
 fixed={'files':{str(f.relative_to(ROOT)):digest(f) for f in sorted(files)},'screen_protocol':p,'horizon':c['horizon'],'prefix_steps':c['prefix_steps'],'state_atol':c['state_atol'],'trajectory_atol':c['trajectory_atol'],'checkpoint':c['checkpoint']}
 import hashlib
 ph=hashlib.sha256(json.dumps(fixed,sort_keys=True).encode()).hexdigest();out=ROOT/'results'/task/'severity_screen';out.mkdir(parents=True,exist_ok=True);path=out/'lock.json'
 if path.exists() and read_json(path)!=fixed:raise RuntimeError('screen source/protocol changed')
 write_json(path,fixed);return p,c,out,ph

def run(task):
 p,c,out,ph=lock(task);engine=None
 try:
  write_json(out/'status.json',{'status':'running','protocol':ph,'started_unix':time.time()})
  engine=make(c);rows=[]
  for j in range(p['screen_starts_per_task']):
   file=out/'episodes'/f'{j:05d}.json';row=cached(file,ph)
   if row is None:
    seed=p['screen_base_seeds'][task]+j;sign=-1 if j%2==0 else 1;traces={};results={};prefixes={};t=time.monotonic()
    context,snap,suc,pa,po=prefix(engine,seed,0);nom,nt=finish(engine,snap,0,suc,restore_state=False);pla,pt=finish(engine,snap,0,suc);traces['nominal']=nt;traces['nominal_placebo']=pt
    # Save failed placebo traces before aborting, without marking the episode complete.
    trace=out/'traces'/f'{j:05d}.npz';save_trace(trace,**traces)
    check_placebo(nom,pla,nt,pt,c);results['nominal']=nom;results['nominal_placebo']=pla;prefixes['nominal']={'success':suc,'context':context.tolist(),'obs':po.tolist(),'actions':pa.tolist()}
    for severity in p['severities_deg']:
     key=str(severity);shift=sign*severity;context,snap,suc,pa,po=prefix(engine,seed,shift)
     shifted,st=finish(engine,snap,0,suc,restore_state=False);placebo,pl=finish(engine,snap,0,suc);oracle,ot=finish(engine,snap,-shift,suc)
     traces[key+'_shifted']=st;traces[key+'_placebo']=pl;traces[key+'_oracle']=ot
     save_trace(out/'traces'/f'{j:05d}_inprogress.npz',**traces)
     check_placebo(shifted,placebo,st,pl,c)
     results[key]={'shifted':shifted,'placebo':placebo,'oracle':oracle}
     prefixes[key]={'success':suc,'context':context.tolist(),'obs':po.tolist(),'actions':pa.tolist()}
    h=save_trace(trace,**traces)
    row={'protocol':ph,'seed':seed,'sign':sign,'results':results,'prefixes':prefixes,'seconds':time.monotonic()-t,'files':{str(trace.relative_to(out)):h}}
    write_json(file,row)
   rows.append(row);print(task,'screen',j+1,len(rows),flush=True)
  nominal=np.asarray([r['results']['nominal']['success'] for r in rows],bool);summary=[]
  for severity in p['severities_deg']:
   key=str(severity);s=np.asarray([r['results'][key]['shifted']['success'] for r in rows],bool);o=np.asarray([r['results'][key]['oracle']['success'] for r in rows],bool)
   signs={}
   for sign in [-1,1]:
    mask=np.asarray([r['sign']==sign for r in rows]);signs[str(sign)]={'n':int(mask.sum()),'shifted':float(s[mask].mean()),'oracle':float(o[mask].mean()),'gain':float(o[mask].mean()-s[mask].mean())}
   gate=p['capacity_criteria'];passed=(nominal.mean()>=gate['nominal_min'] and nominal.mean()-s.mean()>=gate['nominal_minus_shifted_min'] and o.mean()-s.mean()>=gate['oracle_minus_shifted_min'] and all(v['gain']>=gate['each_sign_oracle_minus_shifted_min'] for v in signs.values()))
   summary.append({'severity_deg':severity,'nominal':float(nominal.mean()),'shifted':float(s.mean()),'oracle':float(o.mean()),'oracle_gain_pp':100*float(o.mean()-s.mean()),'rescues':int((o&~s).sum()),'harms':int((~o&s).sum()),'per_sign':signs,'capacity_passed':bool(passed),'n':len(rows)})
  write_json(out/'summary.json',{'task':task,'protocol':ph,'results':summary,'scope':'development severity selection only; no formal inference','placebo':'full live/restored obs/actions/success trajectories passed for every start and severity'})
  write_json(out/'status.json',{'status':'complete','protocol':ph,'completed_unix':time.time()});print(json.dumps(summary),flush=True)
 except BaseException as ex:
  write_json(out/'status.json',{'status':'failed','protocol':ph,'error':repr(ex),'traceback':traceback.format_exc()});raise
 finally:
  if engine:engine.close()

def select():
 screens={}
 for task in TASKS:
  p,c,out,ph=lock(task)
  if read_json(out/'status.json')['status']!='complete':raise RuntimeError('screen incomplete')
  screens[task]=read_json(out/'summary.json')
 valid={t:[r['severity_deg'] for r in s['results'] if r['severity_deg'] in (45,60,90) and r['capacity_passed']] for t,s in screens.items()}
 shared=sorted(set(valid[TASKS[0]])&set(valid[TASKS[1]]));choice={t:(shared[0] if shared else min(valid[t]) if valid[t] else None) for t in TASKS}
 report={'selection_rule':read_json(ROOT/'manifests/screen_protocol.json')['selection'],'chosen_severity':choice,'common_severity':shared[0] if shared else None,'source_summaries':{t:digest(ROOT/'results'/t/'severity_screen/summary.json') for t in TASKS},'formal_test_accessed':False,'needs_independent_confirmation':True}
 target=ROOT/'manifests/selection.json'
 if target.exists() and read_json(target)!=report:raise RuntimeError('selection already frozen differently')
 for t,s in choice.items():
  if s is None:continue
  c=config(t);c['shifts']=[-s,s];write_json(ROOT/'configs'/f'{t}.json',c)
 write_json(target,report);print(json.dumps(report,indent=2))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('task',choices=TASKS+['select']);args=parser.parse_args()
 if args.task=='select':select()
 else:run(args.task)
