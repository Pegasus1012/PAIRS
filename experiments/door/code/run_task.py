"""Resumable development qualification and independent collection/training/evaluation."""
import argparse, os, time, traceback
from pathlib import Path
import numpy as np
from common import ROOT,config,seal,locked,read_json,write_json,digest,episode_file,runtime_manifest
from engines import make,prefix,finish,check_placebo,err

class Rejected(RuntimeError):pass

def save_trace(path,**traces):
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():path.rename(path.with_name(path.name+f'.previous_failed_attempt.{time.time_ns()}'))
 with path.open('wb') as f:np.savez_compressed(f,**{name+'_'+k:v for name,t in traces.items() for k,v in t.items()})
 return digest(path)
def cached(path,protocol):
 if not path.exists():return None
 x=read_json(path)
 if x['protocol']!=protocol:raise RuntimeError('Cached episode protocol differs')
 for key,h in x.get('files',{}).items():
  if digest(path.parent.parent/key)!=h:raise RuntimeError('Cached raw artifact differs')
 return x

def collect(engine,c,out,protocol,n,base,repeat):
 pool=[];factual=[];k=len(c['candidates']);zero=c['candidates'].index(0)
 for j in range(n):
  path=episode_file(out,'collection',j);row=cached(path,protocol)
  if row is None:
   shifts=c.get('collection_shifts',c['shifts']);shift=shifts[j%len(shifts)];seed=base+j;start=time.monotonic()
   context,snap,suc,pa,po=prefix(engine,seed,shift)
   order=np.random.default_rng(base+j+500).permutation(k);results={};traces={}
   # Live factual identity continuation audits restoration against the unrecovered state.
   results[k],traces[k]=finish(engine,snap,0,suc,restore_state=False)
   for idx in order:
    angle=c['candidates'][idx]
    results[int(idx)],traces[int(idx)]=finish(engine,snap,angle,suc)
   trace=out/'traces'/f'collection_{j:05d}.npz';h=save_trace(trace,prefix={'obs':po,'actions':pa},**{str(i):v for i,v in traces.items()})
   check_placebo(results[zero],results[k],traces[zero],traces[k],c)
   row={'protocol':protocol,'seed':seed,'repeat':repeat,'shift_audit_only':shift,'context':context.tolist(),'prefix_success':bool(suc),'outcomes':[results[i] for i in range(k)],'placebo':results[k],'branch_order':[k]+order.tolist(),'prefix_steps':len(pa),'reset_count':1,'restore_count':k,'continuation_episodes':k+1,'seconds':time.monotonic()-start,'files':{str(trace.relative_to(out)):h}}
   write_json(path,row)
  pool.append(row);print(f'collection {j+1}/{n}',flush=True)
 # Factual episode count is configured from full action-step accounting including prefixes and placebo.
 # Every observation is from a fresh independent start; no duplicated outcomes or pair labels.
 for j in range(c.get('factual_episodes',n*(k+1))):
  path=episode_file(out,'factual',j);row=cached(path,protocol)
  if row is None:
   seed=base+100000+j;shifts=c.get('collection_shifts',c['shifts']);shift=shifts[j%len(shifts)];start=time.monotonic()
   context,snap,suc,pa,po=prefix(engine,seed,shift)
   ci=int(np.random.default_rng(seed+991).integers(k))
   # Actual factual continuation proceeds from live prefix without simulator restoration.
   result,tr=finish(engine,snap,c['candidates'][ci],suc,restore_state=False)
   trace=out/'traces'/f'factual_{j:05d}.npz';h=save_trace(trace,prefix={'obs':po,'actions':pa},factual=tr)
   row={'protocol':protocol,'seed':seed,'shift_audit_only':shift,'context':context.tolist(),'prefix_success':bool(suc),'candidate_index':ci,'propensity':1/k,'outcome':result,'prefix_steps':len(pa),'reset_count':1,'restore_count':0,'continuation_episodes':1,'seconds':time.monotonic()-start,'files':{str(trace.relative_to(out)):h}}
   write_json(path,row)
  factual.append(row)
  if (j+1)%16==0:print(f"factual {j+1}/{c.get('factual_episodes',n*(k+1))}",flush=True)
 return pool,factual

def fit(pool,factual,c,out,protocol,seed):
 import torch
 from learning import train
 d=out/'models';d.mkdir(exist_ok=True);p=d/'complete.json'
 if p.exists():
  m=read_json(p)
  if m['protocol']!=protocol or any(digest(d/f)!=h for f,h in m['files'].items()):raise RuntimeError('model manifest mismatch')
  return {n:torch.load(d/f'{n}.pt',map_location='cpu',weights_only=False) for n in ('paired','unpaired','shuffled','factual')}
 models,reports=train(pool,factual,c,d,seed)
 write_json(p,{'protocol':protocol,'files':{f.name:digest(f) for f in d.iterdir() if f.is_file() and f.name!='complete.json'}})
 return models

def evaluate(engine,c,out,protocol,models,n,base,nominal=False):
 from learning import choose
 rows=[];kind='nominal' if nominal else 'evaluation'
 for j in range(n):
  path=episode_file(out,kind,j);row=cached(path,protocol)
  if row is None:
   seed=base+j;shift=0 if nominal else c['shifts'][j%len(c['shifts'])];start=time.monotonic()
   context,snap,suc,pa,po=prefix(engine,seed,shift);decisions={};inference={}
   for method,m in models.items():
    t=time.monotonic();ci,scores=choose(context,m);inference[method]=time.monotonic()-t
    decisions[method]={'candidate_index':ci,'scores':scores,'angle':c['candidates'][ci]}
   methods=['paired','unpaired','shuffled','factual','placebo'];order=np.random.default_rng(seed+1201).permutation(methods).tolist();results={};traces={}
   results['frozen'],traces['frozen']=finish(engine,snap,0,suc,restore_state=False)
   for name in order:
    angle=0 if name in ('frozen','placebo') else decisions[name]['angle']
    results[name],traces[name]=finish(engine,snap,angle,suc)
   trace=out/'traces'/f'{kind}_{j:05d}.npz';h=save_trace(trace,prefix={'obs':po,'actions':pa},**traces)
   check_placebo(results['frozen'],results['placebo'],traces['frozen'],traces['placebo'],c)
   row={'protocol':protocol,'seed':seed,'shift_audit_only':shift,'context':context.tolist(),'prefix_success':bool(suc),'decisions':decisions,'inference_seconds':inference,'methods':results,'branch_order':['frozen']+order,'prefix_steps':len(pa),'reset_count':1,'restore_count':len(methods),'seconds':time.monotonic()-start,'files':{str(trace.relative_to(out)):h}}
   write_json(path,row)
  rows.append(row)
  if (j+1)%10==0:print(f'{kind} {j+1}/{n}',flush=True)
 return rows

def budget(pool,factual,evals,nominal):
 def part(rows,kind):
  return {'starts':len(rows),'continuation_episodes':sum(x.get('continuation_episodes',len(x.get('methods',{}))) for x in rows),'prefix_steps':sum(x['prefix_steps'] for x in rows),'continuation_steps':sum(sum(v['steps'] for v in x['outcomes'])+x['placebo']['steps'] if kind=='paired' else x['outcome']['steps'] if kind=='factual' else sum(v['steps'] for v in x['methods'].values()) for x in rows),'placebo_steps':sum(x['placebo']['steps'] if kind=='paired' else x['methods']['placebo']['steps'] if kind=='eval' else 0 for x in rows),'reset_count':sum(x['reset_count'] for x in rows),'restore_count':sum(x['restore_count'] for x in rows),'measured_episode_wall_seconds':sum(x['seconds'] for x in rows)}
 return {k:part(v,t) for k,v,t in [('adaptation_paired',pool,'paired'),('adaptation_factual',factual,'factual'),('test_shifted',evals,'eval'),('test_nominal',nominal,'eval')]}

def suite(engine,c,out,protocol,n,test,base,repeat):
 pool,factual=collect(engine,c,out,protocol,n,base,repeat)
 models=fit(pool,factual,c,out,protocol,91000+repeat)
 ev=evaluate(engine,c,out,protocol,models,test,base+200000)
 nom=evaluate(engine,c,out,protocol,models,test,base+300000,True)
 write_json(out/'budget.json',budget(pool,factual,ev,nom))
 write_json(out/'audit.json',{'protocol':protocol,'collection_placebo':'passed every start; success flags, observations and commands','evaluation_placebo':'passed shifted and nominal','split_ranges':{'adaptation':[base,base+n-1],'factual':[base+100000,base+100000+c.get('factual_episodes',n*(len(c['candidates'])+1))-1],'test':[base+200000,base+200000+test-1],'nominal':[base+300000,base+300000+test-1]},'hidden_parameters':'stored in audit metadata only; scorer reads context exclusively','restore_limit':'Door uses MuJoCo snapshot and controller state restoration; finite identical-action trajectory checks do not certify all possible interventions.','joint_training':False,'cross_task_transfer':False})
 write_json(out/'status.json',{'status':'complete','protocol':protocol,'repeat':repeat,'completed_unix':time.time()})

def development(engine,c,out,protocol):
 rows=[];n=c['development_starts'];base=c['seed_base']+900000
 for j in range(n):
  p=episode_file(out,'capacity',j);row=cached(p,protocol)
  if row is None:
   seed=base+j;shift=c['shifts'][j%len(c['shifts'])];results={};traces={}
   for condition,angle in [('nominal',0),('shifted',shift)]:
    context,snap,suc,pa,po=prefix(engine,seed,angle)
    r,t=finish(engine,snap,0,suc,restore_state=False);rp,tp=finish(engine,snap,0,suc)
    results[condition]=r;results[condition+'_placebo']=rp;traces[condition]=t;traces[condition+'_placebo']=tp
    if condition=='shifted':
     ro,to=finish(engine,snap,-shift,suc);results['oracle']=ro;traces['oracle']=to
   trace=out/'traces'/f'development_{j:05d}.npz';h=save_trace(trace,**traces)
   for condition in ('nominal','shifted'):check_placebo(results[condition],results[condition+'_placebo'],traces[condition],traces[condition+'_placebo'],c)
   row={'protocol':protocol,'seed':seed,'shift_audit_only':shift,'results':results,'files':{str(trace.relative_to(out)):h}}
   write_json(p,row)
  rows.append(row);print(f'development {j+1}/{n}',flush=True)
 rates={name:float(np.mean([x['results'][name]['success'] for x in rows])) for name in ('nominal','shifted','oracle')}
 gate={'protocol':protocol,'rates':rates,'nominal_competence':rates['nominal']>=c['nominal_min'],'shift_degradation':rates['nominal']-rates['shifted']>=c['degradation_min'],'correction_capacity':rates['oracle']-rates['shifted']>=c['oracle_gain_min'],'restoration':'live versus restored identical-action trajectories passed at all development starts','test_observed':False}
 gate['passed']=all(gate[k] for k in ('nominal_competence','shift_degradation','correction_capacity'));write_json(out/'capacity_gate.json',gate)
 if not gate['passed']:raise Rejected('Prespecified capacity gate rejected; see capacity_gate.json; do not tune on formal tests')
 # Development-only complete pipeline; no threshold on its learned success.
 suite(engine,c,out/'end_to_end',protocol,c['development_adaptation'],c['development_test'],c['seed_base']+5000000,-1)
 write_json(out/'gate.json',{**gate,'status':'passed','end_to_end':'complete'})
 write_json(out/'status.json',{'status':'complete','protocol':protocol,'completed_unix':time.time()})

def main():
 p=argparse.ArgumentParser();p.add_argument('task',choices=[p.stem for p in (ROOT/'configs').glob('*.json')]);p.add_argument('--stage',choices=['development'],required=True);p.add_argument('--repeat',type=int,default=0);a=p.parse_args();c=config(a.task)
 if a.stage=='formal' and a.repeat not in range(3):raise ValueError('repeat must be 0..2')
 out=ROOT/'results'/a.task/(a.stage if a.stage=='development' else f'repeat_{a.repeat}');out.mkdir(parents=True,exist_ok=True)
 protocol=locked(a.task,out)
 if a.stage=='formal':
  g=read_json(ROOT/'results'/a.task/'development/gate.json')
  if g['protocol']!=protocol or g['status']!='passed':raise Rejected('Development end-to-end gate missing or incompatible')
 engine=None
 try:
  write_json(out/'status.json',{'status':'running','pid':os.getpid(),'protocol':protocol,'stage':a.stage,'started_unix':time.time()})
  engine=make(c)
  runtime=runtime_manifest(engine);runtime_path=out/'runtime_manifest.json'
  if runtime_path.exists() and read_json(runtime_path)!=runtime:raise RuntimeError('Runtime package/source provenance changed')
  write_json(runtime_path,runtime)
  if a.stage=='formal' and read_json(ROOT/'results'/a.task/'development/runtime_manifest.json')!=runtime:raise RuntimeError('Formal runtime differs from qualified development runtime')
  if a.stage=='development':development(engine,c,out,protocol)
  else:suite(engine,c,out,protocol,c['adaptation_starts'],c['test_starts'],c['seed_base']+a.repeat*1000000,a.repeat)
 except BaseException as exc:
  write_json(out/'status.json',{'status':'gate_rejected' if isinstance(exc,Rejected) else 'failed','protocol':protocol,'error':repr(exc),'traceback':traceback.format_exc(),'updated_unix':time.time()});raise
 finally:
  if engine:engine.close()
if __name__=='__main__':main()
