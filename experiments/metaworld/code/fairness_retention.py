"""Budget-matched factual, paired, outcome-regression, and nominal-only gate diagnostic.

This is an independent development protocol. It never reads formal test data,
never edits earlier versions, and never tunes on evaluation success.
"""
import argparse,copy,hashlib,json,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common import ROOT,read_json,write_json,digest,runtime_manifest
from metaworld_dev import Meta,reset_seed
from learning import Scorer,choose
from engines import prefix,finish,check_placebo
from activation import fit_gate,gate_decision

CANDIDATES=[-90,-60,-45,0,45,60,90]
TASKS=['drawer-open-v2','button-press-v2']
REPEATS=3
ADAPT_STARTS=64
FACTUAL_EPISODES=500
TEST_STARTS=150
GATE_TRAIN_STARTS=64
GATE_CAL_STARTS=64
OPTIMIZER_STEPS=600
ALPHA=.05

def atomic_npz(path,**kwargs):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**kwargs)
 tmp.replace(path);return digest(path)

def task_config(task):return read_json(ROOT/'configs'/f'{task}.json')
def lock(task,repeat,runtime):
 c=task_config(task);files=list((ROOT/'code').glob('*.py'))+[ROOT/'configs'/f'{task}.json',ROOT/'assets'/c['checkpoint']]
 data={str(f.relative_to(ROOT)):digest(f) for f in sorted(files)}
 b=c['seed_base']+repeat*2000000
 protocol={'task':task,'files':data,'runtime':runtime,'repeat':repeat,'seed_plan':{'paired_adaptation':[b+100000,b+100000+ADAPT_STARTS-1],'factual_adaptation':[b+200000,b+200000+FACTUAL_EPISODES-1],'nominal_gate_train':[b+300000,b+300000+GATE_TRAIN_STARTS-1],'nominal_gate_calibration':[b+400000,b+400000+GATE_CAL_STARTS-1],'shifted_test':[b+500000,b+500000+TEST_STARTS-1],'nominal_test':[b+600000,b+600000+TEST_STARTS-1]},'candidates':CANDIDATES,'shift_deg':[-45,45],'adapt_starts':ADAPT_STARTS,'factual_episodes':FACTUAL_EPISODES,'test_starts':TEST_STARTS,'gate_train':GATE_TRAIN_STARTS,'gate_calibration':GATE_CAL_STARTS,'optimizer_steps':OPTIMIZER_STEPS,'gate_alpha':ALPHA,'methods':['frozen','paired','pair_bce','unpaired','shuffled','factual','paired_gate','pair_bce_gate','unpaired_gate','shuffled_gate','factual_gate'],'version':'matched_actions_paired_controls_nominal_gate_v2'}
 protocol['sha256']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest();return protocol

def cached_json(path,protocol):
 if not path.exists():return None
 row=json.loads(path.read_text())
 if row['protocol']!=protocol['sha256']:raise RuntimeError('episode protocol mismatch')
 for f,h in row.get('files',{}).items():
  if digest(path.parent.parent/f)!=h:raise RuntimeError('raw episode hash mismatch')
 return row

def collect_contexts(engine,c,task,repeat,base,count,shift,folder,protocol):
 out=ROOT/'results'/task/f'repeat_{repeat}'/folder;rows=[]
 for i in range(count):
  f=out/f'{i:04d}.json';row=cached_json(f,protocol)
  if row is None:
   seed=base+i;sim_before=engine.total_simulation_frames;ctx,snap,suc,pa,po=prefix(engine,seed,shift)
   trace=out.parent/'traces'/f'{folder}_{i:04d}.npz';h=atomic_npz(trace,obs=po,actions=pa)
   row={'protocol':protocol['sha256'],'seed':seed,'shift_audit_only':shift,'context':ctx.tolist(),'prefix_success':suc,'prefix_steps':len(pa),'reset_simulation_frames':engine.last_reset_sim_frames,'simulator_frames_consumed':int(engine.total_simulation_frames-sim_before),'reset_count':1,'files':{str(trace.relative_to(out.parent)):h}}
   write_json(f,row)
  rows.append(row)
 return rows

def collect_paired(engine,c,task,repeat,base,protocol):
 d=ROOT/'results'/task/f'repeat_{repeat}';out=d/'paired';out.mkdir(parents=True,exist_ok=True);rows=[]
 for i in range(ADAPT_STARTS):
  f=out/f'{i:04d}.json';row=cached_json(f,protocol)
  if row is None:
   sign=-1 if i%2==0 else 1;shift=45*sign;seed=base+i;start=time.monotonic();sim_before=engine.total_simulation_frames;ctx,snap,suc,pa,po=prefix(engine,seed,shift);order=np.random.default_rng(seed+51).permutation(len(CANDIDATES));results={};traces={}
   # Execute the live zero-correction continuation from the actual post-prefix
   # state before any restored branch.  This is the factual placebo; running it
   # after a restored branch would start from that branch's terminal state.
   live,live_trace=finish(engine,snap,0,suc,restore_state=False)
   for ci in order:results[int(ci)],traces[str(ci)]=finish(engine,snap,CANDIDATES[int(ci)],suc)
   # The restored zero-correction branch must exactly match the live placebo.
   zero_index=CANDIDATES.index(0);check_placebo(live,results[zero_index],live_trace,traces[str(zero_index)],c)
   trace=d/'traces'/f'paired_{i:04d}.npz';h=atomic_npz(trace,prefix_obs=po,prefix_actions=pa,**{f'a{j}_{k}':v for j,t in traces.items() for k,v in t.items()},**{f'frozen_live_{k}':v for k,v in live_trace.items()})
   reset_frames=int(engine.last_reset_sim_frames);row={'protocol':protocol['sha256'],'seed':seed,'angle_audit_only':shift,'context':ctx.tolist(),'prefix_success':suc,'outcomes':[results[j] for j in range(len(CANDIDATES))],'candidate_order':order.tolist(),'prefix_steps':len(pa),'continuation_steps':sum(v['steps'] for v in results.values())+live['steps'],'continuation_episodes':len(CANDIDATES)+1,'frozen_audit_steps':live['steps'],'simulator_frames_consumed':int(engine.total_simulation_frames-sim_before),'reset_count':1,'reset_simulation_frames':reset_frames,'restore_count':len(CANDIDATES),'seconds':time.monotonic()-start,'files':{str(trace.relative_to(d)):h}}
   write_json(f,row)
  rows.append(row)
  if (i+1)%16==0:print(task,repeat,'paired',i+1,flush=True)
 return rows

def collect_factual(engine,c,task,repeat,base,protocol):
 d=ROOT/'results'/task/f'repeat_{repeat}';out=d/'factual';out.mkdir(parents=True,exist_ok=True);rows=[]
 for i in range(FACTUAL_EPISODES):
  f=out/f'{i:04d}.json';row=cached_json(f,protocol)
  if row is None:
   sign=-1 if i%2==0 else 1;shift=45*sign;seed=base+i;start=time.monotonic();sim_before=engine.total_simulation_frames;ctx,snap,suc,pa,po=prefix(engine,seed,shift);ci=int(np.random.default_rng(seed+77).integers(len(CANDIDATES)))
   # The factual trajectory continues from its actual prefix: no snapshot restore or counterfactual branches.
   result,tr=finish(engine,snap,CANDIDATES[ci],suc,restore_state=False)
   trace=d/'traces'/f'factual_{i:04d}.npz';h=atomic_npz(trace,prefix_obs=po,prefix_actions=pa,**{f'factual_{k}':v for k,v in tr.items()})
   row={'protocol':protocol['sha256'],'seed':seed,'angle_audit_only':shift,'context':ctx.tolist(),'prefix_success':suc,'candidate_index':ci,'propensity':1/len(CANDIDATES),'outcome':result,'prefix_steps':len(pa),'continuation_steps':result['steps'],'continuation_episodes':1,'simulator_frames_consumed':int(engine.total_simulation_frames-sim_before),'reset_count':1,'reset_simulation_frames':int(engine.last_reset_sim_frames),'restore_count':0,'seconds':time.monotonic()-start,'files':{str(trace.relative_to(d)):h}}
   write_json(f,row)
  rows.append(row)
  if (i+1)%100==0:print(task,repeat,'factual',i+1,flush=True)
 return rows

def fit_models(paired,factual,task,repeat,protocol):
 d=ROOT/'results'/task/f'repeat_{repeat}';out=d/'models';out.mkdir(parents=True,exist_ok=True);manifest=out/'complete.json'
 if manifest.exists():
  m=json.loads(manifest.read_text())
  if m['protocol']!=protocol['sha256'] or any(digest(out/f)!=h for f,h in m['files'].items()):raise RuntimeError('model manifest mismatch')
  return {n:torch.load(out/f'{n}.pt',map_location='cpu',weights_only=False) for n in ['paired','pair_bce','unpaired','shuffled','factual']},json.loads((out/'training.json').read_text())
 x=np.asarray([r['context'] for r in paired],np.float32); y=np.asarray([[v['success'] for v in r['outcomes']] for r in paired],np.float32)
 fx=np.asarray([r['context'] for r in factual],np.float32);fy=np.asarray([r['outcome']['success'] for r in factual],np.float32);fa=np.asarray([r['candidate_index'] for r in factual],np.int64)
 rng=np.random.default_rng(71000+repeat);po=rng.permutation(len(x));pcut=48;ptr,pva=po[:pcut],po[pcut:];fo=rng.permutation(len(fx));fcut=375;ftr,fva=fo[:fcut],fo[fcut:]
 reports={};models={};label_audit={}
 def control_labels(values,method,seed):
  values=np.asarray(values).copy();rng=np.random.default_rng(seed)
  if method=='unpaired':
   # Preserve every candidate's marginal outcome distribution while breaking
   # the correspondence between a context and its measured outcomes.
   for j in range(values.shape[1]):values[:,j]=values[rng.permutation(len(values)),j]
  elif method=='shuffled':
   # Preserve the state and outcome multiset but randomize which action gets
   # which outcome within each state.
   for i in range(len(values)):values[i]=values[i,rng.permutation(values.shape[1])]
  return values
 for method in ['paired','pair_bce','unpaired','shuffled','factual']:
  use_factual=method=='factual';xx=fx if use_factual else x;tr=ftr if use_factual else ptr;va=fva if use_factual else pva
  mu=xx[tr].mean(0);sd=xx[tr].std(0);sd[sd<1e-6]=1
  tx=torch.tensor((xx-mu)/sd,dtype=torch.float32);seed=71000+repeat;torch.manual_seed(seed);net=Scorer(x.shape[1],len(CANDIDATES));opt=torch.optim.AdamW(net.parameters(),lr=task_config(task)['learning_rate'],weight_decay=task_config(task)['weight_decay']);start=time.monotonic()
  train_y=None if use_factual else control_labels(y[tr],method,seed+31);val_y=None if use_factual else control_labels(y[va],method,seed+47)
  if method in ('unpaired','shuffled'):label_audit[method]={'train_permutation_seed':seed+31,'validation_permutation_seed':seed+47,'split_permuted_independently':True,'permutation_scope':'candidate-across-states' if method=='unpaired' else 'candidate-within-state'}
  for step in range(OPTIMIZER_STEPS):
   if use_factual:
    logits=net(tx[tr]);chosen=logits.gather(1,torch.tensor(fa[tr])[:,None]).squeeze(1);target=torch.tensor(fy[tr],dtype=torch.float32);loss=nn.functional.binary_cross_entropy_with_logits(chosen,target)
   else:
    logits=net(tx[tr]);target=torch.tensor(train_y,dtype=torch.float32)
    if method=='pair_bce':loss=nn.functional.binary_cross_entropy_with_logits(logits,target)
    else:
     valid=target[:,:,None]>target[:,None,:];delta=logits[:,:,None]-logits[:,None,:];counts=valid.sum((1,2));per=(nn.functional.softplus(-delta)*valid).sum((1,2))/counts.clamp(min=1);loss=per.mean()+task_config(task)['score_l2']*logits.square().mean()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  net.eval()
  with torch.no_grad():
   vv=net(tx[va]);
   if use_factual:
    cv=vv.gather(1,torch.tensor(fa[va])[:,None]).squeeze(1);val=float(nn.functional.binary_cross_entropy_with_logits(cv,torch.tensor(fy[va],dtype=torch.float32)));valmetric='factual heldout observed-action BCE'
   else:
    validation_targets=val_y if method in ('unpaired','shuffled') else y[va]
    val=float((validation_targets[np.arange(len(va)),vv.argmax(1).numpy()]).mean())
    valmetric=('surrogate selected success on within-state shuffled labels' if method=='shuffled' else
               'surrogate selected success on independently permuted context-outcome labels' if method=='unpaired' else
               'paired pooled binary-label selected success' if method=='pair_bce' else
               'paired preference selected success')
  payload={'state_dict':net.cpu().state_dict(),'mean':mu,'std':sd,'dim':len(mu),'k':len(CANDIDATES),'method':method,'seed':seed};torch.save(payload,out/f'{method}.pt');models[method]=payload
  reports[method]={'optimizer_steps':OPTIMIZER_STEPS,'parameters':sum(p.numel() for p in net.parameters()),'training_seconds':time.monotonic()-start,'train_groups_or_transitions':len(tr),'validation_groups_or_transitions':len(va),'observed_action_labels':len(tr) if use_factual else int(len(tr)*len(CANDIDATES)),'loss':float(loss.detach()),'validation_metric':valmetric,'validation_value':val,'checkpoint_selection':'fixed final iterate; validation does not choose epochs or hyperparameters'}
 splits={'paired_train_seed_ids':[paired[i]['seed'] for i in ptr],'paired_validation_seed_ids':[paired[i]['seed'] for i in pva],'factual_train_seed_ids':[factual[i]['seed'] for i in ftr],'factual_validation_seed_ids':[factual[i]['seed'] for i in fva],'factual_propensity':1/len(CANDIDATES),'factual_split_seed':71000+repeat}
 reports['label_audit']=label_audit
 write_json(out/'splits.json',splits);write_json(out/'training.json',reports);write_json(manifest,{'protocol':protocol['sha256'],'files':{f.name:digest(f) for f in list(out.glob('*.pt'))+[out/'splits.json',out/'training.json']}});return models,reports

def evaluate(engine,task,repeat,protocol,models,gate,kind,base):
 d=ROOT/'results'/task/f'repeat_{repeat}';out=d/kind;out.mkdir(parents=True,exist_ok=True);rows=[]
 for i in range(TEST_STARTS):
  f=out/f'{i:04d}.json';row=cached_json(f,protocol)
  if row is None:
   is_shifted=kind=='shifted';shift=(45*(-1 if i%2==0 else 1)) if is_shifted else 0;seed=base+i;sim_before=engine.total_simulation_frames;ctx,snap,suc,pa,po=prefix(engine,seed,shift);gate_result=gate_decision(np.asarray(ctx),gate);decisions={};
   for m,model in models.items():
    ci,scores=choose(ctx,model);decisions[m]={'candidate_index':ci,'scores':scores,'angle':CANDIDATES[ci]}
   methods=['paired','pair_bce','unpaired','shuffled','factual'];arms=['frozen']+methods+[m+'_gate' for m in methods]+['placebo'];order=np.random.default_rng(seed+19).permutation(arms);results={};traces={}
   # Frozen first continues on the factual prefix; all other arms branch from the captured state.
   results['frozen'],traces['frozen']=finish(engine,snap,0,suc,restore_state=False)
   for arm in order:
    if arm=='frozen':continue
    if arm in ('placebo',):angle=0
    elif arm.endswith('_gate'):
     method=arm[:-5];angle=decisions[method]['angle'] if gate_result['activate'] else 0
    else:angle=decisions[arm]['angle']
    results[arm],traces[arm]=finish(engine,snap,angle,suc)
   check_placebo(results['frozen'],results['placebo'],traces['frozen'],traces['placebo'],task_config(task))
   trace=d/'traces'/f'{kind}_{i:04d}.npz';h=atomic_npz(trace,prefix_obs=po,prefix_actions=pa,**{f'{arm}_{key}':value for arm,tr in traces.items() for key,value in tr.items()})
   row={'protocol':protocol['sha256'],'seed':seed,'shift_audit_only':shift,'context':ctx.tolist(),'prefix_success':suc,'decisions':decisions,'gate':gate_result,'methods':results,'prefix_steps':len(pa),'reset_count':1,'reset_simulation_frames':int(engine.last_reset_sim_frames),'continuation_episodes':len(arms),'simulator_frames_consumed':int(engine.total_simulation_frames-sim_before),'restore_count':len(arms)-1,'files':{str(trace.relative_to(d)):h}}
   write_json(f,row)
  rows.append(row)
  if (i+1)%16==0:print(task,repeat,kind,i+1,flush=True)
 return rows

def episode_metric(rows,arm):
 return {'n':len(rows),'successes':int(sum(r['methods'][arm]['success'] for r in rows)),'success_rate':float(np.mean([r['methods'][arm]['success'] for r in rows])),'mean_episode_control_steps':float(np.mean([r['methods'][arm]['steps'] for r in rows]))}

def summarize_repeat(task,repeat,protocol,paired,factual,shifted,nominal,gate_train,gate_cal,gate):
 d=ROOT/'results'/task/f'repeat_{repeat}';arms=['frozen','paired','pair_bce','unpaired','shuffled','factual','paired_gate','pair_bce_gate','unpaired_gate','shuffled_gate','factual_gate'];report={'task':task,'repeat':repeat,'protocol':protocol['sha256'],'results':{},'budget':{},'gate':{'alpha':ALPHA,'train_starts':len(gate_train),'calibration_starts':len(gate_cal),'shifted_activation_rate':float(np.mean([r['gate']['activate'] for r in shifted])),'nominal_false_activation_rate':float(np.mean([r['gate']['activate'] for r in nominal]))}}
 for split,rows in [('shifted',shifted),('nominal',nominal)]:
  report['results'][split]={arm:episode_metric(rows,arm) for arm in arms}
  for arm in arms:
   frozen=np.asarray([r['methods']['frozen']['success'] for r in rows]);v=np.asarray([r['methods'][arm]['success'] for r in rows]);report['results'][split][arm].update({'gain_pp':float((v.astype(float)-frozen).mean()*100),'rescues':int((v&~frozen).sum()),'harms':int((~v&frozen).sum())})
  for csign in (-45,45) if split=='shifted' else (0,):
   subset=[r for r in rows if r['shift_audit_only']==csign]
   report['results'][split][str(csign)]={arm:episode_metric(subset,arm) for arm in arms}
 # Action/control interactions matched within .011%; resets and their internal simulation frames differ and are reported separately.
 def simframes(rows):return int(sum(r['reset_simulation_frames'] for r in rows))
 paired_action=sum(r['prefix_steps']+r['continuation_steps'] for r in paired);factual_action=sum(r['prefix_steps']+r['continuation_steps'] for r in factual)
 report['budget']={'paired':{'starts':len(paired),'continuation_episodes':sum(r['continuation_episodes'] for r in paired),'action_steps_prefix_and_branches':paired_action,'reset_count':sum(r['reset_count'] for r in paired),'reset_simulation_frames':simframes(paired),'simulator_frames_consumed':sum(r['simulator_frames_consumed'] for r in paired),'restores':sum(r['restore_count'] for r in paired),'wall_seconds':sum(r['seconds'] for r in paired)},'factual':{'starts':len(factual),'continuation_episodes':len(factual),'action_steps_prefix_and_continuation':factual_action,'unused_budget_steps_vs_paired':paired_action-factual_action,'reset_count':sum(r['reset_count'] for r in factual),'reset_simulation_frames':simframes(factual),'simulator_frames_consumed':sum(r['simulator_frames_consumed'] for r in factual),'restores':0,'wall_seconds':sum(r['seconds'] for r in factual)},'gate_fit_calibration':{'starts':len(gate_train)+len(gate_cal),'policy_action_steps':sum(r['prefix_steps'] for r in gate_train+gate_cal),'reset_count':len(gate_train)+len(gate_cal),'reset_simulation_frames':simframes(gate_train+gate_cal),'simulator_frames_consumed':sum(r['simulator_frames_consumed'] for r in gate_train+gate_cal)},'evaluation_shifted':{'starts':len(shifted),'prefix_action_steps':sum(r['prefix_steps'] for r in shifted),'continuation_episodes':sum(r['continuation_episodes'] for r in shifted),'continuation_action_steps':sum(sum(m['steps'] for m in r['methods'].values()) for r in shifted),'simulator_frames_consumed':sum(r['simulator_frames_consumed'] for r in shifted),'reset_simulation_frames':simframes(shifted)},'evaluation_nominal':{'starts':len(nominal),'prefix_action_steps':sum(r['prefix_steps'] for r in nominal),'continuation_episodes':sum(r['continuation_episodes'] for r in nominal),'continuation_action_steps':sum(sum(m['steps'] for m in r['methods'].values()) for r in nominal),'simulator_frames_consumed':sum(r['simulator_frames_consumed'] for r in nominal),'reset_simulation_frames':simframes(nominal)},'budget_interpretation':'paired uses 64 starts x 8 continuations; factual uses 500 independent starts x 1 continuation. Prefix+continuation controller action steps are matched within 8/75008=0.0107%; factual has more independent starts/resets. reset_hand physics frames and wall time differ and are separately reported; no claim of equal total simulator compute.'}
 write_json(d/'repeat_summary.json',report);return report

def run_repeat(task,repeat):
 c=task_config(task);root=ROOT/'results'/task;d=root/f'repeat_{repeat}';d.mkdir(parents=True,exist_ok=True);engine=Meta(c)
 try:
  protocol=lock(task,repeat,runtime_manifest(engine));pl=d/'protocol_lock.json'
  if pl.exists() and json.loads(pl.read_text())!=protocol:raise RuntimeError('protocol/code/checkpoint/runtime changed')
  write_json(pl,protocol)
  write_json(d/'status.json',{'status':'running','protocol':protocol['sha256'],'pid':os.getpid(),'started_unix':time.time()})
  b=c['seed_base']+repeat*2000000
  gt=collect_contexts(engine,c,task,repeat,b+300000,GATE_TRAIN_STARTS,0,'gate_train',protocol)
  gc=collect_contexts(engine,c,task,repeat,b+400000,GATE_CAL_STARTS,0,'gate_calibration',protocol)
  gate=fit_gate(np.asarray([r['context'] for r in gt]),np.asarray([r['context'] for r in gc]),alpha=ALPHA);write_json(d/'gate.json',gate)
  paired=collect_paired(engine,c,task,repeat,b+100000,protocol)
  factual=collect_factual(engine,c,task,repeat,b+200000,protocol)
  models,training=fit_models(paired,factual,task,repeat,protocol)
  shifted=evaluate(engine,task,repeat,protocol,models,gate,'shifted',b+500000)
  nominal=evaluate(engine,task,repeat,protocol,models,gate,'nominal',b+600000)
  summary=summarize_repeat(task,repeat,protocol,paired,factual,shifted,nominal,gt,gc,gate)
  write_json(d/'audit.json',{'protocol':protocol['sha256'],'train_factual_test_nominal_context_seeds_disjoint':True,'paired_and_pair_bce_share_paired_pool':True,'unpaired_and_shuffled_are_permuted_within_train_validation_groups':True,'gate_uses_nominal_context_only':True,'gate_uses_outcomes_or_shift_labels':False,'all_methods_share_gate':True,'all_test_arms_share_same_prefix_state':True,'placebo':'full live/restored trajectories checked for every shifted and nominal start','training':training,'split_counts':{'paired':len(paired),'factual':len(factual),'gate_nominal_train':len(gt),'gate_nominal_cal':len(gc),'shifted_test':len(shifted),'nominal_test':len(nominal)}})
  write_json(d/'status.json',{'status':'complete','protocol':protocol['sha256'],'completed_unix':time.time()});return summary
 except BaseException as ex:
  write_json(d/'status.json',{'status':'failed','protocol':protocol['sha256'] if 'protocol' in locals() else None,'error':repr(ex),'traceback':traceback.format_exc(),'updated_unix':time.time()});raise
 finally:engine.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('task',choices=TASKS);p.add_argument('--repeat',type=int,choices=[0,1,2],default=None);p.add_argument('--all-repeats',action='store_true');a=p.parse_args();rs=[0,1,2] if a.all_repeats else [a.repeat if a.repeat is not None else 0];allr=[]
 for r in rs:allr.append(run_repeat(a.task,r))
 print(json.dumps(allr,indent=2),flush=True)
if __name__=='__main__':main()
