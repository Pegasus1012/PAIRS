"""Only complete, source-locked, trace-verified repeats become result rows."""
import csv,json,time
import numpy as np
from common import ROOT,read_json,write_json,config,seal,bootstrap,digest
from run_task import cached
from learning import choose
from engines import rotate
import torch

def task_rows(task):
 c=config(task);protocol=seal(task)['sha256'];datasets=[];budget=[];audits=[]
 qualified_runtime=read_json(ROOT/'results'/task/'development/runtime_manifest.json')
 for r in range(3):
  d=ROOT/'results'/task/f'repeat_{r}';status=read_json(d/'status.json')
  if status['status']!='complete' or status['protocol']!=protocol:raise ValueError('incomplete/protocol mismatch')
  if read_json(d/'runtime_manifest.json')!=qualified_runtime:raise ValueError('runtime differs from development qualification')
  data={kind:[cached(d/kind/f'{j:05d}.json',protocol) for j in range(c['test_starts'])] for kind in ('evaluation','nominal')}
  models={n:torch.load(d/'models'/f'{n}.pt',map_location='cpu',weights_only=False) for n in ('paired','unpaired','shuffled','factual')}
  # Recompute recorded online decisions from saved context and exact saved model.
  for values in data.values():
   for row in values:
    for n,m in models.items():
     idx,scores=choose(np.asarray(row['context'],np.float32),m)
     if idx!=row['decisions'][n]['candidate_index'] or not np.allclose(scores,row['decisions'][n]['scores'],atol=1e-6):raise ValueError('saved choice does not match learned selector')
    tracepath=d/next(iter(row['files']))
    with np.load(tracepath,allow_pickle=False) as tr:
     for n in ('frozen','paired','unpaired','shuffled','factual'):
      # Prefix success is shared; check exact episode success against observed flags.
      if bool(tr[n+'_success'].any() or row['prefix_success']) != row['methods'][n]['success']:raise ValueError('success/trace mismatch')
      angle=0 if n=='frozen' else row['decisions'][n]['angle']
      expected=np.stack([rotate(a,angle) for a in tr[n+'_policy_actions']])
      if not np.allclose(expected,tr[n+'_actions'],atol=1e-7):raise ValueError('learned correction differs from issued commands')
  # Verify collection, factual and model manifests, even on resumed completed runs.
  for kind,n in [('collection',c['adaptation_starts']),('factual',c['adaptation_starts']*(len(c['candidates'])+1))]:
   for j in range(n):
    if cached(d/kind/f'{j:05d}.json',protocol) is None:raise ValueError('missing acquisition')
  manifest=read_json(d/'models/complete.json')
  if any(digest(d/'models'/f)!=h for f,h in manifest['files'].items()):raise ValueError('model integrity failed')
  datasets.append(data);budget.append(read_json(d/'budget.json'));audits.append(read_json(d/'audit.json'))
 rows=[]
 for condition,kind in [('mixture','evaluation'),(str(c['shifts'][0]),'evaluation'),(str(c['shifts'][1]),'evaluation'),('nominal','nominal')]:
  for n in ('frozen','paired','unpaired','shuffled','factual'):
   ds=[];rates=[];rescues=0;harms=0;counts=[]
   for data in datasets:
    group=[x for x in data[kind] if condition in ('mixture','nominal') or x['shift_audit_only']==float(condition)]
    f=np.asarray([x['methods']['frozen']['success'] for x in group],bool);v=np.asarray([x['methods'][n]['success'] for x in group],bool)
    ds.append(v.astype(float)-f.astype(float));rates.append(float(v.mean()*100));counts.append(len(v));rescues+=int((v&~f).sum());harms+=int((~v&f).sum())
   rows.append({'task':task,'shift':condition,'method':n,'protocol':protocol,'per_repeat_success':rates,'per_repeat_n':counts,'mean':float(np.mean(rates)),'sd':float(np.std(rates,ddof=1)),'gain_pp':100*float(np.mean([x.mean() for x in ds])),'gain_ci95':bootstrap(ds),'rescues':rescues,'harms':harms,'main_table_eligible':True,'metric':c['primary_metric']})
 return rows,{'protocol':protocol,'repeats':audits,'decisions_recomputed':True,'raw_files_hash_verified':True},budget

def main():
 results=[];audit={};budgets={};states={}
 for task in ('Door','PickCube-v1','StackCube-v1','PegInsertionSide-v1'):
  try:
   rr,aa,bb=task_rows(task);results+=rr;audit[task]=aa;budgets[task]=bb;states[task]='complete_and_verified'
  except (FileNotFoundError,ValueError,RuntimeError) as ex:states[task]={'status':'not_reportable','reason':str(ex)}
 report={'results':results,'task_status':states,'budgets':budgets,'task_average':None,'generated_unix':time.time()};write_json(ROOT/'results.json',report);write_json(ROOT/'audit.json',{'completed_task_audits':audit,'task_status':states,'historical_door_audit':'door_history/audit.json','gpu_formal_tasks_verified':[t for t in audit if t!='Door']})
 with (ROOT/'results.csv').open('w') as f:
  fields=list(results[0]) if results else ['task','shift','method','mean','sd','gain_pp','gain_ci95','protocol']
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(results)
 rows=['% Generated only from three complete audited independent repeats. No pooled task mean.\n']
 for x in results:
  if x['shift']=='mixture':rows.append(f"{x['task']} & {x['method']} & ${x['mean']:.1f}\\pm{x['sd']:.1f}$ & {x['gain_pp']:+.1f} & [{x['gain_ci95'][0]:.1f}, {x['gain_ci95'][1]:.1f}] \\\\\n")
 (ROOT/'main_table_rows.tex').write_text(''.join(rows));print(json.dumps(states,indent=2))
if __name__=='__main__':main()
