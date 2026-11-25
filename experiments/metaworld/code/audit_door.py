"""Read-only historical numeric audit; no simulator imports or provenance inference."""
import ast, csv, hashlib, json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]; L=P.parent

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 src=L/'door_doppler_closed_loop.py'
 tree=ast.parse(src.read_text()); funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('fit_model','choose')]
 ns={'np':np};exec(compile(ast.Module(body=funcs,type_ignores=[]),str(src),'exec'),ns)
 repeats=[]; hashes={}; issues=[]; all_diffs={n:[] for n in ('frozen','paired','unpaired','shuffled')}
 for r in range(3):
  d=L/'runs/door_doppler_formal_v1'/f'repeat_{r}'
  c=dict(np.load(d/'collection.npz',allow_pickle=False)); e=dict(np.load(d/'evaluation.npz',allow_pickle=False)); s=json.loads((d/'summary.json').read_text())
  assert len(c['seeds'])==128 and len(e['seeds'])==100
  assert len(set(c['seeds'])&set(e['seeds']))==0
  assert np.array_equal(c['placebo_outcomes'],c['outcomes'][:,np.flatnonzero(np.isclose(c['candidates'],1))[0]])
  ids={};fits={}
  for i,n in enumerate(('paired','unpaired','shuffled')):
   model=dict(np.load(d/'adapters'/f'{n}.npz',allow_pickle=False)); seed=41031+r+i
   ref=ns['fit_model'](c['features'].astype(np.float64),c['outcomes'],n,seed,1.)
   fits[n]={k:float(np.max(np.abs(ref[k]-model[k]))) for k in ('weights','mean','std')}
   assert max(fits[n].values())<1e-5
   rng=np.random.default_rng(seed)
   if n=='unpaired':rng.permutation(128)
   elif n=='shuffled':
    for row in c['outcomes'].astype(float):rng.shuffle(row)
   split=rng.permutation(128); ids[n]={'seed':seed,'train':split[:102].tolist(),'validation':split[102:].tolist()}
  out={'repeat':r,'model_refit_max_errors':fits,'splits':ids,'methods':{}}
  f=e['frozen_successes'].astype(bool)
  for n in all_diffs:
   v=e[n+'_successes'].astype(bool); pct=100*float(v.mean())
   assert abs(pct-s['aggregate'][n]['success_percent'])<1e-8
   out['methods'][n]={'success_percent':pct,'rescues':int((v&~f).sum()),'harms':int((~v&f).sum())}
   all_diffs[n].append(v.astype(float)-f.astype(float))
  repeats.append(out)
  for file in d.rglob('*'):
   if file.is_file():hashes[str(file)]=sha(file)
  np.savez_compressed(P/'door_history'/f'raw_repeat_{r}.npz',**{**{'collection_'+k:v for k,v in c.items()},**{'evaluation_'+k:v for k,v in e.items()}})
 rows=[]
 for n,ds in all_diffs.items():
  rates=[x['methods'][n]['success_percent'] for x in repeats]; rng=np.random.default_rng(20261108)
  boots=[]
  for _ in range(20000):
   dep=rng.integers(0,3,3); boots.append(100*np.mean([ds[j][rng.integers(0,100,100)].mean() for j in dep]))
  row={'task':'robosuite Door','protocol':'historical_v1_numeric_only_provenance_unverified','method':n,'per_repeat':rates,'mean':float(np.mean(rates)),'sd':float(np.std(rates,ddof=1)),'gain_pp':100*float(np.mean(ds)),'gain_ci95':np.quantile(boots,[.025,.975]).tolist(),'rescues':sum(x['methods'][n]['rescues'] for x in repeats),'harms':sum(x['methods'][n]['harms'] for x in repeats),'main_table_eligible':False}
  rows.append(row)
 issues=['No run-time source snapshot/hash or immutable commit was found in historical repeat artifacts; current source is not historical proof.', 'Evaluation saves choices and successes but not response features or executed action traces; online choice/execution consistency cannot be independently recomputed.', 'Collection placebo records terminal success only, not full transition equality.', 'Control variants use different training RNG seeds and validation splits.', 'No nominal retention or same-budget factual arm; actual environment-step and timing costs not saved.']
 audit={'numeric_summary_matches_raw':True,'collection_test_seeds_disjoint':True,'collection_terminal_placebo':True,'current_code_refits_saved_models':True,'historical_source_provenance':'unverified','historical_restore_full_state':'unverified','historical_no_hidden_parameter_input':'current code uses before/action/delta only; historical execution unverified','current_shift':'xy command rotation -42/+42 degrees, fixed hinge friction/damping; NOT hinge friction shift','main_table_eligible':False,'limitations':issues,'repeats':repeats}
 (P/'door_history/audit.json').write_text(json.dumps(audit,indent=2)+'\n');(P/'door_history/results.json').write_text(json.dumps(rows,indent=2)+'\n');(P/'manifests/door_history_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
 with (P/'door_history/results.csv').open('w') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 (P/'door_history/rows.tex').write_text('% NOT FOR MAIN TABLE: historical source/restore/execution provenance unverified.\n'+''.join('% Door / '+x['method']+f" & ${x['mean']:.1f}\\pm{x['sd']:.1f}$ & {x['gain_pp']:+.1f} \\\\\n" for x in rows))
 print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
