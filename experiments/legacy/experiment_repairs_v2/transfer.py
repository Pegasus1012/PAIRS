"""Fresh transfer version: RNG-isolated adapter construction; strict prefix gate."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'completion_experiments_repair_v2'),str(ROOT)]
import final_evidence as f

def main(a):
 a.out.mkdir(parents=True,exist_ok=True)
 original=list(f.SOURCES);sources=[]
 for dep,name in enumerate(original):
  row=f.load_npz(ROOT/'runs'/name/'manifests/train.npz')
  # Fixed first two TRAIN starts: never select qualification cases by success.
  n=len(row['selection_indices']);p=a.out/f'gate_sources/dep{dep}/manifests/test_seed0.npz'
  p.parent.mkdir(parents=True,exist_ok=True)
  data={k:v[:2] if v.ndim and len(v)==n else v for k,v in row.items()}
  if p.exists():
   if any(not np.array_equal(v,f.load_npz(p)[k]) for k,v in data.items()):raise ValueError('gate manifest drift')
  else:np.savez(p,**data)
  sources.append(str(p.parent.parent))
 gate=a.out/'prefix_gate'
 try:
  f.write_json(a.out/'status.json',dict(status='running',phase='prefix_gate'))
  f.SOURCES=sources
  f.run_transfer(argparse.Namespace(out=gate,prepare_only=False,python=a.python,gpus=a.gpus))
  f.write_json(gate/'status.json',dict(status='complete',passed=True,scope='12 per method across nominal/shifted training starts; strict paired context check'))
  f.SOURCES=original
  f.write_json(a.out/'status.json',dict(status='running',phase='formal_transfer'))
  f.run_transfer(a)
  f.write_json(a.out/'status.json',dict(status='complete'))
 except Exception as e:
  f.write_json(a.out/'status.json',dict(status='failed',reason=str(e)));raise
 finally:f.SOURCES=original
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'sota_diagnostics_v1/cjepa_success_only_v2');p.add_argument('--python',type=Path,default=ROOT/'envs/lewm-clean/bin/python');p.add_argument('--gpus',type=int,nargs='+',default=[0,1,2,3]);a=p.parse_args();a.prepare_only=False;main(a)
