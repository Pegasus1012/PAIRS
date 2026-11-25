"""Regression checks of acquisition, actual continuation budgets, controls and cache safety."""
import tempfile,unittest
from pathlib import Path
import numpy as np
from common import config
from engines import clone,err,rotate,check_placebo
from run_task import collect,fit,evaluate,budget,cached
from learning import train,choose

class Toy:
 def __init__(self,c):self.c=c;self.steps=0;self.restores=0
 def reset(self,seed,shift):self.x=np.zeros(2,np.float32);self.steps=0;self.shift=shift;return self.observe()
 def observe(self):return self.x.copy()
 def response(self):return self.x.copy()
 def policy(self,o):return np.asarray([.3,.1],np.float32)
 def step(self,a):self.x+=rotate(a,self.shift);self.steps+=1;return self.observe(),bool(self.x[0]>.3),False
 def audit(self):return {'state':self.x.copy(),'steps':self.steps}
 def capture(self):return {'x':self.x.copy(),'step':self.steps,'obs':self.observe(),'audit':self.audit()}
 def restore(self,s):self.x=s['x'].copy();self.steps=s['step'];self.restores+=1;return err(s['audit'],self.audit())

class ProtocolTests(unittest.TestCase):
 def test_collection_resume_costs_and_corruption(self):
  c=config('PickCube-v1');c.update(prefix_steps=1,horizon=3,optimizer_steps=8)
  with tempfile.TemporaryDirectory() as tmp:
   d=Path(tmp);e=Toy(c);pool,factual=collect(e,c,d,'fixture',4,10000,0)
   self.assertEqual(e.restores,4*7);self.assertEqual(len(factual),32)
   m=fit(pool,factual,c,d,'fixture',99);ev=evaluate(e,c,d,'fixture',m,2,30000)
   b=budget(pool,factual,ev,ev);self.assertEqual(b['adaptation_paired']['continuation_steps'],4*8*2);self.assertEqual(b['adaptation_factual']['restore_count'],0)
   count=e.restores;collect(e,c,d,'fixture',4,10000,0);self.assertEqual(count,e.restores)
   f=d/next(iter(pool[0]['files']));f.write_bytes(b'corrupted')
   with self.assertRaises(RuntimeError):cached(d/'collection/00000.json','fixture')
 def test_placebo_detects_matching_success_but_wrong_trajectory(self):
  a={'success':True,'terminal_success':True};ta={'obs':np.zeros((2,2)),'actions':np.zeros((1,2)),'success':np.ones(1,bool)};tb=clone(ta);tb['obs'][1,0]=1
  with self.assertRaises(RuntimeError):check_placebo(a,a,ta,tb,config('Door'))
 def test_pair_and_factual_learn_context_without_hidden_field(self):
  rng=np.random.default_rng(4);x=rng.normal(size=(80,2)).astype(np.float32);y=np.stack([x[:,0]<0,x[:,0]>=0],1)
  pool=[{'context':a.tolist(),'outcomes':[{'success':bool(t)} for t in b],'shift_audit_only':'DO_NOT_USE'} for a,b in zip(x,y)]
  factual=[{'context':a.tolist(),'candidate_index':j,'outcome':{'success':bool(b[j])},'shift_audit_only':'DO_NOT_USE'} for a,b in zip(x,y) for j in range(2)]
  c=config('Door');c['candidates']=[-30,30];c['optimizer_steps']=300
  with tempfile.TemporaryDirectory() as tmp:
   m,r=train(pool,factual,c,Path(tmp),17)
   test=rng.normal(size=(100,2)).astype(np.float32)
   for method in ('paired','factual'):
    acc=np.mean([choose(v,m[method])[0]==int(v[0]>=0) for v in test]);self.assertGreater(acc,.9)
if __name__=='__main__':unittest.main()
