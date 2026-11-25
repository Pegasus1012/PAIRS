import random,sys,unittest
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'experiment_repairs_v2'),str(ROOT/'completion_experiments_repair_v2')]
from rng_isolation import preserve_rng
import restore_support as rs
class RepairTests(unittest.TestCase):
 def test_rng_is_preserved_even_on_exception(self):
  random.seed(7);np.random.seed(7);torch.manual_seed(7)
  expected=(random.random(),np.random.rand(),torch.rand(3))
  random.seed(7);np.random.seed(7);torch.manual_seed(7)
  @preserve_rng
  def load():
   random.random();np.random.rand(50);torch.nn.Linear(30,64)
   raise ValueError('bad checkpoint')
  with self.assertRaises(ValueError):load()
  self.assertEqual(random.random(),expected[0]);self.assertEqual(np.random.rand(),expected[1]);torch.testing.assert_close(torch.rand(3),expected[2])
 def test_actual_frozen_policy_loading_preserves_cpu_rng(self):
  sys.path[:0]=[str(ROOT/'repos/stable-worldmodel')]
  from rng_isolation import install_rng_isolation
  from stable_worldmodel.doppler import PushTResponseAdapter
  checkpoint=ROOT/'sota_diagnostics_v1/loss_dev_v1/dep0_success_only_seed0.pt'
  torch.manual_seed(9);before=torch.get_rng_state().clone()
  PushTResponseAdapter(checkpoint,device='cpu')
  self.assertFalse(torch.equal(before,torch.get_rng_state())) # reproduces actual root cause
  install_rng_isolation();torch.manual_seed(9);before=torch.get_rng_state().clone()
  PushTResponseAdapter(checkpoint,device='cpu')
  self.assertTrue(torch.equal(before,torch.get_rng_state()))
 def test_reset_prefix_replays_before_each_continuation(self):
  class Controller:
   def __init__(self,*args):pass
   def seed_history(self,h):pass
   def act(self,*args):return torch.zeros(1,4)
  class Env:
   device='cpu'
   def __init__(self):
    from types import SimpleNamespace as S
    self.agent=S(single_action_space=S(shape=(4,)),controller=S(controllers={}))
    self.value=0;self.resets=0
   def reset(self,seed):self.value=seed;self.resets+=1
   def get_agent_observation(self):return np.array([self.value])
   def step(self,a):self.value+=1;return None,None,torch.tensor([False]),torch.tensor([False]),{'success':torch.tensor([True])}
   def task_progress(self):return self.value
  class PC:
   SmithDelayController=Controller
   @staticmethod
   def force_delay(env,d):pass
   @staticmethod
   def build_prefix(env,n):env.value+=n;return np.array([env.value]),[],False
   @staticmethod
   def scalar(v):return float(v)
  e=Env();snapshot=rs.replay_prefix(e,PC,10,0,4)
  a=rs.finish(e,PC,snapshot,None,False,0,4,6)
  e.value=999
  b=rs.finish(e,PC,snapshot,None,False,0,4,6)
  self.assertEqual(a,b);self.assertEqual(e.resets,3);self.assertEqual(a[2],2)
if __name__=='__main__':unittest.main()
