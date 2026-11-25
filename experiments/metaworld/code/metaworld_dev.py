"""CPU nominal expert-data BC; frozen learned policy, separate target development."""
import argparse,copy,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common import ROOT,write_json,read_json,digest
from engines import rotate,clone,err

TASKS={'drawer-open-v2':'SawyerDrawerOpenV2Policy','button-press-v2':'SawyerButtonPressV2Policy'}

def make_env(task):
 from metaworld.envs import ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE
 e=ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE[task+'-goal-observable'](seed=801)
 e._freeze_rand_vec=False
 return e

def reset_seed(e,seed):
 # Local MetaWorld reset(seed=...) ignores its argument and uses global NumPy.
 saved=np.random.get_state();np.random.seed(seed)
 try:o,_=e.reset()
 finally:np.random.set_state(saved)
 return np.asarray(o,dtype=np.float32)

class BC(nn.Module):
 def __init__(self,dim):
  super().__init__();self.net=nn.Sequential(nn.Linear(dim,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,4),nn.Tanh())
 def forward(self,x):return self.net(x)

def train(task):
 import metaworld.policies as policies
 c=read_json(ROOT/'configs'/f'{task}.json');out=ROOT/'base_training'/task;out.mkdir(parents=True,exist_ok=True)
 cp=ROOT/'assets'/f'{task}_bc.pt'
 if (out/'complete.json').exists():
  if digest(cp)!=read_json(out/'complete.json')['sha256']:raise RuntimeError('checkpoint changed')
  return
 start=time.time();write_json(out/'status.json',{'status':'collecting_nominal_expert_demonstrations','pid':os.getpid()})
 e=make_env(task);expert=getattr(policies,TASKS[task])();obs=[];acts=[];episode_ids=[];successes=[];counts=[]
 try:
  for j in range(128):
   f=out/'demos'/f'{j:04d}.npz';f.parent.mkdir(exist_ok=True)
   if f.exists():
    with np.load(f,allow_pickle=False) as d:oo=d['obs'];aa=d['actions'];ss=bool(d['success']);n=int(d['steps'])
   else:
    o=reset_seed(e,c['seed_base']+8000000+j);oo=[];aa=[];ss=False
    for k in range(c['horizon']):
     a=np.clip(expert.get_action(o),-1,1).astype(np.float32);oo.append(o.copy());aa.append(a)
     o,_,te,tr,info=e.step(a);o=np.asarray(o,np.float32);ss|=bool(info['success'])
     if te or tr:break
    oo=np.stack(oo);aa=np.stack(aa);n=len(aa);np.savez_compressed(f,obs=oo,actions=aa,success=ss,steps=n)
   obs.append(oo);acts.append(aa);episode_ids.extend([j]*len(aa));successes.append(ss);counts.append(n)
   if j%16==15:print(task,'demos',j+1,'success',np.mean(successes),flush=True)
 finally:e.close()
 write_json(out/'status.json',{'status':'training_nominal_BC','pid':os.getpid()})
 x=np.concatenate(obs);y=np.concatenate(acts);ids=np.asarray(episode_ids);tr=np.flatnonzero(ids<112);va=np.flatnonzero(ids>=112)
 mu=x[tr].mean(0);sd=x[tr].std(0);sd[sd<1e-5]=1.;x=torch.tensor((x-mu)/sd);y=torch.tensor(y)
 torch.manual_seed(17101);torch.set_num_threads(2);model=BC(x.shape[1]);opt=torch.optim.Adam(model.parameters(),lr=3e-4)
 rng=np.random.default_rng(17101);t=time.monotonic()
 for step in range(3000):
  ix=rng.choice(tr,256);pred=model(x[ix]);loss=nn.functional.mse_loss(pred,y[ix]);opt.zero_grad();loss.backward();opt.step()
  if step%500==0:print(task,'BC step',step,'MSE',float(loss.detach()),flush=True)
 with torch.no_grad():val=float(nn.functional.mse_loss(model(x[va]),y[va]))
 payload={'state_dict':model.state_dict(),'mean':mu,'std':sd,'dim':x.shape[1]};torch.save(payload,cp)
 manifest={'task':task,'sha256':digest(cp),'source':'nominal state BC on official scripted expert demonstrations; deployed controller is frozen learned MLP','demonstration_starts':128,'demonstration_steps':sum(counts),'expert_success':float(np.mean(successes)),'train_episode_ids':list(range(112)),'validation_episode_ids':list(range(112,128)),'optimizer_steps':3000,'training_seconds':time.monotonic()-t,'wall_seconds_this_attempt':time.time()-start,'validation_action_mse':val,'selection':'fixed final iterate; independent closed-loop competence pending','seed_reset':'global NumPy controlled because installed MetaWorld reset ignores seed argument','policy_inputs':'all 39 official state/goal coordinates; no hidden rotation','joint_training':False}
 write_json(out/'complete.json',manifest);write_json(out/'status.json',{'status':'complete',**manifest});write_json(ROOT/'manifests'/f'{task}_policy.json',manifest)

class Meta:
 def __init__(self,c):
  import mujoco
  self.mj=mujoco;self.c=c;self.env=make_env(c['env_id']);self.steps=0;self.total_simulation_frames=0;self.last_reset_sim_frames=0
  original=self.env.do_simulation
  def counted_simulation(ctrl,n_frames):
   self.total_simulation_frames+=int(n_frames)
   return original(ctrl,n_frames)
  self.env.do_simulation=counted_simulation
  d=torch.load(ROOT/'assets'/c['checkpoint'],map_location='cpu',weights_only=False);self.model=BC(d['dim']);self.model.load_state_dict(d['state_dict']);self.model.eval();self.mu=d['mean'];self.std=d['std'];torch.set_num_threads(1)
  for p in self.model.parameters():p.requires_grad_(False)
 def reset(self,seed,shift):
  before=self.total_simulation_frames;self.steps=0;self.shift=shift;self.o=reset_seed(self.env,seed);self.last_reset_sim_frames=self.total_simulation_frames-before;return self.observe()
 def observe(self):return self.o.copy()
 def response(self):return self.o[:3].copy()
 def policy(self,o):
  with torch.inference_mode():return self.model(torch.tensor((o-self.mu)/self.std,dtype=torch.float32)).numpy()
 def step(self,a):
  o,_,te,tr,info=self.env.step(rotate(a,self.shift));self.steps+=1;self.o=np.asarray(o,np.float32)
  return self.observe(),bool(info['success']),bool(te or tr)
 def integration(self):
  spec=self.mj.mjtState.mjSTATE_INTEGRATION;v=np.empty(self.mj.mj_stateSize(self.env.model,spec));self.mj.mj_getState(self.env.model,self.env.data,v,spec);return v
 def audit(self):return {'integration':self.integration(),'obs':self.observe(),'prev_obs':self.env._prev_obs.copy(),'steps':self.steps}
 def capture(self):
  e=self.env;simple=(np.ndarray,np.generic,int,float,bool,str,type(None))
  attrs={k:clone(v) for k,v in vars(e).items() if isinstance(v,simple)}
  models={k:getattr(e.model,k).copy() for k in ('body_pos','body_quat','site_pos','site_quat','dof_damping','dof_frictionloss')}
  return {'state':self.integration(),'attrs':attrs,'model':models,'np_random':copy.deepcopy(e.np_random.bit_generator.state),'np_global':np.random.get_state(),'py_rng':random.getstate(),'obs':self.observe(),'step':self.steps,'shift':self.shift,'audit':self.audit()}
 def restore(self,s):
  e=self.env
  for k,v in s['model'].items():getattr(e.model,k)[...]=v
  for k,v in s['attrs'].items():setattr(e,k,clone(v))
  self.mj.mj_setState(e.model,e.data,s['state'],self.mj.mjtState.mjSTATE_INTEGRATION);self.mj.mj_forward(e.model,e.data)
  # mj_forward updates warmstart; reinstate integration fields after derived kinematics.
  self.mj.mj_setState(e.model,e.data,s['state'],self.mj.mjtState.mjSTATE_INTEGRATION)
  e.np_random.bit_generator.state=copy.deepcopy(s['np_random']);np.random.set_state(s['np_global']);random.setstate(s['py_rng']);self.o=s['obs'].copy();self.steps=s['step'];self.shift=s['shift']
  return err(s['audit'],self.audit())
 def close(self):self.env.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('task',choices=list(TASKS));a=p.parse_args()
 try:train(a.task)
 except BaseException as ex:
  write_json(ROOT/'base_training'/a.task/'status.json',{'status':'failed','error':repr(ex),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
