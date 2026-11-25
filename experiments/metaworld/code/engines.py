"""Frozen policies. Audit state and hidden shift never enter the adapter context."""
import copy, random, sys, time
import numpy as np
from common import ROOT

def arr(x):
 if hasattr(x,'detach'):return x.detach().cpu().numpy().copy()
 return np.asarray(x).copy()
def clone(x):
 if hasattr(x,'detach'):return x.detach().clone()
 if isinstance(x,dict):return {k:clone(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return type(x)(clone(v) for v in x)
 return copy.deepcopy(x)
def flat(x):
 if isinstance(x,dict):
  return np.concatenate([flat(x[k]) for k in sorted(x)]) if x else np.zeros(0)
 if isinstance(x,(tuple,list)):return np.concatenate([flat(v) for v in x]) if x else np.zeros(0)
 return arr(x).reshape(-1).astype(np.float64)
def err(a,b):
 aa,bb=flat(a),flat(b)
 if aa.shape!=bb.shape or not np.isfinite(aa).all() or not np.isfinite(bb).all():raise RuntimeError('invalid/nonfinite restored state')
 return float(np.max(np.abs(aa-bb))) if aa.size else 0.
def rotate(a,angle):
 # Radial rescale avoids independent coordinate clipping during correction.
 out=np.asarray(a,dtype=np.float32).copy();t=np.deg2rad(angle);x,y=out[0:2].copy()
 out[0]=np.cos(t)*x-np.sin(t)*y;out[1]=np.sin(t)*x+np.cos(t)*y
 peak=max(1.,float(np.abs(out[:2]).max()));out[:2]/=peak
 return np.clip(out,-1.,1.)

class Door:
 def __init__(self,c):
  sys.path.insert(0,str(ROOT/'vendor'))
  from task_causal_bench.robosuite import DoorHiddenHingeEnv
  self.env=DoorHiddenHingeEnv(expose_audit_info=False,horizon=c['horizon']);self.c=c;self.steps=0
 def reset(self,seed,shift):
  o,_=self.env.reset(seed=seed);self.env._hidden_response=1.+shift/70.;self.env._apply_hidden_mechanism();self.steps=0
  return self.observe()
 def observe(self):return self.env.get_agent_observation()
 def policy(self,o):
  a=np.zeros(self.env.action_space.shape,np.float32);a[-1]=-1.
  a[:3]=np.clip(self.env.official_env._gripper_to_handle/.05,-1,1) if self.steps<20 else [-.3,1.,-.5]
  return a
 def response(self):return self.observe()
 def step(self,a):
  o,_,te,tr,i=self.env.step(a);self.steps+=1
  return np.asarray(o),bool(i['success']),bool(te or tr)
 def capture(self):
  s=self.env.capture_counterfactual_state()
  return {'native':s,'step':self.steps,'obs':self.observe(),'audit':self.audit()}
 def audit(self):
  e=self.env;d=e.official_env.sim.data
  return {'qpos':d.qpos.copy(),'qvel':d.qvel.copy(),'act':d.act.copy(),'ctrl':d.ctrl.copy(),'warmstart':d.qacc_warmstart.copy(),'obs':self.observe()}
 def restore(self,s):
  self.env.restore_counterfactual_state(s['native']);self.steps=s['step']
  return err(s['audit'],self.audit())
 def close(self):self.env.close()

class Mani:
 def __init__(self,c):
  import torch,gymnasium as gym,mani_skill.envs
  if c['env_id']=='StackPyramid-v1':
   from register_extra import register
   register()
  self.torch=torch;self.c=c;self.steps=0
  self.env=gym.make(c['env_id'],obs_mode='state',control_mode='pd_ee_delta_pose',render_mode=None,sim_backend='physx_cuda',num_envs=1,reconfiguration_freq=1).unwrapped
  self.device=self.env.device
  state=torch.load(ROOT/'assets'/c['checkpoint'],map_location='cpu',weights_only=True)
  self.actor=torch.nn.Sequential(torch.nn.Linear(state['actor_mean.0.weight'].shape[1],256),torch.nn.Tanh(),torch.nn.Linear(256,256),torch.nn.Tanh(),torch.nn.Linear(256,256),torch.nn.Tanh(),torch.nn.Linear(256,state['actor_mean.6.weight'].shape[0])).to(self.device)
  self.actor.load_state_dict({k[len('actor_mean.'):]:v for k,v in state.items() if k.startswith('actor_mean.')},strict=True);self.actor.eval()
  self.bc_mean=state.get('bc_mean');self.bc_std=state.get('bc_std')
  for p in self.actor.parameters():p.requires_grad_(False)
  if state['actor_mean.6.weight'].shape[0]!=7:raise RuntimeError('Expected 7D pose+gripper action')
 def reset(self,seed,shift):
  self.shift=shift;self.steps=0;self.queue=[]
  o,_=self.env.reset(seed=seed);return arr(o).reshape(-1)
 def observe(self):return arr(self.env.get_obs()).reshape(-1)
 def response(self):return arr(self.env.agent.tcp.pose.p).reshape(-1)
 def policy(self,o):
  if self.bc_mean is not None:o=(o-self.bc_mean.numpy())/self.bc_std.numpy()
  with self.torch.inference_mode():return arr(self.actor(self.torch.as_tensor(o,dtype=self.torch.float32,device=self.device)[None]))[0].clip(-1,1)
 def step(self,a):
  # Shift affects translation only; orientation/gripper commands are unchanged.
  effective=rotate(a,self.shift)
  o,_,te,tr,i=self.env.step(self.torch.as_tensor(effective,device=self.device)[None]);self.steps+=1
  return arr(o).reshape(-1),bool(arr(i['success']).item()),bool(arr(te).item() or arr(tr).item())
 def buffers(self):
  result={}
  for name,c in self.env.agent.controller.controllers.items():
   v={k:clone(x) for k,x in vars(c).items() if isinstance(x,self.torch.Tensor) or k=='_step'}
   if getattr(c,'_target_pose',None) is not None:v['_target_pose_raw']=clone(c._target_pose.raw_pose)
   result[name]=v
  return result
 def audit(self):
  return {'sim':clone(self.env.get_state_dict()),'buffers':self.buffers(),'qf':clone(self.env.agent.robot.get_qf()),'elapsed':clone(self.env._elapsed_steps),'obs':self.observe()}
 def capture(self):
  e=self.env;t=self.torch
  return {'native':clone(e.get_state_dict()),'controller':clone(e.agent.controller.get_state()),'buffers':self.buffers(),'qf':clone(e.agent.robot.get_qf()),'elapsed':clone(e._elapsed_steps),'step':self.steps,'shift':self.shift,'queue':clone(self.queue),'rng':{k:copy.deepcopy(getattr(e,k)) for k in ('_episode_rng','_batched_episode_rng','_main_rng','_batched_main_rng') if hasattr(e,k)},'np_rng':np.random.get_state(),'py_rng':random.getstate(),'torch_rng':t.get_rng_state(),'cuda_rng':t.cuda.get_rng_state_all(),'obs':self.observe(),'audit':self.audit()}
 def restore(self,s):
  e=self.env;t=self.torch
  e.set_state_dict(clone(s['native']));e.agent.controller.set_state(clone(s['controller']))
  for name,vs in s['buffers'].items():
   c=e.agent.controller.controllers[name]
   for k,v in vs.items():
    if k=='_target_pose_raw':
     from mani_skill.utils.structs.pose import Pose
     c._target_pose=Pose.create(clone(v))
    else:setattr(c,k,clone(v))
   if getattr(c,'_target_qpos',None) is not None:c.set_drive_targets(c._target_qpos)
  e.agent.robot.set_qf(clone(s['qf']));e._elapsed_steps=clone(s['elapsed']);self.steps=s['step'];self.shift=s['shift'];self.queue=clone(s['queue'])
  for k,v in s['rng'].items():setattr(e,k,copy.deepcopy(v))
  np.random.set_state(s['np_rng']);random.setstate(s['py_rng']);t.set_rng_state(s['torch_rng']);t.cuda.set_rng_state_all(s['cuda_rng'])
  e.scene._gpu_apply_all();e.scene.px.gpu_update_articulation_kinematics();e.scene._gpu_fetch_all()
  return err(s['audit'],self.audit())
 def close(self):self.env.close()

def make(c):
 if c['env_id'] in ('drawer-open-v2','button-press-v2'):
  from metaworld_dev import Meta
  return Meta(c)
 return Door(c) if c['env_id']=='Door' else Mani(c)
def prefix(engine,seed,shift):
 o=engine.reset(seed,shift);rows=[];success=False;actions=[];obs=[o.copy()]
 for _ in range(engine.c['prefix_steps']):
  before=engine.response();a=engine.policy(o);o,s,done=engine.step(a);after=engine.response();rows.append(np.r_[a,after-before]);actions.append(a);obs.append(o.copy());success|=s
  if done:raise RuntimeError('prefix ended early')
 snapshot=engine.capture()
 # Align the last prefix observation with canonical simulator-derived state.
 rows[-1]=np.r_[actions[-1],engine.response()-before];obs[-1]=snapshot['obs'].copy()
 return np.concatenate(rows).astype(np.float32),snapshot,success,np.stack(actions),np.stack(obs)
def finish(engine,snapshot,correction,success,restore_state=True):
 start=time.monotonic();error=engine.restore(snapshot) if restore_state else err(snapshot['audit'],engine.audit())
 if error>engine.c['state_atol']:raise RuntimeError(f'restore state error {error}')
 o=engine.observe();observations=[o.copy()];actions=[];policy_actions=[];flags=[];last=success
 while engine.steps<engine.c['horizon']:
  raw=engine.policy(o);a=rotate(raw,correction);o,last,done=engine.step(a);success|=last;observations.append(o.copy());actions.append(a);policy_actions.append(raw);flags.append(last)
  if done:break
 return {'success':bool(success),'terminal_success':bool(last),'steps':len(actions),'restore_error':error,'seconds':time.monotonic()-start}, {'obs':np.stack(observations),'actions':np.stack(actions),'policy_actions':np.stack(policy_actions),'success':np.asarray(flags,bool),'snapshot_audit_state':flat(snapshot['audit'])}
def check_placebo(a,b,ta,tb,c):
 if a['success']!=b['success'] or a['terminal_success']!=b['terminal_success']:raise RuntimeError('identical-action terminal placebo failed')
 for k in ('obs','actions'):
  if err(ta[k],tb[k])>c['trajectory_atol']:raise RuntimeError(f'identical-action {k} trajectory placebo failed')
 if not np.array_equal(ta['success'],tb['success']):raise RuntimeError('identical-action per-step success placebo failed')
