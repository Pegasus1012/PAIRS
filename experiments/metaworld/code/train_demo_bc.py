"""Official nominal action-converted demonstrations -> common frozen state MLP."""
import argparse,json,shutil,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import h5py,torch
from torch import nn
from common import ROOT,write_json,read_json,digest

def main(task):
 out=ROOT/'base_training'/task;out.mkdir(parents=True,exist_ok=True);start=time.time()
 cp=ROOT/'assets'/f'{task}_pose.pt';complete=out/'complete.json'
 if complete.exists():
  if digest(cp)!=read_json(complete)['sha256']:raise ValueError('BC checkpoint changed')
  return
 # Isolated input copies prevent replay output from modifying the raw downloaded archive.
 replay=out/'converted';replay.mkdir(exist_ok=True)
 for name in ('trajectory.h5','trajectory.json'):
  dst=replay/name
  if not dst.exists():shutil.copy2(ROOT/'assets'/task/name,dst)
 cmd=[sys.executable,'-u',str(ROOT/'code/replay_extra.py'),'--traj-path',str(replay/'trajectory.h5'),'--sim-backend','physx_cpu','--obs-mode','state','--target-control-mode','pd_ee_delta_pose','--count','256','--num-envs','1','--save-traj','--reward-mode','sparse']
 lock={'source_sha256':digest(ROOT/'assets'/task/'trajectory.h5'),'metadata_sha256':digest(ROOT/'assets'/task/'trajectory.json'),'requested_episodes':256,'conversion_command':cmd,'method':'state BC 3x256 tanh MLP, 10000 optimizer steps, final iterate','selection':'first 256 source episodes only, successful action-converted demonstrations; no target development/test information'}
 if (out/'training_lock.json').exists() and read_json(out/'training_lock.json')!=lock:raise ValueError('base BC protocol changed')
 write_json(out/'training_lock.json',lock)
 if not (out/'replay_complete.json').exists():
  # A failed prior replay output must never count as a completed conversion.
  for f in replay.glob('trajectory.state.*'):
   if f.is_file():f.rename(f.with_name(f.name+f'.failed_attempt.{time.time_ns()}'))
  write_json(out/'status.json',{'status':'converting_official_nominal_demonstrations','command':cmd})
  with (out/'replay.log').open('a') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:raise RuntimeError(f'official replay failed {r.returncode}; see {out}/replay.log')
  files=list(replay.glob('trajectory.state.pd_ee_delta_pose.physx_cpu.h5'))
  if len(files)!=1:raise RuntimeError('expected converted state/pose/CPU file missing')
  write_json(out/'replay_complete.json',{'file':str(files[0]),'sha256':digest(files[0]),'metadata_sha256':digest(files[0].with_suffix('.json'))})
 rec=read_json(out/'replay_complete.json');file=Path(rec['file'])
 if digest(file)!=rec['sha256']:raise ValueError('replay changed')
 meta=read_json(file.with_suffix('.json'));episodes=meta['episodes']
 if len(episodes)<64:raise RuntimeError(f'only {len(episodes)} successful converted demos; no adequate nominal BC data')
 xx=[];yy=[];ids=[]
 with h5py.File(file,'r') as h:
  for i,ep in enumerate(episodes):
   g=h[f"traj_{ep['episode_id']}"];a=g['actions'][:];o=g['obs'][:]
   if o.ndim!=2 or a.ndim!=2 or a.shape[1]!=7 or len(o)!=len(a)+1:raise ValueError('unexpected converted data dimensions')
   xx.append(o[:-1]);yy.append(a);ids.extend([i]*len(a))
 x=np.concatenate(xx).astype(np.float32);y=np.concatenate(yy).astype(np.float32);ids=np.asarray(ids);cut=int(.875*len(episodes));tr=np.flatnonzero(ids<cut);va=np.flatnonzero(ids>=cut)
 mean=x[tr].mean(0);std=x[tr].std(0);std[std<1e-6]=1
 device='cuda' if torch.cuda.is_available() else 'cpu';torch.manual_seed(18071);torch.set_num_threads(2)
 net=nn.Sequential(nn.Linear(x.shape[1],256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,7)).to(device)
 tx=torch.tensor((x-mean)/std,device=device);ty=torch.tensor(y,device=device);opt=torch.optim.Adam(net.parameters(),lr=3e-4);rng=np.random.default_rng(18071)
 write_json(out/'status.json',{'status':'training_nominal_BC','converted_successful_episodes':len(episodes)})
 t=time.monotonic()
 for step in range(10000):
  ix=rng.choice(tr,512);loss=nn.functional.mse_loss(net(tx[ix]),ty[ix]);opt.zero_grad();loss.backward();opt.step()
  if step%1000==0:print(task,'BC',step,float(loss.detach()),flush=True)
 with torch.no_grad():val=float(nn.functional.mse_loss(net(tx[va]),ty[va]))
 state={'actor_mean.'+k:v.detach().cpu() for k,v in net.state_dict().items()};state.update(bc_mean=torch.tensor(mean),bc_std=torch.tensor(std));torch.save(state,cp)
 result={'sha256':digest(cp),'policy':'common state MLP BC from official nominal motion-planning demonstrations, action-converted by actual simulator execution','source':lock,'converted_successful_episodes':len(episodes),'nominal_training_transitions':len(tr),'nominal_validation_transitions':len(va),'train_episode_ids':[ep['episode_id'] for ep in episodes[:cut]],'validation_episode_ids':[ep['episode_id'] for ep in episodes[cut:]],'validation_action_mse':val,'optimizer_steps':10000,'training_seconds':time.monotonic()-t,'wall_seconds_this_attempt':time.time()-start,'competence_verified':False,'cost_limit':'Replay interaction counts available in replay metadata/log; unsuccessful conversion steps not fully instrumented, not counted as adaptation'}
 write_json(complete,result);write_json(out/'status.json',{'status':'complete',**result});write_json(ROOT/'manifests'/f'{task}_pose_source.json',result)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('task',choices=['PlugCharger-v1','StackPyramid-v1']);a=p.parse_args()
 try:main(a.task)
 except BaseException as e:write_json(ROOT/'base_training'/a.task/'status.json',{'status':'failed','error':repr(e),'traceback':traceback.format_exc()});raise
