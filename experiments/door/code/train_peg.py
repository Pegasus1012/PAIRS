"""Nominal PPO only, separate costs and provenance from target adaptation."""
import json,os,subprocess,sys,time
from pathlib import Path
from common import ROOT,MOTION,digest,write_json,read_json

def main():
 out=ROOT/'base_training/PegInsertionSide-v1';out.mkdir(parents=True,exist_ok=True)
 cp=ROOT/'assets/PegInsertionSide-v1_pose.pt';done=out/'complete.json'
 if done.exists():
  if digest(cp)!=read_json(done)['checkpoint_sha256']:raise RuntimeError('base checkpoint changed')
  return
 cmd=[sys.executable,'-u',str(ROOT/'vendor/ppo.py'),'--env-id=PegInsertionSide-v1','--control-mode=pd_ee_delta_pose','--num-envs=1024','--num-eval-envs=16','--update-epochs=8','--num-minibatches=32','--total-timesteps=250000000','--num-steps=100','--num-eval-steps=100','--eval-freq=25','--seed=17011','--exp-name=peg_nominal_pose','--no-capture-video','--resume-state='+str(out/'resume.pt')]
 lock={'command':cmd,'source_sha256':digest(ROOT/'vendor/ppo.py'),'source':'local official ManiSkill PPO with isolated optimizer-resume/logging patch','adaptation_data_used':False,'selection':'fixed final iterate, 250M requested nominal transitions; not selected by target test success','resume':'optimizer and weights resumed with fresh nominal rollout; not bitwise simulator continuation'}
 lp=out/'training_lock.json'
 if lp.exists() and read_json(lp)!=lock:raise RuntimeError('nominal training protocol changed')
 write_json(lp,lock);start=time.time();write_json(out/'status.json',{'status':'running','pid':os.getpid(),'started_unix':start})
 with (out/'train.log').open('a') as f:r=subprocess.run(cmd,cwd=out,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:
  write_json(out/'status.json',{'status':'failed','returncode':r.returncode,'wall_seconds_this_attempt':time.time()-start});raise SystemExit(r.returncode)
 src=out/'runs/peg_nominal_pose/final_ckpt.pt'
 cp.write_bytes(src.read_bytes())
 progress=[json.loads(s) for s in (out/'resume.pt.progress.jsonl').read_text().splitlines() if s.strip()]
 report={'checkpoint_sha256':digest(cp),'checkpoint':str(cp),'source':str(src),'observed_completed_rollout_steps_all_attempts':sum(x['rollout_steps'] for x in progress),'last_optimizer_global_step':progress[-1]['global_step'],'wall_seconds_last_attempt':time.time()-start,'cost_limitations':'Evaluation steps and interrupted partial rollouts not included in observed_completed_rollout_steps; train.log preserves nominal eval counts.','nominal_competence':'pending independent development gate'}
 write_json(ROOT/'manifests/PegInsertionSide-v1_pose_source.json',report);write_json(done,report);write_json(out/'status.json',{'status':'complete',**report})
if __name__=='__main__':main()
