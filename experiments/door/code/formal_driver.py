import argparse,fcntl,os,time,traceback
from common import ROOT,config,locked,read_json,write_json,digest,runtime_manifest
from engines import make
from run_task import suite

def main(repeat):
 out=ROOT/'results'/f'repeat_{repeat}';out.mkdir(parents=True,exist_ok=True)
 lock=(out/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 dev=ROOT.parent/'door_fair_retention_dev_v5'
 assert read_json(dev/'completion.json')['status']=='verified_development_complete'
 for name in ['engines.py','learning.py','run_task.py']:
  assert digest(ROOT/'code'/name)==digest(dev/'code'/name),'Algorithm differs from qualified development'
 c=config('Door');protocol=locked('Door',out);engine=None
 if (out/'status.json').exists():
  old=read_json(out/'status.json')
  if old['status']=='complete' and old['protocol']==protocol:return
 try:
  write_json(out/'status.json',dict(status='running',pid=os.getpid(),repeat=repeat,protocol=protocol,started_unix=time.time()))
  engine=make(c);runtime=runtime_manifest(engine);devruntime=read_json(dev/'results/Door/development/runtime_manifest.json')
  assert runtime['packages']==devruntime['packages']
  assert sorted(runtime['runtime_class_sources'].values())==sorted(devruntime['runtime_class_sources'].values())
  f=out/'runtime_manifest.json'
  if f.exists():assert read_json(f)==runtime
  write_json(f,runtime)
  write_json(out/'development_reference.json',dict(source=str(dev),audit_sha256=digest(dev/'audit.json'),results_sha256=digest(dev/'results.json'),config_sha256=digest(dev/'configs/Door.json')))
  suite(engine,c,out,protocol,c['adaptation_starts'],c['test_starts'],c['seed_base']+repeat*1000000,repeat)
 except BaseException as ex:
  write_json(out/'status.json',dict(status='failed',protocol=protocol,repeat=repeat,error=repr(ex),traceback=traceback.format_exc()));raise
 finally:
  if engine:engine.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repeat',type=int,choices=[0,1,2],required=True);main(p.parse_args().repeat)
