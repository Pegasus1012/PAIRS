"""Pinned-source asset inventory; does not infer competence from checkpoint presence."""
import concurrent.futures,json,urllib.request,zipfile,hashlib,time
from common import ROOT,read_json,write_json,digest
TASKS=['PlugCharger-v1','StackPyramid-v1']
def download(t):
 rev=read_json(ROOT/'manifests/huggingface_revision.json')['revision'];files={}
 for name in ('trajectory.json','trajectory.h5'):
  rel=f'demos/{t}/motionplanning/{name}';u=f'https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/resolve/{rev}/{rel}'
  p=ROOT/'assets'/t/name;p.parent.mkdir(exist_ok=True)
  if not p.exists():
   with urllib.request.urlopen(u,timeout=60) as response,p.with_suffix('.tmp').open('wb') as f:
    while True:
     b=response.read(1048576)
     if not b:break
     f.write(b)
   p.with_suffix('.tmp').replace(p)
  files[name]={'url':u,'sha256':digest(p),'bytes':p.stat().st_size}
 metadata=read_json(ROOT/'assets'/t/'trajectory.json')
 report={'task':t,'files':files,'metadata':{k:v for k,v in metadata.items() if k!='episodes'},'episodes':len(metadata.get('episodes',[])),'checkpoint_found':False,'status':'demonstrations_downloaded_not_replayed','source_revision':rev}
 write_json(ROOT/'manifests'/f'{t}_demonstrations.json',report);return report
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
  for r in ex.map(download,TASKS):print(json.dumps(r),flush=True)
