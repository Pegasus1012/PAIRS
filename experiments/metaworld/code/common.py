from pathlib import Path
import hashlib, json, os, time, threading
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
MOTION=Path(os.environ.get("MOTION_ROOT", ROOT))

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+f'.{os.getpid()}.{threading.get_ident()}.tmp')
 tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def read_json(path):return json.loads(Path(path).read_text())
def config(task):return read_json(ROOT/'configs'/f'{task}.json')
def seal(task):
 c=config(task); files=list((ROOT/'code').glob('*.py'))+list(ROOT.glob('run_*.sh'))+[ROOT/'configs'/f'{task}.json']
 files+=list((ROOT/'vendor/task_causal_bench').rglob('*.py')) if task=='Door' else [ROOT/'vendor/ppo.py',ROOT/'vendor/stack_pyramid.py']
 cp=ROOT/'assets'/c['checkpoint'] if c.get('checkpoint') else None
 if cp:files.append(cp)
 data={str(p.relative_to(ROOT)):digest(p) for p in sorted(files)}
 return {'sha256':hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest(),'files':data,'config':c}
def locked(task,out):
 value=seal(task);p=Path(out)/'protocol_lock.json'
 if p.exists():
  if read_json(p)!=value:raise RuntimeError(f'Protocol/code/checkpoint changed: {p}; use a new independent version')
 else:write_json(p,value)
 return value['sha256']
def episode_file(out,kind,index):return Path(out)/kind/f'{index:05d}.json'
def bootstrap(ds,seed=20261108,n=20000):
 rng=np.random.default_rng(seed); ds=[np.asarray(d,dtype=float) for d in ds];vals=[]
 for _ in range(n):
  indices=rng.integers(0,len(ds),len(ds));vals.append(np.mean([rng.choice(ds[j],len(ds[j])).mean() for j in indices])*100)
 return np.quantile(vals,[.025,.975]).tolist()

def runtime_manifest(engine):
 import importlib.metadata, inspect, platform
 packages={}
 for name in ('numpy','torch','mani-skill','sapien','robosuite','mujoco','gymnasium','metaworld'):
  try:packages[name]=importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError:pass
 classes=[type(engine.env)]
 if hasattr(engine.env,'agent'):
  classes.extend([type(engine.env.agent),type(engine.env.agent.controller)])
  classes.extend(type(x) for x in engine.env.agent.controller.controllers.values())
 elif hasattr(engine.env,'official_env'):classes.extend([type(engine.env.official_env),type(engine.env.official_env.robots[0].controller)])
 sources={}
 for cls in classes:
  for base in cls.__mro__:
   try:
    path=Path(inspect.getfile(base))
    if path.is_file():sources[str(path.resolve())]=digest(path)
   except (TypeError,OSError):pass
 return {'python':platform.python_version(),'packages':packages,'runtime_class_sources':sources}
