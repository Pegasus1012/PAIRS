"""Check imports and recorded package versions without creating a simulator."""
from pathlib import Path
import argparse
import importlib
import importlib.metadata
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
PROFILES={
    'cpu': [('numpy','numpy'),('torch','torch'),('pytest','pytest')],
    'pusht': [('numpy','numpy'),('torch','torch'),('torchvision','torchvision'),
              ('hydra-core','hydra'),('omegaconf','omegaconf'),('h5py','h5py'),
              ('scikit-learn','sklearn'),('gymnasium','gymnasium'),
              ('pygame','pygame'),('pymunk','pymunk'),('shapely','shapely'),
              ('stable-pretraining','stable_pretraining'),('stable-worldmodel','stable_worldmodel')],
    'door': [('numpy','numpy'),('torch','torch'),('gymnasium','gymnasium'),
             ('mujoco','mujoco'),('robosuite','robosuite')],
    'metaworld': [('numpy','numpy'),('torch','torch'),('gymnasium','gymnasium'),
                  ('mujoco','mujoco'),('metaworld','metaworld')],
    'pushcube': [('numpy','numpy'),('torch','torch'),('gymnasium','gymnasium'),
                 ('sapien','sapien'),('mani-skill','mani_skill')],
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=PROFILES,default='cpu')
    p.add_argument('--external',type=Path,default=ROOT/'external')
    p.add_argument('--strict-versions',action='store_true',help='Require the exact recorded historical versions, where listed')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.profile=='pusht':
        for name in ['stable-worldmodel','le-wm']:
            sys.path.insert(0,str(a.external/name))
    recorded=json.loads((ROOT/'configs/simulator_runtime_versions.json').read_text()).get(a.profile,{})
    rows=[]
    for distribution,module in PROFILES[a.profile]:
        row={'distribution':distribution,'module':module}
        try:
            imported=importlib.import_module(module)
            try:version=importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:version=getattr(imported,'__version__','source checkout')
            row.update(status='PASS',version=version)
            expected=recorded.get('packages',{}).get(distribution)
            if expected and version!=expected:
                row['recorded_version']=expected
                row['version_match']=False
                if a.strict_versions:row['status']='VERSION_MISMATCH'
        except Exception as error:
            row.update(status='IMPORT_FAILED',error_type=type(error).__name__)
        rows.append(row)
        print(f"{row['status']:16} {distribution}: {row.get('version',row.get('error_type'))}")
    ok=all(row['status']=='PASS' for row in rows)
    result={'status':'PASS' if ok else 'FAIL','profile':a.profile,
            'python':sys.version.split()[0],'packages':rows,
            'scope':'Import/version checks only; no environment reset, rendering, GPU evaluation or simulator-parity claim'}
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(result['scope'])
    raise SystemExit(0 if ok else 1)


if __name__=='__main__':main()
