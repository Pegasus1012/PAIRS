"""Create a fresh simulation workspace without modifying archived results."""
from pathlib import Path
import argparse
import json
import os
import shutil

ROOT=Path(__file__).resolve().parents[1]


def link(source,target):
    if not source.exists():raise FileNotFoundError(source)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.symlink_to(os.path.relpath(source.resolve(),target.parent),target_is_directory=source.is_dir())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,default=ROOT/'artifacts/runtime')
    parser.add_argument('--external',type=Path,default=ROOT/'external')
    parser.add_argument('--assets',type=Path,default=ROOT/'artifacts/release_data')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--dataset',type=Path)
    args=parser.parse_args()
    workspace=args.workspace.resolve()
    if workspace.exists():raise FileExistsError(workspace)
    for dep in ['stable-worldmodel','le-wm']:
        if not (args.external/dep).is_dir():raise FileNotFoundError(f'Run setup_external.py first: {args.external/dep}')
    shutil.copytree(ROOT/'experiments/legacy',workspace)
    for path in workspace.rglob('*'):
        if path.suffix in ['.py','.sh']:
            text=path.read_text().replace('${PAIRS_WORKSPACE}',str(workspace)).replace('${MOTION_ROOT}',str(workspace))
            if '${EXTERNAL_PATH}' in text:raise RuntimeError(f'Unresolved path: {path}')
            path.write_text(text)
    for dep in ['stable-worldmodel','le-wm']:link(args.external/dep,workspace/'repos'/dep)
    for label in ['door','metaworld']:
        dest=workspace/f'{label}_controller'
        shutil.copytree(ROOT/'experiments'/label,dest)
        assets=args.assets/'checkpoints'/label
        if assets.is_dir():link(assets,dest/'assets')
    link(ROOT/'experiments/door/vendor',workspace/'vendor')
    if args.checkpoint:link(args.checkpoint,workspace/'checkpoints/pusht/lewm_object.ckpt')
    if args.dataset:link(args.dataset,workspace/'data/pusht_expert_train.h5')
    names=['pusht_heterogeneous_closed_loop_20261030_v1','pusht_independent_repeat_seed31001','pusht_independent_repeat_seed31002']
    for i,name in enumerate(names):
        link(ROOT/'data/pusht'/f'repeat_{i}'/'collection',workspace/'runs'/name/'collection')
        link(ROOT/'data/pusht'/f'repeat_{i}'/'manifests',workspace/'runs'/name/'manifests')
    (workspace/'PREPARED.json').write_text(json.dumps({'scope':'fresh execution workspace; archived results are not installed as cached evaluation outputs','checkpoint_attached':bool(args.checkpoint),'dataset_attached':bool(args.dataset)},indent=2)+'\n')
    print('Prepared',workspace)


if __name__=='__main__':main()
