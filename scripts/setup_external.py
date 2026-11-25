"""Fetch pinned upstream code and apply the exported integration overlays."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,default=ROOT/'external')
    parser.add_argument('--workspace',type=Path,default=ROOT/'artifacts/runtime')
    parser.add_argument('--local-root',type=Path,help='Optional existing upstream repositories for offline setup')
    args=parser.parse_args()
    for dep in json.loads((ROOT/'third_party/dependencies.json').read_text()):
        dest=args.destination/dep['name']
        if dest.exists():
            raise FileExistsError(f'{dest} already exists; preserve it before a fresh setup')
        dest.parent.mkdir(parents=True,exist_ok=True)
        origin=str(args.local_root/dep['name']) if args.local_root else dep['url']
        subprocess.run(['git','clone','--no-hardlinks',origin,str(dest)],check=True)
        subprocess.run(['git','checkout','--detach',dep['revision']],cwd=dest,check=True)
        for relative in dep['overlays']:
            source=ROOT/'third_party/overlays'/dep['name']/relative
            target=dest/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            text=source.read_text().replace('${PAIRS_WORKSPACE}',str(args.workspace.resolve()))
            if '${EXTERNAL_PATH}' in text:
                raise RuntimeError(f'Unresolved nonportable path in {source}')
            target.write_text(text)
        print('Prepared',dep['name'],dep['revision'])


if __name__=='__main__':main()
