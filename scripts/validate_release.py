"""Check exported hashes, privacy, source syntax and scientific array fidelity."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=ROOT/'artifacts/release_data')
    p.add_argument('--repository-only',action='store_true',help='Check code/compact data without downloading separate assets')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/integrity.json')
    a=p.parse_args()
    rows=json.loads((ROOT/'results/export_provenance.json').read_text())
    checked=0
    for row in rows:
        prefix,relative=row['file'].split('/',1)
        if a.repository_only and prefix=='data_release':continue
        path=(ROOT if prefix=='repository' else a.assets)/relative
        if sha(path)!=row['public_sha256']:raise ValueError(f'Export hash mismatch: {relative}')
        checked+=1
    violations=[]
    for path in ROOT.rglob('*'):
        if path.is_symlink() or not path.is_file():continue
        rel=path.relative_to(ROOT)
        if rel.parts[0] in ['.git','.venv','artifacts','external','outputs','build','dist'] or '__pycache__' in rel.parts:continue
        if path.suffix in ['.py','.sh','.json','.md','.toml','.yml','.yaml','.txt','.cff','.csv']:
            text=path.read_text()
            if re.search(r'/(?:mnt|home)/|(?:hf_|ghp_)[A-Za-z0-9]{20,}',text):violations.append(str(rel))
            if path.suffix=='.py':ast.parse(text,filename=str(rel))
    if violations:raise ValueError(f'Nonpublic metadata or credential-like text: {violations}')
    report={'status':'PASS','exported_files_verified':checked,'separate_assets_checked':not a.repository_only,'public_text_privacy':'PASS','python_syntax':'PASS','scope':'Artifact integrity and public-text checks; does not establish GPU reproduction or third-party redistribution rights'}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
