"""Validate immutable failed-run inputs before reuse in separate repair outputs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DIAG=ROOT/'sota_diagnostics_v1'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def verify_lock(source):
    lock=source/'protocol_lock.json'
    spec=json.loads(lock.read_text())
    for name, expected in spec['fingerprints'].items():
        if digest(name) != expected:
            raise ValueError(f'source protocol fingerprint drift: {name}')
    return digest(lock)


def link(source, destination):
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise ValueError(f'wrong reuse target: {destination}')
    elif destination.exists():
        raise FileExistsError(destination)
    else:
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.symlink_to(source)


def record(out, source, artifacts, lock_sha):
    data=dict(source=str(source), source_protocol_sha256=lock_sha,
        artifacts={str(p):digest(p) for p in sorted(artifacts)},
        rule='read-only reuse; failed evaluation excluded; original artifacts preserved')
    path=out/'reuse_audit.json'
    if path.exists() and json.loads(path.read_text()) != data:
        raise ValueError('reused source artifacts changed since preparation')
    path.write_text(json.dumps(data,indent=2)+'\n')


def control():
    sys.path.insert(0,str(ROOT/'action_effect_experiments_repair_v2'))
    import run
    from train import load_pool
    from analyze import audit_collection
    source=DIAG/'action_effect_control_v5'
    out=DIAG/'action_effect_control_v7'
    if json.loads((source/'status.json').read_text()).get('status') != 'failed':
        raise ValueError('source control must be stopped/failed before immutable reuse')
    lock_sha=verify_lock(source)
    for dep in range(3):
        load_pool(source/f'collection/dep{dep}')
        audit_collection(source/f'collection/dep{dep}')
        audit_collection(source/f'pilot/dep{dep}')
    run.prepare(out,policy_labels='success-only',full_wm=True)
    artifacts=list((source/'collection').rglob('*.npz'))+list((source/'pilot').rglob('*.npz'))
    if len(artifacts) != 96:
        raise ValueError('expected 24 collection + 24 pilot outcome/trace pairs')
    record(out,source,artifacts,lock_sha)
    link(source/'collection',out/'collection')
    link(source/'pilot',out/'pilot')
    print('CONTROL_READY',out,'will retrain all 36 models; zero old models/evals reused')


def factual():
    sys.path.insert(0,str(ROOT/'completion_experiments_repair_v2'))
    import run_pushcube
    import torch
    source=DIAG/'pushcube_factual_v3'
    out=DIAG/'pushcube_factual_v5'
    if json.loads((source/'status.json').read_text()).get('status') != 'failed':
        raise ValueError('source factual must be stopped/failed before immutable reuse')
    lock_sha=verify_lock(source)
    run_pushcube.prepare(out,[0,1,2,3])
    for dep in range(3):
        with np.load(source/f'collection/dep{dep}.npz') as pool, np.load(out/f'manifests/train_dep{dep}.npz') as manifest:
            for key in ('seeds','physical_delays'):
                if not np.array_equal(pool[key],manifest[key]):raise ValueError('pool manifest mismatch')
            if pool['features'].shape != (960,30) or not np.isfinite(pool['features']).all():raise ValueError('invalid features')
            if not np.all(pool['logging_probability']==.5):raise ValueError('invalid propensity')
            model=torch.load(source/f'models/factual_dep{dep}.pt',map_location='cpu',weights_only=False)
            train,val=map(set,(model['train_seeds'],model['validation_seeds']))
            if train & val or train | val != set(pool['seeds'].tolist()):raise ValueError('model split mismatch')
            for shard in range(4):
                with np.load(source/f'collection/dep{dep}/shard{shard:03d}.npz') as part:
                    mask=np.arange(960)%4==shard
                    for key in ('seeds','physical_delays'):
                        if not np.array_equal(part[key],manifest[key][mask]):raise ValueError('shard mismatch')
                    for key in ('features','successes','progress','environment_steps','assumed_delays','logging_probability'):
                        if not np.array_equal(part[key],pool[key][mask]):raise ValueError(f'merged shard mismatch:{key}')
    artifacts=list((source/'collection').rglob('*.npz'))+list((source/'models').glob('*.pt'))
    record(out,source,artifacts,lock_sha)
    link(source/'collection',out/'collection')
    link(source/'models',out/'models')
    print('FACTUAL_READY',out,'acquisition/models reused; development gate + all formal evals new')


def spatial():
    source=DIAG/'spatial_switch_v1';out=DIAG/'spatial_switch_v2'
    lock=source/'protocol_lock.json'
    payload=json.loads(lock.read_text())
    for name,expected in payload['sha256'].items():
        if digest(name)!=expected:raise ValueError(f'spatial source drift: {name}')
    out.mkdir(parents=True,exist_ok=True)
    artifacts=list((source/'manifests').glob('*'))
    record(out,source,artifacts,digest(lock))
    # Only immutable development/test manifests are reused. Screen and formal
    # physics are rerun with RNG-isolated entrypoints and masked trace padding.
    link(source/'manifests',out/'manifests')
    print('SPATIAL_READY',out,'old screen/formal results excluded')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['control','factual','spatial'])
    args=p.parse_args()
    {'control':control,'factual':factual,'spatial':spatial}[args.stage]()
