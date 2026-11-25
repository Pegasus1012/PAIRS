"""Update all original predictor parameters on cached frozen-encoder branches.

Same-pool factual loss is an information/objective ablation, not independent
factual acquisition. Paired effect is formed only at the shared first block.
"""
from __future__ import annotations
import argparse
import copy
import sys
from pathlib import Path
import numpy as np
import torch
from protocol import ANGLES, ROOT, sha256, write_json
from train import load_pool


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--collection',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--device',default='cuda')
    p.add_argument('--epochs',type=int,default=200);p.add_argument('--patience',type=int,default=40)
    p.add_argument('--objective',choices=['paired','factual'],required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    sys.path[:0]=[str(ROOT/'repos/le-wm'),str(ROOT/'repos/stable-worldmodel')]
    torch.manual_seed(80000+a.seed)
    rows,traces=load_pool(a.collection)
    ready=np.stack([t['ready'].astype(bool) for t in traces]).all(0)
    selected=rows[0]['selection_indices'][ready]
    times=traces[0]['block_times']
    arrays=[np.stack([t[k] for t in traces],1)[ready] for k in ('action_emb','block_valid')]
    action,valid=arrays
    z=np.stack([t['z'][:,times] for t in traces],1)[ready]
    target=np.stack([t['z'][:,times+5] for t in traces],1)[ready]
    ids=np.random.default_rng(70000+a.seed).permutation(len(z));nv=max(8,round(.25*len(ids)))
    val_ids,train_ids=ids[:nv],ids[nv:]
    if len(train_ids)<8: raise ValueError('too few groups')
    ckpt=ROOT/'checkpoints/pusht/lewm_object.ckpt'
    model=torch.load(ckpt,map_location=a.device,weights_only=False).float().eval().requires_grad_(False)
    model.predictor.requires_grad_(True)
    z,action,target=[torch.tensor(x,device=a.device,dtype=torch.float32) for x in (z,action,target)]
    valid=torch.tensor(valid,device=a.device,dtype=torch.bool)
    optimizer=torch.optim.AdamW(model.predictor.parameters(),lr=5e-5,weight_decay=1e-4)
    reference=ANGLES.index(0)
    def loss(group):
        zz,aa=z[group],action[group]
        pred=model.predict(zz.reshape(-1,1,zz.shape[-1]),aa.reshape(-1,1,aa.shape[-1])).reshape(zz.shape)
        vm=valid[group];counts=vm.sum((1,2));use=counts>0
        if not use.any(): raise ValueError('no factual transitions')
        err=(pred-target[group]).square().mean(-1)
        result=((err*vm).sum((1,2))[use]/counts[use]).mean()
        if a.objective=='paired':
            mask=vm[:,:,0]&vm[:,reference:reference+1,0];mask[:,reference]=False
            delta=pred[:,:,0]-pred[:,reference:reference+1,0]
            truth=target[group,:,0]-target[group,reference:reference+1,0]
            err=(delta-truth).square().mean(-1);counts=mask.sum(1);use=counts>0
            if not use.any(): raise ValueError('no matched first-block pairs')
            result=result+((err*mask).sum(1)[use]/counts[use]).mean()
        return result
    best=None;history=[]
    for epoch in range(a.epochs):
        total=[]
        for offset in range(0,len(train_ids),8):
            optimizer.zero_grad(set_to_none=True);objective=loss(train_ids[offset:offset+8])
            if not torch.isfinite(objective): raise RuntimeError('nonfinite objective')
            objective.backward();torch.nn.utils.clip_grad_norm_(model.predictor.parameters(),1.)
            optimizer.step();total.append(float(objective.detach()))
        with torch.no_grad(): validation=float(loss(val_ids))
        history.append(dict(epoch=epoch,training=float(np.mean(total)),validation=validation))
        if best is None or validation<best['value']:
            best=dict(value=validation,epoch=epoch,state={k:v.detach().cpu().clone() for k,v in model.predictor.state_dict().items()})
        elif epoch-best['epoch']>=a.patience: break
    meta=dict(kind='full_predictor',objective=a.objective,seed=a.seed,
        train_selection_indices=selected[train_ids].tolist(),validation_selection_indices=selected[val_ids].tolist(),
        base_checkpoint_sha256=sha256(ckpt),trainable_parameters=sum(p.numel() for p in model.predictor.parameters()),
        best_epoch=best['epoch'],best_validation_loss=best['value'],lr=5e-5,
        scope='all original predictor weights; frozen visual/action encoders and pred_proj; same executed pool',
        acquisition='same-pool factual arm still receives interventional transitions, but no pair grouping in its loss')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(kind='full_predictor',predictor_state_dict=best['state'],metadata=meta),a.output)
    write_json(a.output.with_suffix('.json'),dict(metadata=meta,history=history))

if __name__=='__main__':main()
