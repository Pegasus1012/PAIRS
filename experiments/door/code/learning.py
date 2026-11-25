"""Shared scorer capacity and optimization budget; factual uses observed-action BCE."""
import time
import numpy as np
import torch
from torch import nn
from common import write_json

class Scorer(nn.Module):
 def __init__(self,dim,k):
  super().__init__();self.net=nn.Sequential(nn.Linear(dim,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,k))
 def forward(self,x):return self.net(x)

def train(pool,factual,c,out,seed):
 torch.set_num_threads(1)
 x=np.asarray([p['context'] for p in pool],np.float32); y=np.asarray([[v['success'] for v in p['outcomes']] for p in pool],np.float32)
 rng=np.random.default_rng(seed);order=rng.permutation(len(x));cut=round(.75*len(x));tr,va=order[:cut],order[cut:]
 splits={'paired_train':tr.tolist(),'paired_validation':va.tolist(),'train_seed':seed,'variants_share_split_and_initialization':True}
 models={};reports={}
 for method in ('paired','unpaired','shuffled','factual'):
  start=time.monotonic();xx=x.copy();yy=y.copy();observed=None
  if method=='unpaired':
   # Permute contexts separately within each split; no train/validation crossing.
   rr=np.random.default_rng(seed+900);xx[tr]=xx[rr.permutation(tr)];xx[va]=xx[rr.permutation(va)]
  if method=='shuffled':
   rr=np.random.default_rng(seed+901)
   for row in yy:rr.shuffle(row)
  it,iv=tr,va
  if method=='factual':
   xx=np.asarray([p['context'] for p in factual],np.float32);yy=np.asarray([p['outcome']['success'] for p in factual],np.float32)
   observed=np.asarray([p['candidate_index'] for p in factual],np.int64)
   rr=np.random.default_rng(seed);ix=rr.permutation(len(xx));n=round(.75*len(ix));it,iv=ix[:n],ix[n:]
   splits['factual_train']=it.tolist();splits['factual_validation']=iv.tolist()
  mean=xx[it].mean(0);std=xx[it].std(0);std[std<1e-6]=1
  tx=torch.tensor((xx-mean)/std);ty=torch.tensor(yy);torch.manual_seed(seed)
  model=Scorer(x.shape[1],len(c['candidates']));opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
  informative=0
  for step in range(c['optimizer_steps']):
   pred=model(tx[it])
   if method=='factual':
    target=ty[it];logits=pred.gather(1,torch.tensor(observed[it])[:,None]).squeeze(1)
    loss=nn.functional.binary_cross_entropy_with_logits(logits,target)
   else:
    target=ty[it];valid=target[:,:,None]>target[:,None,:];delta=pred[:,:,None]-pred[:,None,:]
    counts=valid.sum((1,2));informative=int((counts>0).sum())
    per=(nn.functional.softplus(-delta)*valid).sum((1,2))/counts.clamp(min=1)
    loss=per.mean()+c['score_l2']*pred.square().mean()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
  model.eval()
  with torch.no_grad():
   pv=model(tx[iv]);chosen=pv.argmax(1).numpy()
   if method=='factual':val=float(nn.functional.binary_cross_entropy_with_logits(pv.gather(1,torch.tensor(observed[iv])[:,None]).squeeze(1),ty[iv]));metric='observed_action_BCE'
   else:val=float(y[iv,chosen].mean());metric='clean_validation_selected_success'
  payload={'state_dict':model.state_dict(),'mean':mean,'std':std,'dim':x.shape[1],'k':len(c['candidates']),'method':method,'seed':seed}
  torch.save(payload,out/f'{method}.pt');models[method]=payload
  reports[method]={'training_seconds':time.monotonic()-start,'steps':c['optimizer_steps'],'parameters':sum(p.numel() for p in model.parameters()),'loss':float(loss.detach()),'validation_metric':metric,'validation_value':val,'informative_train_groups':informative if method!='factual' else None,'selection':'fixed final iterate; no early stopping or validation-based model selection'}
 write_json(out/'splits.json',splits);write_json(out/'training.json',reports)
 return models,reports

def choose(feature,model):
 net=Scorer(model['dim'],model['k']);net.load_state_dict(model['state_dict']);net.eval()
 with torch.no_grad():score=net(torch.tensor((feature-model['mean'])/model['std'],dtype=torch.float32)[None])[0].numpy()
 return int(np.argmax(score)),score.tolist()
