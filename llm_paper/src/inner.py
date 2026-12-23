"""Strictly nested score features for training the stacker. One training run serves both orderings of two excluded dates."""
from pathlib import Path
import sys,os,itertools,json,time
import numpy as np,pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F
from models import imu,tensor,scale,pretrain,seed_all,dev
threadpool_limits(1)
torch.set_num_threads(2)
assert dev=='cpu'
p=Path('../article')
a=dict(np.load(p/'input/alfa.npz'))
d=a['day'];Y=a['y'];x=imu(a['x'])
idx=pd.read_csv('data/cases.csv').row.values
nom=(Y==0)&(np.isnan(a['onset'])|(a['t']<a['onset']-1))
def context(pair):
    fc=np.zeros((len(x),3))
    for day in np.unique(d):
        ex=sorted(set(pair)|{day})
        f=np.load(p/'results/context'/('_'.join(ex)+'.npz'))
        assert not np.isin(d[f['tr']],ex).any()
        mask=d[f['idx']]==day
        assert np.array_equal(np.where(d==day)[0],f['idx'][mask])
        fc[d==day]=f['mlp'][mask]
    return tensor(fc)
def fit(pair,seed):
    tr=~np.isin(d,pair);trt=tensor(tr)>0
    enc,h=pretrain(x[tr],seed,720);fc=context(pair)
    with torch.no_grad():
        z0,z1=[torch.cat([enc(p) for p in xt.split(512)]) for xt in (x[:,:45],x[:,45:])]
    u=scale(tensor(a['u']),trt);aux=scale(fc,trt);obs=tensor(a['change']);cat=lambda *v:torch.cat(v,1)
    v=cat(z0,u,aux)
    elig=torch.where(tensor(tr&nom)>0)[0]
    seed_all(seed)
    net=nn.Sequential(nn.Linear(v.shape[1],64),nn.SiLU(),nn.Linear(64,32))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    for i in range(150):
        j=elig[torch.randint(len(elig),(192,))]
        loss=F.mse_loss(net(v[j]),z1[j]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():err=z1-net(v)
    features=cat(z0,z1,err,err.abs(),u,obs,fc,(obs-fc).abs()).numpy().astype('float64')
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.025,max_iter=800))
    m.fit(features[tr],Y[tr]);ix=idx[~tr[idx]]
    pr=m.predict_proba(features[ix])[:,1]
    return dict(held=pair,seed=seed,rows=ix.tolist(),scores=pr.tolist(),history=h,ntrain=int(sum(tr)),neligible=len(elig))
store=Path('output/nested');store.mkdir(parents=True,exist_ok=True)
for pair in itertools.combinations(np.unique(d),2):
    for seed in [17,41,83]:
        dest=store/('_'.join(pair)+f'_{seed}.json')
        if dest.exists():continue
        start=time.monotonic()
        out=fit(pair,seed)
        dest.write_text(json.dumps(out,allow_nan=False))
        print(pair,seed,round(time.monotonic()-start,2),flush=True)
