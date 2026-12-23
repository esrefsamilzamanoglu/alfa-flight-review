"""Small causal convolutional encoder with a next-block objective and SIGReg."""
import random
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
torch.set_num_threads(2)
dev='cuda' if torch.cuda.is_available() else 'cpu'
def seed_all(s):
    torch.manual_seed(s); np.random.seed(s);random.seed(s)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32,device=dev)
def scale(x,train):
    xt=x[train]
    return ((x-xt.mean(0))/xt.std(0).clamp(min=1e-4)).clamp(-8,8)
class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.d=d
        self.conv=nn.Conv1d(24,24,3,dilation=d)
    def forward(self,x):
        return x+F.silu(self.conv(F.pad(x,(2*self.d,0))))
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Conv1d(6,24,1)
        self.blocks=nn.Sequential(*[Block(d) for d in (1,2,4,8)])
        self.read=nn.Sequential(nn.Linear(48,32),nn.LayerNorm(32))
    def forward(self,x):
        h=self.blocks(self.stem(x.transpose(1,2)))
        return self.read(torch.cat((h[:,:,-1],h.mean(-1)),1))
def sigreg(z):
    # Monte Carlo directional Epps-Pulley approximation on each batch.
    directions=F.normalize(torch.randn(z.shape[1],48,device=dev),dim=0)
    t=torch.linspace(0,3,13,device=dev)
    ref=torch.exp(-.5*t.square())
    a=(z@directions)[:,:,None]*t
    distance=(a.cos().mean(0)-ref).square()+a.sin().mean(0).square()
    return torch.trapezoid(distance*ref,t,dim=-1).mean()*len(z)
def pretrain(x,seed,steps=480):
    seed_all(seed)
    enc=Encoder().to(dev)
    proj=nn.Linear(32,16).to(dev)
    pred=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,16)).to(dev)
    opt=torch.optim.AdamW(list(enc.parameters())+list(proj.parameters())+list(pred.parameters()),lr=.002)
    history=[]
    for n in range(steps):
        if steps==240:
            ids=torch.randint(0,len(x),(128,),device=dev)
        else:
            if n==0:
                ids_all=torch.cat([torch.randperm(len(x),device=dev) for _ in range(steps*128//len(x)+1)])
            ids=ids_all[n*128:(n+1)*128]
        block=x[ids]
        z=proj(enc(block[:,:45])); v=proj(enc(block[:,45:]))
        loss_pred=F.mse_loss(pred(z),v)
        loss_reg=(sigreg(z)+sigreg(v))/2
        loss=.9*loss_pred+.1*loss_reg
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if (n+1)%40==0 or n==0:
            history.append([n+1,float(loss_pred.detach()),float(loss_reg.detach()),float(v.detach().std(0).mean())])
    assert np.isfinite(history).all()
    return enc.eval(),history
def imu(x):
    return (tensor(x)*tensor([2,2,2,2,2,2])).clamp(-6,6)
