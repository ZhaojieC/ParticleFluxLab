"""Train once on independent clean node-rate systems only."""
import numpy as np
import torch
from torch import nn
from systems import sample,OUT,H

def main():
    torch.set_num_threads(1)
    torch.manual_seed(507)
    torch.set_default_dtype(torch.float64)
    rows=[]
    for seed in range(7100,7228):
        _,B,r,_,c,end,*_=sample(seed)
        rows.append((r,-B*(B.T@c),(end-c)/H))
    X,M,y=[torch.tensor(np.array(col)) for col in zip(*rows)]
    net=nn.Sequential(nn.Linear(1,12),nn.Tanh(),nn.Linear(12,1),nn.Sigmoid())
    optimizer=torch.optim.Adam(net.parameters(),lr=.02)
    def loss():
        return ((M@(2*net(X[:,:,None]))).squeeze(-1)-y).square().mean()
    for _ in range(800):
        optimizer.zero_grad()
        obj=loss()
        obj.backward()
        optimizer.step()
    OUT.mkdir(exist_ok=True)
    np.savez(OUT/'frozen.npz',*[p.detach().numpy() for p in net.parameters()])
    print('128 training systems, rate RMSE',loss().sqrt().item())
if __name__=='__main__':main()
