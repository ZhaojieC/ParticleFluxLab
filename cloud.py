"""Exploratory unstructured periodic extension."""
import csv,itertools
import numpy as np
from scipy.optimize import lsq_linear
import torch
from torch import nn
from exchange import incidence,advance,design,select
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
h=.012

def geom(points,phase,t):
    X=(points+.032*np.sin(phase+.45*t))%1
    i,j=np.triu_indices(len(X),1)
    r=X[i]-X[j];r-=np.round(r)
    d=np.linalg.norm(r,axis=1)
    use=d<.29
    B=incidence(len(X),np.stack((i[use],j[use]),1))
    x=d[use]/.29
    g=(1-x)**2
    return B,x,g
def dictionary(x):
    return np.stack(((1-x)**2,2*x*(1-x),x*x),1)
def truth(x):
    return .6+1.25*np.exp(-10*x*x)+.24*np.sin(6*x)
def matrix(G,c):
    B,x,g=G
    return design(B,c)*g@dictionary(x)
def sequence(gs,c,h=h):
    rows=[]
    for B,x,g in gs:
        w=g*truth(x)
        rows.append((c,design(B,c)@w))
        c=advance(B,c,w,h)
    return rows,c

def fit(rows,seed):
    A=np.vstack([matrix(G,c) for G,c,y in rows])
    b=np.concatenate([y for G,c,y in rows])
    if seed<0:
        theta=lsq_linear(A,b,bounds=(0,2.5)).x
        return lambda x:dictionary(x)@theta
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(1,16),nn.Tanh(),nn.Linear(16,1))
    opt=torch.optim.LBFGS(net.parameters(),max_iter=65,line_search_fn='strong_wolfe',tolerance_change=1e-12)
    data=[(torch.tensor(design(G[0],c)*G[2]),torch.tensor(G[1][:,None]),torch.tensor(y)) for G,c,y in rows]
    def closure():
        opt.zero_grad()
        loss=torch.cat([M@(2.5*net(x).flatten().sigmoid())-y for M,x,y in data]).square().mean()
        loss=loss+1e-6*sum(p.square().sum() for p in net.parameters())
        loss.backward()
        return loss
    opt.step(closure)
    def predict(x):
        with torch.no_grad(): return 2.5*net(torch.tensor(x[:,None])).flatten().sigmoid().numpy()
    return predict

def run(rep,amp):
    rng=np.random.default_rng(rep)
    def batch(n,T):
        pts=rng.random((n,2));phase=rng.uniform(0,2*np.pi,(n,2))
        return [geom(pts,phase,t) for t in range(T)]
    train=batch(36,3);test=batch(64,20)
    yield from transfer(train,test,rep,amp,rng,h)

def transfer(train,test,rep,amp,rng,h):
    U=1+amp*rng.uniform(-1,1,36)
    raw,_=sequence(train,U,h)
    data=[(G,c,y+.02*rng.normal(size=36)) for G,(c,y) in zip(train,raw)]
    A=np.vstack([matrix(G,c) for G,c,y in data])
    B,x,g=test[0]
    e=x.argmin()
    V=rng.uniform(.2,1.8,len(B));V[B[:,e]>0]=1.5;V[B[:,e]<0]=.5
    _,end=sequence(test,V,h)
    t=g[e]*dictionary(x)[e]
    pulses=[]
    for i,j in itertools.combinations(range(36),2):
        c=np.ones(36);c[i]=1.8;c[j]=.2;pulses.append(c)
    J,s,k=train[0]
    probes=[matrix(train[0],c) for c in pulses]
    (a,d),_=select(A,probes,t)
    nearest=np.argmax(np.array(pulses)@J[:,s.argmin()])
    assert np.isclose(pulses[nearest]@J[:,s.argmin()],1.6)
    eps=.02*rng.normal(size=36)
    for policy,l in [('passive',None),('random',rng.integers(len(pulses))),('nearest',nearest),('D',d),('target',a)]:
        rows=data.copy()
        if l is not None:
            p=pulses[l]
            rows.append((train[0],p,design(J,p)@(k*truth(s))+eps))
        for seed in [-1,7,19,31]:
            fn=fit(rows,seed)
            err=(B.T@V)*g*(fn(x)-truth(x))
            pred=V.copy()
            for C,r,u in test: pred=advance(C,pred,u*fn(r),h)
            yield dict(rep=rep,amp=amp,policy=policy,model='edge' if seed>=0 else 'linear',
                       seed=seed,probe=l,target=abs(err[e]),flux=np.mean(err**2)**.5,
                       roll=np.mean((pred-end)**2)**.5,mass=abs(pred.sum()-V.sum()),
                       minimum=min(pred),maxdegree=max(max(abs(C)@u) for C,r,u in test),
                       shortest=x[e],trainmin=min(s),rank=np.linalg.matrix_rank(A))
if __name__=='__main__':
    from pathlib import Path
    Path('evidence').mkdir(exist_ok=True)
    with open('evidence/cloud.csv','w') as f:
        w=None
        for rep in range(300,316):
            for amp in (.01,.7):
                for row in run(rep,amp):
                    if w is None:
                        w=csv.DictWriter(f,fieldnames=row);w.writeheader()
                    w.writerow(row)
            f.flush()
