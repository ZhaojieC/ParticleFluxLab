"""Rebuild the synthetic transfer study. No network, GPU or input files."""
import csv,sys,itertools
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.optimize import lsq_linear
from exchange import incidence,design,advance,select,residual
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
H=.06
def graph(z,phase,t,broken=False):
    """Prescribed moving columns. Edge channels: adjacent, bypass, track."""
    n=len(z)
    x=np.arange(n)+.14*np.sin(phase+.32*t)
    gap=.35+.06*np.cos(.41*t+phase)
    xyz=np.stack((np.repeat(x,3),np.outer(gap,[1,0,-1]).ravel()),axis=1)
    e=[];features=[]
    def add(i,j,k,s):
        d=np.linalg.norm(xyz[i]-xyz[j])
        if d>=1.14: return
        g=(1-d/1.14)**2
        e.append((i,j));features.append((k,s,g))
    for j,s in enumerate(z):
        a=3*j
        add(a,a+1,0,s)
        add(a+1,a+2,0,s)
        add(a,a+2,1,s)
        if j:
            for b in range(3):
                add(a+b-3,a+b,2,(z[j-1]+s)/2)
    B=incidence(3*n,e)
    k,s,g=np.array(features).T
    if not broken:
        # Matched radial gate for the two internal channels preserves the ambiguity.
        tri=np.where(k==1)[0]
        g[tri]=g[tri-1]
    return B,k.astype(int),s,g

def frame(G,c):
    B,k,z,g=G
    E=np.eye(3)[k]
    phi=(E[:,:,None]*np.stack([1-z,z],1)[:,None,:]).reshape(len(k),6)
    M=design(B,c)*g
    return M,phi,np.column_stack((E,z)),B.T@c*g

def law(G,curve):
    B,k,z,g=G
    a=.55+.7*z
    b=1.6-1.1*z
    if curve:
        b=b+.46*np.sin(2*np.pi*z)
        a=a+.22*np.sin(np.pi*z)
    return g*np.choose(k,[a,b,.7+.55*z])

def generate(z,ph,c,T,curve,broken):
    out=[]
    for t in range(T):
        G=graph(z,ph,t,broken)
        w=law(G,curve)
        y=design(G[0],c)@w
        out.append((G,c,y))
        c=advance(G[0],c,w,H)
    return out,c

def encode(rows):
    from scipy.linalg import block_diag
    f=[frame(G,c) for G,c,y in rows]
    M=block_diag(*[r[0] for r in f])
    P=np.vstack([r[1] for r in f])
    X=np.vstack([r[2] for r in f])
    # Node sum features for an unconstrained prediction-only network.
    U=np.column_stack((M@P,np.concatenate([c for G,c,y in rows])))
    return M,P,X,U,np.concatenate([y for G,c,y in rows])

def learn(rows,seed):
    M,P,X,U,y=encode(rows)
    linear=lsq_linear(M@P,y,bounds=(0,2.5)).x
    yield 'linear',lambda G,c:frame(G,c)[1]@linear
    if seed is None: return
    for direct in (False,True):
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(7 if direct else 4,16),nn.Tanh(),nn.Linear(16,1))
        x=torch.tensor(U if direct else X)
        m=torch.tensor(M)
        obs=torch.tensor(y)
        opt=torch.optim.LBFGS(net.parameters(),max_iter=65,line_search_fn="strong_wolfe",tolerance_change=1e-12)
        def closure():
            opt.zero_grad()
            p=net(x).flatten()
            r=p if direct else m@(2.5*p.sigmoid())
            loss=((r-obs)**2).mean()+1e-6*sum(a.square().sum() for a in net.parameters())
            loss.backward()
            return loss
        opt.step(closure)
        def fn(G,c,direct=direct,net=net):
            M,P,X,_=frame(G,c)
            with torch.no_grad():
                p=net(torch.tensor(np.column_stack((M@P,c)) if direct else X)).flatten()
                return (p if direct else 2.5*p.sigmoid()).numpy()
        yield 'node' if direct else 'edge',fn

def run(rep,curve,noise,broken,seeds,policies=None,guard=False):
    rng=np.random.default_rng(rep)
    z=np.sort(rng.uniform(0,1,12));ph=rng.uniform(0,6.28,12)
    c=(1+np.outer(rng.uniform(.3,.95,12),[1,0,-1])).ravel()
    passive,_=generate(z,ph,c,6,curve,broken)
    train=[(G,c,y+noise*rng.normal(size=len(y))) for G,c,y in passive]
    M,P,*_=encode(train)
    D=M@P
    G=passive[0][0]
    candidates=[];probes=[]
    pairs=list(itertools.combinations(range(12),2))
    for i,j in pairs:
        p=np.ones((12,3))
        p[[i,j]]=[.5,2,.5]
        p=p.ravel()
        L,Q,*_=frame(G,p)
        probes.append(L@Q)
        candidates.append(p)
    Z=rng.random(19);Z[0]=.9
    phases=rng.uniform(0,6.28,19)
    init=rng.uniform(.1,1.9,57);init[:3]=[1.5,.3,.5]
    test,end=generate(Z,phases,init,20,curve,broken)
    T=test[0][0]
    _,Q,_,g=frame(T,init)
    target=g[2]*Q[2]
    (active,det),scores=select(D,probes,target)
    choices={'passive':None,'fixed':0,'spread':10,'random':rng.integers(len(pairs)),'D':det,'target':active}
    if guard:
        choices["guard"]=int(np.argmin(np.where(scores[:,0]<=1.25*scores[active,0],scores[:,1],np.inf)))
    eps=noise*rng.normal(size=len(c))
    for policy,index in choices.items():
        if policies and policy not in policies: continue
        rows=train.copy()
        A=D
        if index is not None:
            p=candidates[index]
            rows.append((G,p,design(G[0],p)@law(G,curve)+eps))
            A=np.vstack([D,probes[index]])
        for seed in seeds:
            for model,fn in itertools.chain(learn(rows,seed),[('oracle',lambda G,c:law(G,curve)/G[3])]):
                if seed!=seeds[0] and model in ('linear','oracle'): continue
                direct=model=='node'
                def rate(G,c):
                    return fn(G,c) if direct else frame(G,c)[0]@fn(G,c)
                def rms(v): return np.sqrt(np.mean(np.square(v)))
                fit=rms(np.concatenate([rate(J,x)-y for J,x,y in passive]))
                err=rms(np.concatenate([rate(J,x)-y for J,x,y in test]))
                flux=tar=np.nan
                if not direct:
                    ferr=(T[0].T@init)*(T[3]*fn(T,init)-law(T,curve))
                    tar=abs(ferr[2]);flux=rms(ferr)
                pred=init.copy()
                drift=0.;low=pred.min()
                for J,_,_ in test:
                    pred=pred+H*rate(J,pred)
                    drift=max(drift,abs(pred.sum()-init.sum()))
                    low=min(low,pred.min())
                yield dict(rep=rep,curve=int(curve),noise=noise,broken=int(broken),policy=policy,
                    model=model,seed=seed if model in ('edge','node') else -1,
                    pair=str(pairs[index]) if index is not None else '-',rank=np.linalg.matrix_rank(A),
                    residual=residual(A,target),score=scores[index,0] if index is not None else np.nan,
                    target=tar,flux=flux,fit=fit,rate=err,roll=rms(pred-end),mass=drift,minimum=low,
                    contacts=len(set(len(J[1]) for J,_,_ in test)))
def main(mode):
    Path('evidence').mkdir(exist_ok=True)
    with open('evidence/'+mode+'.csv','w') as f:
        writer=None
        for rep in range(100,101 if mode=='pilot' else 116):
            cases=[(False,.02,False),(True,.02,False),(False,.02,True),(False,.1,False),(False,0.,False)]
            for args in cases[:1] if mode=='pilot' else cases:
                seeds=[7] if mode=='pilot' else [7,19,31]
                for r in run(rep,*args,seeds):
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=r);writer.writeheader()
                    writer.writerow(r)
            f.flush()
if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else 'pilot')
