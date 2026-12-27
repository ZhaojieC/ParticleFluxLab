"""Controlled irregular geometry. The label generator is separate from inference."""
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from pathlib import Path
OUT=Path('results')
H=.06
CAP=2.
DELTAS=(.001,.01,.04)

def sample(seed):
    rng=np.random.default_rng(seed)
    xy=rng.random((8,2))
    dist=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=2)
    tree=minimum_spanning_tree(dist).toarray()
    connected=(tree+tree.T)>0
    i,j=np.triu_indices(8,1)
    edges=sorted(zip(i,j),key=lambda p:dist[p])
    chosen=[p for p in edges if connected[p]]+[p for p in edges if not connected[p]][:2]
    i,j=np.array(sorted(chosen,key=lambda p:dist[p])).T
    B=(np.eye(8)[i]-np.eye(8)[j]).T
    r=dist[i,j]
    e=int(rng.integers(9))
    c=rng.uniform(.3,1.7,8)
    w=1+.45*np.cos(np.pi*r)+.35*rng.uniform(-1,1)+.15*rng.uniform(-1,1,9)
    q=w*(B.T@c)
    end=c-H*(B@q)
    noise=rng.uniform(-.5,.5,(2,8))
    noise-=noise.mean(1,keepdims=True)
    return xy,B,r,e,c,end,w,q,noise
