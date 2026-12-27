"""Read integer-indexed particle states and a time-dependent contact dictionary."""
import csv,argparse
import numpy as np
from scipy.optimize import linprog,lsq_linear
from exchange import incidence,design,residual
def table(path,head,prefix):
    with open(path,newline='') as f:
        r=csv.reader(f);names=next(r)
        k=len(names)-len(head)
        if k<1 or names!=head+[prefix+str(i) for i in range(k)]:
            raise ValueError('bad header')
        x=np.asarray(list(r),float)
    if x.ndim!=2 or x.shape[1]!=len(names) or not np.isfinite(x).all():
        raise ValueError('bad data')
    return x
def load(states,edges):
    s=table(states,['step','dt'],'c')
    e=table(edges,['step','i','j'],'p')
    if len(s)<2 or np.any(s[:,0]!=np.arange(len(s))) or (s[:,1]<=0).any() or (s[:,2:]<0).any():
        raise ValueError("invalid steps or concentrations")
    if not np.all(e[:,:3]==np.floor(e[:,:3])) or set(e[:,0])!=set(range(len(s)-1)):
        raise ValueError("edge steps must match all transitions")
    mats=[];obs=[]
    for k,row in enumerate(s[:-1]):
        E=e[e[:,0]==k];ids=E[:,1:3].astype(int)
        if len(np.unique(np.sort(ids,axis=1),axis=0))!=len(ids):
            raise ValueError('duplicate contact')
        B=incidence(len(row)-2,ids)
        mats.append(design(B,row[2:],E[:,3:]))
        obs.append((s[k+1,2:]-row[2:])/row[1])
    return np.vstack(mats),np.concatenate(obs),e[:,3:]
def interval(M,y,P,t,eps=0.):
    """Sharp componentwise residual interval, arbitrary signed dictionary."""
    if eps<0: raise ValueError("negative tolerance")
    C=np.vstack((M,-M,-P))
    d=np.r_[y+eps,-y+eps,np.zeros(len(P))]
    out=[]
    for sign in (1,-1):
        f=linprog(sign*t,A_ub=C,b_ub=d,bounds=(None,None),method='highs',
                  options={'threads':1})
        if f.status==3: out.append(-sign*np.inf)
        elif f.success: out.append(sign*f.fun)
        else: raise ValueError(f.message)
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('states');a.add_argument('edges')
    a.add_argument('--target',type=float,nargs='+',required=True)
    a.add_argument('--eps',type=float,default=0.)
    args=a.parse_args()
    M,y,P=load(args.states,args.edges)
    t=np.array(args.target)
    print("rank",np.linalg.matrix_rank(M),"row residual",residual(M,t))
    print("identified set",interval(M,y,P,t,args.eps))
