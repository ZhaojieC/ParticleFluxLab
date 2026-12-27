"""No optimizer or training labels in the prediction function."""
import numpy as np
import csv
from scipy.special import expit
from intervals import project,bounds,ridge
from systems import OUT,CAP,H,DELTAS,sample

def predict(B,r,e,a,b,d,params):
    A,u,D,v=params
    neural=2*expit(np.tanh(r[:,None]@A.T+u)@D.T+v).ravel()
    prior=ridge(B,a,b,H,CAP,neural)
    simple=ridge(B,a,b,H,CAP,np.ones(len(r)))
    estimates={}
    for target,drop in [('new',1.),('current',(B.T@a)[e])]:
        estimates[target]=dict(raw=neural[e]*drop,conditioned=prior[e]*drop,
                               simple=simple[e]*drop)
    for mode in ('naive','row','joint'):
        regions=bounds(B,a,b,H,d,CAP,e,mode)
        for target,I in regions.items():
            x=estimates[target]
            x[mode+'_lo'],x[mode+'_hi']=(np.nan,np.nan) if I is None else I
            for k in ('raw','conditioned'):
                x[k+'_'+mode]=project(x[k],I)
            if mode=='joint':
                x['midpoint']=None if I is None else sum(I)*.5
    return estimates

def main():
    with np.load(OUT/'frozen.npz',allow_pickle=False) as f:
        params=[f['arr_'+str(i)] for i in range(4)]
    rows=[]; records=[]
    for seed in range(9100,9356):
        xy,B,r,e,c,end,w,q,noise=sample(seed)
        bridge=int(np.linalg.matrix_rank(np.delete(B,e,axis=1))<7)
        for delta in DELTAS:
            a,b=np.array([c,end])+delta*noise
            pred=predict(B,r,e,a,b,delta,params)
            for target,x in pred.items():
                truth=w[e] if target=='new' else q[e]
                rows.append(dict(seed=seed,delta=delta,edge=e,bridge=bridge,
                                 target=target,truth=truth,**x))
        records.append((xy,B,r,e,c,end,w,q,noise))
    np.savez_compressed(OUT/'reference.npz',**dict(zip(
        ['xy','B','r','edge','c','end','w','q','noise'],map(np.array,zip(*records)))))
    with open(OUT/'targets.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('Evaluated',len(rows),'scalar decisions before scoring.')
if __name__=='__main__':main()
