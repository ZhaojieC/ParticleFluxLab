"""Independent check from saved evidence. No simulation, learning or policy calls."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog,OptimizeWarning
import warnings
from pathlib import Path
warnings.filterwarnings('ignore', message='Unrecognized options.*threads',category=OptimizeWarning)
root=Path('results')
x=pd.read_csv(root/'targets.csv')
s=pd.read_csv(root/'summary.csv')
a=np.load(root/'reference.npz',allow_pickle=False)
assert len(x)==1536 and set(x.seed)==set(range(9100,9356))
assert not x.duplicated(['seed','target','delta']).any()

def eliminated(B,pre,post,d,e):
    # For fixed signs, the attainable positive magnitude is 0 <= u <= 2 |drop|.
    # Replace observations by interval bounds. No explicit weight variables.
    n,m=B.shape
    signs=np.sign(B.T@pre)
    C=B*signs
    E=np.eye(n+m)
    S,U=E[:n],E[n:]
    A=np.vstack((S,-S,S-.06*C@U,-S+.06*C@U,U-2*C.T@S,-U))
    b=np.r_[pre+d,d-pre,post+d,d-post,np.zeros(2*m)]
    def optimize(A,b,f,Aeq=None):
        ans=[]
        for k in (1.,-1.):
            r=linprog(k*f,A_ub=A,b_ub=b,A_eq=Aeq,b_eq=None if Aeq is None else [1.],
                      bounds=(None,None),method='highs-ipm',options={'threads':1})
            assert r.success,r.message
            ans.append(k*r.fun)
        return np.array(ans)
    flow=optimize(A,b,signs[e]*U[e])
    # Scale all variables by reciprocal target drop magnitude.
    T=np.column_stack((A,-b))
    T=np.vstack((T,-np.eye(n+m+1)[-1]))
    unit=optimize(T,np.zeros(len(T)),np.r_[U[e],0.],np.r_[C[:,e]@S,0.][None,:])
    return {'new':unit,'current':flow}

tests=[]
for (seed,d),g in x.groupby(['seed','delta']):
    i=seed-9100
    B,c,end,q,w,noise,e=[a[k][i] for k in ('B','c','end','q','w','noise','edge')]
    assert np.max(abs(noise))<=1 and min(w)>=0 and max(w)<=2
    pre,post=np.array([c,end])+noise*d
    ref=c.copy()
    for j,v in enumerate(B.T):
        l,r=v.argmax(),v.argmin()
        assert np.isclose(np.linalg.norm(a['xy'][i,l]-a['xy'][i,r]),a['r'][i,j])
        value=w[j]*(c[l]-c[r])
        assert abs(q[j]-value)<1e-12
        ref[l]-=.06*value;ref[r]+=.06*value
    assert np.max(abs(ref-end))<1e-12
    # Cut characterization via reachability with the target removed.
    nodes={int(B[:,e].argmax())}
    for _ in range(8):
        for col in np.delete(B,e,axis=1).T:
            pair={col.argmax(),col.argmin()}
            if nodes & pair: nodes.update(pair)
    signed=min(abs(B.T@pre))>2*d
    if signed: exact=eliminated(B,pre,post,d,e)
    for r in g.itertuples():
        assert r.bridge==(len(nodes)<8)
        assert abs(r.truth-(w[e] if r.target=='new' else q[e]))<1e-12
        assert r.row_lo<=r.truth<=r.row_hi and r.joint_lo<=r.truth<=r.joint_hi
        assert r.row_lo<=r.joint_lo+2e-7 and r.row_hi>=r.joint_hi-2e-7
        for k in ('raw','conditioned'):
            for method in ('naive','row','joint'):
                lo,hi=getattr(r,method+'_lo'),getattr(r,method+'_hi')
                v=getattr(r,k+'_'+method)
                if np.isnan(lo):
                    assert method=='naive' and np.isnan(v) and np.isnan(hi)
                    continue
                assert abs(v-np.clip(getattr(r,k),lo,hi))<1e-12
                if method!='naive':
                    assert abs(v-r.truth)<=abs(getattr(r,k)-r.truth)+1e-12
        if signed:
            l,h=exact[r.target]
            gap=(h-l)-(r.joint_hi-r.joint_lo)
            assert r.joint_lo<=l+2e-7 and h<=r.joint_hi+2e-7
            if r.target=='current':assert abs(gap)<2e-7
            tests.append([seed,d,r.target,l,h,-gap])
v=pd.DataFrame(tests,columns='seed delta target exact_low exact_high excess_width'.split())
v.to_csv(root/'signed.csv',index=False)
print(v.groupby(['target','delta']).excess_width.agg(['size','mean','max']))
for r in s.itertuples():
    g=x[(x.delta==r.delta)&(x.target==r.target)]
    if r.stratum!='all':g=g[g.bridge==int(r.stratum=='bridge')]
    p=g[r.pred];f=g[r.pred+'_'+r.method] if r.method!='none' else p
    assert r.n==len(g) and r.refused==f.isna().sum()
    if r.method!='none':
        lo=g[r.method+'_lo'];hi=g[r.method+'_hi']
        assert abs((hi-lo).mean()-r.width)<1e-10
        assert r.covered==((lo<=g.truth)&(g.truth<=hi)).sum()
    assert r.changed==((f-p).abs()>1e-7).sum()
    loss=abs(f.fillna(p)-g.truth)
    assert r.worse==(loss>abs(p-g.truth)+1e-7).sum()
    assert abs(loss.mean()-r.mae_fallback)<1e-12
print('All coverage, refusal, width, correction, safety and fallback checks passed.')
