"""Summaries computed from paired configuration means. All runs retained."""
from pathlib import Path
import pandas as pd
import numpy as np
path=Path('evidence')
names=['full','guard','cloud','dpd']
def read(name):
    d=pd.read_csv(path/(name+'.csv'))
    if name in ['full','guard']:
        d['case']=np.select([d.curve==1,d.broken==1,d.noise==0,d.noise==.1],
                             ['curved','radial','exact','noisy'],default='affine')
    elif name=='cloud': d['case']=d.amp.astype(str)
    else: d['case']=d.dt.astype(str)
    return d
def summary(name):
    d=read(name)
    idx=names.index(name)
    assert len(d)==[3840,1024,640,480][idx],name
    keys=['case','model','policy']
    assert not d.duplicated(keys+['rep','seed']).any()
    cols=[k for k in ['target','flux','fit','rate','roll','minimum','mass','residual','rank'] if k in d]
    assert np.isfinite(d[d.model!='node'][cols]).all().all()
    assert np.isfinite(d[['roll','mass','minimum']]).all().all()
    count=d.groupby(keys+['rep']).size()
    for (case,m,p,r),n in count.items(): assert n==(3 if m in ('node','edge') else 1)
    u=d.groupby(keys+['rep'])[cols].mean().reset_index()
    assert (u.groupby(keys).size()==(8 if name=='dpd' else 16)).all()
    u.to_csv(path/(name+'_units.csv'),index=False)
    a=u.groupby(keys)[cols].mean()
    a.to_csv(path/(name+'_means.csv'))
    rows=[]
    rng=np.random.default_rng(715)
    for (case,m),g in u.groupby(keys[:2]):
        if m=='oracle': continue
        for metric in ('target','flux','roll'):
            if m=='node' and metric!='roll': continue
            x=g.pivot(index='rep',columns='policy',values=metric)
            for p in x:
                if p=='target': continue
                diff=(x.target-x[p]).values
                boot=rng.choice(diff,(10000,len(diff))).mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
                rows.append(dict(case=case,model=m,metric=metric,baseline=p,n=len(x),
                            wins=(diff<0).sum(),ties=(diff==0).sum(),mean=diff.mean(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(path/(name+'_paired.csv'),index=False)
if __name__=='__main__':
    for name in names: summary(name)
    t=pd.read_csv(path/'thermo.csv')
    assert len(t)==48 and not t.duplicated(['n','dt','rep']).any()
    t.groupby(['dt','n']).agg(T=('temperature','mean'),sd=('temperature','std'),
        momentum=('momentum','max'),mass=('mass','max'),minimum=('minimum','min'),
        cfl=('cfl','max')).to_csv(path/'thermo_summary.csv')
