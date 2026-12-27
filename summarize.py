"""Regenerate the paired v2 tables, adoption screen and vector plot."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

out = Path('evidence')
data = pd.read_csv(out/'v2_rows.csv')
keys = ['family','observed','policy']
metrics = ['target','flux','roll']
assert len(data)==6912 and data.groupby(keys+['rep']).size().eq(3).all()
assert np.isfinite(data[metrics]).all().all() and data.drift.max()<1e-12 and data.minimum.min()>=0
u = data.groupby(keys+['rep'])[metrics].mean().reset_index()
u.to_csv(out/'v2_units.csv',index=False)
means = u.groupby(keys)[metrics].mean()
means.to_csv(out/'v2_means.csv')
rng = np.random.default_rng(1729)
results, screen = [], []
for (family,obs),g in u.groupby(keys[:2]):
    passed = True
    for metric in metrics:
        x = g.pivot(index='rep',columns='policy',values=metric)
        assert x.shape==(64,9)
        for name in x.columns:
            if name=='learned': continue
            d = (x.learned-x[name]).to_numpy()
            q = np.quantile(rng.choice(d,(10000,64)).mean(axis=1),[.025,.975])
            if name in ('affine','nearest') and metric=='target':
                passed &= q[1]<0
            results.append(dict(family=family,observed=obs,metric=metric,baseline=name,
                                wins=(d<0).sum(),ties=(d==0).sum(),mean=d.mean(),lo=q[0],hi=q[1]))
        if metric=='flux':
            ratio = x.learned.mean()/x.learnedD.mean()
    screen.append(dict(family=family,observed=obs,target_pass=passed,ratio=ratio,
                       adopt=passed and ratio<=1.25))
pd.DataFrame(screen).to_csv(out/'v2_screen.csv',index=False)
pd.DataFrame(results).to_csv(out/'v2_paired.csv',index=False)
fig,axes = plt.subplots(1,2,figsize=(6.95,2.65),layout='constrained',sharey=True)
for a,family,title in zip(axes,['smooth','shift'],['a   Smooth materials','b   Higher frequency']):
    for j,name in enumerate(['random','spread','committee','affineD','affine','nearest','learnedD']):
        for k,obs,col in [(0,'rates','#145b85'),(1,'states','#b64a11')]:
            row = next(r for r in results if r['family']==family and r['observed']==obs
                       and r['metric']=='target' and r['baseline']==name)
            y = j+.23*k
            a.plot([row['lo'],row['hi']],[y,y],color=col,lw=1.3)
            a.scatter(row['mean'],y,color=col,s=12,label=obs if j==0 else None)
    a.locator_params(axis='x',nbins=4)
    a.axvline(0,color='black',ls=':',lw=.9)
    a.set_title(title,fontsize=10,loc='left')
    a.set_xlabel('Target error difference',fontsize=9)
    a.tick_params(labelsize=8)
    a.spines[['top','right']].set_visible(False)
axes[0].set_yticks(np.arange(7)+.115,['Random','Extremes','Committee','Affine D','Affine target','Nearest','Learned D'])
axes[0].invert_yaxis()
axes[0].legend(loc='upper left',frameon=False,ncol=2,bbox_to_anchor=(0,-.22),fontsize=8)
Path('plots').mkdir(exist_ok=True)
fig.savefig('plots/transfer.pdf',bbox_inches='tight')
print(pd.DataFrame(screen))
