"""Aggregate locked predictions. Each group contains one row per independent graph."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from systems import OUT

data=pd.read_csv(OUT/'targets.csv')
assert len(data)==1536 and not data.duplicated(['seed','target','delta']).any()
rng=np.random.default_rng(610)
stats=[]
def score(x,d,t,stratum):
    n=len(x)
    assert n==x.seed.nunique()
    for pred in ('raw','conditioned','simple','midpoint'):
        err=(x[pred]-x.truth).abs()
        for method in (['none','naive','row','joint'] if pred in ('raw','conditioned') else ['none']):
            a=x[pred] if method=='none' else x[pred+'_'+method]
            ok=a.notna()
            if method!='none':
                L,R=x[method+'_lo'],x[method+'_hi']
                inside=(L<=x.truth)&(x.truth<=R)
                width=(R-L).mean()
                count=int(inside.sum())
            else:
                width=count=np.nan
            loss=(a-x.truth).abs()
            change=loss.fillna(err)-err
            ci=np.quantile(rng.choice(change.to_numpy(),size=(10000,n)).mean(1),[.025,.975])
            stats.append(dict(target=t,delta=d,stratum=stratum,n=n,pred=pred,method=method,
                              answered=int(ok.sum()),refused=int((~ok).sum()),covered=count,
                              width=width,changed=int(((a-x[pred]).abs()>1e-7).sum()),
                              improved=int((change < -1e-7).sum()),worse=int((change>1e-7).sum()),
                              mae_answered=loss.mean(),mae_fallback=loss.fillna(err).mean(),
                              difference=change.mean(),low=ci[0],high=ci[1],
                              common_width=((R-L)[x.naive_lo.notna()]).mean() if method!='none' else np.nan))
for (d,t),x in data.groupby(['delta','target']):
    score(x,d,t,'all')
    for k,name in enumerate(['cycle','bridge']):
        score(x[x.bridge==k],d,t,name)
s=pd.DataFrame(stats)
s.to_csv(OUT/'summary.csv',index=False)
# Display means for the controlled query and paired reductions by target.
fig,axes=plt.subplots(1,3,figsize=(7.05,2.55),layout='constrained')
plt.rcParams['pdf.fonttype']=42
g=s.query("stratum=='all' and pred=='raw'")
for name,lab,col,m in [('none','Raw','#444444','o'),('naive','Exact input','#c04c14','v'),
                    ('row','Row','#178863','s'),('joint','Joint','#11578b','D')]:
    x=g.query("target=='new' and method==@name").sort_values('delta')
    axes[0].plot(range(3),x.mae_fallback,color=col,label=lab,marker=m,ms=4)
    if name!='none':
        axes[1].plot(range(3),x.changed/x.n,color=col,marker=m,ms=4)
        axes[2].plot(range(3),x.width,color=col,marker=m,ms=4)
for a,title in zip(axes,['a   Error with fallback','b   Fraction changed','c   Mean width']):
    a.set_title(title,fontsize=9,loc='left',fontweight='bold')
    a.set_xticks(range(3),['.001','.01','.04']);a.tick_params(labelsize=8)
    a.set_xlabel('State error bound',fontsize=8)
    a.spines[['top','right']].set_visible(False)
    a.grid(axis='y',alpha=.2)
    a.set_ylim(bottom=0)
axes[1].legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='upper center',
               bbox_to_anchor=(.5,-.29),fontsize=8,frameon=False)
fig.savefig(OUT/'safety.pdf',bbox_inches='tight')
