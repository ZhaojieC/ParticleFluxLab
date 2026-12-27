"""Recreate vector figures from machine-readable configuration means."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
from lesson import triangle
from exchange import incidence,advance
mpl.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                      'pdf.fonttype':42,'axes.titlelocation':'left','axes.titleweight':'bold'})
out=Path('plots');out.mkdir(exist_ok=True)
blue='#11578b';orange='#c04c14';green='#087960';gray='#646774'
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def example():
    B=incidence(3,[(0,1),(1,2),(0,2)])
    fig,ax=plt.subplots(1,3,figsize=(7,2.13),layout='constrained')
    for w,color,style,label in [(np.ones(3),blue,'-','I'),(np.array([1.5,1.5,.75]),orange,'--','II')]:
        for case,c in enumerate([np.array([2.,1.,0.]),np.array([.5,2.,.5])]):
            x=[];j=[]
            for k in range(11):
                x.append(c[0]);j.append(w[2]*(c[0]-c[2]))
                c=advance(B,c,w,.1)
            ax[2*case].plot(x,style,color=color,label=label,lw=2)
            if not case: ax[1].plot(j,style,color=color,lw=2)
    for a,t in zip(ax,['a   Passive node 1','b   Passive flux 1–3','c   Reset node 1']):
        a.set_title(t,fontsize=10)
        a.set_xlabel('Euler step');a.grid(axis='y',alpha=.2)
    ax[0].legend(frameon=False)
    save(fig,'triangle')
colors={'target':orange,'D':blue,'guard':green,'spread':gray,'random':'#8c6bb1',
        'nearest':'#9b693e','passive':'#444444','fixed':'#999999'}
def panel(ax,d,metric,order,title):
    for j,p in enumerate(order):
        x=d[d.policy==p][metric].to_numpy()
        ax.scatter(x,np.full(len(x),j)+np.linspace(-.17,.17,len(x)),s=9,color=colors[p],alpha=.5,linewidths=0)
        ax.plot(x.mean(),j,'D',mec='black',ms=5,mfc=colors[p])
    ax.set_yticks(range(len(order)),order);ax.invert_yaxis()
    ax.set_xscale('log');ax.set_title(title,fontsize=10);ax.grid(axis='x',alpha=.18)
def units(name):
    return pd.read_csv('evidence/'+name+'_units.csv',dtype={'case':str}).query("model=='edge'")
if __name__=='__main__':
    example()
    for name,case,order in [('full','affine',['passive','fixed','random','spread','D','target']),
        ('guard','curved',['spread','D','target','guard']),('cloud','0.01',['passive','random','nearest','D','target'])]:
        d=units(name);d=d[d.case==case]
        fig,ax=plt.subplots(1,3,figsize=(7,2.42),layout='constrained')
        for a,key,title in zip(ax,['target','flux','roll'],['a   Target error','b   Flux RMSE','c   Rollout RMSE']):
            panel(a,d,key,order,title)
        save(fig,name)

def thermal():
    fig,axs=plt.subplots(1,3,figsize=(7.05,2.35),layout='constrained')
    temps=pd.read_csv('evidence/thermo.csv')
    d=units('dpd').copy();d['dt']=d.case.astype(float)
    vals=[.005,.01,.02]
    ticks=['.005','.01','.02']
    xs=np.arange(3)
    a=axs[0]
    a.axhline(1,color=gray,ls=':',lw=1)
    for n,offset,color in [(36,-.11,blue),(49,.11,orange)]:
        g=temps[temps.n==n].groupby('dt').temperature
        a.errorbar(xs+offset,g.mean(),yerr=g.std(),fmt='o',ms=4,capsize=3,color=color,label=str(n))
    a.legend(ncol=2,loc='upper center',frameon=False,fontsize=7,columnspacing=.4,handletextpad=.2)
    a.set_ylim(.9,1.13);a.set_title('a   Temperature',fontsize=10)
    for a,metric,title in zip(axs[1:],['target','roll'],['b   Target error','c   Rollout RMSE']):
        for p,m in [('random','^'),('D','s'),('target','o')]:
            g=d[d.policy==p].groupby('dt')[metric].mean()
            a.plot(xs,g,marker=m,color=colors[p],label=p,lw=1.5,ms=4)
        a.set_title(title,fontsize=10);a.set_ylim(bottom=0)
    axs[1].legend(frameon=False,fontsize=7,handlelength=1,loc='upper center',ncol=3,handletextpad=.25,columnspacing=.45)
    axs[1].set_ylim(0,.17)
    for a in axs:
        a.set_xticks(xs,ticks);a.set_xlabel('Step size');a.grid(axis='y',alpha=.2);a.set_xlim(-.38,2.38)
    save(fig,'dpd')
if __name__=='__main__':thermal()
