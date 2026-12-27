"""Isothermal 2D DPD. Conservative velocity Verlet with exact pair OU sweeps."""
import csv,sys
from pathlib import Path
import numpy as np
from exchange import incidence,advance
from cloud import truth,transfer
def contacts(x,L,ij):
    i,j=ij
    r=x[i]-x[j];r-=L*np.rint(r/L)
    d=np.linalg.norm(r,axis=1)
    m=d<1
    return i[m],j[m],d[m],r[m]/d[m,None]
def force(n,p):
    i,j,d,e=p
    f=25*(1-d[:,None])*e
    return np.column_stack([np.bincount(i,u,minlength=n)-np.bincount(j,u,minlength=n) for u in f.T])
def sweep(v,p,h,rng):
    i,j,d,e=p
    a=np.exp(-2*4.5*(1-d)**2*h)
    noise=np.sqrt(2*(1-a*a))*rng.normal(size=len(d))
    vx,vy=v.T
    for l,r,u,w,b,z in zip(i,j,e[:,0],e[:,1],a-1,noise):
        delta=.5*(b*((vx[l]-vx[r])*u+(vy[l]-vy[r])*w)+z)
        vx[l]+=delta*u; vx[r]-=delta*u
        vy[l]+=delta*w; vy[r]-=delta*w
def simulate(n,rep,h,short=False):
    rng=np.random.default_rng([rep,n])
    L=np.sqrt(n/3)
    x=np.indices((int(np.sqrt(n)),)*2).reshape(2,-1).T/np.sqrt(3.)
    v=rng.normal(size=(n,2));v-=v.mean(0)
    ij=np.triu_indices(n,1)
    p=contacts(x,L,ij);f=force(n,p)
    burn=round((.2 if short else 3)/h)
    count=round((.4 if short else 5)/h)
    temp=[];graphs=[];mom=0.;mass=0.;cfl=0.
    c=1+.6*np.sin(2*np.pi*x[:,0]/L)
    total=c.sum();low=min(c)
    for k in range(burn+count):
        v+=.5*h*f
        x=(x+h*v)%L
        p=contacts(x,L,ij);f=force(n,p)
        v+=.5*h*f
        sweep(v,p,h,rng)
        mom=max(mom,np.linalg.norm(v.sum(0)))
        if k<burn: continue
        temp.append((v*v).sum()/(2*(n-1)))
        i,j,d,e=p
        B=incidence(n,np.column_stack([i,j]))
        g=(1-d)**2;w=g*truth(d)
        if len(graphs)<round(.4/h): graphs.append((B,d,g))
        cfl=max(cfl,h*max(abs(B)@w))
        c=advance(B,c,w,h)
        low=min(low,min(c));mass=max(mass,abs(c.sum()-total))
    return graphs,dict(rep=rep,n=n,dt=h,temperature=np.mean(temp),momentum=mom,
                       mass=mass,minimum=low,cfl=cfl,Tsteps=len(temp))
def main():
    Path('evidence').mkdir(exist_ok=True)
    if 'check' in sys.argv:
        for n in (36,49): print(simulate(n,500,.02,True)[1])
        return
    with open('evidence/thermo.csv','w') as f,open('evidence/dpd.csv','w') as g:
        w=b=None
        for rep in range(500,508):
            for dt in (.02,.01,.005):
                tr,a=simulate(36,rep,dt)
                te,c=simulate(49,rep,dt)
                if w is None:
                    w=csv.DictWriter(f,fieldnames=a);w.writeheader()
                w.writerows([a,c]);f.flush()
                for row in transfer(tr[:3],te,rep,.01,np.random.default_rng([rep,9]),dt):
                    row['dt']=dt
                    if b is None:
                        b=csv.DictWriter(g,fieldnames=row);b.writeheader()
                    b.writerow(row)
                g.flush()
if __name__=='__main__': main()
