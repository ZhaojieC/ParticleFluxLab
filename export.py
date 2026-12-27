"""Export one short thermal trajectory for a worked file round trip."""
import csv
import numpy as np
from pathlib import Path
from dpd import simulate
from cloud import sequence
from inverse import load
def export(folder):
    folder=Path(folder)
    folder.mkdir(exist_ok=True)
    graphs,_=simulate(36,500,.01)
    steps=graphs[:5]
    rows,end=sequence(steps,1+.3*np.sin(np.arange(36)),.01)
    s=folder/'states.csv';e=folder/'edges.csv'
    with open(s,'w') as f,open(e,'w') as g:
        a=csv.writer(f);b=csv.writer(g)
        a.writerow(['step','dt']+['c'+str(i) for i in range(36)])
        b.writerow(['step','i','j','p0','p1','p2'])
        for k,((B,x,u),(c,_)) in enumerate(zip(steps,rows)):
            a.writerow([k,.01,*c])
            for i,j,r,q in zip(B.argmax(0),B.argmin(0),x,u):
                b.writerow([k,i,j,q,q*np.exp(-10*r*r),q*np.sin(6*r)])
        a.writerow([len(steps),.01,*end])
    M,y,P=load(s,e)
    fit=np.linalg.lstsq(M,y,rcond=None)[0]
    print('matched radial reference only',M.shape,fit,'max discrepancy',abs(M@fit-y).max())
    np.testing.assert_allclose(fit,[.6,1.25,.24],atol=1e-10,rtol=0)
if __name__=='__main__':export('thermal_example')
