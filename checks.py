import numpy as np
from exchange import *
from inverse import load,interval
from lesson import triangle,ring
from study import graph,frame,law
from dpd import sweep,force
from pathlib import Path
import tempfile

def test():
    triangle();ring()
    S,E='example/states.csv','example/edges.csv'
    M,y,P=load(S,E)
    assert np.allclose(interval(M,y,P,np.array([0,0,2])),[0,3])
    assert np.allclose(interval(M,y,P,np.array([1,0,2])),[3,3])
    assert np.allclose(interval(M,y,P,np.array([1,0,2]),.1),[2.9,3.1])
    with tempfile.TemporaryDirectory(dir='.') as d:
        f=Path(d)/'bad.csv'
        for bad in ['0,1,0,0,1,0','2,0,1,1,0,0','0,3,2,0,1,0','0,1,1,1,0,0']:
            f.write_text(Path(E).read_text()+bad+'\n')
            try: load(S,f)
            except ValueError: continue
            raise AssertionError('bad contact accepted')
    G=graph(np.array([0.,.5,1.]),np.zeros(3),0)
    c=np.arange(9.)/9
    B=G[0]; w=law(G,False)
    L,Q,*_=frame(G,c)
    assert np.allclose(L@Q@np.array([.55,1.25,1.6,.5,.7,1.25]),design(B,c)@w)
    # Scalar pair loop independent of the matrix implementation.
    r=np.zeros_like(c)
    for b,v in zip(B.T,w):
        i,j=b.argmax(),b.argmin()
        q=v*(c[i]-c[j]);r[i]-=q;r[j]+=q
    assert np.allclose(c+.06*r,advance(B,c,w,.06))
    assert np.allclose(design(-B,c),design(B,c))
    p=np.array([c.size-1,*range(c.size-1)])
    assert np.allclose(advance(B[p],c[p],w,.06),advance(B,c,w,.06)[p])
    # Distinct positive channel laws give identical passive motion.
    u=np.tile([2.,1.,0.],3)
    for k in range(20):
        G=graph(np.array([0.,.5,1.]),np.arange(3.),k)
        B,t,z,g=G
        w=law(G,False); v=w+g*np.choose(t,[.2,-.1,0.])
        u1=advance(B,u,w,.06)
        assert np.allclose(u1,advance(B,u,v,.06))
        u=u1
    # OU pair with zero Gaussian increment.
    p=(np.array([0]),np.array([1]),np.array([.5]),np.array([[1.,0.]]))
    assert np.allclose(force(2,p),[[12.5,0],[-12.5,0]])
    v=np.array([[1.,2.],[-1.,-2.]])
    class Quiet:
        def normal(self,size): return np.zeros(size)
    sweep(v,p,.1,Quiet())
    assert np.allclose(v,[[np.exp(-.225),2.],[-np.exp(-.225),-2.]])
    print('All controls passed')
if __name__=='__main__':test()
