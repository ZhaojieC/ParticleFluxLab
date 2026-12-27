"""Classroom controls. Run python lesson.py."""
import numpy as np
from exchange import incidence,design,advance,residual
def triangle():
    B=incidence(3,[(0,1),(1,2),(0,2)])
    u=np.ones(3)
    v=np.array([1.5,1.5,.75])
    c=np.array([2.,1.,0.])
    p=np.array([.5,2.,.5])
    M=design(B,c)
    assert np.linalg.matrix_rank(M)==2
    assert np.linalg.matrix_rank(np.vstack([M,design(B,p)]))==3
    assert abs(residual(M,np.array([0.,0.,2.]))-2/3)<1e-12
    assert residual(M,B[0]*(B.T@c))<1e-12
    a=b=c
    for k in range(40):
        assert np.allclose(a,1+.7**k*(c-1),atol=1e-13,rtol=0)
        assert np.allclose(a,b) and abs(a.sum()-3)<1e-13
        a,b=advance(B,a,u,.1),advance(B,b,v,.1)
    print("passive rates",M@u,M@v,"reset rates",design(B,p)@u,design(B,p)@v)
    for w,h in [(-u,.1),(u,1.)]:
        try: advance(B,c,w,h)
        except ValueError: continue
        raise AssertionError("unsafe step accepted")
def ring():
    last=1.
    for n in (16,32,64,128):
        s=np.sin(2*np.pi*np.arange(n)/n)
        c=1+.5*s
        steps=n*n//16
        h=.25/n**2
        for _ in range(steps):
            c+=.25*(np.roll(c,1)+np.roll(c,-1)-2*c)
        gain=(1-np.sin(np.pi/n)**2)**steps
        assert np.max(abs(c-1-.5*gain*s))<1e-12 and min(c)>=0
        err=np.max(abs(c-1-.5*np.exp(-4*np.pi**2*h*steps)*s))
        print(n,steps,gain,err,last/err if n>16 else '-')
        assert err<last
        last=err
if __name__=="__main__":
    triangle()
    ring()
