"""Balance intervals for a single fixed graph and two measured Euler frames."""
import numpy as np
from scipy.optimize import linprog, lsq_linear
from scipy.optimize import OptimizeWarning
import warnings

PAD = 1e-8

def project(x, bounds):
    if bounds is None:
        return None
    lo, hi = bounds
    if lo > hi or not np.isfinite([x,lo,hi]).all():
        raise ValueError('invalid interval or prediction')
    return min(hi,max(lo,x))

def extrema(A,b,box,t):
    """Re-evaluate the LP dual on a finite box. No equality multipliers needed."""
    lower,upper = np.array(box).T
    result=[]
    for sign in (1,-1):
        f=sign*t
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Unrecognized options.*threads',category=OptimizeWarning)
            r=linprog(f,A_ub=A,b_ub=b,bounds=box,method='highs',
                      options={'threads':1,'primal_feasibility_tolerance':1e-9,
                               'dual_feasibility_tolerance':1e-9})
        if r.status==2:
            return None
        if not r.success:
            raise RuntimeError(r.message)
        dual=np.minimum(0.,r.ineqlin.marginals)
        rem=f-A.T@dual
        bound=b@dual+np.minimum(rem*lower,rem*upper).sum()
        if abs(bound-r.fun)>1e-6:
            raise ArithmeticError('check primal-dual agreement')
        result.append(sign*(bound-PAD))
    return tuple(result)

def joint(B,a,b,h,delta,U):
    """Variables ordered as latent initial values, conductances, edge flows."""
    n,m=B.shape
    I=np.eye(n+2*m)
    C,W,Q=I[:n],I[n:n+m],I[n+m:]
    R=C-h*B@Q
    H=B.T@C
    lo=B.T@a-2*delta
    hi=B.T@a+2*delta
    low=lo[:,None]*W
    high=hi[:,None]*W
    A=np.vstack([R,-R,low-Q,Q-high,high+U*H-Q,Q-low-U*H])
    rhs=np.r_[b+delta,-b+delta,np.zeros(2*m),U*hi,-U*lo]
    box=list(zip(a-delta,a+delta))+[(0,U)]*m
    box+=list(zip(np.minimum(0,U*lo),np.maximum(0,U*hi)))
    return A,rhs,box,W,Q

def bounds(B,a,b,h,delta,U,e,mode):
    if min(h,U)<=0 or delta<0 or not np.isfinite([h,U,delta]).all():
        raise ValueError('require step, error bound and finite cap')
    if mode=='joint':
        A,rhs,box,W,Q=joint(B,a,b,h,delta,U)
        return {k:extrema(A,rhs,box,t) for k,t in [('new',W[e]),('current',Q[e])]}
    if mode not in ('naive','row'):
        raise ValueError('unknown mode')
    d=0 if mode=='naive' else delta
    drops=B.T@a
    M=-B*drops
    y=(b-a)/h
    A=np.vstack([M,-M])-2*d*np.vstack([abs(B),abs(B)])
    rhs=np.r_[y,-y]+2*d/h
    u=np.eye(B.shape[1])[e]
    unit=extrema(A,rhs,[(0,U)]*len(u),u)
    if unit is None:
        return dict(new=None,current=None)
    corners=np.outer(unit,drops[e]+np.array([-2*d,2*d]))
    return dict(new=unit,current=(corners.min()-PAD,corners.max()+PAD))

def ridge(B,a,b,h,U,prior):
    M=-B*(B.T@a)
    return lsq_linear(np.vstack([M,.1*np.eye(len(prior))]),
                      np.r_[(b-a)/h,.1*prior],bounds=(0,U)).x
