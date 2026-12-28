"""Equal-capacity exchange on oriented edges. All arrays in float64."""
import numpy as np
def incidence(n, edges):
    e=np.asarray(edges,int)
    if e.ndim!=2 or e.shape[1]!=2 or np.any(e<0) or np.any(e>=n) or np.any(e[:,0]==e[:,1]):
        raise ValueError("bad edges")
    B=np.zeros((n,len(e)))
    B[e[:,0],np.arange(len(e))]=1
    B[e[:,1],np.arange(len(e))]=-1
    return B

def design(B,c,P=None):
    M=-B*(B.T@c)
    return M if P is None else M@P

def advance(B,c,w,h):
    if not all(np.isfinite(a).all() for a in (B,c,w,h)) or min(c)<0 or min(w)<0 or h<=0 or h*max(abs(B)@w)>1+1e-14:
        raise ValueError("invalid state or unsafe timestep")
    return c+h*design(B,c)@w

def residual(M,t):
    return np.linalg.norm(t-M.T@np.linalg.lstsq(M.T,t,rcond=None)[0])

def select(M,probes,t,ridge=.01):
    """Return target and determinant minimizers and respective scores."""
    if ridge<=0: raise ValueError("positive regularization required")
    I=M.T@M+ridge*np.eye(M.shape[1])
    scores=[]
    for P in probes:
        H=I+P.T@P
        scores.append((t@np.linalg.solve(H,t),-np.linalg.slogdet(H)[1]))
    return np.argmin(scores,axis=0),np.array(scores)
