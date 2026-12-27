"""Fast analytic checks without training or evaluation systems."""
import numpy as np
from intervals import bounds,project
B=np.array([[1.,0.,1.],[-1.,1.,0.],[0.,-1.,-1.]])
a=np.array([2.,1.,0.])
b=np.array([1.7,1.,.3])
for mode in ('row','joint','naive'):
    d=bounds(B,a,b,.1,0.,2.,2,mode)
    # a_adj in [0,2] implies q_bypass=3-a_adj in [1,3].
    np.testing.assert_allclose(d['current'],[1,3],atol=5e-8,rtol=0)
    np.testing.assert_allclose(d['new'],[.5,1.5],atol=5e-8,rtol=0)
assert bounds(B,a,b+.01,.1,0,2,0,'naive')['new'] is None
assert project(1,None) is None
for x in [-3.,.5,8.]:
    for truth in np.linspace(.2,.8,13):
        assert abs(project(x,(.2,.8))-truth)<=abs(x-truth)
assert abs(project(2,(20/11,102/55))-2)>0
try: bounds(B,a,b,.1,.01,np.inf,0,'joint')
except ValueError: pass
else: raise AssertionError
print('Triangle, cap, infeasibility and scalar safety checks passed')
