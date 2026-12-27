"""Independent algebra and evidence checks. Does not simulate evaluation responses."""
import numpy as np
import pandas as pd
from acquisition import OUT, PAIRS, SEEDS, POLICIES, SD, components, geometry, graph, treatment

ledger = pd.read_csv(OUT/'v2_choices.csv')
rows = pd.read_csv(OUT/'v2_rows.csv')
assert set(ledger.rep)==set(range(2000,2064))
assert set(ledger.seed)==set(SEEDS) and set(ledger.policy)==set(POLICIES)
keys = ['rep','seed','policy']
assert len(ledger)==1728 and not ledger.duplicated(keys).any()
assert (ledger.pick.eq(-1)==ledger.policy.eq('passive')).all()
assert len(rows)==6912 and not rows.duplicated(keys+['family','observed']).any()
assert rows.merge(ledger,on=keys+['pick'],validate='many_to_one').shape[0]==len(rows)
assert rows.minimum.min()>=0 and rows.drift.max()<1e-12
with np.load(OUT/'v2_features.npz',allow_pickle=False) as bank:
    assert len(bank.files)==192
    for (r,s),df in ledger.groupby(['rep','seed']):
        z,ph,Z,phase,_,c = geometry(r)
        G = graph(z,ph,0)
        assert np.max(abs(components(G,c)[1]))<1e-13
        V = bank[f's{s}_{r}']
        assert V.shape==(31,24) and np.isfinite(V).all()
        # In one selected triplet the derivative vector is g*(1.5,-3,1.5).
        # The two columns have disjoint support. Evaluate the 2x2 dual
        # independently of the acquisition code's 24x24 primal inverse.
        g = G[3][G[1]==0][::2]
        idx = np.asarray(PAIRS)
        X = (np.sqrt(13.5)*g[:,None]*V[:12])[idx]
        K = X@X.transpose(0,2,1) + SD**2*np.eye(2)
        b = X@V[12]
        gain = (np.linalg.solve(K,b[:,:,None])[:,:,0]*b).sum(axis=1)
        picks = df.set_index('policy').pick
        assert np.isclose(gain[picks.learned],gain.max(),rtol=1e-9,atol=1e-12)
        assert picks.learnedD==np.argmax(np.linalg.det(K))
        assert picks.nearest==PAIRS.index(tuple(sorted(np.argsort(abs(z-Z[0]))[:2])))
        assert picks.spread==10
        assert picks.committee==np.argmax(np.var(X,axis=2).sum(1))
u = pd.read_csv(OUT/'v2_units.csv')
for name in ['target','flux','roll']:
    idx = ['rep','family','observed','policy']
    np.testing.assert_allclose(rows.groupby(idx)[name].mean(),u.set_index(idx).sort_index()[name],atol=1e-13)
p = pd.read_csv(OUT/'v2_paired.csv')
for r in p.itertuples():
    g = u[(u.family==r.family)&(u.observed==r.observed)]
    x = g.pivot(index='rep',columns='policy',values=r.metric)
    d = x.learned-x[r.baseline]
    assert len(d)==64 and (d==0).sum()==r.ties and (d<0).sum()==r.wins
    assert abs(d.mean()-r.mean)<1e-12
for r in pd.read_csv(OUT/'v2_screen.csv').itertuples():
    g = u[(u.family==r.family)&(u.observed==r.observed)].groupby('policy').flux.mean()
    q = p[(p.family==r.family)&(p.observed==r.observed)&(p.metric=='target')&
          p.baseline.isin(['affine','nearest'])]
    assert len(q)==2 and np.isclose(r.ratio,g.learned/g.learnedD)
    assert r.adopt==((q.hi.max()<0) and g.learned<=1.25*g.learnedD)
print('Verified all 192 dual designs, locked responses, paired results and screens.')
