"""Score the locked probes. No design decisions are made here."""
import time
import numpy as np
import pandas as pd
from acquisition import (geometry, material, weights, components, treatment,
                         OUT, PAIRS, SEEDS, POLICIES, SD, H, graph, design, advance)


def measured(G, c, f, draws, states):
    y = design(G[0],c) @ weights(G,f)
    a, b = draws
    if states:
        before = c + a*(H*SD/np.sqrt(2))
        after = c + H*y + b*(H*SD/np.sqrt(2))
        return before, (after-before)/H
    return c, y + SD*(b-a)/np.sqrt(2)


def fit(G, rows, V):
    M, u = [], []
    for c,y in rows:
        baseline,L = components(G,c)
        M.append(L@V)
        u.append(y-baseline)
    X = np.vstack(M)
    return np.linalg.solve(X.T@X+SD**2*np.eye(V.shape[1]),X.T@np.concatenate(u))


def evaluate(rep, choices, bank):
    z,ph,Z,phase,init,c = geometry(rep)
    G = graph(z,ph,0)
    frames = [graph(Z,phase,k) for k in range(20)]
    rng = np.random.default_rng([rep,9207])
    coeff = rng.uniform(-1,1,4)
    noise = rng.normal(size=(2,2,len(c)))
    for shifted in (False,True):
        f = material(z,coeff,shifted)
        truth = material(Z,coeff,shifted)
        endpoint = init.copy()
        for T in frames:
            endpoint = advance(T[0],endpoint,weights(T,truth),H)
        T = frames[0]
        for states in (False,True):
            base = measured(G,c,f,noise[0],states)
            for r in choices.itertuples():
                assert np.isclose(r.q,Z[0])
                V = bank[f's{r.seed}_{rep}']
                assert V.shape==(31,24)
                rows = [base]
                if r.pick!=-1:
                    reset = treatment(PAIRS[r.pick])
                    rows.append(measured(G,reset,f,noise[1],states))
                start = time.perf_counter()
                theta = fit(G,rows,V[:12])
                raw = V[12:]@theta
                estimate = np.clip(raw,-.9,.9)
                elapsed = time.perf_counter()-start
                diff = (T[0].T@init)*(weights(T,estimate)-weights(T,truth))
                pred = init.copy()
                for J in frames:
                    pred = advance(J[0],pred,weights(J,estimate),H)
                yield dict(rep=rep,seed=r.seed,policy=r.policy,pick=r.pick,
                           family='shift' if shifted else 'smooth',
                           observed='states' if states else 'rates',
                           target=abs(diff[2]),flux=np.mean(diff**2)**.5,
                           roll=np.mean((endpoint-pred)**2)**.5,
                           drift=abs(pred.sum()-init.sum()),minimum=pred.min(),
                           clipped=int(np.sum(abs(raw)>.9)),fit_s=elapsed)


if __name__=='__main__':
    choices = pd.read_csv(OUT/'v2_choices.csv')
    assert len(choices)==64*len(SEEDS)*len(POLICIES)
    assert not choices.duplicated(['rep','seed','policy']).any()
    with np.load(OUT/'v2_features.npz') as cache:
        bank = dict(cache)
    results = [r for rep, group in choices.groupby('rep') for r in evaluate(rep,group,bank)]
    pd.DataFrame(results).to_csv(OUT/'v2_rows.csv', index=False)
