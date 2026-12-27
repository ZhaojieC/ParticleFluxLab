"""Supplemental transfer study. Run lock before evaluate. No test response in lock."""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from study import graph, H
from exchange import design, advance

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
OUT = Path("evidence")
SD = .02
PAIRS = list(itertools.combinations(range(12), 2))
SEEDS = (41, 43, 47)
POLICIES = ("passive", "random", "spread", "nearest", "committee",
            "affine", "affineD", "learnedD", "learned")


def material(z, coefficients, shifted=False):
    angle = (6 if shifted else 2) * np.pi * z
    return np.stack([np.full_like(z, .12), .18*(2*z-1),
                     .27*np.sin(angle), .20*np.cos(angle)], axis=-1) @ coefficients


def system(n, rng, query=False):
    z = np.sort(rng.random(n)) if not query else rng.random(n)
    if query:
        z[0] = rng.uniform(.1, .9)
    ph = rng.uniform(0, 6.28, n)
    return z, ph


def treatment(pair):
    x = np.ones((12, 3))
    x[list(pair)] = [.5, 2., .5]
    return x.ravel()


def components(G, c):
    """Return baseline rate and derivative wrt f for each site."""
    B, k, _, g = G
    M = design(B, c)*g
    L = M[:, k==0].reshape(len(c), -1, 2).sum(2) - .5*M[:, k==1]
    return M.sum(1), L


def weights(G, f):
    _, k, _, g = G
    w = g.copy()
    w[k==0] *= 1 + f.repeat(2)
    w[k==1] *= 1 - f/2
    return w


def training():
    features, operators, observations = [], [], []
    for rep in range(1000,1024):
        rng = np.random.default_rng(rep)
        z, ph = system(12, rng)
        G = graph(z, ph, 0)
        f = material(z, rng.uniform(-1,1,4))
        rows, deviations = [], []
        for pair in rng.permutation(12).reshape(6,2):
            c = treatment(pair)
            base, L = components(G,c)
            y = design(G[0],c) @ weights(G,f) + SD*rng.normal(size=len(c))
            rows.append(L)
            deviations.append(y-base)
        features.append(z)
        operators.append(np.vstack(rows))
        observations.append(np.concatenate(deviations))
    return [torch.tensor(np.array(a)) for a in (features, operators, observations)]


def encoder(z, L, y, seed):
    """For each development system use only its own residual-rate loss."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(1,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),
                        nn.Linear(32,24),nn.Tanh())
    opt = torch.optim.Adam(net.parameters(),lr=.01)
    idx = torch.arange(24)
    for _ in range(1500):
        opt.zero_grad()
        f = .9*net(2*z[:,:,None]-1)[idx,:,idx]
        loss = ((L@f[:,:,None]).squeeze(2)-y).square().mean()
        loss.backward()
        opt.step()
    def features(x):
        with torch.no_grad():
            a = torch.tensor(2*x[:,None]-1)
            return .9*net(a).numpy()/np.sqrt(24)
    with torch.no_grad():
        f = .9*net(2*z[:,:,None]-1)[idx,:,idx]
        rmse = (((L@f[:,:,None]).squeeze(2)-y).square().mean()).sqrt().item()
    return features, rmse


def geometry(rep):
    rng = np.random.default_rng(rep)
    z, ph = system(12,rng)
    Z, phase = system(19,rng,True)
    initial = rng.uniform(.1,1.9,57)
    initial[:3] = [1.5,.3,.5]
    c = (1 + np.outer(rng.uniform(.3,.95,12), [1.,0.,-1.])).ravel()
    return z,ph,Z,phase,initial,c


def choose(policy,z,q,candidates,tgate,encoder_fn,rep):
    if policy == "passive":
        return -1
    if policy == "random":
        return int(np.random.default_rng([rep,81]).integers(len(PAIRS)))
    if policy == "spread":
        return PAIRS.index((0,11))
    if policy == "nearest":
        return PAIRS.index(tuple(sorted(np.argsort(abs(z-q))[:2])))
    points = np.r_[z,q]
    if policy.startswith("affine"):
        V = .3*np.column_stack((np.ones(len(points)),2*points-1))
    else:
        V = encoder_fn(points)
    X = candidates@V[:-1]
    if policy == "committee":
        # undo 1/sqrt(24) for headwise sample variance
        return int(np.argmax((24*np.var(X,axis=2)).sum(1)))
    # The passive sensitivity is exactly zero on the nominal odd mode.
    J = X.transpose(0,2,1)@X + SD**2*np.eye(X.shape[-1])
    if policy.endswith("D"):
        return int(np.argmax(np.linalg.slogdet(J)[1]))
    t = -.5*tgate*V[-1]
    rhs = np.tile(t[None,:,None], (len(J),1,1))
    return int(np.argmin(np.linalg.solve(J,rhs)[:,:,0]@t))


def check():
    z = np.linspace(0,1,12)
    G = graph(z,np.arange(12.),0)
    f = material(z,np.array([1.,.4,-1.,.8]))
    c = np.tile([2.,1.,0.],12)
    assert np.max(abs(components(G,c)[1]))<1e-13
    for pair in PAIRS:
        p = treatment(pair)
        base, L = components(G,p)
        np.testing.assert_allclose(design(G[0],p)@weights(G,f),base+L@f,atol=1e-12)
        assert min(p)>=0 and p.sum()==c.sum()
    print("All 66 analytic reset derivatives verified.")


def lock():
    check()
    start = time.perf_counter()
    dev = training()
    cost = {"generation_s":time.perf_counter()-start}
    rows, bank = [], {}
    for seed in SEEDS:
        start = time.perf_counter()
        fn, err = encoder(*dev, seed)
        cost[str(seed)] = {"training_s":time.perf_counter()-start,"rate_rmse":err}
        for rep in range(2000,2064):
            z,ph,Z,phase,initial,c = geometry(rep)
            G = graph(z,ph,0)
            tgate = graph(Z,phase,0)[3][2]
            assert np.max(abs(components(G,c)[1]))<1e-12
            start = time.perf_counter()
            candidates = np.stack([components(G,treatment(p))[1] for p in PAIRS])
            shared = time.perf_counter()-start
            for policy in POLICIES:
                start = time.perf_counter()
                j = choose(policy,z,Z[0],candidates,tgate,fn,rep)
                elapsed = time.perf_counter()-start
                rows.append(dict(seed=seed,rep=rep,policy=policy,pick=j,
                                 q=Z[0],menu_s=shared,selection_s=elapsed))
            bank[f"s{seed}_{rep}"] = fn(np.r_[z,Z])
    pd.DataFrame(rows).to_csv(OUT/"v2_choices.csv",index=False)
    np.savez_compressed(OUT/"v2_features.npz",**bank)
    (OUT/"v2_cost.json").write_text(json.dumps(cost,indent=2))
    print(cost)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['lock','check'])
    stage=parser.parse_args().stage
    (check if stage=='check' else lock)()
