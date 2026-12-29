"""Independent checks using a transition matrix, cosine modes and noise moments."""
from pathlib import Path
import csv
import tempfile
import numpy as np
from importlib.metadata import version
from lesson import (design, evaluate, step, flux, initial_states, HAND, CASES,
                    observations, reconstruct, order, label, best)

if not __debug__:
    raise RuntimeError("Run without -O")


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-10)


def reference(x, U, s, noise):
    # Independent solution by inversion or a single row's minimum-norm formula.
    rows = U[list(s)]
    inv = np.linalg.inv(rows) if len(s) == 2 else rows.T / (rows @ rows.T)[0, 0]
    gain = U @ inv
    bias = (x[:, s]-1) @ gain.T - (x-1)
    functional = np.array([0., 1., -1., 0., 0.])
    var = noise**2
    field_mse = np.mean(bias**2) + var * np.sum(gain**2)/5
    flux_mse = np.mean((bias @ functional)**2) + var * np.sum((functional @ gain)**2)
    return np.sqrt([field_mse, flux_mse])


def check():
    assert version("python-sensors") == "0.4.3"
    M = np.diag([.8, .6, .6, .6, .8]) + .2*(np.eye(5, k=1)+np.eye(5, k=-1))
    U = np.sqrt(2/5)*np.cos(np.pi*np.outer(np.arange(5)+.5, [1, 2])/5)
    close(step(HAND), [1.2, 1.6, 1.2, .8, .2])
    close(flux(HAND), 1)
    close(flux(step(HAND)), .4)
    close(flux(step(HAND)[::-1]), -.4)
    close(step(np.eye(5)), M)
    close(M.sum(axis=0), 1.)
    assert M.min() == 0 and M.max() <= 1
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        p = Path(tmp)/"input.csv"
        np.savetxt(p, HAND[None, :], delimiter=",")
        close(initial_states(p), HAND[None, :])
        for invalid in ("0,1,2,1,2", "1,1,1", "1,1,1,-1,3", "1,1,1,1,nan"):
            p.write_text(invalid)
            try:
                initial_states(p)
            except ValueError:
                continue
            raise AssertionError(invalid)
    for n, noise in CASES:
        plan = design(n, noise)
        model, dev, ds, choices = plan
        frozen = dict(choices)
        initial = initial_states()
        assert initial.shape == (64, 5) and len(np.unique(np.vstack([dev, initial]), axis=0)) == 69
        close(initial.sum(axis=1), 5)
        close(model.basis_matrix_ @ model.basis_matrix_.T, U @ U.T)
        close(step(initial), initial @ M)
        close(step(initial).sum(axis=1), 5)
        scores, raw = evaluate(plan, noise, initial)
        assert choices == frozen and len(scores) == (10 if n==2 else 5)
        assert len(raw) == 64*len(scores)*2**n
        assert sum(order(scores).values()) == (45 if n==2 else 10)
        test = initial @ M
        for s in scores:
            assert np.linalg.matrix_rank(U[list(s)]) == n
            close(reference(test, U, s, noise), scores[s])
            close(reference(dev @ M, U, s, noise), ds[s])
            y = observations(test, s, noise)
            pred = reconstruct(model.basis_matrix_, s, y)
            close(pred.sum(axis=-1), 5.)
            close(pred[..., list(s)], y)
            close(reconstruct(model.basis_matrix_, s, np.ones(n)), np.ones(5))
            if n == 2:
                close(reconstruct(model.basis_matrix_, s, 1 + U[list(s)].T), 1 + U.T)
        piv = model.get_selected_sensors()
        inputs = test[:, piv]
        library = 1 + model.predict(inputs-1, method="unregularized")
        close(library, reconstruct(model.basis_matrix_, tuple(piv), inputs))
        if n == 1:
            # Two different in-span states agree at the center.
            contrast = U[:, 0]
            close(contrast[2], 0.)
            assert abs(flux(contrast)) > .1
        else:
            close(scores[(1, 2)][1], np.sqrt(2)*noise)
        folder = Path("data") / ("one" if n == 1 else "two" if noise else "exact")
        with (folder/"scores.csv").open() as f:
            archived = list(csv.DictReader(f))
        assert len(archived) == len(scores)
        for s, r in zip(scores, archived):
            assert label(s) == r["layout"] and int(r["rank"]) == n
            close([float(r[k]) for k in ("dev_field","dev_flux","test_field","test_flux")],
                  [*ds[s], *scores[s]])
        close(initial_states(folder/"initial.csv"), initial)
        close(np.loadtxt(folder/"dev.csv", delimiter=",", skiprows=1), dev)
        close(np.loadtxt(folder/"truth.csv", delimiter=",", skiprows=1), test)
        modes = np.loadtxt(folder/"basis.csv", delimiter=",", skiprows=1)
        close(modes @ modes.T, U @ U.T)
        with (folder/"readings.csv").open() as f:
            stored = list(csv.reader(f))[1:]
        assert [r[0] for r in raw] == [r[0] for r in stored]
        close([r[1:] for r in raw], np.array([r[1:] for r in stored], float))
        from collections import Counter
        bad = Counter(r[0] for r in raw if min(r[-7:-2]) < -1e-10)
        print("Negative reconstructions", dict(bad))
        if n == 2:
            assert choices["QR"] == choices["Field"] == (0, 4)
            assert choices["Target"] == choices["Ends"] == (1, 2)
            assert order(scores)["reverse"] == 14
        else:
            assert best(ds, 0) == [(0,), (4,)] and choices["QR"] in best(ds, 0)
            assert choices["Target"] == choices["Fixed"] == (2,)
        print(n, noise, len(raw), "rows", order(scores),
              "field", list(map(label,best(scores,0))), "flux", list(map(label,best(scores,1))))
    print("PASS hand, conservation, sign, rank, independent modes and moments, library predictions, archived scores")


if __name__ == "__main__":
    check()
