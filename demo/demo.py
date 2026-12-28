"""Check a linear flux query on known states and exact node rates. MIT."""
import argparse
import json
from pathlib import Path
import numpy as np
from exchange import incidence, design


def check(M, y, t):
    """Test the linear equalities only. No feasibility check for inequalities."""
    M, y, t = [np.asarray(a, float) for a in (M, y, t)]
    if (M.ndim != 2 or not min(M.shape) or y.shape != (len(M),)
            or t.shape != (M.shape[1],) or
            not all(np.isfinite(a).all() for a in (M, y, t))):
        raise ValueError("incompatible shapes or nonfinite data")
    x, _, rank, s = np.linalg.lstsq(M, y, rcond=None)
    norm = np.linalg.norm
    misfit = norm(M @ x - y)
    if misfit > 1e-10 * norm(y):
        raise ValueError("node rates inconsistent with fixed linear model")
    a = np.linalg.lstsq(M.T, t, rcond=None)[0]
    v = t - M.T @ a
    gap = norm(v)
    ok = bool(gap <= 1e-10 * norm(t))
    return dict(rank=int(rank), columns=len(t), singular_values=s.tolist(),
                fit_residual=float(misfit), row_residual=float(gap),
                in_row_space=ok, value=float(a @ y) if ok else None,
                noise_gain=float(norm(a)) if ok else None,
                witness=a.tolist() if ok else None,
                null_direction=None if ok else (v / gap).tolist())


def diagnose(edges, states, rates, edge, query):
    """One constant weight per edge. Query the signed flow at a given state."""
    C, Y, q = [np.asarray(a, float) for a in (states, rates, query)]
    E = np.asarray(edges)
    if (C.ndim != 2 or not min(C.shape) or C.shape != Y.shape
            or q.shape != C.shape[1:] or np.any(C < 0) or np.any(q < 0)
            or E.ndim != 2 or E.shape[1] != 2 or E.dtype.kind not in 'iu'
            or len(np.unique(np.sort(E, axis=1), axis=0)) != len(E)
            or not isinstance(edge, (int, np.integer)) or isinstance(edge, bool)
            or not 0 <= edge < len(E) or not np.isfinite(q).all()):
        raise ValueError("check states, rates, edge index and unique integer edges")
    B = incidence(len(q), E)
    M = np.vstack([design(B, c) for c in C])
    t = np.zeros(len(E))
    t[edge] = B[:, edge] @ q
    return check(M, Y.ravel(), t)


def experiment(alpha):
    """Closed forms for the triangle in Fig. 2, with a variable reset."""
    if not (alpha == 0 or 1e-6 <= alpha <= 1):
        raise ValueError("choose zero or a reset fraction in [1e-6, 1]")
    edges = [[0, 1], [1, 2], [0, 2]]
    B = incidence(3, edges)
    c = np.array([2., 1., 0.])
    p = (1-alpha)*c + alpha*np.array([.5, 2., .5])
    laws = np.array([[1., 1., 1.], [1.5, 1.5, .75]])
    # Snapshots of the common exact solution at h = 0.1, no integration.
    mode = c-1
    eigen = np.array([-design(B, mode) @ w for w in laws])
    assert np.allclose(eigen, eigen[0]) and np.allclose(eigen[0], eigen[0, 0]*mode)
    C = 1 + (1-.1*eigen[0, 0])**np.arange(5)[:, None]*mode
    A = np.vstack([design(B, x) for x in C])
    Y = (A @ laws.T).T.reshape(2, len(C), 3)
    assert np.allclose(Y[0], Y[1])
    flows = laws*(B.T @ c)
    reset = laws @ design(B, p).T
    passive = diagnose(edges, C, Y[0], 2, c)
    combined = [diagnose(edges, np.vstack([C, p]), np.vstack([y, r]), 2, c)
                for y, r in zip(Y, reset)]
    assert not passive['in_row_space'] and not np.isclose(*flows[:, 2])
    assert np.allclose(A @ passive['null_direction'], 0)
    for f, report in zip(flows, combined):
        if report['in_row_space']:
            assert np.isclose(report['value'], f[2])
    return dict(fraction=alpha, edges=edges, weights=laws.tolist(),
                states=C.tolist(), rates=Y.tolist(), initial_flows=flows.tolist(),
                reset_state=p.tolist(), reset_rates=reset.tolist(),
                passive=passive, with_reset=combined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--fraction', type=float, default=1.)
    group.add_argument('--input', type=Path)
    parser.add_argument('--out', type=Path, default=Path('result.json'))
    args = parser.parse_args()
    try:
        if args.input:
            if args.input.resolve() == args.out.resolve():
                raise ValueError("choose a separate output path")
            data = diagnose(**json.loads(args.input.read_text(encoding='utf8')))
            print('row test', data['in_row_space'], 'flow', data['value'])
        else:
            data = experiment(args.fraction)
            print('initial fluxes', data['initial_flows'])
            print('common first rates', data['rates'][0][0])
            print('reset rates', np.round(data['reset_rates'], 8).tolist())
            print('passive rank', data['passive']['rank'], 'combined rank',
                  data['with_reset'][0]['rank'])
            print('original bypass after reset',
                  [None if r['value'] is None else round(r['value'], 8)
                   for r in data['with_reset']])
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n',
                            encoding='utf8')
    except (ValueError, TypeError, OSError, np.linalg.LinAlgError) as err:
        parser.error(str(err))


if __name__ == '__main__':
    main()
