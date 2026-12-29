"""Choose sensors for a closed five-site chain. All labels printed from one."""
import argparse
import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np
from pysensors import SSPOR
from pysensors.basis import SVD
from pysensors.optimizers import QR

H, RATE, TOL = .2, 1., 1e-10
CASES = ((2, .01), (2, 0.), (1, .01))
HAND = np.array([1., 2., 1., 1., 0.])
SITES = [f"c{i}" for i in range(1, 6)]


def flux(c):
    return RATE * (c[..., 1] - c[..., 2])


def step(c):
    """Move the signed amount h*q once across each bond."""
    c = np.asarray(c, float)
    q = RATE * (c[..., :-1] - c[..., 1:])
    after = c.copy()
    after[..., :-1] -= H * q
    after[..., 1:] += H * q
    return after


def initial_states(path=None):
    if path is None:
        z = np.random.Generator(np.random.PCG64(1601)).uniform(-.4, .4, (64, 5))
        return 1 + (z - z.mean(axis=1, keepdims=True))
    x = np.loadtxt(path, delimiter=",", ndmin=2)
    if (x.shape[1] != 5 or not len(x) or not np.isfinite(x).all()
            or x.min() < 0 or np.max(abs(x.sum(axis=1)-5)) > TOL):
        raise ValueError("Each row needs five finite nonnegative values summing to 5")
    return x


def observations(x, sites, noise):
    signs = np.array(list(product([-1, 1], repeat=len(sites))))
    return x[:, None, sites] + noise * signs[None, :, :]


def reconstruct(basis, sites, y):
    """Minimum norm if the observations do not determine both coefficients."""
    return 1 + ((y-1) @ np.linalg.pinv(basis[list(sites)], rcond=1e-12).T) @ basis.T


def errors(pred, truth):
    d = pred - truth[:, None, :]
    return np.sqrt(np.mean(d*d)), np.sqrt(np.mean(flux(d)**2))


def label(sites):
    return "-".join(str(i+1) for i in sites)


def best(scores, j):
    low = min(v[j] for v in scores.values())
    return [s for s in scores if scores[s][j] <= low + TOL]


def design(budget, noise):
    if budget not in (1, 2) or noise < 0 or not np.isfinite(noise):
        raise ValueError("Choose one or two readings and finite nonnegative noise")
    dev = .9 + .5*np.eye(5)
    x = step(dev)
    model = SSPOR(basis=SVD(n_basis_modes=2, random_state=16),
                  optimizer=QR(), n_sensors=budget)
    model.fit(x-1, seed=16)
    basis = model.basis_matrix_
    scores = {}
    for s in combinations(range(5), budget):
        y = observations(x, s, noise)
        scores[s] = errors(reconstruct(basis, s, y), x)
    choices = {"QR": tuple(sorted(model.get_selected_sensors())),
               "Fixed": (1, 3) if budget == 2 else (2,),
               "Field": best(scores, 0)[0], "Target": best(scores, 1)[0]}
    if budget == 2:
        choices["Ends"] = (1, 2)
    return model, dev, scores, choices


def evaluate(plan, noise, initial):
    model, dev, dev_scores, choices = plan
    basis = model.basis_matrix_
    x = step(initial)
    scores, raw = {}, []
    for sites in dev_scores:
        y = observations(x, sites, noise)
        pred = reconstruct(basis, sites, y)
        scores[sites] = errors(pred, x)
        for i, (ys, estimates) in enumerate(zip(y, pred)):
            for k, (a, p) in enumerate(zip(ys, estimates)):
                raw.append([label(sites), i+1, k, *a, *p, flux(p), flux(x[i])])
    return scores, raw


def order(scores):
    counts = dict(agree=0, reverse=0, field_tie=0, flux_tie=0, both_tie=0)
    for a, b in combinations(scores.values(), 2):
        df, dq = np.subtract(a, b)
        if abs(df) <= TOL:
            name = "both_tie" if abs(dq) <= TOL else "field_tie"
        elif abs(dq) <= TOL:
            name = "flux_tie"
        else:
            name = "agree" if df*dq > 0 else "reverse"
        counts[name] += 1
    return counts


def report(plan, scores, noise):
    model, dev, ds, choices = plan
    lines = [f"Budget {model.n_sensors}   noise {noise:g}",
             "Layout    field RMSE    flux RMSE    rules"]
    for s, (f, q) in scores.items():
        roles = ", ".join(n for n, v in choices.items() if v == s)
        lines.append(f"{label(s):<7} {f:12.6f} {q:12.6f}    {roles}".rstrip())
    for name, results in [("Development", ds), ("Test", scores)]:
        winners = [", ".join(map(label, best(results, j))) for j in (0, 1)]
        lines.append(f"{name} minima   field {winners[0]}   flux {winners[1]}")
    lines.append("Test pairs   " + "   ".join(f"{k} {v}" for k,v in order(scores).items()))
    return "\n".join(lines)


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def plot(plan, scores, noise):
    import matplotlib.pyplot as plt
    model, _, _, choices = plan
    navy, red, teal = "#16334a", "#b64526", "#00786c"
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.7), sharey=True)
    fig.subplots_adjust(left=.23, right=.97, top=.81, bottom=.17, wspace=.15)
    fig.suptitle(f"{model.n_sensors} readings" if model.n_sensors == 2 else "One reading",
                 fontsize=15, fontweight="bold", color=navy, y=.986)
    names = [label(s)+"   "+" ".join(n for n,v in choices.items() if s==v) for s in scores]
    for j, (ax, title, unit, color) in enumerate(zip(
            axes, ["A   Whole field", "B   Flux from 2 to 3"],
            ["RMSE (concentration)", "RMSE (concentration / s)"], [teal, red])):
        values = [a[j] for a in scores.values()]
        ax.barh(range(len(names)), values, color=color, height=.57)
        for i, v in enumerate(values):
            ax.text(v+.02*max(values), i, f"{v:.4f}", va="center", fontsize=9, color=navy)
        ax.set(xlim=(0, 1.35*max(max(values), 1e-9)), xlabel=unit)
        ax.set_title(title, loc="left", fontsize=12, color=navy, weight="bold")
        ax.set_yticks(range(len(names)), names, fontsize=9)
        ax.tick_params(axis="both", length=0, colors=navy)
        ax.xaxis.grid(True, color="#e0e6ea")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    axes[0].invert_yaxis()
    fig.text(.5, .016, f"Noise magnitude {noise:g}    •    Same two modes for every layout    •    Shorter bars mean smaller errors",
             ha="center", color=navy, fontsize=10)
    return fig


def run(budget=2, noise=.01, inputs=None, out=None):
    plan = design(budget, noise)
    model, dev, ds, choices = plan
    initial = initial_states(inputs)
    scores, raw = evaluate(plan, noise, initial)
    print(report(plan, scores, noise))
    if out is not None:
        path = Path(out)
        path.mkdir(exist_ok=True, parents=True)
        np.savetxt(path/"initial.csv", initial, delimiter=",", fmt="%.17g")
        write(path/"dev.csv", SITES, dev)
        write(path/"truth.csv", SITES, step(initial))
        write(path/"basis.csv", ["mode1", "mode2"], model.basis_matrix_)
        write(path/"scores.csv", ["layout", "rules", "rank", "dev_field", "dev_flux", "test_field", "test_flux"],
              ([label(s), " ".join(k for k,v in choices.items() if v==s),
                np.linalg.matrix_rank(model.basis_matrix_[list(s)]), *ds[s], *scores[s]] for s in ds))
        write(path/"readings.csv", ["layout","case","sign_index"]+[f"y{j+1}" for j in range(budget)]+
              ["estimated_"+n for n in SITES]+["estimated_q23","true_q23"], raw)
        fig = plot(plan, scores, noise)
        fig.savefig(path/"errors.png", dpi=180, bbox_inches="tight")
        import matplotlib.pyplot as plt
        plt.close(fig)
    return plan, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=2, choices=(1, 2))
    parser.add_argument("--noise", type=float, default=.01)
    parser.add_argument("--inputs", help="headerless CSV, five initial values per row")
    parser.add_argument("--out", default="output")
    args = parser.parse_args()
    print("Hand check", step(HAND), "flux", round(flux(step(HAND)), 6))
    run(**vars(args))
