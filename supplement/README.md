# ParticleFluxLab | Two noisy readings and one reported flux

This [ParticleFluxLab](../README.md) study is self-contained in `supplement/`. From the repository root run `cd supplement` once. Use this directory for all commands below, since the design experiments in the parent directory have different scripts with some of the same names.

## Check the archived evidence

Use a working copy. Start in this directory with Python 3.12.13 on Linux, the tested platform. Install the versions in requirements.txt in an isolated environment. Only train.py imports torch. For a CPU installation use the matching PyTorch CPU wheel. No GPU or internet connection is used by the study. With the dependencies installed, run in a POSIX shell

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
sha256sum -c LOCK.sha256
python check.py
python verify.py
```

check.py runs analytic unit tests. verify.py uses the saved outputs and an independent flow formulation on sign-resolved cases. It rewrites results/signed.csv. It does not refit or resimulate. Run python report.py to regenerate the summaries and Figure 7 from the per-query CSV. Table 3 uses delta 0.01, stratum all, pred raw and methods naive, row and joint.

## Reproduce with the frozen model

Use a fresh copy of `supplement/` with the same environment variables. The commands replace generated outputs under `results/`. Only the scripts and [frozen parameters](results/frozen.npz) are needed for this step.

```sh
python evaluate.py
python report.py
python verify.py
```

## Reproduce from scratch

Only in a separate fresh working directory, copy the seven Python scripts, set the variables above, and run in order

```sh
python check.py
python train.py
python evaluate.py
python report.py
python verify.py
```

The first fit creates results/. For a frozen-model reproduction instead, supply results/frozen.npz and skip train.py. Compare numbers with tolerances, since numerical libraries and PDF metadata can change bytes. The archived hashes identify the original files only.

## Separation and interpretation

The [protocol](PROTOCOL.md) preserves the original wording at the time the experiment was designed. The [checksums](LOCK.sha256) identify that protocol, the model and the pre-evaluation scripts. They do not independently certify timing. Training uses 128 clean systems with seeds 7100 through 7227 and a single initialization. The rate RMSE on the training batch was 0.2473095. The four arrays in frozen.npz are input weights, biases, output weights and bias. The test code loads them with NumPy. systems.py draws independent test graphs for seeds 9100 through 9355. No evaluation label, random effect or clean concentration enters evaluate.predict. Its inputs are the node-by-edge incidence matrix B, distances r, zero-based edge index e, observed frames a and b, absolute error bound d and frozen parameters. The common step and cap are in systems.py. A positive drop is from lower to higher node index. The new query imposes a unit drop at unchanged weights. Current uses the original latent drop.

* results/reference.npz stores xy, B, r, edge, initial c, end, weights w, current q and normalized frame errors noise in seed order. Reconstruct observations as stack([c,end]) + delta * noise for each system. Clean values serve generation and scoring.
* results/targets.csv has 256 systems times three paired error levels times two queries. Empty endpoints and projected estimates denote refusal. raw uses distance and the specified drop. conditioned and simple fit both readings with shrinkage towards the network and unity respectively. midpoint uses the joint interval.
* results/summary.csv gives counts, conditional width and MAE, and all-system MAE with original prediction on refusal. Divide covered by n for overall coverage or by answered for coverage among answers. common_width uses systems where the exact-input comparator answered. difference, low and high compare fallback errors with the corresponding original estimator. Changed and worse use a threshold of 1e-7. Unexpected solver failures halt evaluation. No such failures occurred.
* results/signed.csv reports the separate elimination check under box constraints. Exact here refers to that feasible set up to solver tolerances. No constraint on mean error is imposed. The outer intervals can be wide. The guarantee requires a valid model, correct bounds and coverage. Projecting one flux provides no certificate of balance for an entire graph.
