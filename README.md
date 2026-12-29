# ParticleFluxLab

Software author: Zhaojie Chai  
Repository: https://github.com/ZhaojieC/ParticleFluxLab

MIT applies to the original software code only. It does not grant rights to third-party material, publications, figures or data. The examples use analytic models and synthetic simulation data.

## Which two sites should you measure?

In the [PySensors tutorial](tutorials/pysensors/README.md), compare two sensors for reconstructing a five-site concentration field with two for estimating one edge flux. The exchange rate is known. Use a fresh Python 3.12 environment and start at the repository root.

```sh
cd tutorials/pysensors
python -m pip install --only-binary=:all: -r requirements.txt
python lesson.py
python run_notebook.py
```

Open the [two-page lesson](tutorials/pysensors/LESSON.pdf) or the [notebook](tutorials/pysensors/lesson.ipynb). The repository root has a different lesson.py for triangle and ring examples. Return to the repository root before following the other examples.

## Can node balances determine one edge flux?

Start with the [standalone NumPy demo](demo/README.md). From the repository root run

```sh
cd demo
python demo.py
python demo.py --fraction 0.01 --out weak.json
python demo.py --input bridge.json --out cut.json
python test_demo.py
cd ..
```

Compare `demo/result.json` and `demo/weak.json`. Two laws give identical passive node histories but initial bypass flows of 2 and 1.5. Both resets distinguish them, yet the smaller reset amplifies rate errors more. The bridge example determines one edge even though the full set of weights is unresolved. Try your own JSON with the same fields.

This short experiment uses exact states and linear equalities. The root [lesson](lesson.py) also covers diffusion on a ring. Use [inverse.py](inverse.py) for fixed-design constrained intervals and the separate two-frame study below for noisy concentrations. The demo needs no training or research outputs.

## Which flow did the particles reveal?

CPU-only Python 3.12. All teaching inputs and synthetic generators are included. The classroom and design studies require no external pretrained files, services, downloads at run time or credentials. Use a prepared environment with the versions in requirements.txt (CPU Torch suffices). The classroom lesson is independent of the research study.

## Two noisy readings and one reported flux

The [two-frame study](supplement/README.md) is separate from the lesson, `run.sh` and the learned design transfer script `supplemental.sh`. For the correction experiment start with `cd supplement` from a fresh working copy of the repository. Use the commands in that directory's README. They check the [locked inputs](supplement/LOCK.sha256) and let you reproduce [Table 3](supplement/results/summary.csv) and [the original two-frame plot](supplement/results/safety.pdf) using the included frozen network without training. The comparison covers current flow and a new imposed drop on simulated irregular graphs. A bound on one flow does not certify whole-graph balance.

## A five to ten minute lab

1. With NumPy alone run `python lesson.py`. Read 1→2, 2→3, 1→3 as the positive directions. Write the concentration drops (1,1,2) for (2,1,0). Multiply by weights (1,1,1) then (1.5,1.5,.75). Flow changes from (1,1,2) to (1.5,1.5,1.5). Both take 3 units per time out of node 1. Node 2 receives as much as it loses. Predict the first new state at step .1 before looking in example/states.csv.
2. Put all three particles back at (.5,2,.5). The long edge has zero drop. Why does this reveal its weight? The two short contacts now fix their own weights. The old measurement then gives the missing weight.
3. Fick's first law is J = -D dc/dx. For a unit periodic line with D=1 and spacing 1/n, each pair transfers concentration at rate n² times its drop. The mode 1+0.5 sin(2πx) loses a fraction sin²(π/n) of its amplitude each step at dt=1/(4n²). Compare the printed gain at time 1/64 with exp(-4π²/64). Predict the error ratio when n doubles. Expect about four. Exercise: adding a constant changes no flows. Doubling dt reaches the nonnegative limit for this ring.
4. With SciPy, run `python inverse.py example/states.csv example/edges.csv --target 0 0 2`. The long flow can be anywhere in [0,3]. Replace the target by `1 0 2` for the outgoing cut. Expect [3,3]. Try --eps 0.1 for a per-rate bound [2.9,3.1] on this cut. The solver may announce that threads=1 is forwarded to HiGHS.
5. With full dependencies run `sh run.sh smoke`. Inspect evidence/pilot.csv. Compare passive and target on seed 100. Node-only rows have no identifiable edge output. Missing flux entries there are intentional.

## Import and Python API

States are CSV with step (consecutive starting at zero), dt to the next row (positive placeholder on last row), c0,... in fixed particle-ID order. Edges CSV has step,i,j,p0,... with one oriented undirected contact per transition and no repeated/reversed pairs. A row p means conductance p @ theta. Contacts can change. Every transition must have edges. For independent free contacts assign one basis coordinate per persistent edge, not per row. The same theta must drive all transitions. Use only isolated Euler exchange observations with equal capacities. Do not difference through resets, reaction or unobserved forcing. Chain separate files by stacking M,y,P from each import. Match time, length and concentration units across files. The rate is concentration/time, w inverse time, entries of P dimensionless in the examples. Measured concentration error affects both sides of this regression. The LP assumes the design is fixed.

```python
import numpy as np
from inverse import load, interval
from exchange import incidence, design, residual, select
M,y,P=load('example/states.csv','example/edges.csv')
t=np.array([0.,0.,2.])
print(residual(M,t),interval(M,y,P,t))
B=incidence(3,[(0,1),(1,2),(0,2)])
probes=[design(B,np.array(c,float)) for c in ([2,1,0],[.5,2,.5])]
print(select(M,probes,t)[0])  # target and determinant indices
```

For a new design call design(B,c,P_step). A target flow row is (c[i]-c[j])*P_step[e]. The LP constrains P @ theta >= 0 for supplied rows only. Append any required transfer constraints to P. Infinite bounds indicate unbounded directions. Inspect numerical tolerances near singularities. For a radial neural law, cloud.fit accepts a list of ((B,normalized_distance,gate),c,rate) tuples and an optimizer seed (negative for bounded Bernstein). It returns a function of normalized distance. Multiply by the gate then call exchange.advance. The reduced DPD simulator assumes square particle counts and a periodic square larger than two cutoffs.

## Research rebuild

Run `sh run.sh` from a clean copy. The command overwrites generated evidence and plots. It runs the controls, small pilot, prescribed triad study, unstructured clouds, isothermal DPD, new-seed guard comparison, summaries and figures serially. No GPU required. The full command also runs the supplemental transfer study below. For the original summaries alone use `python report.py && python figures.py`. Each raw row identifies a configuration, setting, method and initialization. A negative seed flags deterministic baselines. *_units averages network seeds within independent configuration pairs. *_paired uses a configuration bootstrap of target-policy minus comparator (negative favors target), without multiplicity adjustment. The pilot is part of the main set. No pooled comparisons across settings. Preserve package versions for LBFGS and random streams. Other BLAS builds can alter nonlinear fits.

Model selection uses test geometry and desired drop, never test rates or fluxes. The synthetic oracle checks the same law used for labels. See checks.py for separate scalar-pair, symmetry, thermostat, invalid input and integration checks. No full hydrodynamic validation, patient data, educational outcome study or claim of release.

Run `python export.py` for a measured file round trip from the simulated thermal trajectory. This separate software control deliberately supplies the exact analytic basis. It is excluded from training and transfer results. The last CSV state has no outgoing edges. Particle identifiers must be stable through time.

## Notebook and operating systems

Open ParticleFlux.ipynb from the package folder in a Python 3 notebook interface. Run all cells in order. First predict the effect of D, then edit D in the plot cell. For the last exercise edit the reset cell. The notebook imports exchange.py and uses NumPy, Matplotlib and IPython only. A notebook front end or editor is needed for interactive use. See classroom-requirements.txt for the tested kernel and programmatic execution stack. The notebook has no saved outputs. Default and edited runs were executed in a clean Linux working directory with only the notebook and exchange.py on the prepared interpreter.

From the unpacked toolkit folder with an active Python environment:

| System | Lesson | External-input example | Pilot |
|---|---|---|---|
| Linux | `python lesson.py` | `python inverse.py example/states.csv example/edges.csv --target 0 0 2` | `sh run.sh smoke` |
| macOS | `python3 lesson.py` | `python3 inverse.py example/states.csv example/edges.csv --target 0 0 2` | `python3 study.py pilot` |
| Windows PowerShell | `python .\lesson.py` | `python .\inverse.py .\example\states.csv .\example\edges.csv --target 0 0 2` | `python .\study.py pilot` |

Linux x86-64 CPU tested. Windows and macOS examples are untested. The shell script requires POSIX sh. On Windows run the Python commands in run.sh separately without shell syntax, using a CPU environment. Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 before starting Python. Binary wheel availability and exact floating point agreement on other platforms are unverified. A clean folder test reused installed packages; a fresh dependency installation was not tested.

## Supplemental research study • transfer of a learned design

For this experiment alone use `sh supplemental.sh` from this folder. Alternatively run the following commands on the same Python environment, one at a time, in order. They replace the corresponding generated files in evidence and plots. The classroom notebook needs none of these steps.

1. `python acquisition.py lock` trains three independent initializations on the same 24 development systems. It writes v2_choices.csv, v2_features.npz (frozen feature evaluations, no pickled objects), and v2_cost.json. The design stage uses geometry, known channel directions and a specified test drop. It does not use evaluation responses. Development fitting is the only neural training step.
2. `python evaluate.py` reads the locked choices and bank before generating new material responses. Each nonpassive policy observes one reset in addition to the passive state. Each uses the same frozen basis and ridge readout per network. v2_rows.csv records both error and timing. The selection ledger uses zero-based indices into lexicographic unordered pairs of the 12 sorted sites, with -1 for passive.
3. `python summarize.py` constructs configuration means, paired differences, the predeclared supplemental screen and plots/transfer.pdf. `python sensitivity.py` tests the resolution of the closest comparison using 20 alternative bootstrap seeds. `python verify_transfer.py` checks analytic identities and the saved tables independently of the optimizer.

To inspect the supplied simulation evidence without training, run only step 3. Runtime fields vary between machines. The configuration count is 64 in every condition. High-frequency materials reuse the smooth material coefficients and geometry. Rate and state errors are paired. The 24 output heads represent different development materials, not 24 independent network fits. A target comparison below zero favors learned targeting. Passing the internal screen is conditional on this family and is sensitive to bootstrap resolution. The shifted family failed the screen. No physical DPD result is claimed for this additional design. All timing values exclude infrastructure and reference simulation unless stated otherwise.

AI assistance: OpenAI Codex assisted with the design, implementation, testing, numerical analysis and preparation of the accompanying draft. The research files remain subject to scientific review.


## Software citation and reuse

Use the [citation file](CITATION.cff) with the commit identifier of your copy. The project code, including the code cells of the [teaching notebook](ParticleFlux.ipynb), is available under the [MIT License](LICENSE). This software license does not grant rights to third-party materials or to any separate research article. The included numerical tables describe model systems.
