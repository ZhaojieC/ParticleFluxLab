# Which edge flux follows from node balances?

In this folder, with Python 3 and NumPy installed, run

```
python demo.py
```

On Windows use `py demo.py` if that is your Python launcher. On macOS or Linux you can use `python3 demo.py`. Install NumPy with the same interpreter via `python -m pip install numpy` if needed. Only Linux with Python 3.12 and NumPy 2.4 was tested. All paths below are relative. No training, network access, accelerator or private files are needed to run the example. Save earlier results under distinct names because output files are replaced.

## Predict first

Solute leaves node 1 at rate 3. How much goes directly to 3 instead of going via 2? Can five observations tell you? The paper numbers these three nodes from 1. Code indices start at 0. Positive flow runs from the first endpoint to the second.

Open `result.json`. The two weight vectors give flows (1,1,2) and (1.5,1.5,1.5). All three initial rates agree at (−3,0,3). Both laws give the same passive concentrations at every step because the initial deviation is a common eigenvector. Five exact samples at steps 0 through 4 of the analytic solution in Fig. 2 give rank 2. A general single-frame ambiguity need not survive a second frame.

The experiment keeps the weights fixed and moves a fraction of the way from (2,1,0) to (0.5,2,0.5). The full reset gives rates (1.5,−3,1.5) and (2.25,−4.5,2.25). Adding this observation gives rank 3 and recovers the **original** bypass flows 2 and 1.5. At the reset itself the bypass carries zero.

## Change one parameter

```
python demo.py --fraction 0 --out repeat.json
python demo.py --fraction 0.01 --out weak.json
python test_demo.py
```

Predict whether the two interventions are equally useful. Check `with_reset[0]` against the default. At zero the sixth sample repeats the first. Its value is null because ambiguity persists. At 0.01 the value is determined but the Euclidean noise gain rises from 0.580 to 33.494. Multiply this gain by a bound on the norm of the stacked rate error. This assumes exact states. Allowed fractions are zero and 0.000001 through 1 to avoid resolving vanishing changes at machine precision.

Exercise. If an isolated edge has a known drop of 0.01 and its scalar flow is off by 0.001, how wrong can a unit-drop prediction be? Answer. Dividing by 0.01 gives 0.1. The same error at a drop of 0.1 gives 0.01. This calculation does not cover uncertainty in the measured drop. The test script checks both cases, independent scalar edge sums, elimination using the middle balance, a cut, reversal of orientation, zero drops and invalid inputs.

## Try your own graph

```
python demo.py --input bridge.json --out cut.json
python demo.py --input opening.json --out opening-result.json
```

The first file has four unknowns and rank 3. The rate at the leaf determines flow 1 on edge index 3. Change `edge` to 2 to see an unresolved cycle edge. The second file uses exact synthetic inputs from the eight-node example behind Fig. 1, before the reading errors shown in A and B. Its edge 0 to 5 fails the row test. It contains no fitted weights or answers.

For a Python caller in this folder

```python
from demo import diagnose
report = diagnose(edges=[[0,1]], states=[[2,1]], rates=[[-3,3]],
                  edge=0, query=[1,0])
print(report["value"])
```

Supply unique oriented pairs of zero-based integer indices, K by N nonnegative concentrations and matching signed node **rates** (positive for gain), one edge index and an N-vector of query concentrations. Include one row per experiment or instant. Use equal unit capacities and a fixed graph with one constant weight per edge. For a specified Euler step use (next−current)/h. An arbitrary interval average need not be an instantaneous derivative. For a shared linear dictionary or a linear readout call `check(M,y,t)` with a two-dimensional design, stacked one-dimensional response and target coefficient vector as defined in Methods.

For exact consistent equalities the query is determined when M transpose times a equals t. The report gives the least-norm witness a, value a dot y and its noise gain. Otherwise it returns a unit null direction instead of an arbitrary fitted answer. Singular values and residuals are included. NumPy uses its default least-squares rank cutoff. Relative residual tests use 1e−10. Rescale and inspect near-singular cases. Inconsistent rates raise an error. A small residual is a numerical diagnostic.

This checks linear equalities only. It does not test positivity or upper bounds. A failed row test proves physical ambiguity if there is a strictly feasible solution. Boundary constraints can instead force uniqueness. Even a successful test requires a physically feasible model. For constrained intervals use ParticleFluxLab's separate inverse tool. No arbitrary nonlinear network is certified. The example uses analytic states and individual synthetic observations. It does not repeat the paper's training, thermal runs or noisy interval studies.

`exchange.py` is unchanged from ParticleFluxLab. The classroom example adapts its triangle lesson. The included MIT license covers original code only. The synthetic inputs and manuscript are outside this code license.
