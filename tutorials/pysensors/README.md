# ParticleFluxLab · Two sensors, two decisions

Pick two sites on a five-site chain. Which readings help you recover the whole concentration field? Which help you estimate flux across one edge? Start with the [two-page lesson](LESSON.pdf). Predict both pairs before you run the [notebook](lesson.ipynb).

## Install once

Use 64-bit CPython 3.12 and work from this directory. The distribution is [python-sensors 0.4.3](https://pypi.org/project/python-sensors/0.4.3/). It provides the **pysensors** import. Do not install a package named pysensors. Use a fresh environment. On macOS or Linux run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
```

On Windows PowerShell run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --only-binary=:all: -r requirements.txt
```

After activating the environment, run this offline on an ordinary CPU.

```sh
python lesson.py
```

Open output/errors.png. The command replaces its own files in output. Use a new --out directory to save a variation. No internet, training service, external data, TeX, GPU or manuscript folder is needed after installation. The notebook can run in an existing notebook editor using this environment as kernel, or use `python run_notebook.py` to execute the default cells in order without a browser and save output/executed.ipynb. It compares the printed tables with the script, so restore the default notebook parameter first.

## Predict, change one value and check

The five initial values (1, 2, 1, 1, 0) mM become (1.2, 1.6, 1.2, 0.8, 0.2) after 0.2 s. Flux per unit capacity from 2 to 3 is now +0.4 mM/s. Numbering starts at one. The arrows point from lower labels to higher labels. Values are synthetic.

|Default layout and rule|Field RMSE (mM)|Flux RMSE (mM/s)|
|---|---:|---:|
|1,5 · PySensors QR and development Field|0.071706|0.125014|
|2,3 · development Target and both target Ends|0.120874|0.014142|
|2,4 · Fixed interior spacing|0.132934|0.148773|

The whole field and the target reverse the ordering of 14 out of 45 layout pairs. QR and Field coincide here. QR makes no general promise to minimize field RMSE. Target ties the obvious endpoint choice. Noise-free endpoint values suffice for this known-rate flux even when the rest of the field is wrong.

```sh
python lesson.py --noise 0 --out exact
python lesson.py --budget 1 --out one
python lesson.py --inputs data/two/initial.csv --out replay
```

**Exercise.** Keep two sensors at 2 and 3. Double the noise magnitude from 0.01 to 0.02. Predict their flux RMSE, then change only the noise. The four independent-sign combinations give error 0, +0.04, −0.04 and 0 mM/s in some order. The RMS is about 0.028284 mM/s. With only one reading, sites 1 and 5 tie on development field error and site 3 wins on development flux. The field at one site cannot determine two mode coefficients. See [ACCESS.md](ACCESS.md) for the separate post hoc exercise where one or both target sites are inaccessible.

## What the program computes

1. Five separate pulses provide five development snapshots. The five test sites retain their labels. All states have known mean 1 mM. Subtract this value and pass only the five updated development rows to PySensors SVD and SSPOR with pivoted QR. The two leading modes form a 5 × 2 matrix U. The state mean is prior information supplied to every method.
2. For a sensor set S, estimate the full field as 1 + U times the pseudoinverse of the sampled rows of U times the measured deviations. The same unregularized rule applies to every layout. Use the minimum-norm solution for one sensor. Compute the signed flux as the estimated concentration at 2 minus that at 3, times 1 per second. The rate is known. We never infer conductances or certify an error interval.
3. Score all allowed sets on the development states and freeze both minimizers before creating test states. Field and Target use different errors. All ties within 1e-10 of the minimum are shown. The first layout in label order is used by the development rules. QR uses the actual pivot, which may be mirrored under symmetry.
4. Evaluate on 64 independent initial states. Average squared errors over starts and all equally weighted sensor error signs, additionally over sites for the field. Then take a square root. At zero noise all sign rows coincide. There are still only 64 independent starts. A rank-two interpolation can produce a negative concentration. All such rows remain in the scores.

## Files and independent checks

Supply a headerless numeric CSV to --inputs. Each row must contain five finite, nonnegative initial concentrations in mM summing to 5 within 1e-10. The script computes the next snapshot. It does not fit to these inputs or ingest arbitrary noisy experimental series. Keep evaluation samples separate from the five pulses. A single-row file is valid.

[Archived cases](data/) use two for default, exact for zero noise and one for a single sensor. Each holds initial.csv, dev.csv (initial pulses), basis.csv, truth.csv (updated concentrations), readings.csv, scores.csv and errors.png. In readings.csv the one-based case indexes initial.csv. The zero-based sign index enumerates minus before plus in ascending site order. The y columns follow that order. The final two columns are estimated and true target rates. Scores give numerical rank and both development and test errors. A blank rules cell denotes an enumerated alternative.

```sh
python checks.py
python restricted.py
python check_restricted.py
python handout.py
python verify.py
```

checks.py uses analytic cosine modes, a separate transition matrix, exact noise second moments and PySensors predictions. restricted.py and check_restricted.py operate only on the archived two-sensor table. handout.py rebuilds LESSON.pdf from the stored main plot. verify.py runs the scripts and notebook in a temporary copy. Use Python with assertions enabled. Checks allow absolute and relative errors of 2e-10. Singular-vector signs, pivot ties, figure pixels and PDF metadata can vary. Tested on Linux x86-64, CPython 3.12.13 with one CPU thread. Windows and macOS commands are guidance only. Direct versions are pinned in requirements.txt.

Original software by Zhaojie Chai. [MIT](LICENSE) covers original code only. No rights in third-party software, data, papers or artwork are granted here. The diagrams and tables were generated locally. Please credit [PySensors](https://github.com/dynamicslab/pysensors), [de Silva et al.](https://doi.org/10.21105/joss.02828) and [Karnik et al.](https://doi.org/10.21105/joss.09265). This teaching package is separate from the upstream project and the manuscript.
