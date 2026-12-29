# What if the target sites cannot both be read?

**Post hoc exercise.** The access rules were added after inspecting the main results. This is a subset analysis of the same ten rows of [stored scores](data/two/scores.csv), with the original two modes, two readings, 0.01 mM noise and the same 64 test states. Neither the simulation nor the reconstruction is repeated. No new external validation is implied.

Remove every pair containing a blocked site. Minimize the chosen development RMSE among the remaining pairs, retain every tie within 1e-10 of the minimum and take the lexicographically first if a single choice is needed. Test scores are read only for reporting. The two numbers in each error column are field RMSE (mM) and flux RMSE (mM/s), in that order.

|Blocked sites|Eligible pairs|Development rule|All minimizers|Development errors|Test errors|
|---|---:|---|---|---|---|
|2|6|Field|1,5|0.063856 / 0.120258|0.071706 / 0.125014|
|2|6|Flux|3,4|0.112745 / 0.088056|0.129427 / 0.091947|
|3|6|Field|1,5|0.063856 / 0.120258|0.071706 / 0.125014|
|3|6|Flux|1,5|0.063856 / 0.120258|0.071706 / 0.125014|
|2 and 3|3|Field|1,5|0.063856 / 0.120258|0.071706 / 0.125014|
|2 and 3|3|Flux|1,5|0.063856 / 0.120258|0.071706 / 0.125014|

Try blocking site 2. The target rule cannot subtract two measured endpoints. It selects 3 and 4, lowering flux error by 0.033067 mM/s while increasing field error by 0.057721 mM relative to 1 and 5. Now block site 3, or both sites. The target rule offers no improvement in either case. Shared choices are exact policy coincidences. Each within-rule optimum is unique. All eligible pairs have rank two. The poorly performing 1,4 pair remains eligible throughout and 2,5 remains when only 3 is blocked. Neither instability nor failed physical plausibility is filtered out. The exercise does not test constrained QR or estimate performance in a new population. The score table alone cannot support paired uncertainty estimates.

Run `python restricted.py` for all rows and `python check_restricted.py` for an independent check using decimal comparisons and hand-listed feasible pairs. Both commands use the standard library only.
