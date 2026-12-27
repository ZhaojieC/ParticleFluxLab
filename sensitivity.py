"""Post hoc Monte Carlo resolution check. Reuses configuration summaries only."""
import numpy as np
import pandas as pd

data = pd.read_csv("evidence/v2_units.csv")
out = []
for (family,observed),group in data.groupby(['family','observed']):
    x = group.pivot(index='rep',columns='policy',values='target')
    d = (x.learned-x.nearest).to_numpy()
    for seed in range(20):
        b = np.random.default_rng(seed).choice(d,(10000,len(d))).mean(1)
        out.append(dict(family=family,observed=observed,seed=seed,
                        upper=np.quantile(b,.975),largest_loo=((d.sum()-d)/63).max()))
df = pd.DataFrame(out)
df.to_csv('evidence/v2_sensitivity.csv',index=False)
print(df.groupby(['family','observed']).upper.agg(['min','max',lambda x:sum(x>=0)]))
