"""Recompute both modulus-transfer panels in table order from paired arrays."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'phase6B'))
import score6 as s
tables=[pd.read_csv(here/n) for n in ('diagnostic6E.csv','results/transfer.csv')]
df=pd.concat(tables,ignore_index=True)
with np.load(here/'paired.npz') as z:
    X,Y=z['X'],z['Y']
assert len(X)==len(Y)==len(df)==96
for i,r in enumerate(df.itertuples()):
    x=X[i].ravel()+s.noise(r.family,r.window)
    p=s.predict(x,r.De,r.g,s.model)[0]
    h=s.scaled(p,s.pulse(x,r.De,s.bs))
    b=h*((1/r.g-1)/3)
    values=[s.rms(v-Y[i].ravel()).mean() for v in (p,h,b)]
    np.testing.assert_allclose(values,[r.original,r.hybrid,r.corrected],atol=1e-8,rtol=1e-8)
print('Both panels verified. New combinations only:')
print(tables[1].query('g != 0.25').groupby('g')[['original','hybrid','corrected']].mean())
