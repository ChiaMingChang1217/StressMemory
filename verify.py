"""Replay all held-out predictions from paired observations, without FEM."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'phase6B'))
import score6 as s

table = pd.read_csv(s.out / 'ZZ_scores.csv')
assert len(table) == 256 and table.family.nunique() == 16
with np.load(s.here / 'observations.npz') as data:
    images, labels = data['X'], data['Y_kPa']
    for key in ['family', 'De', 'window']:
        np.testing.assert_array_equal(data[key], table[key].to_numpy())
assert images.shape == (256, 2, 8, 16) and labels.shape == (256, 16, 16)
for i, row in enumerate(table.itertuples()):
    x = images[i].ravel() + s.noise(row.family, row.window)
    y = labels[i].ravel()
    raw, env = s.predict(x, row.De, .25, s.model)
    pulse = s.pulse(x, row.De, s.bs)
    hybrid = s.scaled(raw, pulse)
    errors = [s.rms(field-y).mean() for field in (x@s.pool, raw, env, pulse, hybrid)]
    np.testing.assert_allclose(errors, [row.pooled, row.original, row.envelope,
                                      row.pulse, row.hybrid], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(errors[-1]-errors[1], row.change_kPa, atol=1e-8)
    assert np.sum((np.max(abs(x[:, :128]), axis=1) > .002) != (row.window == 'E')) == row.misclassified
means = table.groupby('family').change_kPa.mean().to_numpy()
draws = np.random.default_rng(61215).choice(means, (20000, 16)).mean(axis=1)
summary = json.loads((s.out / 'primary.json').read_text())
np.testing.assert_allclose(np.percentile(draws, [2.5,97.5]), summary['family_bootstrap_interval'])
np.testing.assert_allclose(means.mean(), summary['family_mean_change_kPa'])
print('Verified 256 pairs, five estimators, window counts and family bootstrap.')
print(table.groupby('window')[['original', 'envelope', 'hybrid']].mean())
