from pathlib import Path
import numpy as np
def predict(delta_c,De,g):
    """A-B normalized concentration at 25%,75% in (2,16,16) or (2,8,16). Returns (16,16,2) YY,ZZ compression differences in kPa."""
    c=np.asarray(delta_c,dtype=float)
    if c.shape==(2,16,16):c=c.reshape(2,8,2,16).mean(2)
    if c.shape!=(2,8,16) or not np.isfinite(c).all() or not (np.isfinite(De) and De>0 and 0<g<=1):raise ValueError('Invalid images or parameters')
    r=(1/g-1)/3
    h=np.array([1,r,r*np.exp(-.25/De),r*np.exp(-.75/De)])
    with np.load(Path(__file__).parent/'analysis'/'conditioned'/'decay_ridge.npz') as model:
        return ((c.reshape(-1,1)*h).ravel()@model['coef']).reshape(16,16,2)
