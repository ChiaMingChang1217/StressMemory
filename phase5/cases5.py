from model import ROOT,solve
import numpy as np,sys,hashlib,json,csv
def make(i,kind,n,cap,w,letter):
    rng=np.random.default_rng(57000+i)
    a=rng.normal(size=(2,4))
    if i%2:a[:,3]=0
    x,y=a*rng.uniform(.55,.90)/max(abs(a[0]).sum(),abs(a[1]).sum(),abs(a.sum(0)).sum())
    if letter=='B':x,y=y,x
    z=-x-y
    c=np.array([z,x,y,np.zeros(4)] if w=='L' else [x,y,z,np.zeros(4)])
    assert np.allclose(c.sum(0),0) and abs(c).sum(1).max()<1
    return dict(id=f'{kind}_{i}_{n}_{cap}_{w}{letter}',kind=kind,family=i,n=n,dt=1/cap,
        g=1. if kind=='elastic' else .25,de=dict(elastic=1.,fast=.1,base=1.,slow=3.16228)[kind],audit=True,coef=c.tolist())
def expand(spec):
    return [make(*s,w,l) for s in spec for w in 'EL' for l in 'AB']
core=[(i,k,32,800) for i in [101,24,102,103,104,105,106,107,108] for k in ['elastic','fast','base','slow']]
extra=[(i,k,n,t) for n,t in [(16,800),(32,400),(32,1600),(32,3200),(48,800),(64,800)] for i,k in [(101,'fast'),(24,'base')]]
jobs=expand(core+extra)
tests=expand([(999,'elastic',8,16),(999,'fast',8,16),(999,'fast',8,32),(999,'fast',16,16)])
assert len(set(j['id'] for j in jobs))==len(jobs)==192
version=hashlib.sha256(b''.join(p.read_bytes() for p in [ROOT/'model.py',ROOT/'cases5.py',ROOT.parent/'phase1/film.py',ROOT.parent/'phase1/batch.py'])).hexdigest()[:12]
base=ROOT/'results'/version
testbase=ROOT/'tests'/version
if __name__=='__main__':
    t=sys.argv[2]=='test';j=(tests if t else jobs)[int(sys.argv[1])]
    solve(j,(testbase if t else base)/j['id'])
