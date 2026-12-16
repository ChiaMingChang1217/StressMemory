from model import solve,ROOT
import numpy as np,sys,json,hashlib,os
def masks(i):
    if i==0:return np.array([[.32,-.14,.28,0],[-.49,.22,-.06,0]])
    rng=np.random.default_rng(57000+i)
    a=rng.normal(size=(2,4))
    if i%2==1:a[:,3]=0
    return a*rng.uniform(.55,.90)/max(abs(a[0]).sum(),abs(a[1]).sum(),abs(a.sum(0)).sum())
def cases():
    def make(prefix,i,n,dt,g,de,late,p,audit):
        x,y=masks(i)
        if p=='B':x,y=y,x
        z=-x-y
        c=np.array([z,x,y,np.zeros(4)] if late else [x,y,z,np.zeros(4)])
        assert abs(c).sum(1).max()<1 and np.allclose(c.sum(0),0)
        return dict(id=f'{prefix}_{i:02d}_{"L" if late else "E"}{p}',n=n,dt=dt,g=g,de=de,coef=c.tolist(),audit=audit,family=i)
    for n,dt in [(16,.0025),(16,.00125),(32,.0025),(32,.00125)]:
        for p in 'AB':yield make(f'check{n}_{dt}',0,n,dt,.25,1.,False,p,True)
    for i in range(1,41):
        for prefix,g,de in [('base',.25,1.)]+([('fast',.25,.316228),('slow',.25,3.16228),('soft',.5,1.),('stiff',.75,1.)] if i%5 in [1] else []):
            for late in [False,True]:
                for p in 'AB':yield make(prefix,i,32,.00125,g,de,late,p,False)
jobs=list(cases())
assert len(jobs)==len(set(j['id'] for j in jobs))==296
version=hashlib.sha256(b''.join(x.read_bytes() for x in [ROOT/'model.py',ROOT/'cases.py',ROOT.parent/'phase1'/'film.py'])).hexdigest()[:12]
base=ROOT/'results'/version
if __name__=='__main__':
    i=int(sys.argv[1]);j=jobs[i].copy()
    if sys.argv[2] in ['test','bench']:
        j.update(n=32 if sys.argv[2]=='bench' else 12,dt=.20 if sys.argv[2]=='bench' else .035,audit=True)
        base=ROOT/'tests'/version/sys.argv[2]
    d=base/j['id']
    solve(j,d)

