from cases import ROOT,solve,masks,version as original
from pathlib import Path
import sys,numpy as np,hashlib,json,csv
home=ROOT/'blind'
home.mkdir(exist_ok=True)
conditions=[('extrapolate',.1,.25),('extrapolate',.2,.25)]+[('interpolate',d,.25) for d in (.5,.75,1.5,2.)]+[('joint',d,g) for g in (.375,.625) for d in (.5,2.)]
def make(k,i,w,p,stage):
    group,de,g=conditions[k]
    x,y=masks(i)
    if p=='B':x,y=y,x
    z=-x-y
    c=np.array([z,x,y,np.zeros(4)] if w=='L' else [x,y,z,np.zeros(4)])
    assert abs(c).sum(1).max()<1 and np.allclose(c.sum(0),0)
    return dict(id=f'{stage}{k:02d}_{i}_{w}{p}',family=i,de=de,g=g,n=16 if stage=='test' else 32,
        dt={'test':.01,'fine':.000625,'main':.00125}[stage],coef=c.tolist(),audit=stage!='main' or i==101,group=group)
jobs=[make(0,101,w,p,s) for s in ('main','fine') for w in 'EL' for p in 'AB']
jobs.extend(make(k,i,w,p,'main') for i in range(101,109) for k in range(10) if (i,k)!=(101,0) for w in 'EL' for p in 'AB')
tests=[make(k,999,'L',p,'test') for k in (0,9) for p in 'AB']
assert len(jobs)==len(set(j['id'] for j in jobs))==324
version=hashlib.sha256(Path(__file__).read_bytes()+original.encode()).hexdigest()[:12]
base=home/version
testbase=home/('test_'+version)
if __name__=='__main__':
    if sys.argv[1]=='manifest':
        (home/'jobs.json').write_text(json.dumps(jobs,indent=2))
        print(base)
    else:
        test=sys.argv[2]=='test'
        j=(tests if test else jobs)[int(sys.argv[1])]
        solve(j,(testbase if test else base)/j['id'])
