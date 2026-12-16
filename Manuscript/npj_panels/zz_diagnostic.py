import numpy as np,pandas as pd
from pathlib import Path
from hashlib import sha256
path=Path('../../phase4/blind/locked.npz')
assert sha256(path.read_bytes()).hexdigest()=='22845ef9f90989adac3187032fd409404df55d6b6ee0d02e4d6d113c1549edb3'
lock=np.load(path)
saved=np.load('spatial.npz')
out=[]
for family in [*range(101,109),*range(201,217)]:
 for de in [.1,.2]:
  for w in 'EL':
   key=f'main0{int(de==.2)}_{family}_{w}'
   if family<200:
    y,p0,p1=saved[key][...,1]
   else:
    def read(l):
     name=('fast' if de==.1 else 'mid')+f'_{family}_32_800_{w}{l}'
     return np.load(Path('../../phase5/night_check/results')/name/'fields.npz')['fields'].reshape(4,16,2,16,2,15).mean((2,4))
    v=read('A')-read('B');y=v[-1,:,:,4]*1000
    x=v[[0,2],:,:,2].reshape(2,8,2,16).mean(2).ravel()
    h=np.array([1,1,np.exp(-.25/de),np.exp(-.75/de)])
    p0=(x@lock['two_pooled']).reshape(16,16,2)[...,1]
    p1=(np.kron(x,h)@lock['two_decay']).reshape(16,16,2)[...,1]
   for tag,p in [('pooled',p0),('decay',p1)]:
    a=(p*y).sum()/(y*y).sum()
    e=np.mean((p-y)**2);parallel=np.mean(((a-1)*y)**2)
    np.testing.assert_allclose(e,parallel+np.mean((p-a*y)**2))
    out.append([family,de,w,tag,np.sqrt(e),a,parallel/e,(p*y).sum()/np.linalg.norm(y)/np.linalg.norm(p)])
d=pd.DataFrame(out,columns='family De window model clean_RMSE_kPa projection parallel_MSE_fraction cosine'.split())
d.to_csv('zz_diagnostic.csv',index=False)
print(d.groupby(['De','window','model']).agg(error=('clean_RMSE_kPa','mean'),gain=('projection','median'),frac=('parallel_MSE_fraction','median'),cos=('cosine','median'),negative=('projection',lambda x:(x<0).sum())).round(3))
print((d.pivot(index=['family','De','window'],columns='model',values='clean_RMSE_kPa').eval('decay>pooled')).groupby(level=[1,2]).sum())
