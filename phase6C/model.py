"""Train-only amplitude envelope for low-De ZZ. No Phase 6A projections in estimator."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd,hashlib
root=Path(__file__).resolve().parent
os.chdir(root)
pan=Path('../Manuscript/npj_panels')
data=np.load(pan/'training.npz');meta=pd.read_csv(pan/'training.csv')
assert list(meta.id)==list(data['ids'])
X=data['X'].reshape(80,-1);Y=data['Y_kPa'][...,1].reshape(80,-1)
locked=Path('../phase4/blind/locked.npz')
assert hashlib.sha256(locked.read_bytes()).hexdigest()=='22845ef9f90989adac3187032fd409404df55d6b6ee0d02e4d6d113c1549edb3'
rms=lambda v:np.sqrt(np.mean(v*v,axis=-1))
def operator(W,de,g):
 r=(1/g-1)/3
 return np.einsum('ijk,j->ik',W.reshape(256,4,256),[1,r,r*np.exp(-.25/de),r*np.exp(-.75/de)])
def fit(mask):
 Z=(X[mask,:,None]*data['features'][mask,None,:]).reshape(sum(mask),1024)
 K=Z@Z.T
 W=Z.T@np.linalg.solve(K+.001*np.trace(K)/len(K)*np.eye(len(K)),Y[mask])
 m=meta[mask&(meta.g==.25)].copy()
 m['gain']=rms(Y[m.index])/rms(X[m.index])
 lo,hi=sorted(m.De.unique())[:2]
 pars=[]
 for w,lag in [('E',.5),('L',.25)]:
  q=m[m.window==w].pivot(index='family',columns='De',values='gain')
  p=(np.log(q[lo]/q[hi])+lag*(1/lo-1/hi))/np.log(hi/lo)
  pars.append(np.median(p))
 return W,lo,np.array(pars)
def predict(x,de,g,model):
 W,lo,p=model
 raw=x@operator(W,de,g)
 if de>=lo or g!=.25:return raw,raw.copy()
 # A first-frame difference above the bounded-noise limit detects early exchange.
 early=np.max(abs(x[:,:128]),axis=1)>.002
 lag=np.where(early,.5,.25)
 loggain=np.log(lo/de)*np.where(early,p[0],p[1])-lag*(1/de-1/lo)
 amp=rms(x@operator(W,lo,g))*np.exp(loggain)
 return raw,raw*(amp/np.maximum(rms(raw),1e-14))[:,None]
def noise(f,w):
 e=np.random.default_rng(41000+2*f+int(w=='L')).uniform(-.001,.001,(2,500,256))
 return e[0]-e[1]
if __name__=='__main__':
 cv=[]
 for mode in ['family','family_and_low_De']:
  for fam in sorted(meta.family.unique()):
   mask=meta.family!=fam
   if mode!='family':mask&=meta.De>meta.De.min()
   model=fit(mask)
   for i,r in meta[(meta.family==fam)&((meta.De==meta.De.min())|(mode=='family'))].iterrows():
    pred=predict(X[i]+noise(fam,r.window),r.De,r.g,model)
    cv.append([mode,r.id,r.window,model[1],*model[2],*[rms(v-Y[i]).mean() for v in pred]])
 df=pd.DataFrame(cv,columns='split id window anchor pE pL raw candidate'.split());df.to_csv('cross_validation.csv',index=False)
 print(df.groupby(['split','window'])[['raw','candidate']].mean())
 W,lo,p=fit(np.ones(80,bool))
 np.testing.assert_allclose(W,np.load(locked)['two_decay'][:,1::2],atol=1e-8)
 print(lo,p)
 np.savez_compressed('candidate.npz',W=W,lo=lo,p=p,ids=data['ids'])

