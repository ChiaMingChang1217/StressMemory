from model import *
def basis(de,early):
 # Two exchanged constant-rate quarters, followed by a common tail.
 return (-np.expm1(-.25/de))**2*np.exp(-np.where(early,.5,.25)/de)
def fit_pulse(mask):
 bs=[]
 for w,start in [('E',0),('L',128)]:
  sel=mask&(meta.g==.25)&(meta.window==w)
  a=X[sel,start:start+128]
  h=basis(meta.De[sel].to_numpy(),w=='E')
  z=np.column_stack((a,h[:,None]*a/h.max()))
  K=z@z.T
  B=z.T@np.linalg.solve(K+.001*np.trace(K)/len(K)*np.eye(len(K)),Y[sel])
  bs.append((B,h.max()))
 return bs
def pulse(x,de,bs):
 early=np.max(abs(x[:,:128]),axis=1)>.002
 pred=np.zeros((len(x),256))
 for i,(B,norm) in enumerate(bs):
  sel=early if i==0 else ~early
  a=x[sel,i*128:(i+1)*128]
  pred[sel]=np.column_stack((a,basis(de,i==0)*a/norm))@B
 return pred
def scaled(p,v):
 return p*(rms(v)/np.maximum(rms(p),1e-14))[:,None]
if __name__=='__main__':
 rows=[]
 for f in sorted(meta.family.unique()):
  mask=(meta.family!=f)&(meta.De>meta.De.min())
  model=fit(mask);bs=fit_pulse(mask)
  for i,r in meta[(meta.family==f)&(meta.De==meta.De.min())].iterrows():
   x=X[i]+noise(f,r.window);raw,v=predict(x,r.De,r.g,model);u=pulse(x,r.De,bs)
   rows.append([r.id,r.window,*[rms(a-Y[i]).mean() for a in (raw,v,u,scaled(raw,u))]])
 d=pd.DataFrame(rows,columns='id window raw envelope pulse hybrid'.split())
 d.to_csv('extrapolation.csv',index=False);print(d.groupby('window').mean(numeric_only=True))
 bs=fit_pulse(np.ones(80,bool));np.savez_compressed('pulse.npz',B=np.stack([q[0] for q in bs]),norm=[q[1] for q in bs])

