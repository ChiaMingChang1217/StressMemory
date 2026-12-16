import os
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,json,hashlib
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
pan=Path('../Manuscript/npj_panels')
blind=Path('../phase4/blind/fb6a6b48c1bc')
new=Path('../phase5/night_check/results')
lock=blind.parent/'locked.npz'
assert hashlib.sha256(lock.read_bytes()).hexdigest()=='22845ef9f90989adac3187032fd409404df55d6b6ee0d02e4d6d113c1549edb3'
W=np.load(lock)
old=pd.read_csv(blind/'scores.csv').query('param_noise==0').set_index(['pair','model'])
follow=pd.read_csv(pan/'New16.csv').query("component=='ZZ'").set_index(['family','De','window'])
prev=pd.read_csv(pan/'zz_diagnostic.csv').set_index(['family','De','window','model'])
assert len(W['ids'])==80
def op(de):
 return np.einsum('ijk,j->ik',W['two_decay'][:,1::2].reshape(256,4,256),[1,1,np.exp(-.25/de),np.exp(-.75/de)])
def read(letter):
 path=root/(key+letter)
 info=json.loads((path/'summary.json').read_text())
 assert info['protocol']==key+letter and info['mass_error']<1e-8
 if 'job' in info:assert info['job']['g']==.25 and info['job']['de']==de
 with np.load(path/'fields.npz') as z:
  np.testing.assert_allclose(z['time'],[.25,.5,.75,1])
  a=z['fields'];assert a.shape[:3]==(4,32,32) and np.isfinite(a).all()
  return a.reshape(4,16,2,16,2,-1).mean((2,4)),info['coefficients']
rows=[];maps={};contrasts=[];draws=[]
rms=lambda x: np.sqrt(np.mean(x*x,axis=-1))
for fam in [*range(101,109),*range(201,217)]:
 for window in 'EL':
  seed=41000+2*fam+int(window=='L')
  e=np.random.default_rng(seed).uniform(-.001,.001,(2,500,256));noise=e[0]-e[1]
  inputs=[];targets=[];coeff=[]
  for de in [.1,.2]:
   root=blind if fam<200 else new
   key=(f'main0{int(de==.2)}_{fam}_{window}' if fam<200 else ('fast' if de==.1 else 'mid')+f'_{fam}_32_800_{window}')
   a,ca=read('A');b,cb=read('B');v=a-b;coeff.append([ca,cb])
   x=v[[0,2],:,:,2].reshape(2,8,2,16).mean(2).ravel()
   y=v[-1,:,:,4].ravel()*1000;inputs.append(x);targets.append(y)
   for tag,M in [('pooled',W['two_pooled'][:,1::2]),('decay',op(de))]:
    p=x@M;P=np.vstack([p,(x+noise)@M]);alpha=(P@y)/(y@y)
    par=(alpha[:,None]-1)*y;orth=P-alpha[:,None]*y
    total=rms(P-y)**2;pa=rms(par)**2;pe=rms(orth)**2
    np.testing.assert_allclose(total,pa+pe,rtol=1e-10,atol=1e-11)
    cos=(P@y)/(256*rms(P)*rms(y))
    noisy=np.sqrt(total[1:]).mean()
    ref=old.loc[(key,'two_'+tag),'ZZ_kPa'] if fam<200 else follow.loc[(fam,de,window),tag]
    np.testing.assert_allclose(noisy,ref,atol=1e-9,rtol=1e-9)
    np.testing.assert_allclose([np.sqrt(total[0]),alpha[0],pa[0]/total[0],cos[0]],prev.loc[(fam,de,window,tag)].values,atol=1e-9)
    var=2e-6/3*np.sum(M*M)/256
    rows.append([fam,de,window,tag,seed,rms(y),rms(p),alpha[0],cos[0],np.sqrt(total[0]),pa[0],pe[0],pa[0]/total[0],noisy,pa[1:].mean(),pe[1:].mean(),pa[1:].mean()/total[1:].mean(),total[0]/(total[0]+var),np.sqrt(var)])
    draws.append(np.stack([alpha[1:],cos[1:],pa[1:],pe[1:]]))
    if tag=='decay':maps[key]=np.stack([y,p,par[0],orth[0]]).reshape(4,16,16)
  np.testing.assert_allclose(coeff[0],coeff[1])
  x1,x2=inputs;y1,y2=targets;M1,M2=op(.1),op(.2)
  # Symmetric decomposition between two paired De settings, referenced to the fixed De=0.1 field
  deltaX=(x1-x2)@((M1+M2)/2);deltaM=((x1+x2)/2)@(M1-M2);deltaY=y2-y1
  shift=x1@M1-y1-(x2@M2-y2)
  np.testing.assert_allclose(deltaX+deltaM+deltaY,shift,atol=1e-9)
  contrasts.append([fam,window,*[z@y1/(y1@y1) for z in [x2@M2-y2,deltaX,deltaM,deltaY,x1@M1-y1]]])
d=pd.DataFrame(rows,columns='family De window model seed true_rms pred_rms alpha cosine clean_RMSE parallel_MSE orthogonal_MSE clean_fraction noisy_RMSE noisy_parallel_MSE noisy_orthogonal_MSE noisy_fraction clean_expected_fraction noise_rms'.split())
d.to_csv('pair_metrics.csv',index=False)
np.savez_compressed('maps.npz',**maps);np.savez_compressed('draws.npz',values=draws)
t=pd.DataFrame(contrasts,columns='family window start input operator target end'.split());t.to_csv('shift.csv',index=False)
q=d.query("model=='decay'").copy()
for col in ['clean_RMSE','noisy_RMSE','parallel_MSE','orthogonal_MSE','noisy_parallel_MSE','noisy_orthogonal_MSE']:
 q['delta_'+col]=q[col].values-d.query("model=='pooled'")[col].values
q.to_csv('comparison.csv',index=False)
print(q.groupby(['De','window'])[['true_rms','pred_rms','alpha','cosine','clean_fraction','noisy_fraction','clean_expected_fraction']].median().round(4).to_string())
print(q.groupby(['De','window']).agg(amp=('alpha',lambda x:sum(x>1)),dom=('noisy_fraction',lambda x:sum(x>.5)),worse=('delta_noisy_RMSE',lambda x:sum(x>0)),more_par=('delta_noisy_parallel_MSE',lambda x:sum(x>0)),more_orth=('delta_noisy_orthogonal_MSE',lambda x:sum(x>0))))
print(t.groupby('window').mean().round(4))
print(q.groupby(['De','window']).delta_noisy_RMSE.mean())

