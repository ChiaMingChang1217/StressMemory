from pathlib import Path
import sys,json,hashlib
here=Path(__file__).resolve().parent
src=here.parent/'phase6C'
for k,v in json.loads((here/'v1_hashes.json').read_text(encoding='utf-8-sig')).items():
 assert hashlib.sha256((src/k).read_bytes()).hexdigest()==v,k
sys.path.insert(0,str(src))
from pulse import *
out=here/'results'
q=np.load('candidate.npz');model=q['W'],float(q['lo']),q['p']
q=np.load('pulse.npz');bs=list(zip(q['B'],q['norm']))
pool=np.load(locked)['two_pooled'][:,1::2]
def evaluate(f,w,de,folder,stem):
 def raw(l):
  d=folder/(stem+l)
  j=json.loads((d/'summary.json').read_text())
  assert j['mass_error']<1e-8 and j['job']['de']==de and j['job']['g']==.25 and j['job']['family']==f
  with np.load(d/'fields.npz') as z:
   np.testing.assert_allclose(z['time'],[.25,.5,.75,1])
   n=j['job']['n']
   assert n==int(stem.split('_')[2]) and j['job']['dt']==1/int(stem.split('_')[3])
   return z['fields'].reshape(4,16,n//16,16,n//16,15).mean((2,4))
 v=raw('A')-raw('B')
 x=v[[0,2],:,:,2].reshape(2,8,2,16).mean(2).ravel()+noise(f,w)
 y=v[-1,:,:,4].ravel()*1000
 orig,env=predict(x,de,.25,model);u=pulse(x,de,bs)
 wrong=int(np.sum((np.max(abs(x[:,:128]),1)>.002)!=(w=='E')))
 errs=[rms(pr-y).mean() for pr in [x@pool,orig,env,u,scaled(orig,u)]]
 assert np.isfinite(errs).all()
 return [f,de,w,wrong,*errs,errs[-1]-errs[1]]
if __name__=='__main__':
 check='--check' in sys.argv
 rows=[]
 for f,num in [(101,100),(204,200),(301,150),(302,200)]:
  for n,t in [(32,800),(32,1600),(32,3200),(48,800),(64,800)]:
   folder=out
   kind=f'de{num}'
   if f==101:folder=here.parent/'phase5/results/75748f503084';kind='fast'
   elif (n,t)==(32,800):
    if f==204:folder=here.parent/'phase5/night_check/results';kind='mid'
    else:folder=here.parent/'phase6B/results'
   elif check:continue
   for w in 'EL':
    a=evaluate(f,w,num/1000,folder,f'{kind}_{f}_{n}_{t}_{w}')
    if n==32 and t==800:
     ref=pd.read_csv(src/'retrospective.csv' if f<300 else here.parent/'phase6B/interim.csv')
     r=ref[(ref.family==f)&(ref.De==num/1000)&(ref.window==w)].iloc[0]
     np.testing.assert_allclose(a[8],r.hybrid,atol=1e-8)
    rows.append([n,t,*a])
 df=pd.DataFrame(rows,columns='mesh cap family De window wrong pooled original envelope pulse hybrid change'.split())
 assert len(df)==(16 if check else 40)
 df['vs_envelope']=df.hybrid-df.envelope
 for k in ['hybrid','change','vs_envelope']:
  base=df.groupby(['family','window'])[k].transform('first')
  df[k+'_drift']=df[k]-base
  if k!='hybrid':df[k+'_flip']=np.sign(df[k])!=np.sign(base)
 if check:
  print('8 baseline scores reproduced + 8 existing refinements verified')
  print(df[df.family==101][['mesh','cap','window','change','hybrid_drift']].round(4).to_string(index=False))
 else:
  df.to_csv(out/'refinement.csv',index=False)
  ret={}
  for k,g in df.groupby(['mesh','cap']):
   ret[str(k)]=dict(max_abs_hybrid_drift_kPa=float(g.hybrid_drift.abs().max()),max_abs_change_drift_kPa=float(g.change_drift.abs().max()),vs_original_flips=int(g.change_flip.sum()),vs_envelope_flips=int(g.vs_envelope_flip.sum()),wrong_draws=int(g.wrong.sum()))
  (out/'primary.json').write_text(json.dumps(ret,indent=2))

