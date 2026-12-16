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
   return z['fields'].reshape(4,16,2,16,2,15).mean((2,4))
 v=raw('A')-raw('B')
 x=v[[0,2],:,:,2].reshape(2,8,2,16).mean(2).ravel()+noise(f,w)
 y=v[-1,:,:,4].ravel()*1000
 orig,env=predict(x,de,.25,model);u=pulse(x,de,bs)
 wrong=int(np.sum((np.max(abs(x[:,:128]),1)>.002)!=(w=='E')))
 errs=[rms(pr-y).mean() for pr in [x@pool,orig,env,u,scaled(orig,u)]]
 assert np.isfinite(errs).all()
 return [f,de,w,wrong,*errs,errs[-1]-errs[1]]
if __name__=='__main__':
 if '--check' in sys.argv:
  prev=pd.read_csv(src/'retrospective.csv')
  for f in [201,216]:
   for w in 'EL':
    for k,de in [('fast',.1),('mid',.2)]:
     row=evaluate(f,w,de,here.parent/'phase5/night_check/results',f'{k}_{f}_32_800_{w}')
     ref=prev[(prev.family==f)&(prev.window==w)&(prev.De==de)].iloc[0]
     np.testing.assert_allclose(row[4:9],ref[['pooled','raw','envelope','pulse','hybrid']].astype(float),atol=1e-9)
  print('8 previous comparisons reproduced');sys.exit()
 assert 'Completed' in (out/'status.txt').read_text()
 data=[evaluate(f,w,n/1000,out,f'de{n}_{f}_32_800_{w}') for f in range(301,317) for n in [100,110,125,140,150,175,190,200] for w in 'EL']
 df=pd.DataFrame(data,columns='family De window misclassified pooled original envelope pulse hybrid change_kPa'.split())
 df.to_csv(out/'ZZ_scores.csv',index=False)
 df[df.change_kPa>0].to_csv(out/'worsening.csv',index=False)
 df.groupby(['De','window']).mean(numeric_only=True).to_csv(out/'ZZ_summary.csv')
 means=df.groupby('family').change_kPa.mean().to_numpy()
 boot=np.random.default_rng(61215).choice(means,(20000,16)).mean(1)
 res=dict(family_mean_change_kPa=means.mean(),family_bootstrap_interval=np.percentile(boot,[2.5,97.5]).tolist(),worsening=int((df.change_kPa>0).sum()),misclassified=int(df.misclassified.sum()),pairs=len(df))
 (out/'primary.json').write_text(json.dumps(res,indent=2))
 print(res)
