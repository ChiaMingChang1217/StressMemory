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
prior=here.parent/'phase6B/results'
ref=pd.read_csv(prior/'ZZ_scores.csv')
check='--check' in sys.argv
rows=[]
for f in range(301,305):
 for num in [100,200]:
  de=num/1000
  for w in 'EL':
   for g in ([.25] if check else [.25,.375,.625]):
    def read(l):
     stem=f'de{num}_{f}_32_800_{w}{l}'
     name=stem if g==.25 else stem.replace('_',f'g{int(g*1000)}_',1)
     folder=(prior if g==.25 else out)/name
     r=json.loads((folder/'summary.json').read_text())
     job=json.loads((prior/stem/'summary.json').read_text())['job']
     job.update(g=g,id=name,kind=name.split('_')[0])
     assert r['job']==job and abs(r['mass_error'])<1e-8
     with np.load(folder/'fields.npz') as z:
      np.testing.assert_allclose(z['time'],[.25,.5,.75,1])
      return z['fields'].reshape(4,16,2,16,2,15).mean((2,4))
    v=read('A')-read('B')
    x=v[[0,2],:,:,2].reshape(2,8,2,16).mean(2).ravel()+noise(f,w)
    y=v[-1,:,:,4].ravel()*1000
    p=predict(x,de,g,model)[0]
    u=pulse(x,de,bs)
    h=scaled(p,u)
    wrong=int(np.sum((np.max(abs(x[:,:128]),axis=1)>.002)!=(w=='E')))
    a,b,c=[float(rms(m-y).mean()) for m in (p,u,h)]
    if g==.25:
     old=ref[(ref.family==f)&(ref.De==de)&(ref.window==w)].iloc[0]
     np.testing.assert_allclose([a,b,c,wrong],[old.original,old.pulse,old.hybrid,old.misclassified],rtol=1e-9,atol=1e-9)
     baseline=c-a
    rows.append([f,de,w,g,a,b,c,c-a,float(rms(u).mean()-rms(y)),wrong,int((c-a)*baseline<0)])
df=pd.DataFrame(rows,columns='family De window g original pulse hybrid delta_kPa pulse_amp_bias_kPa wrong_draws reversal'.split())
assert len(df)==(16 if check else 48) and df.notna().all().all()
print('16 matched baseline pairs reproduced. Frozen weights verified.')
if check:sys.exit()
df.to_csv(out/'transfer.csv',index=False)
df[df.delta_kPa>0].to_csv(out/'worsening.csv',index=False)
df.groupby(['g','De','window']).mean(numeric_only=True).to_csv(out/'by_window.csv')
stats=[]
for g,t in df.groupby('g'):
 stats.append(dict(g=g,pairs=len(t),original_kPa=t.original.mean(),hybrid_kPa=t.hybrid.mean(),delta_kPa=t.delta_kPa.mean(),worse=int((t.delta_kPa>0).sum()),reversals_vs_baseline=int(t.reversal.sum()),wrong_draws=int(t.wrong_draws.sum())))
(out/'primary.json').write_text(json.dumps(stats,indent=2))
