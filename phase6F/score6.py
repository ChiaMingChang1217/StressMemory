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
diagnose='--diagnose' in sys.argv
if diagnose:out=here.parent/'phase6E/results'
rows=[]
for f in (range(301,305) if diagnose else range(305,309)):
 for num in [100,200]:
  de=num/1000
  for w in 'EL':
   for g in ([.25] if check else ([.25,.375,.625] if diagnose else [.25,.45,.70])):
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
    factor=(1/g-1)/3
    corrected=h*factor
    aa=rms(p);bb=rms(corrected);opt=(p*y).mean(1)/aa
    err=rms(corrected-y)
    np.testing.assert_allclose(err**2-rms(p-y)**2,(bb-aa)*(aa+bb-2*opt),atol=1e-9)
    eq=v[-1,:,:,9].ravel()*1000;vis=v[-1,:,:,11].ravel()*1000
    np.testing.assert_allclose(y,eq+vis,atol=1e-7)
    if g==.25:y0=y
    rows.append([f,de,w,g,a,c,err.mean(),err.mean()-a,err.mean()-c,wrong,(aa-opt).mean(),(bb-opt).mean(),(err>rms(p-y)).sum(),rms(eq),rms(vis),rms(y-factor*y0)/rms(y)])
df=pd.DataFrame(rows,columns='family De window g original hybrid corrected vs_original vs_hybrid wrong original_bias corrected_bias worse_draws eq_RMS vis_RMS relative_scaling_residual'.split())
assert len(df)==(16 if check else 48) and np.isfinite(df.select_dtypes('number')).all().all()
if check:
 print('16 baseline scores, stress partition and projection identity verified');sys.exit()
if diagnose:
 old=pd.read_csv(out/'exploratory_ratio.csv')
 np.testing.assert_allclose(old.scaled_test,df.corrected,atol=1e-8)
 df.to_csv(here/'diagnostic6E.csv',index=False)
 print(df[df.vs_original>0].round(4).to_string(index=False));print(df.groupby('g').relative_scaling_residual.mean());sys.exit()
df.to_csv(out/'transfer.csv',index=False)
new=df[df.g!=.25]
new[new.vs_original>0].to_csv(out/'worsening.csv',index=False)
new.groupby(['g','De','window']).mean(numeric_only=True).to_csv(out/'windows.csv')
stats=dict(mean_change_vs_original=new.groupby('family').vs_original.mean().mean(),mean_change_vs_hybrid=new.vs_hybrid.mean(),worse=int((new.vs_original>0).sum()),wrong=int(new.wrong.sum()),pairs=len(new))
stats['by_g']=new.groupby('g')[['original','hybrid','corrected','vs_original']].mean().to_dict('index')
(out/'primary.json').write_text(json.dumps(stats,indent=2))
