from pulse import *
q=np.load('candidate.npz');model=q['W'],float(q['lo']),q['p']
p=np.load('pulse.npz');bs=list(zip(p['B'],p['norm']))
refs=pd.read_csv('../phase6A/pair_metrics.csv').set_index(['family','De','window','model'])
rows=[]
for f in [*range(101,109),*range(201,217)]:
 for de in [.1,.2]:
  for w in 'EL':
   def read(l):
    path=Path('../phase4/blind/fb6a6b48c1bc')/f'main0{int(de==.2)}_{f}_{w}{l}' if f<200 else Path('../phase5/night_check/results')/(('fast' if de==.1 else 'mid')+f'_{f}_32_800_{w}{l}')
    return np.load(path/'fields.npz')['fields'].reshape(4,16,2,16,2,-1).mean((2,4))
   v=read('A')-read('B');y=v[-1,:,:,4].ravel()*1000
   x=v[[0,2],:,:,2].reshape(2,8,2,16).mean(2).ravel()+noise(f,w)
   raw,env=predict(x,de,.25,model);u=pulse(x,de,bs)
   assert np.all((np.max(abs(x[:,:128]),1)>.002)==(w=='E'))
   errs=[rms(pred-y).mean() for pred in (raw,env,u,scaled(raw,u))]
   np.testing.assert_allclose(errs[0],refs.loc[(f,de,w,'decay'),'noisy_RMSE'],atol=1e-8)
   rows.append([f,de,w,refs.loc[(f,de,w,'pooled'),'noisy_RMSE'],*errs])
d=pd.DataFrame(rows,columns='family De window pooled raw envelope pulse hybrid'.split())
d['pulse_minus_raw']=d.pulse-d.raw
d.to_csv('retrospective.csv',index=False)
print(d.groupby(['De','window']).mean(numeric_only=True).round(3).to_string())
print(d.groupby(['De','window']).pulse_minus_raw.apply(lambda x:sum(x<0)))
print(d.groupby([d.family>200,'De','window']).pulse_minus_raw.mean())

