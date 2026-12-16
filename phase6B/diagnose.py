from score6 import *
rows=[]
for f in [*range(101,109),*range(201,217),*range(301,317)]:
 def read(l):
  path=Path('../phase4/blind/fb6a6b48c1bc')/f'main01_{f}_L{l}' if f<200 else Path('../phase5/night_check/results')/f'mid_{f}_32_800_L{l}' if f<300 else out/f'de200_{f}_32_800_L{l}'
  return np.load(path/'fields.npz')['fields'].reshape(4,16,2,16,2,-1).mean((2,4))
 v=read('A')-read('B');y=v[-1,:,:,4].ravel()*1000
 x=v[[0,2],:,:,2].reshape(2,8,2,16).mean(2).ravel()+noise(f,'L')
 p,_=predict(x,.2,.25,model);h=scaled(p,pulse(x,.2,bs))
 a=rms(p);b=rms(h);q=np.mean(p*y,axis=1)/a
 change=rms(h-y)-rms(p-y)
 np.testing.assert_allclose((b-a)*(b+a-2*q),rms(h-y)**2-rms(p-y)**2,atol=1e-9)
 z=pd.read_csv(out/'ZZ_scores.csv' if f>300 else src/'retrospective.csv')
 r=z[(z.family==f)&(z.De==.2)&(z.window=='L')].iloc[0]
 np.testing.assert_allclose([r.hybrid,r.original if f>300 else r.raw],[rms(h-y).mean(),rms(p-y).mean()])
 rows.append([f,a.mean(),b.mean(),q.mean(),(a-q).mean(),(b-q).mean(),change.mean(),(change>0).sum()])
z=pd.DataFrame(rows,columns='family original hybrid projection before after change worse'.split())
z.to_csv(here/'projection.csv',index=False)
print(z[z.change>0].round(3));print(z.describe().round(2).loc[['min','max']])
