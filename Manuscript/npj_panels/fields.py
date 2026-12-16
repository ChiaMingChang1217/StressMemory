exec(open('panels.py',encoding='utf-8-sig').read().split('f=plt.figure')[0])
assert hashlib.sha256((root.parent/'locked.npz').read_bytes()).hexdigest()=='22845ef9f90989adac3187032fd409404df55d6b6ee0d02e4d6d113c1549edb3'
lock=np.load(root.parent/'locked.npz');res=[];data={}
def read(pair,ab):
 return np.load(root/(pair+ab)/'fields.npz')['fields'][...,2:5].reshape(4,16,2,16,2,3).mean((2,4))
for row in q.itertuples():
 p=row.pair;diff=read(p,'A')-read(p,'B');truth=diff[-1,:,:,1:]*1000
 x=diff[[0,2],:,:,0].reshape(2,8,2,16).mean(2).ravel()
 noise=np.random.default_rng(41000+2*row.family+int(p.endswith('L'))).uniform(-.001,.001,(2,500,256))
 hs=[np.ones(1),np.array([1,1,np.exp(-.25/row.De),np.exp(-.75/row.De)])]
 data[p]=[truth]
 for m,h in enumerate(hs):
  B=np.einsum('ijk,j->ik',lock[['two_pooled','two_decay'][m]].reshape(256,len(h),512),h)
  pred=(x@B).reshape(16,16,2);data[p].append(pred)
  noisy=((x+noise[0]-noise[1])@B).reshape(500,16,16,2)
  rmse=np.sqrt(((noisy-truth)**2).mean((1,2))).mean(0)
  np.testing.assert_allclose(rmse,[getattr(row,k+str(m)) for k in ['YY','ZZ']],atol=1e-8)
  clean=((pred-truth)**2).mean((0,1))
  var=(2*.001**2/3)*(B**2).sum(0).reshape(256,2).mean(0)
  for j,k in enumerate(['YY','ZZ']):
   res.append([p,row.De,row.family,row.window,k,m,rmse[j],np.sqrt(clean[j]),np.sqrt(var[j]),100*clean[j]/(clean[j]+var[j])])
r=pd.DataFrame(res,columns='pair De family window field conditioned mean_RMSE clean_RMS noise_RMS clean_pct_MSE'.split())
r.to_csv('error_budget.csv',index=False)
print(r[r.field=='ZZ'].groupby(['De','window','conditioned']).mean(numeric_only=True).iloc[:,-4:].to_string())
a=q[(q.De==.1)&(q.window=='E')].sort_values('ZZdiff').iloc[3]
p=a.pair;print(p);arr=np.stack(data[p])[...,1];print(arr.min(),arr.max(),np.abs(arr[1:]-arr[0]).max())
np.savez('spatial.npz',**{k:np.stack(v) for k,v in data.items()})

