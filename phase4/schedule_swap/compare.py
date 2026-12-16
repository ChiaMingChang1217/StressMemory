from pathlib import Path
import os,sys,csv
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'../../phase3')
import numpy as np, sensitivity as s
tr=np.stack([s.read(s.early if k in '12' else s.late,k,'fine') for k in '123456abcdef'])
z=np.load('../analysis/pairs.npz');ii=np.where(np.char.startswith(z['ids'],'base_'))[0]
ids=z['ids'][ii];C=z['delta_c'][ii];Y=z['delta_stress_kPa'][ii].reshape(-1,256,2)
assert C.shape==(80,4,16,16) and np.allclose(z['time'],[.25,.5,.75,1])
def x(c,j):return c[:,[j,2]].reshape(len(c),2,8,2,16).mean(3).reshape(len(c),256)
B=[s.fit(x(tr[...,0],j),s.target(tr)) for j in [0,1]]
np.testing.assert_allclose(B[0],np.load(s.out/'frozen.npz')['25+75'],atol=1e-8)
X=np.stack([x(C,j) for j in [0,1]])
old={r['id']:[float(r[k]) for k in ['YY','ZZ']] for r in csv.DictReader(open('../analysis/scores.csv')) if r['strategy']=='25+75' and r['model']=='frozen' and r['group']=='base'}
a=[];rows=[]
for i,key in enumerate(ids):
 _,f,w=key.split('_');seed=1500+2*int(f)+int(w=='L')
 e=np.random.default_rng(seed).uniform(-.001,.001,(2,500,256))
 v=np.array([s.score(X[j,i],Y[i],B[j],e[0]-e[1]) for j in [0,1]])
 a.append(v);rows.append([key,f,w,seed,*v.ravel(),*(v[1]-v[0])])
a=np.array(a);err=abs(a[:,0]-np.array([old[k] for k in ids])).max();print('baseline max error',err);assert err<1e-8
def save(n,head,rows):
 with open(n+'.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(head.split());w.writerows(rows)
save('pairs','id family window seed YY25 ZZ25 YY50 ZZ50 deltaYY deltaZZ',rows)
out=[];groups=[]
for w in ['E','L','']:
 idx=sorted(np.where(np.char.endswith(ids,w))[0],key=lambda i:ids[i]);b=a[idx]
 groups.append(b);print(w,len(idx),'separable by frame', (np.abs(C[idx].reshape(-1,4,8,2,16).mean(3)).max((2,3))>.002).sum(0))
 for h in range(2):
  t=b[:,:,h];v=t.mean(0);delta=t[:,1]-t[:,0]
  if w=='':delta=delta.reshape(40,2).mean(1)
  r=np.random.default_rng(950+h).choice(delta,size=(20000,40)).mean(1)
  out.append([w or 'all',['YY','ZZ'][h],*v,v[1]-v[0],100*(v[1]/v[0]-1),int((delta<0).sum()),*np.percentile(r,[2.5,97.5])]);print(out[-1])
save('summary','window component old_kPa new_kPa change_kPa change_pct families_improved boot_low boot_high',out)
import matplotlib.pyplot as plt
fig,axs=plt.subplots(2,2,figsize=(7.09,4.5));fig.subplots_adjust(left=.12,right=.965,bottom=.15,top=.86,wspace=.28,hspace=.63)
for j,ax in enumerate(axs.flat):
 i,h=divmod(j,2);d=groups[i][:,:,h];colour=['#007675','#b34719'][i]
 for row in d:ax.plot([0,1],row,color=colour,alpha=.32,lw=.65,marker='o',ms=2)
 ax.plot([0,1],d.mean(0),color='#17334a',lw=2,marker='D',ms=4)
 ax.set(xticks=[0,1],xticklabels=['25 + 75%','50 + 75%'],xlim=(-.2,1.2),yscale='log' if h else 'linear')
 ax.set_title('abcd'[j]+'   '+['Early','Late'][i]+' exchange  /  '+['YY','ZZ'][h],loc='left',fontsize=9,weight='bold')
 ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=7);ax.grid(axis='y',alpha=.25)
 if not h:ax.set_ylabel('RMSE (kPa)',fontsize=8)
fig.text(.5,.027,'Each line links the same family. Diamonds show arithmetic means. ZZ uses a log scale.',ha='center',fontsize=7)
plt.rcParams['pdf.fonttype']=42
fig.savefig('comparison.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'});fig.savefig('comparison.pdf');fig.savefig('comparison.jpg',dpi=110)



print('disjoint',(abs(X).max(2)>.002).sum(1),'higher errors',(a[:,1]>a[:,0]).sum(0))
