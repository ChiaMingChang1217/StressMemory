exec(open('panels.py',encoding='utf-8-sig').read().split('f=plt.figure')[0])
import json
base=Path('../../phase5/results/75748f503084')
def read5(k,w,l):
 name=f'{k}_101_32_800_{w}{l}';sub=base/name
 s=json.loads((sub/'summary.json').read_text());assert s['mass_error']<1e-8 and s['job']['id']==name
 with np.load(sub/'fields.npz') as z:
  v=z['fields'];assert v.shape==(4,32,32,15) and np.isfinite(v).all() and v[...,6].min()>0
  np.testing.assert_allclose(v[...,3:5],v[...,8:10]+v[...,10:12],atol=1e-10)
  if k=='elastic':assert np.max(abs(v[...,10:12]))<1e-10
  return v[-1].reshape(16,2,16,2,15).mean((1,3))
rms=lambda x:np.sqrt(np.mean(x*x))
f=plt.figure(figsize=(180/25.4,5.95))
table=[];vals={}
for i,w in enumerate('EL'):
 ctrl,fast=[(read5(k,w,'A')-read5(k,w,'B'))*1000 for k in ['elastic','fast']]
 old=np.load('spatial.npz')['main00_101_'+w][0]
 np.testing.assert_allclose(fast[...,3:5],old,atol=1e-5)
 for j,c in enumerate(['YY','ZZ']):
  x=fast[...,8+j];y=fast[...,10+j];s=fast[...,3+j];t=ctrl[...,3+j]
  cross=2*(x*y).mean();coef=(x*y).mean()/(rms(x)*rms(y))
  table.append([w,c,rms(t),rms(x),rms(y),rms(s),cross,coef])
  vals[w+c]=np.stack([x,y,s,t])
  left=.092+j*.493;bottom=.59-i*.435
  a=f.add_axes([left,bottom,.282,.32]);L=max(abs(x).max(),abs(y).max())*1.08
  a.fill_between([-L,0],0,L,color='#f5ead9');a.fill_between([0,L],-L,0,color='#f5ead9')
  a.axhline(0,c=gray,lw=.5);a.axvline(0,c=gray,lw=.5);a.plot([-L,L],[L,-L],ls='--',c=ink,lw=.8)
  a.scatter(x,y,c=np.repeat((np.arange(16)+.5)/16,16),s=9,lw=0,cmap='viridis',alpha=.8,vmin=0,vmax=1)
  a.set(xlim=(-L,L),ylim=(-L,L),aspect='equal',xlabel='Equilibrium gap (kPa)')
  if not j:a.set_ylabel('Relaxing gap (kPa)')
  a.locator_params(nbins=4);a.tick_params(pad=1)
  title(f,left-.04,bottom+.347,'abcd'[2*i+j],('Early' if not i else 'Late')+' exchange   /   '+c)
  for m,(name,num) in enumerate([('Eq.',rms(x)),('Relax.',rms(y)),('Total',rms(s)),('Elastic',rms(t))]):
   f.text(left+.286,bottom+.273-m*.074,name,size=7,color=gray)
   f.text(left+.286,bottom+.245-m*.074,f'{num:.2f}',size=8,weight='bold')
from matplotlib.cm import ScalarMappable
cb=f.colorbar(ScalarMappable(cmap='viridis'),cax=f.add_axes([.126,.039,.26,.014]),orientation='horizontal',ticks=[0,1])
cb.ax.set_xticklabels(['Base','Entry face']);cb.outline.set_visible(False)
f.text(.44,.036,'Dashed line: exact cancellation     Values: RMS in kPa',size=7)
t=pd.DataFrame(table,columns='window field elastic eq relaxing total cross_kPa2 cosine'.split());print(t.to_string(index=False));t.to_csv('branches101.csv',index=False)
np.savez('branches101.npz',**vals);save(f,'04_Branches')

