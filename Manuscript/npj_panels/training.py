exec(open('fields.py',encoding='utf-8-sig').read().split('res=[]')[0])
import json
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
base=Path('../../phase4/results/33839ac9767f')
ids=lock['ids'];assert len(set(ids))==80
z=np.load('../../phase4/analysis/pairs.npz')
def extract(key):
 with np.load(base/key/'fields.npz') as u:
  assert np.allclose(u['time'],[.25,.5,.75,1])
  m=u['fields'][...,2:5].reshape(4,16,2,16,2,3).mean((2,4))
 return m
X=[];Y=[];H=[];A=[];B=[];info=[]
for key in ids:
 a,b=[extract(key+k) for k in 'AB']
 u=json.loads((base/(key+'A')/'summary.json').read_text())['job']
 de,g=u['de'],u['g'];rho=(1/g-1)/3
 h=[1,rho,rho*np.exp(-.25/de),rho*np.exp(-.75/de)]
 idx=np.flatnonzero(z['ids']==key).item()
 np.testing.assert_allclose((a-b)[...,0],z['delta_c'][idx],atol=1e-12)
 target=(a-b)[-1,:,:,1:]*1000
 np.testing.assert_allclose(target,z['delta_stress_kPa'][idx],atol=1e-8)
 def sample(t):return t[[0,2],:,:,0].reshape(2,8,2,16).mean(2)
 x=sample(a-b);np.testing.assert_allclose(x,sample(a)-sample(b),atol=1e-12)
 X.append(x);Y.append(target);A.append(sample(a));B.append(sample(b));H.append(h)
 info.append([key,u['family'],key[-1],de,g,*abs(x).max((1,2)),*np.sqrt((target**2).mean((0,1)))])
X,Y,H,A,B=map(np.array,(X,Y,H,A,B))
for tag,mat in [('pooled',np.ones((80,1))),('decay',H)]:
 Z=(X.reshape(80,256,1)*mat[:,None,:]).reshape(80,-1)
 K=Z@Z.T
 coef=Z.T@np.linalg.solve(K+.001*np.trace(K)/80*np.eye(80),Y.reshape(80,512))
 print(tag,np.max(abs(coef-lock['two_'+tag])))
 np.testing.assert_allclose(coef,lock['two_'+tag],rtol=1e-8,atol=1e-8)
np.savez_compressed('training.npz',ids=ids,A=A,B=B,X=X,Y_kPa=Y,features=H)
pd.DataFrame(info,columns='id family window De g d25 d75 YY_kPa ZZ_kPa'.split()).to_csv('training.csv',index=False)
cm=LinearSegmentedColormap.from_list('diff',['#25367c','#609fcb','#fbfaf6','#e7905c','#9b2815'])
sc=LinearSegmentedColormap.from_list('stress',['#532877','#a389c9','#fbfaf6','#48b6a8','#00564b'])
f=plt.figure(figsize=(180/25.4,6.65))
title(f,.017,.962,'a','Simulated concentrations')
title(f,.521,.962,'b','Two-frame input')
title(f,.766,.962,'c','FEM targets')
def tile(x,y,w,v,m,r):
 ax=f.add_axes([x,y,w,w*180/25.4/6.65])
 ax.imshow(v,interpolation='nearest',origin='lower',cmap=m,vmin=r[0],vmax=r[1],aspect='auto')
 ax.set(xticks=[],yticks=[])
 for s in ax.spines.values():s.set(visible=True,color='#99acb4',linewidth=.42)
def bar(x,y,w,m,v,t):
 c=f.colorbar(ScalarMappable(norm=Normalize(*v),cmap=m),cax=f.add_axes([x,y,w,.011]),orientation='horizontal',ticks=t)
 c.ax.tick_params(length=1.5,labelsize=6.5,pad=2);c.outline.set_visible(False)
for x,s in zip([.105,.218,.351,.464,.594,.707,.833,.946],['A','B','A','B','25%','75%','YY','ZZ']):f.text(x,.903,s,ha='center',size=7.5)
for x,s in zip([.161,.407,.65,.89],['25%','75%','A − B','100%']):f.text(x,.929,s,weight='bold',ha='center',size=8)
for i,y in enumerate([.779,.659]):
 f.text(.023,y+.055,['Early','Late'][i],rotation=90,ha='center',va='center',weight='bold',color=[teal,orange][i])
 for k,x in enumerate([.105,.218,.351,.464]):tile(x-.05,y,.10,[A,B][k%2][i,k//2],'viridis',(0,1.2))
 for k,x in enumerate([.594,.707]):tile(x-.05,y,.1,X[i,k],cm,(-.18,.18))
 for k,x in enumerate([.833,.946]):tile(x-.05,y,.10,Y[i,:,:,k],sc,(-70,70))
for x,w,m,v,t,s in [(.085,.39,'viridis',(0,1.2),[0,.6,1.2],'Concentration / C*'),(.556,.19,cm,(-.18,.18),[-.18,0,.18],'Δc'),(.80,.18,sc,(-70,70),[-70,0,70],'Δstress (kPa)')]:
 bar(x,.621,w,m,v,t);f.text(x+w/2,.58,s,ha='center',size=7)
title(f,.017,.527,'d','All 80 training pairs')
f.text(.989,.527,'Each tile: 25% above 75%',ha='right',size=7)
fam=list(dict.fromkeys(v[1] for v in info));mx=np.ceil(abs(X).max()*100)/100
print('max',mx)
for j,(name,_) in enumerate(zip(['base','fast','slow','soft','stiff'],range(5))):
 xx=.124+j*.174
 ix=list(ids).index(name+'_01_E');de,g=info[ix][3:5]
 f.text(xx+.075,.49,f'{de:.3g} / {g:g}',ha='center',weight='bold',size=7.5)
 for k,w in enumerate('EL'):
  x=xx+.08*k
  f.text(x+.034,.465,['Early','Late'][k],ha='center',size=6.6,color=[teal,orange][k])
  for i,family in enumerate(fam):
   h=list(ids).index(f'{name}_{family:02}_{w}')
   y=.414-i*.046
   if j==k==0:f.text(.077,y+.015,str(family),ha='center',size=7)
   a=f.add_axes([x,y,.068,.041])
   a.imshow(X[h].reshape(16,16)[np.r_[7:-1:-1,15:7:-1]],cmap=cm,vmin=-mx,vmax=mx,interpolation='nearest',aspect='auto')
   a.axhline(7.5,color='#647d88',lw=.27);a.set(xticks=[],yticks=[])
   for s in a.spines.values():s.set(visible=True,lw=.35,color='#b5c1c7')
f.text(.077,.49,'De / g',ha='center',size=7);f.text(.077,.465,'Family',ha='center',size=7)
bar(.38,.054,.31,cm,(-mx,mx),[-mx,0,mx]);f.text(.354,.052,'Δc',ha='right',size=7)
save(f,'03_Training')

