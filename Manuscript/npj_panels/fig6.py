from pathlib import Path
import numpy as np,pandas as pd,json,sys
import matplotlib.pyplot as p
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
base=Path('../../phase5/results/75748f503084')
blind=pd.read_csv('../../phase4/blind/fb6a6b48c1bc/paired_effects.csv')
data=[];fields={}
def read(l):
 path=base/f'{kind}_{family}_32_800_{w}{l}'
 s=json.loads((path/'summary.json').read_text())
 assert s['mass_error']<1e-8 and s['job']['g']==.25 and s['job']['de']==de
 with np.load(path/'fields.npz') as q:
  assert q['time'][-1]==1 or np.isclose(q['time'][-1],1)
  return q['fields'][-1].reshape(16,2,16,2,15).mean((1,3))
for kind,de in [('fast',.1),('base',1),('slow',3.16228)]:
 for family in range(101,109):
  for w in 'EL':
   v=(read('A')-read('B'))*1000
   for j,comp in enumerate(['YY','ZZ']):
    x,y,z=v[...,8+j],v[...,10+j],v[...,3+j]
    np.testing.assert_allclose(x+y,z,atol=1e-7)
    fields[f'{kind}_{family}_{w}_{comp}']=np.array([x,y,z])
    rms=lambda a: np.sqrt(np.mean(a*a))
    C=-2*np.mean(x*y)/np.mean(x*x+y*y)
    row=[family,de,w,comp,C,rms(x),rms(y),rms(z)]
    if de==.1:
     key=f'main00_{family}_{w}'
     b=blind[blind.pair==key].iloc[0];assert b.De==de and b.g==.25
     np.testing.assert_allclose(z,np.load('spatial.npz')[key][0,...,j],atol=1e-5)
     row+=[b[comp+'0'],b[comp+'1'],b[comp+'1']/b[comp+'0']]
    data.append(row)
d=pd.DataFrame(data,columns='family De window component C eq_kPa relax_kPa total_kPa pooled_RMSE decay_RMSE ratio'.split())
d.to_csv('Fig6_source.csv',index=False);np.savez_compressed('Fig6_fields.npz',**fields)
print(d.groupby(['De','component','window']).C.agg(['min','max','median']))
print(d[d.De==.1].groupby(['component','window']).ratio.agg(['min','max']))
if 'test' in sys.argv:quit()
p.rcParams.update({'font.family':'Arial','font.size':7.6,'pdf.fonttype':42,'text.color':'#132e45','axes.spines.top':False,'axes.spines.right':False})
ink='#132e45';mut='#4c6479';teal='#00837d';org='#c65024';blue='#305791'
cm=LinearSegmentedColormap.from_list('field',['#262c6e','#205995','#59aaca','#e6f1ef','#f7b481','#dc553c','#90153d'])
f=p.figure(figsize=(7.087,7.1))
def text(x,y,s,n=8,c=ink,b='normal',h='left'):f.text(x,y,s,fontsize=n,color=c,weight=b,ha=h)
def title(x,y,k,s):
 text(x,y,k,12,teal,'bold');text(x+.034,y,s,9,ink,'bold')
def line(x,y,X,Y,c='#c3d4dc',lw=.6):f.add_artist(Line2D([x,X],[y,Y],color=c,lw=lw,transform=f.transFigure))
def ax(x,y,w,h):
 a=f.add_axes([x,y,w,h]);a.tick_params(labelsize=7,colors=mut,length=2,pad=3);a.spines[:].set_color(mut);return a
title(.026,.958,'a','Opposing stress fields during late exchange')
text(.974,.958,'Family 101    /    De = 0.1    /    In-plane YY',7.5,mut,h='right')
F=fields['fast_101_L_YY'];L=np.ceil(abs(F).max()/5)*5
print('L',L)
for j,Z in enumerate(F):
 x=.161+.334*j
 text(x,.911,['Equilibrium','Relaxing','Total'][j],8.5,ink,'bold','center')
 a=ax(x-.144,.68,.288,.22);a.axis('off');a.set(xlim=(-.01,1.52),ylim=(-.55,.93))
 U,V=np.meshgrid(np.arange(16)/15,np.arange(16)/15)
 X=U+.48*V;Y=.415*V-.206*U
 def surface(H,flat=False):
  poly=[];cols=[]
  for r in reversed(range(15)):
   for l in reversed(range(15)):
    idx=[(r,l),(r,l+1),(r+1,l+1),(r+1,l)]
    poly.append([(X[k],Y[k]+H[k]) for k in idx])
    cols.append(cm(.5+.5*np.mean([Z[k] for k in idx])/L))
  a.add_collection(PolyCollection(poly,facecolors='#e8eff3' if flat else cols,edgecolors='#a5bac7' if flat else '#18375199',linewidths=.27 if flat else .34))
 surface(Y*0,True)
 for r,l in [(0,0),(15,0),(0,15),(15,15)]:a.plot([X[r,l]]*2,[Y[r,l],Y[r,l]+.48*Z[r,l]/L],color=mut,lw=.6,ls=':',zorder=0)
 surface(.48*Z/L)
 text(x,.658,f'{rms(Z):.2f} kPa RMS',8,ink,'bold','center')
for x,c in [(.327,'+'),(.664,'=')]:text(x,.766,c,17,mut,'bold','center')
a=ax(.306,.619,.39,.012);a.imshow(np.linspace(0,1,256)[None],aspect='auto',extent=(-L,L,0,1),cmap=cm);a.axis('off')
for x,l in zip([.306,.501,.696],[-L,0,L]):text(x,.599,f'{l:g}',7,mut,h='center')
text(.027,.617,'Signed gap, A − B (kPa)',7.5,mut);text(.975,.617,'Addition is pointwise.',7.5,mut,h='right')
line(.025,.579,.975,.579)
title(.025,.545,'b','Branch interaction across eight families')
text(.974,.546,'Reinforcement  ←  0  →  Cancellation',8,mut,h='right')
for j,k in enumerate(['YY','ZZ']):
 x=.13+.455*j
 a=ax(x,.34,.365,.151)
 a.axvspan(-.75,0,color='#eef1fa');a.axvspan(0,1,color='#fdf1e5');a.axvline(0,color=mut,lw=.7)
 a.set(xlim=(-.75,1),ylim=(-.56,2.6),xticks=[-.5,0,.5,1],yticks=[2,1,0],yticklabels=['0.1','1','3.16'])
 a.set_title(['In-plane YY','Out-of-plane ZZ'][j],color=ink,fontsize=8.3,weight='bold')
 a.set_ylabel('De',rotation=0,labelpad=10,color=ink)
 for i,de in enumerate([.1,1,3.16228]):
  for m,w in enumerate('EL'):
   q=d[(d.De==de)&(d.component==k)&(d.window==w)].C.to_numpy()
   yy=2-i+.205-.41*m
   a.plot([min(q),max(q)],[yy]*2,lw=1.1,color=[teal,org][m])
   a.scatter(q,yy+np.linspace(-.135,.135,8),s=14,marker=['o','D'][m],c=[teal,org][m],ec='white',lw=.4,zorder=3)
text(.5,.287,r'Normalized interaction   $C=-2\langle\Delta\sigma_{\mathrm{eq}}\Delta\sigma_{\mathrm{rel}}\rangle/(\langle\Delta\sigma_{\mathrm{eq}}^2\rangle+\langle\Delta\sigma_{\mathrm{rel}}^2\rangle)$',8,ink,h='center')
line(.025,.27,.975,.27)
title(.025,.235,'c','Prediction error at De = 0.1')
for j,l in enumerate(['Early exchange','Late exchange']):
 x=.622+.186*j
 f.add_artist(Line2D([x],[.24],marker=['o','D'][j],ms=5,color=[teal,org][j],transform=f.transFigure));text(x+.016,.235,l,7.6)
for j,k in enumerate(['YY','ZZ']):
 a=ax(.13+.455*j,.064,.365,.122);a.set(xscale='log',xlim=(.08,8),ylim=(-.55,1.55),yticks=[1,0],yticklabels=['Early','Late'])
 a.set_xticks([.1,.25,.5,1,2,4,8],['0.1','0.25','0.5','1','2','4','8']);a.minorticks_off()
 a.axvspan(.08,1,color='#e7f3f1');a.axvline(1,color=ink,lw=.8,ls='--')
 a.set_title(['In-plane YY','Out-of-plane ZZ'][j],fontsize=8.3,weight='bold')
 for m,w in enumerate('EL'):
  q=d[(d.De==.1)&(d.component==k)&(d.window==w)].ratio.to_numpy()
  a.scatter(q,1-m+np.linspace(-.31,.31,8),marker=['o','D'][m],s=18,c=[teal,org][m],ec='white',lw=.45)
text(.53,.011,'RMSE ratio  /  relaxation features relative to pooled model     •     Shading indicates lower error',7.6,ink,h='center')
for ext in (['jpg','pdf','tif'] if 'full' in sys.argv else ['jpg']):
 f.savefig('Fig6_preview.'+ext,dpi=154 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))


