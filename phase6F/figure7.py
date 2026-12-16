import numpy as np,pandas as pd, matplotlib.pyplot as p
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from pathlib import Path
from scipy.stats import gaussian_kde
import sys
root=Path(__file__).resolve().parents[1]/'phase4/schedule_swap'
d=pd.read_csv(root/'pairs.csv');s=pd.read_csv(root/'summary.csv')
q=np.load(root.parent/'analysis/pairs.npz')
X=np.array([q['delta_c'][list(q['ids']).index(i)] for i in d.id]).reshape(80,4,8,2,16).mean(3)*100
G=abs(X).max((2,3)); assert (G[:,[0,2]].max(1)>.2).all() and (G[:,[1,2]].max(1)>.2).all()
for k in ['YY','ZZ']:
 np.testing.assert_allclose(d['delta'+k],d[k+'50']-d[k+'25'],atol=1e-12)
 d[k]=d['delta'+k]*1000
assert d.id.nunique()==80 and sum(d.YY<0)==74 and min(d.ZZ)>0

ink='#132e45';mut='#476479';teal='#00837b';org='#cc501f';cols=[teal,org]
cm=LinearSegmentedColormap.from_list('field',['#263977','#327cb7','#96cfdb','#f6f6f1','#ffbb88','#d85542','#90153d'])
p.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42,'text.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':ink})
f=p.figure(figsize=(7.087,7.35))
def t(x,y,l,n=8,c=ink,b='normal',h='left'):f.text(x,y,l,size=n,color=c,weight=b,ha=h)
def head(x,y,k,l):
 t(x,y,k,12,teal,'bold');t(x+.034,y,l,9,ink,'bold')
def line(x,y,X,Y,c='#bdcfd9',lw=.6):f.add_artist(Line2D([x,X],[y,Y],color=c,lw=lw,transform=f.transFigure))
def ax(x,y,w,h):
 a=f.add_axes([x,y,w,h]);a.tick_params(labelsize=7,colors=mut,length=2,pad=3);a.spines[:].set_color(mut);return a
head(.023,.954,'a','Same image budget, different first sampling time')
t(.974,.954,'256 readings per history',7.5,mut,h='right')
for j,(y,l) in enumerate([(.814,'25% + 75%'),(.706,'50% + 75%')]):
 t(.029,y+.054,l,8.2,ink,'bold')
 a=ax(.164,y+.012,.265,.09);a.axis('off');a.set(xlim=(-.08,1.08),ylim=(-1,1))
 a.plot([0,1],[0,0],lw=1,color='#97b1bf')
 for time in [0,.25,.5,.75,1]:
  active=time in ([.25,.75] if not j else [.5,.75])
  a.scatter(time,0,s=70 if active else 16,color=('#285d94' if time!=.75 else '#704f96') if active else '#c3d1db',ec='white',zorder=3)
  a.text(time,-.62,f'{time:.0%}',color=ink if active else mut,ha='center',size=7)
 for i,w in enumerate('EL'):
  ii=d.index[d.id==f'base_24_{w}'][0]
  for k,fr in enumerate([j,2]):
   x=.477+i*.257+k*.121
   r=ax(x,y+.02,.111,.074);r.imshow(X[ii,fr],origin='lower',cmap=cm,vmin=-8,vmax=8,interpolation='nearest');r.set(xticks=[],yticks=[])
   for sp in r.spines.values():sp.set(visible=True,color='#acbcc8',linewidth=.4)
   if j==0:r.set_title(['First','Fixed'][k],size=7,color=mut,pad=2)
for j,l in enumerate(['Early exchange','Late exchange']):t(.593+.257*j,.917,l,8,cols[j],'bold','center')
t(.029,.679,'Family 24   /   signed concentration gap, A − B (% of C*)',7.3,mut)
a=ax(.502,.681,.425,.012);a.imshow(np.linspace(0,1,256)[None],cmap=cm,aspect='auto',extent=(-8,8,0,1));a.set_yticks([]);a.spines[:].set_visible(False);a.set_xticks([-8,-4,0,4,8])
line(.022,.642,.978,.642)

head(.023,.602,'b','Both frames resolve the pair independently')
t(.195,.575,'Early exchange',7,teal,'bold');t(.60,.575,'Late exchange',7,org,'bold');t(.974,.602,'One square per family',7.1,mut,h='right')
ix=np.lexsort((d.family,d.window))
for j in [0,1]:
 valid=(G[:,j]>.2)&(G[:,2]>.2)
 assert valid.sum()==[17,57][j]
 y=.541-.043*j
 t(.03,y,['25% + 75%','50% + 75%'][j],7.4,ink,'bold')
 for l in [0,1]:
  v=valid[ix[40*l:40*(l+1)]]
  x=.18+.409*l
  z=ax(x,y-.005,.305,.026);z.axis('off')
  z.scatter(np.arange(40),np.zeros(40),marker='s',s=12,c=np.where(v,cols[l],'#d9e3e7'),lw=0)
  z.set_xlim(-.7,39.7)
  t(x+.312,y,str(v.sum())+'/40',7.1,cols[l],'bold')
line(.022,.48,.978,.48)
head(.023,.443,'c','ZZ error rises in all 80 pairs')
head(.54,.443,'d','Changes by exchange window')
a=ax(.093,.109,.397,.276);a.axvspan(-.7,0,color='#eaf5f2');a.axvspan(0,.83,color='#fcf2e8');a.axvline(0,color=mut,ls='--',lw=.75)
a.set(xlim=(-.7,.83),ylim=(.25,95),yscale='log',xlabel='Change in YY RMSE (Pa)',ylabel='Change in ZZ RMSE (Pa)')
a.set_yticks([.5,1,2,5,10,20,50],['0.5','1','2','5','10','20','50']);a.minorticks_off()
for j,w in enumerate('EL'):
 e=d[d.window==w]
 a.scatter(e.YY,e.ZZ,s=20,c=cols[j],marker=['o','D'][j],edgecolors='white',linewidths=.45)
 f.add_artist(Line2D([.12+j*.18],[.411],marker=['o','D'][j],ms=5,color=cols[j],transform=f.transFigure));t(.135+j*.18,.406,['Early','Late'][j],7.4)
for x,l in [(-.35,'74 / 80'),(.415,'6 / 80')]:a.text(x,.303,l,ha='center',weight='bold',color=ink,size=8)
for j,k in enumerate(['YY','ZZ']):
 r=ax(.622,.275-.19*j,.34,.112);r.set(xlim=[(-.75,.85),(-4,67)][j],ylim=(-.56,1.83),yticks=[1,0],yticklabels=['Early','Late'])
 r.set_xticks([[-.5,0,.5],[0,20,40,60]][j]);r.axvline(0,ls='--',color=mut,lw=.75)
 r.set_title(['In-plane YY','Out-of-plane ZZ'][j]+'   /   change in RMSE (Pa)',size=7.8,weight='bold')
 for i,w in enumerate('EL'):
  e=d[d.window==w];v=e[k].values;h=1-i
  grid=np.linspace(v.min(),v.max(),201);den=gaussian_kde(v)(grid)
  r.fill_between(grid,h,h+.49*den/den.max(),color=cols[i],alpha=.26)
  r.scatter(v,h-.17-np.linspace(0,.24,40),s=6,c=cols[i],lw=.2,ec='white')
  m=s[(s.component==k)&(s.window==w)].iloc[0]
  r.plot([m.boot_low*1000,m.boot_high*1000],[h,h],lw=1.8,color=ink)
  r.scatter(m.change_kPa*1000,h,marker='|',c=ink,s=45,zorder=4)
t(.027,.026,'Change = (50% + 75%) − (25% + 75%). Negative values indicate lower error. Black bars show 95% bootstrap intervals for means.',6.55,mut)
for ext in (['jpg','pdf','tif'] if True else ['jpg']):f.savefig('Fig7.'+ext,dpi=155 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))



