from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
import numpy as np,pandas as pd,matplotlib.pyplot as plt,matplotlib as m,sys
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
root=Path('../phase4/blind/fb6a6b48c1bc')
d=pd.read_csv(root/'paired_effects.csv');s=pd.read_csv(root/'scores.csv')
assert len(d)==160 and d.pair.is_unique
d['window']=d.pair.str[-1]
for k in ['YY','ZZ']:
 for j,l in enumerate(['two_pooled','two_decay']):
  v=s[(s.model==l)&(s.param_noise==0)].set_index('pair').loc[d.pair]
  np.testing.assert_allclose(v[k+'_kPa'],d[k+str(j)],atol=1e-10)
 d[k+'ratio']=d[k+'1']/d[k+'0']
 np.testing.assert_allclose(d[k+'diff'],d[k+'1']-d[k+'0'],atol=1e-10)
d=d.sort_values(['De','g','window','family'])
assert d.groupby(['De','g','window']).family.apply(list).apply(lambda x:x==list(range(101,109))).all()
d['outcome']=np.select([(d.YYratio<1)&(d.ZZratio<1),(d.YYratio<1)&(d.ZZratio>1),(d.YYratio>1)&(d.ZZratio>1)],['Both lower','YY lower','Both higher'],default='Other')
assert d.outcome.value_counts().tolist()==[144,9,7] and ((d.De==.1)==(d.ZZratio>1)).all()
d.to_csv('Fig5_source.csv',index=False)
m.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
ink='#122f48';mut='#456176';teal='#007d79';orange='#ce5120';pur='#7952a2'
f=plt.figure(figsize=(7.10,7.15))
def txt(x,y,s,n=8,c=ink,b='normal',h='left'):f.text(x,y,s,size=n,color=c,weight=b,ha=h)
def mid(x,y,s,n=8,c=ink,b='normal'):txt(x,y,s,n,c,b,'center')
def head(x,y,k,s):
 txt(x,y,k,12,teal,'bold');txt(x+.033,y,s,9,ink,'bold')
def line(x,y,X,Y,c='#bdcfd9',w=.6):f.add_artist(Line2D([x,X],[y,Y],color=c,lw=w,transform=f.transFigure))
def ax(*v):
 a=f.add_axes(v);a.tick_params(colors=mut,length=2,pad=3,labelsize=7);a.spines[:].set_color(mut);return a
head(.021,.963,'a','Transfer to 160 held-out pairs')
txt(.975,.963,'RMSE ratio   /   conditioned ÷ pooled',7.4,mut,h='right')
cm=LinearSegmentedColormap.from_list('r',[(0,'#122e60'),(.28,'#126492'),(.49,'#19a398'),(.65,'#9ed9c6'),(.70,'#e2f0e6'),(5/7,'#f9f6ee'),(.735,'#ffd898'),(.85,'#e9622d'),(1,'#8a1947')])
def coord(r):return (np.log10(r)+2.2)/3.08
centers=[.158+j*.396+np.arange(8)*.046 for j in range(2)]
for j,cx in enumerate(centers):
 mid(cx.mean(),.92,['Early exchange','Late exchange'][j],8.6,ink,'bold')
 for i,x in enumerate(cx):mid(x,.895,str(i+101),7,mut)
for x,l in zip([.044,.101,.949],['De','g','Both ↓']):mid(x,.895,l,7.4,ink,'bold')
for i,((de,g),e) in enumerate(d.groupby(['De','g'])):
 y=.862-i*.0367
 for x,l in zip([.044,.101,.949],[f'{de:g}',f'{g:g}',f'{sum(e.outcome=="Both lower")}/16']):mid(x,y-.0045,l,7.3,orange if i==0 else ink,'bold' if i==0 else 'normal')
 for r in e.itertuples():
  x=centers[int(r.window=='L')][r.family-101]
  for j,k in enumerate([r.YYratio,r.ZZratio]):
   assert 0<=coord(k)<=1
   f.add_artist(m.patches.Rectangle((x-.021,y+.00065-j*.0164),.042,.0151,transform=f.transFigure,fc=cm(coord(k)),lw=0))
 if i in [0,1,4,6]:line(.022,y-.0183,.978,y-.0183,'#becdd6',.45)
mid(.067,.491,'Upper  YY',7.3,ink,'bold');mid(.067,.471,'Lower  ZZ',7.3,ink,'bold')
a=ax(.18,.487,.628,.015);a.imshow(np.linspace(0,1,512)[None],aspect='auto',extent=(0,1,0,1),cmap=cm)
tick=[.01,.03,.1,.3,1,2,6];a.set_xticks(coord(tick),[str(t) for t in tick]);a.set_yticks([]);a.spines[:].set_visible(False);a.axvline(coord(1),color=ink,lw=.75)
mid(.902,.49,'< 1   lower',7.4,teal,'bold');mid(.902,.47,'> 1   higher',7.4,orange,'bold')
line(.023,.447,.977,.447)
head(.021,.41,'b','Which stress errors fall?')
head(.526,.41,'c','Fast relaxation   /   De = 0.1')
a=ax(.087,.1,.378,.254);a.set(xscale='log',yscale='log',xlim=(.005,4),ylim=(.005,11))
a.axvspan(.005,1,ymax=np.log(1/.005)/np.log(11/.005),color='#e8f5f1')
a.axhspan(1,11,color='#f2eef8')
a.axvspan(1,4,ymin=np.log(1/.005)/np.log(11/.005),color='#fff0e6')
for fn in [a.axvline,a.axhline]:fn(1,color=mut,ls='--',lw=.7)
for name,c,mark in [('Both lower',teal,'o'),('YY lower',pur,'D'),('Both higher',orange,'^')]:
 r=d[d.outcome==name];a.scatter(r.YYratio,r.ZZratio,s=15 if len(r)>10 else 24,marker=mark,c=c,ec='white',lw=.4,alpha=.78 if len(r)>10 else 1)
for fn in [a.set_xticks,a.set_yticks]:fn([.01,.1,1],['0.01','0.1','1'])
a.minorticks_off();a.set_xlabel('In-plane YY error ratio',color=ink);a.set_ylabel('Out-of-plane ZZ error ratio',color=ink)
a.text(.007,4.5,'9   YY lower only',color=pur,size=7.1,weight='bold')
a.text(.007,.0063,'144   Both lower',color=teal,size=7.1,weight='bold')
a.text(2,.32,'7',color=orange,weight='bold',ha='center')
a.annotate('',xy=(2,1.48),xytext=(2,.58),arrowprops=dict(arrowstyle='->',color=orange,lw=.8))
for x,l,c,sym in [(.1,'Both lower',teal,'o'),(.224,'YY lower only',pur,'D'),(.37,'Both higher',orange,'^')]:
 f.add_artist(Line2D([x],[.378],marker=sym,color=c,ms=4,transform=f.transFigure));txt(x+.011,.373,l,6.8,mut)
for x,l,fc in [(.622,'Pooled','white'),(.785,'Relaxation features',ink)]:
 f.add_artist(Line2D([x],[.38],marker='o',mfc=fc,mec=ink,ms=4,transform=f.transFigure));txt(x+.012,.375,l,7.1,mut)
v=d[d.De==.1]
for i,k in enumerate(['YY','ZZ']):
 for j,w in enumerate('EL'):
  b=ax(.582+.222*j,.227-.157*i,.174,.104)
  r=v[v.window==w];mx=[28,92][i]
  b.set(ylim=(108.6,100.4),xlim=(-.045*mx,mx))
  b.set_yticks(range(101,109),[str(x) if not j else '' for x in range(101,109)])
  b.tick_params(axis='y',labelsize=6.8,length=0)
  if i==0:b.set_title(['Early exchange','Late exchange'][j],size=7.5,color=ink,weight='bold')
  if j==0:b.set_ylabel(k,rotation=0,labelpad=10,weight='bold',color=ink)
  b.spines['left'].set_visible(False)
  b.set_xticks([0,10,20] if not i else [0,30,60,90])
  for _,row in r.iterrows():
   x0,x1=row[k+'0'],row[k+'1'];color=teal if x1<x0 else orange
   b.plot([x0,x1],[row.family]*2,lw=1.25,color=color)
   b.scatter([x0,x1],[row.family]*2,c=['white',color],s=12,ec=color,lw=.7,zorder=3)
mid(.776,.02,'Open = pooled    /    solid = conditioned    (kPa)',7.3,mut)
for ext in (['jpg','pdf','tif'] if True else ['jpg']):f.savefig('Fig5_transfer.'+ext,dpi=126 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))

