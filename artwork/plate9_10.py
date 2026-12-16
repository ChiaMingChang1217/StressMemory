from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as p,os
from matplotlib.lines import Line2D
os.chdir(Path(__file__).resolve().parent)
d=pd.read_csv('../phase6B/results/ZZ_scores.csv')
assert len(d)==256 and d.family.nunique()==16 and (d.change_kPa>0).sum()==2
ink='#122f48';mut='#506779';teal='#008477';org='#ca521c';pur='#7255a0'
p.rcParams.update({'font.family':'DejaVu Sans','font.size':7.6,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'text.color':ink,'axes.labelcolor':ink})
f=p.figure(figsize=(7.10,6.85))
def label(x,y,j,s):
 f.text(x,y,j,color=teal,size=12,weight='bold');f.text(x+.034,y,s,size=8.8,weight='bold')
def ax(x,y,w,h):
 a=f.add_axes([x,y,w,h]);a.tick_params(colors=mut,length=2,labelsize=7);a.spines[:].set_color(mut);return a
f.text(.025,.955,'Out-of-plane stress   /   16 held-out families',weight='bold',color=ink,size=9)
f.text(.976,.955,'256 pairs    •    500 noise draws per pair',ha='right',color=mut)
for i,(k,l,c,m) in enumerate([('original','Original',ink,'o'),('pulse','Pulse',pur,'s'),('envelope','Envelope',org,'^'),('hybrid','Hybrid',teal,'D')]):
 x=.167+.18*i
 f.add_artist(Line2D([x,x+.038],[.907,.907],color=c,marker=m,markersize=3,transform=f.transFigure))
 f.text(x+.048,.901,l)
 for j,w in enumerate('EL'):
  if i==0:
   label(.025+.5*j,.846,'ab'[j],['Early exchange','Late exchange'][j])
   a=ax(.092+.495*j,.538,.38,.267)
   a.set(xlim=(.094,.206),ylim=(0,34),xlabel='De',xticks=[.1,.125,.15,.175,.2],xticklabels=['0.1','0.125','0.15','0.175','0.2'])
   if j==0:a.set_ylabel('Mean ZZ RMSE (kPa)')
   a.grid(axis='y',lw=.45,color='#deeaee')
  else:a=f.axes[j]
  v=d[d.window==w].groupby('De')[k].mean()
  a.plot(v.index,v,color=c,lw=1.4,marker=m,ms=4,mec='white',mew=.4)
f.add_artist(Line2D([.025,.975],[.445,.445],color='#c5d6df',lw=.6,transform=f.transFigure))
label(.025,.394,'c','Hybrid minus original')
label(.522,.394,'d','Hybrid minus Envelope')
a=ax(.091,.085,.376,.278)
for i,(fam,z) in enumerate(d.groupby('family')):
 a.hlines(i,z.change_kPa.min(),z.change_kPa.max(),color='#c6dae0',lw=.8)
 for w,c,m in [('E',teal,'o'),('L',org,'D')]:
  v=z[z.window==w].change_kPa
  a.scatter(v,np.full(len(v),i+(.135 if w=='E' else -.135)),s=7,c=c,marker=m,ec='white',lw=.3)
 a.scatter(z.change_kPa.mean(),i,marker='|',s=28,c=ink,lw=1.4)
a.tick_params(axis='y',labelsize=6.8);a.set_yticks(range(16),range(301,317));a.invert_yaxis();a.axvline(0,color=mut,ls='--',lw=.7)
a.set_xlabel('Change in RMSE (kPa)')
a.set_xlim(-54,3)
for j,(fam,rec) in enumerate(d[d.change_kPa>0].groupby('family')):
 y=fam-301-.135
 a.annotate(f'+{rec.change_kPa.iloc[0]:.2f}',xy=(rec.change_kPa.iloc[0],y),xytext=(-38,y-.26),size=6.7,color=org,weight='bold',va='center',arrowprops=dict(arrowstyle='->',color=org,lw=.7,connectionstyle='arc3,rad=-.13'))
a=ax(.599,.085,.37,.278)
for j,w in enumerate('EL'):
 z=d[d.window==w].copy();z['diff']=z.hybrid-z.envelope
 for _,v in z.groupby('family'):a.plot(v.De,v['diff'],lw=.65,color=[teal,org][j],alpha=.32)
 u=z.groupby('De')['diff'].mean();a.plot(u.index,u,color=[teal,org][j],lw=1.7,marker=['o','D'][j],ms=3.6)
a.axhline(0,ls='--',color=ink,lw=.75);a.set(xlabel='De',ylabel='Change in RMSE (kPa)',xticks=[.1,.125,.15,.175,.2],xticklabels=['0.1','0.125','0.15','0.175','0.2'])
for j,w in enumerate(['Early','Late']):
 x=.06+.113*j;f.add_artist(Line2D([x],[.02],marker=['o','D'][j],color=[teal,org][j],ms=4,transform=f.transFigure));f.text(x+.012,.014,w)
f.text(.31,.014,'Negative favours Hybrid. Labels flag both increases (kPa).',size=7.4,color=mut)
for ext in ['jpg','pdf','tif']:f.savefig('Fig9.'+ext,dpi=135 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))


p.close(f)
f=p.figure(figsize=(7.10,6.12))
z=pd.read_csv('../phase6B/projection.csv')
r=pd.read_csv('../phase6D/results/refinement.csv')
bad=z[z.change>0]
assert list(bad.family)==[106,204,311,315] and not r.change_flip.any() and not r.vs_envelope_flip.any()
label(.022,.952,'a','Late exchange   /   De = 0.2')
label(.545,.952,'b','Four amplitude overshoots')
a=ax(.105,.594,.357,.286)
a.fill_between([0,16],[0,16],16,color='#fbefe7')
a.plot([0,16],[0,16],lw=.9,color=mut,ls='--')
for mask,c,m in [(z.family<300,pur,'o'),(z.family>300,teal,'D')]:
 a.scatter(z.before[mask],-z.after[mask],s=19,c=c,marker=m,edgecolors='white',lw=.45)
a.scatter(bad.before,-bad.after,s=47,facecolors='none',edgecolors=org,lw=.9)
a.set(xlim=(-.4,16),ylim=(-.4,16),xticks=[0,4,8,12,16],yticks=[0,4,8,12,16],xlabel='Original excess (kPa)',ylabel='Hybrid shortfall (kPa)')
a.text(.6,14,'Overcorrection',color=org,size=7)
a.text(9,1,'Smaller shortfall',color=teal,size=7)
a=ax(.616,.594,.335,.286)
a.axvline(0,c=mut,lw=.9,ls=':')
for j,(_,v) in enumerate(bad.iterrows()):
 a.plot([v.after,v.before],[j,j],color='#bed0d9',lw=3,zorder=0)
 for val,col,mark in [(v.after,teal,'D'),(v.before,ink,'o')]:
  a.scatter(val,j,s=23,color=col,marker=mark)
  a.text(val,j-.20,('%+.2f'%val).replace('-','−'),ha='center',size=6.8,color=col)
a.axvspan(-3,0,color='#eaf6f3',zorder=-2);a.axvspan(0,3,color='#edf1fa',zorder=-2)
a.set(yticks=range(4),yticklabels=bad.family,ylim=(3.5,-.72),xlim=(-3,3),xlabel='Signed amplitude error (kPa)',ylabel='Family')
for x,c,m,t in [(.075,pur,'o','Development (24)'),(.265,teal,'D','Held out (16)'),(.59,ink,'o','Original'),(.74,teal,'D','Hybrid')]:
 f.add_artist(Line2D([x],[.49],marker=m,color=c,ms=4,transform=f.transFigure));f.text(x+.015,.484,t)
f.add_artist(Line2D([.025,.97],[.455,.455],color='#c5d6df',lw=.65,transform=f.transFigure))
for i,sets in enumerate([[(48,800),(64,800)],[(32,1600),(32,3200)]]):
 label(.022+i*.505,.401,'cd'[i],['Mesh refinement','Time-step refinement'][i])
 a=ax(.125+i*.49,.121,.345,.224)
 a.axvline(0,color=mut,ls=':',lw=.8)
 for k,(n,t) in enumerate(sets):
  h=r[(r.mesh==n)&(r.cap==t)]
  if k==0:
   y=np.arange(8)
   for j in range(0,8,4):a.axhspan(j-.5,j+1.5,color='#edf4f6',zorder=-2)
   a.set_yticks(y,[str(int(v.family))+'  '+v.window for _,v in h.iterrows()])
   a.set_ylim(7.5,-.5)
  a.scatter(h.hybrid_drift,y+(-.13 if k==0 else .13),marker=['o','D'][k],color=[pur,teal][k],edgecolors='white',lw=.45,s=18)
  x=.178+i*.49+k*.138
  f.add_artist(Line2D([x],[.027],marker=['o','D'][k],color=[pur,teal][k],ms=4,transform=f.transFigure));f.text(x+.015,.021,str(n)+' × '+str(n) if not i else '1/'+str(t))
 a.set_xlabel('Change in Hybrid RMSE (Pa)');a.text(.99,1.035,('max |change| = %.1f Pa'%(1000*r[r.mesh>32 if not i else r.cap>800].hybrid_drift.abs().max())),ha='right',transform=a.transAxes,size=6.8,color=mut)
 a.set_xlim((-12,12) if not i else (-175,175))
 from matplotlib.ticker import FuncFormatter
 a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:'%g'%(1000*x)))
 a.set_xlim((-.012,.012) if not i else (-.175,.175))
 a.set_xticks(np.arange(-2,3)*(.005 if not i else .075))
for ext in ['jpg','pdf','tif']:f.savefig('Fig10.'+ext,dpi=135 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))


