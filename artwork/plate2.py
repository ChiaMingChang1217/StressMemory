from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
import numpy as np, matplotlib.pyplot as plt, matplotlib as m, pandas as pd
from matplotlib.lines import Line2D
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
import sys
m.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
ink='#112e47';mut='#476279';teal='#007d79';orange='#c65126';blue='#265297';red='#b12c4c'
f=plt.figure(figsize=(7.10,7.22))
def txt(x,y,s,n=8,c=ink,b='normal',h='left'):f.text(x,y,s,size=n,color=c,weight=b,ha=h)
def title(x,y,k,s):
 txt(x,y,k,12,teal,'bold');txt(x+.033,y,s,9,ink,'bold')
def line(x,y,X,Y,c='#bdcfd9',w=.6):f.add_artist(Line2D([x,X],[y,Y],color=c,lw=w,transform=f.transFigure))
def ax(*v):
 a=f.add_axes(v);a.tick_params(colors=mut,length=2,pad=3,labelsize=7);a.spines[:].set_color(mut);return a
p=np.load('../Manuscript/npj_panels/Fig2_fields.npz')
C,S=p['delta_c_percent'],p['delta_stress_kPa']
G=np.max(abs(C),axis=(-2,-1));R=np.sqrt(np.mean(S*S,axis=(2,3)))
cm=LinearSegmentedColormap.from_list('field',['#173776','#3077ae','#83c6d7','#f3f5ee','#ffb482','#d85445','#8b1941'])
title(.024,.96,'a','Concentration contrast fades')
title(.68,.96,'b','Stress gaps persist')
txt(.026,.929,'Family 24    /    A − B    /    16 × 16 pixels',7.5,mut)
for i,l in enumerate(['25%','50%','75%','100%','In-plane YY','Out-of-plane ZZ']):
 x=[.134,.286,.438,.59,.757,.91][i]
 txt(x,.899,l,8,ink,'bold','center')
 for j in range(2):
  z=C[23,j,i] if i<4 else S[23,j,:,:,i-4]
  val=G[23,j,i] if i<4 else R[23,j,i-4]
  y=.741-.173*j
  a=ax(x-.073,y,.146,.15);a.axis('off');a.set(xlim=(-.04,1.28),ylim=(-.405,.95))
  u=np.arange(16)/15
  scale=lambda z:np.arcsinh(z/.15)/np.arcsinh(8/.15) if i<4 else z/24
  for k in range(15,-1,-1):
   X=u+.235*k/15;Y=.65*k/15;v=scale(z[k]);H=Y+.23*v
   a.plot(X,np.full(16,Y),lw=.38,color='#819bab',zorder=40-k*2)
   polys=[[(X[l],Y),(X[l],H[l]),(X[l+1],H[l+1]),(X[l+1],Y)] for l in range(15)]
   a.add_collection(PolyCollection(polys,facecolors=cm(.5+.25*(v[1:]+v[:-1])),edgecolors='face',linewidths=.25,zorder=41-2*k))
   a.plot(X,H,color=ink,alpha=.65,lw=.35,zorder=41.5-k*2)
  txt(x,y+.001,(f'{val:.3f}%' if i<4 else f'{val:.2f} kPa'),7.5,([teal,orange][j] if i>=3 else ink),'bold','center')
for j,l in enumerate(['Early','Late']):f.text(.026,.815-j*.173,l,rotation=90,ha='center',va='center',color=[teal,orange][j],weight='bold',size=9)
line(.672,.944,.672,.49)
for x,w,ticks,k in [(.087,.527,[-8,-1,-.15,0,.15,1,8],0),(.71,.242,[-24,-12,0,12,24],1)]:
 a=ax(x,.53,w,.012);a.imshow(np.linspace(0,1,512)[None],aspect='auto',extent=(-1,1,0,1),cmap=cm);a.set_yticks([]);a.spines[:].set_visible(False)
 a.set_xticks(np.arcsinh(np.array(ticks)/.15)/np.arcsinh(8/.15) if not k else np.array(ticks)/24,[str(t) for t in ticks])
 txt(x+w/2,.487,['Peak labels   /   signed gap (% of C*) on an asinh scale','Signed gap (kPa)   /   RMS labels'][k],7,mut,h='center')
txt(.027,.45,'Ridges span the width, ordered from base to entry.',7.2,mut)
txt(.975,.45,'63 of 80 pairs overlap at interruption    /    median ZZ gap 4.24 kPa',7.3,ink,'bold','right')
line(.024,.433,.976,.433)
title(.024,.397,'c','Final contrast and stress across 40 families')
title(.689,.397,'d','Resolvable pairs')
for i in range(2):
 a=ax(.083+.314*i,.128,.247,.209);a.set(xscale='log',yscale='log',xlim=(.001,.8),ylim=(.008,45) if not i else (.4,48))
 a.axvspan(.001,.2,color='#edf2f6');a.axvline(.2,ls='--',color=mut,lw=.8)
 for k in range(40):
  a.plot(G[k,:,-1],R[k,:,i],color='#adc3cd' if k!=23 else ink,lw=.5 if k!=23 else 1.4,zorder=1 if k!=23 else 2)
 for j in range(2):
  a.scatter(G[:,j,-1],R[:,j,i],s=14,marker=['o','D'][j],color=[teal,orange][j],edgecolors='white',linewidth=.35,zorder=3)
  a.scatter(G[23,j,-1],R[23,j,i],s=60,facecolors='none',edgecolors=ink,lw=.9,zorder=4)
 a.set_xticks([.001,.01,.1,.2],['.001','.01','.1','.2']);a.minorticks_off()
 ticks=[.01,.1,1,10] if not i else [.5,1,5,10,40];a.set_yticks(ticks,list(map(str,ticks)))
 a.set_title(['In-plane YY','Out-of-plane ZZ'][i],color=ink,size=8,weight='bold')
 if not i:a.set_ylabel('RMS gap (kPa)',color=ink)
txt(.36,.077,'Largest absolute pixel gap (% of C*)',7.5,ink,h='center')
a=ax(.747,.128,.217,.209);a.set(xscale='log',xlim=(.0005,.5),ylim=(-2,42))
a.axvline(.1,ls='--',color=mut,lw=.85)
for j in range(2):
 e=np.r_[.0005,np.sort(G[:,j,-1]/2),.5]
 a.step(e,np.r_[40,np.arange(39,-1,-1),0],where='post',color=[teal,orange][j],lw=1.5)
 n=int((G[:,j,-1]>.2).sum());a.scatter(.1,n,c=[teal,orange][j],s=17,zorder=4);a.text(.117,n+1,str(n),size=8,color=ink,weight='bold')
a.set_xticks([.001,.01,.1],['.001','.01','.1']);a.minorticks_off();a.set_ylabel('Separable pairs',color=ink)
a.set_title('At interruption',color=ink,size=8,weight='bold')
txt(.853,.077,'Pixel error bound (% of C*)',7.4,ink,h='center')
for i,(x,l) in enumerate([(.033,'Early'),(.143,'Late'),(.242,'Family 24')]):
 f.add_artist(Line2D([x],[.034],marker=['o','D','o'][i],markersize=5,color=[teal,orange,ink][i],markerfacecolor=[teal,orange,'white'][i],transform=f.transFigure))
 txt(x+.015,.029,l,7.5)
txt(.397,.029,'Shading marks overlapping observation sets at ±0.1% of C* per pixel.',7.5,mut)
print((G>.2).sum(0),G[23],R[23])
f.savefig('Fig2.jpg',dpi=126)
if True:
 f.savefig('Fig2.pdf',dpi=600);f.savefig('Fig2.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'})

