from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as p
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import PolyCollection
rms=lambda x:np.sqrt(np.mean(x*x))
d=pd.read_csv('../Manuscript/npj_panels/New16.csv')
fields=np.load('../Manuscript/npj_panels/Fig6_fields.npz')
p.rcParams.update({'font.family':'DejaVu Sans','font.size':7.6,'pdf.fonttype':42,'text.color':'#132e45','axes.spines.top':False,'axes.spines.right':False})
ink='#132e45';mut='#4c6479';teal='#00837d';org='#c65024';blue='#305791'
cm=LinearSegmentedColormap.from_list('field',['#262c6e','#205995','#59aaca','#e6f1ef','#f7b481','#dc553c','#90153d'])
f=p.figure(figsize=(7.10,7.1))
def text(x,y,s,n=8,c=ink,b='normal',h='left'):f.text(x,y,s,fontsize=n,color=c,weight=b,ha=h)
def title(x,y,k,s):
 text(x,y,k,12,teal,'bold');text(x+.034,y,s,9,ink,'bold')
def line(x,y,X,Y,c='#c3d4dc',lw=.6):f.add_artist(Line2D([x,X],[y,Y],color=c,lw=lw,transform=f.transFigure))
def ax(x,y,w,h):
 a=f.add_axes([x,y,w,h]);a.tick_params(labelsize=7,colors=mut,length=2,pad=3);a.spines[:].set_color(mut);return a
title(.026,.958,'a','Opposing branches at late exchange')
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
  a.add_collection(PolyCollection(poly,facecolors='#e8eff3' if flat else cols,edgecolors='#a5bac7' if flat else '#18375199',linewidths=.22 if flat else .43))
 surface(Y*0,True)
 for r,l in [(0,0),(15,0),(0,15),(15,15)]:a.plot([X[r,l]]*2,[Y[r,l],Y[r,l]+.48*Z[r,l]/L],color=mut,lw=.6,ls=':',zorder=0)
 surface(.48*Z/L)
 text(x,.658,f'{rms(Z):.2f} kPa RMS',8,ink,'bold','center')
for x,c in [(.327,'+'),(.664,'=')]:text(x,.766,c,17,mut,'bold','center')
a=ax(.306,.619,.39,.012);a.imshow(np.linspace(0,1,256)[None],aspect='auto',extent=(-L,L,0,1),cmap=cm);a.axis('off')
for x,l in zip([.306,.501,.696],[-L,0,L]):text(x,.599,f'{l:g}',7,mut,h='center')
text(.027,.617,'Signed gap, A − B (kPa)',7.5,mut);text(.975,.617,f'Cancellation C = {-2*np.mean(F[0]*F[1])/np.mean(F[0]**2+F[1]**2):.3f}',7.5,mut,h='right')
line(.025,.579,.975,.579)
def save(name):
 for ext in ['jpg','pdf','tif']:
  f.savefig(name+'.'+ext,dpi=122 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))
def legend(y):
 for i,(c,l) in enumerate([(teal,'Early'),(org,'Late')]):
  x=.763+i*.117
  f.add_artist(Line2D([x],[y+.005],marker=['o','D'][i],color=c,ms=4,transform=f.transFigure));text(x+.012,y,l,7.5)
title(.025,.546,'b','Branch interaction   /   16 families');legend(.546)
title(.025,.264,'c','Stress prediction error ratios');text(.975,.264,'Below 1 favours relaxation features',7.5,mut,h='right')
for j,k in enumerate(['YY','ZZ']):
 for h in [0,1]:
  a=ax(.106+.48*j,[.342,.064][h],.365,.149)
  a.set(ylim=(-.56,3.56),yticks=[3,2,1,0],yticklabels=['0.1','0.2','1','3.16'])
  a.set_title(['In-plane YY','Out-of-plane ZZ'][j],color=ink,fontsize=8.3,weight='bold')
  a.set_ylabel('De',rotation=0,labelpad=8,color=ink)
  if h:
   a.set(xscale='log',xlim=(.001,12));a.set_xticks([.001,.01,.1,1,10],['0.001','0.01','0.1','1','10']);a.minorticks_off()
   a.axvspan(.001,1,color='#e6f4f1');a.axvline(1,color=ink,ls='--',lw=.8)
  else:
   a.set(xlim=(-.8,1),xticks=[-.5,0,.5,1]);a.axvspan(-.8,0,color='#eef1fa');a.axvspan(0,1,color='#fcf1e3');a.axvline(0,color=ink,lw=.7)
  for i,de in enumerate([.1,.2,1,3.16228]):
   for m,w in enumerate('EL'):
    q=d[(d.De==de)&(d.component==k)&(d.window==w)][['C','ratio'][h]].to_numpy()
    assert len(q)==16 and (not h or q.min()>.001 and q.max()<12)
    y=3-i+.22-.44*m;c=[teal,org][m]
    a.plot([min(q),max(q)],[y,y],color=c,lw=.65)
    a.plot([np.median(q)]*2,[y-.145,y+.145],color=ink,lw=1.2,zorder=4)
    a.scatter(q,y+np.linspace(-.145,.145,16),s=10,marker=['o','D'][m],c=c,ec='white',lw=.32,zorder=3)
text(.5,.297,'Reinforcement  ←  0  →  Cancellation     /     dark ticks mark medians',7.6,ink,h='center')
text(.5,.013,'Mean spatial RMSE ratio   /   relaxation features relative to the pooled model',7.6,ink,h='center')
save('Fig6_validation')
f=p.figure(figsize=(7.10,5.7))
v=pd.read_csv('convergence.csv')
assert not v.threshold_flip.any()
z=pd.read_csv('../Manuscript/npj_panels/Schedule_refinement.csv')
for j,axis in enumerate(['mesh','time']):
 x=.102+.49*j
 title(x-.08,.946,'ab'[j],['Mesh refinement','Time-step refinement'][j])
 a=ax(x,.59,.367,.267);a.set_yscale('log');a.set_ylim(.01,30)
 a.set_yticks([.01,.1,1,10],['0.01','0.1','1','10']);a.minorticks_off()
 a.grid(axis='y',color='#d9e4eb',lw=.5);a.set_ylabel('Relative field difference (%)',color=ink)
 t=v[(v.axis==axis)&((v.ref_n==64) if not j else np.isclose(v.ref_dt,1/3200))]
 vals=[16,32,48] if not j else [400,800,1600]
 for l,k in enumerate(['C','YY','ZZ']):
  c=[blue,org,teal][l];q=t[t.field==k];arr=[]
  for i,n in enumerate(vals):
   y=q[(q.n==n) if not j else np.isclose(q.dt,1/n)].relative_pct.to_numpy()
   assert len(y)==4
   xx=i+(l-1)*.11
   a.scatter(xx+np.linspace(-.023,.023,4),y,s=12,c=c,alpha=.55,ec='none')
   arr.append(y.max())
  a.plot(np.arange(3)+(l-1)*.11,arr,c=c,marker='o',ms=4,lw=1.3)
 a.set_xticks([0,1,2],vals)
 a.set_xlabel(['Cells per side   /   reference 64','Inverse step cap   /   reference 3200'][j],color=ink)
for j,(c,l) in enumerate([(blue,'Concentration'),(org,'YY stress'),(teal,'ZZ stress')]):
 x=.115+.155*j;line(x,.896,x+.025,.896,c,2);text(x+.032,.891,l,7.3)
text(.975,.891,'Maximum over four cases',7.3,mut,h='right')
line(.02,.492,.98,.492)
title(.023,.448,'c','Timing sensitivity in family 24');legend(.448)
for j,k in enumerate(['YY','ZZ']):
 a=ax(.107+.49*j,.144,.368,.221)
 a.axhline(0,c=mut,lw=.7,ls='--');a.axvspan(3.5,6.5,color='#edf2f7')
 a.set_title(['In-plane YY','Out-of-plane ZZ'][j],fontsize=8.4,color=ink,weight='bold')
 for m,w in enumerate('EL'):
  y=z[z.window==w]['d'+k+'_Pa'].to_numpy()
  for xx,yy in [(np.arange(4),y[:4]),(np.arange(4,7),y[4:])]:a.plot(xx,yy,marker=['o','D'][m],ms=4,c=[teal,org][m],lw=1)
 a.text(.23,.91,'Mesh',color=mut,transform=a.transAxes,ha='center',size=7);a.text(.79,.91,'Time step',color=mut,transform=a.transAxes,ha='center',size=7);a.margins(y=.25)
 a.set_xticks(range(7),['16','32','48','64','400','1600','3200']);a.set_ylabel('RMSE change (Pa)',color=ink)
text(.5,.062,'White: mesh size at cap 1/800     •     Grey: inverse step cap on the 32 × 32 mesh',7.6,ink,h='center')
text(.5,.021,'Change = RMSE (50% + 75%) − RMSE (25% + 75%). Negative values favour the later first image.',7.6,mut,h='center')
save('Refinement')
