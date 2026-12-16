from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
import numpy as np,json,matplotlib.pyplot as p,sys
from matplotlib.colors import LinearSegmentedColormap as CM
from pathlib import Path
data=np.load('slabs.npz')
a,b=data['fields']
c=CM.from_list('c',['#122e5a','#106696','#12b2ae','#93dcab','#ffe188'])
d=CM.from_list('d',['#303b87','#468dc3','#f5f5ef','#ea8560','#a02048'])
z=(a-b)[-1,:,:,4]*1000
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as Curve
from matplotlib import rcParams
rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42,'svg.fonttype':'none'})
f=p.figure(figsize=(7.087,7.45));ink='#122d45';mut='#465e71';teal='#007d79'
def t(x,y,s,n=8,col=ink,b='normal',ha='left'):f.text(x,y,s,fontsize=n,color=col,weight=b,ha=ha)
def ax(x,y,w,h):return f.add_axes([x,y,w,h])
def line(x,y,X,Y,col='#c7d5dc',lw=.65):f.add_artist(Line2D([x,X],[y,Y],transform=f.transFigure,lw=lw,color=col))
def head(x,y,l,name):
 t(x,y,l,12,teal,'bold');t(x+.034,y,name,9,ink,'bold')
head(.024,.96,'a','Equal local dose, different flux order')
t(.973,.96,'Family 101    /    De = 0.1    /    g = 0.25',7.5,mut,ha='right')
y=np.linspace(0,1,201);colors=['#417ca9','#c55229','#008679','#667c8c']
def flux(q,u):return 1-q@np.cos(np.arange(1,5)[:,None]*np.pi*u)
Q=data['coef']
assert np.allclose(Q[0][[0,2,1,3]],Q[1])
for j,coeff in enumerate(Q):
 t(.04,.871-.065*j,'AB'[j],10,ink,'bold')
 for i,q in enumerate(coeff):
  x=[.112,.324,.587,.8][i]
  r=ax(x,.853-.065*j,.164,.051);v=flux(q,y);col=colors[np.argmin(np.linalg.norm(Q[0]-q,axis=1))]
  r.fill_between(y,0,v,color=col,alpha=.17);r.plot(y,v,color=col,lw=1.3);r.axhline(1,color=mut,ls=':',lw=.65);r.set(xlim=(0,1),ylim=(0,2),xticks=[],yticks=[0,1,2] if not i else [])
  r.spines[:].set_visible(False);r.tick_params(length=0,labelsize=6.5,colors=mut)
  if not j:r.set_title(['0–25%','25–50%','50–75%','75–100%'][i],fontsize=7.5,pad=4,color=ink)
 for co,lw in [('white',4),(colors[j+1],1.8)]:
  y0=.879-.065*j;y1=.814+.065*j
  f.add_artist(FancyArrowPatch(path=Curve([(.493,y0),(.538,y0),(.536,y1),(.582,y1)],[1,4,4,4]),transform=f.transFigure,color=co,lw=lw,arrowstyle='-|>',mutation_scale=8))
t(.111,.765,'Width profiles of inward flux   /   dotted line = mean flux   /   arrows mark the exchanged intervals',7.4,mut)
line(.025,.749,.975,.749)
head(.024,.719,'b','History A at half time');head(.522,.719,'c','History B at half time')

def slab(i,x,y0):
 w=.433 if i<2 else .35;x+=(.46-w)/2;h=w*1350/2130*7.087/7.45
 r=ax(x,y0,w,h);r.imshow(p.imread('filmV2_%d.png'%i));r.axis('off')
 def proj(X,Y,Z):
  return x+w*(.5+(.92848*X+.37139*Y)/6.4),y0+h/2+w*7.087/7.45*(-.1432*X+.358*Y+.9227*(Z+.13))/6.4
 if i<2:
  us=np.linspace(.04,.96,11)
  for u,vv in zip(us,flux(Q[i][1],us)):
   xx,yy=proj(5*u-2.5,0,1)
   f.add_artist(FancyArrowPatch((xx,yy+.047*vv),(xx,yy),transform=f.transFigure,fc=colors[i+1],arrowstyle='simple,head_length=4,head_width=4.5,tail_width=1.55',lw=.35,ec='white',mutation_scale=1.35,shrinkA=0,shrinkB=0))
  for X in np.linspace(-2.48,2.48,24):
   xx,yy=proj(X,-1.275,-1.286);line(xx,yy,xx-.008,yy-.009,mut,.55)
 return proj
for i in range(2):
 slab(i,.022+.497*i,.422)
 x=.035+.497*i
 t(x+.432,.719,'Peak  '+format([a,b][i][1,:,:,2].max(),'.3f'),7.8,colors[i+1],'bold','right')
def bar(x,y,w,cm,lo,hi,ticks):
 r=ax(x,y,w,.012);r.imshow(np.linspace(lo,hi,256)[None],aspect='auto',extent=[lo,hi,0,1],cmap=cm);r.set_xticks(ticks);r.set_yticks([]);r.tick_params(length=2,pad=2,labelsize=7,colors=ink);r.spines[:].set_visible(False)
t(.03,.394,'Concentration increment scaled by C*',7.6,ink,'bold')
bar(.032,.371,.415,c,.3,1,[.3,.4,.5,.6,.7,.8,.9,1])
t(.522,.392,'Arrow length shows local flux during 25–50%.',7.5,mut)
t(.522,.366,'Bonded base   /   X across thickness, Y along width',7.3,mut)
line(.025,.333,.975,.333)
head(.024,.305,'d','Terminal ZZ stress gap, A − B')
head(.522,.305,'e','Depth profiles at 32 width positions')
slab(2,.022,.087)
bar(.042,.052,.406,d,-150,150,[-150,-75,0,75,150])
t(.047,.079,'Compressive stress difference (kPa)',7.3)
r=ax(.604,.114,.35,.155);u=(np.arange(32)+.5)/32
for k in range(32):
 r.plot(z[:,k],u,color=CM.from_list('pos',['#303b87','#4094bc','#cc604e','#a02048'])(k/31),lw=.85,alpha=.85)
r.plot(z.mean(1),u,color=ink,lw=1.35,ls='--')
r.set(yticks=[0,.5,1],yticklabels=['Base','0.5','Entry'],xticks=[-100,-50,0,50,100,150],ylim=(0,1),xlim=(-115,155));r.spines[['top','right']].set_visible(False);r.tick_params(labelsize=7,colors=ink,length=2);r.set_xlabel('Stress difference (kPa)',labelpad=1)
t(.525,.051,'Blue to red spans the width. Dashes show the mean.',7.3,mut)
t(.525,.026,'Field mean   −0.012 kPa      •      RMS   46.47 kPa',7.7,ink,'bold')
t(.03,.012,'Plane strain   /   Front faces show 32 × 32 FEM fields. Extrusion and aspect ratio are schematic.',7,mut)
f.savefig('Fig1_v2.jpg',dpi=126)
if True:
 f.savefig('Fig1_v2.pdf',dpi=600);f.savefig('Fig1_v2.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'})

