from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
from pathlib import Path
import numpy as np,pandas as pd, hashlib
import matplotlib.pyplot as p,sys
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap as CM
from matplotlib.collections import PolyCollection
root=Path('../phase4/blind/fb6a6b48c1bc')
assert hashlib.sha256((root.parent/'locked.npz').read_bytes()).hexdigest()=='22845ef9f90989adac3187032fd409404df55d6b6ee0d02e4d6d113c1549edb3'
lock=np.load(root.parent/'locked.npz');W=lock['two_decay']
u=np.load('../Manuscript/npj_panels/training.npz');ids=list(u['ids']);assert ids==list(lock['ids'])
X=u['X'];H=u['features'];Y=u['Y_kPa']
np.testing.assert_allclose(u['A']-u['B'],X,atol=1e-12)
Z=(X.reshape(80,256,1)*H[:,None,:]).reshape(80,1024);K=Z@Z.T
np.testing.assert_allclose(Z.T@np.linalg.solve(K+.001*np.trace(K)/80*np.eye(80),Y.reshape(80,512)),W,atol=1e-8)
d=pd.read_csv(root/'paired_effects.csv');assert len(d)==160
row=d.sort_values('ZZ1').iloc[79];key=row.pair
m=np.load('../Manuscript/npj_panels/Fig4_data.npz')
assert str(m['pair'])==key
truth=m['truth'];pred=[m['prediction']];err=[m['residual']];rmse=m['rmse'];k=0
np.testing.assert_allclose(pred[0]-truth,err[0])
p.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42,'svg.fonttype':'none','text.color':'#132e45','axes.spines.top':False,'axes.spines.right':False})
f=p.figure(figsize=(7.10,7.84))
ink='#132e45';mut='#476479';teal='#00837b';org='#c65024'
c=CM.from_list('c',['#122e5a','#106696','#12b2ae','#93dcab','#ffe188'])
gap=CM.from_list('gap',['#213573','#2b75af','#93c8db','#f8f8f3','#ffb880','#d75340','#91183e'])
res=CM.from_list('res',['#4c267e','#a48bcd','#fbfaf6','#46b3a2','#005846'])
def t(x,y,l,n=8,col=ink,b='normal',h='left'):f.text(x,y,l,size=n,color=col,weight=b,ha=h)
def mid(x,y,l,n=7.5,col=ink,b='normal'):t(x,y,l,n,col,b,'center')
def head(x,y,k,l):
 t(x,y,k,12,teal,'bold');t(x+.033,y,l,9,ink,'bold')
def line(x,y,X,Y,col='#c0d1da',lw=.65):f.add_artist(Line2D([x,X],[y,Y],color=col,lw=lw,transform=f.transFigure))
def arrow(x,y,X,Y):
 f.add_artist(FancyArrowPatch((x,y),(X,Y),transform=f.transFigure,color=mut,lw=1.1,arrowstyle='-|>',mutation_scale=10))
def ax(x,y,w,h):
 a=f.add_axes([x,y,w,h]);a.tick_params(labelsize=7,colors=mut,length=2,pad=2);a.spines[:].set_color(mut);return a
def tile(x,y,w,V,m,L,low=None):
 a=ax(x-w/2,y,w,w*.904*V.shape[0]/V.shape[1]);a.imshow(V,origin='lower',interpolation='nearest',cmap=m,vmin=-L if low is None else low,vmax=L)
 a.set(xticks=[],yticks=[])
 for s in a.spines.values():s.set(visible=True,lw=.42,color='#839aac')
def bar(x,y,w,m,L,low=None):
 lo=-L if low is None else low
 a=ax(x,y,w,.009);a.imshow(np.linspace(0,1,256)[None],aspect='auto',extent=(lo,L,0,1),cmap=m)
 a.set_xticks([lo,(lo+L)/2,L],[f'{j:g}' for j in [lo,(lo+L)/2,L]]);a.set_yticks([]);a.spines[:].set_visible(False)
head(.022,.961,'a','Paired input images')
t(.975,.961,'Training family 1    /    De = 1    /    g = 0.5',7.6,mut,h='right')
ii=[ids.index('soft_01_'+w) for w in 'EL']
for x,l in zip([.209,.498,.824],['25% of loading','75% of loading','Signed input  A − B']):mid(x,.92,l,8,ink,'bold')
for x,l in zip([.141,.277,.43,.566,.756,.892],['A','B','A','B','25%','75%']):mid(x,.896,l,7.4,mut)
for j,i in enumerate(ii):
 y=.827-j*.086
 mid(.044,y+.023,['Early','Late'][j],7.8,[teal,org][j],'bold')
 for a0,x0 in enumerate([.141,.277,.43,.566]):tile(x0,y,.126,u['AB'[a0%2]][i,a0//2],c,1.2,0)
 arrow(.636,y+.029,.681,y+.029)
 for a0,x0 in enumerate([.756,.892]):tile(x0,y,.126,X[i,a0],gap,.18)
line(.354,.739,.354,.911)
bar(.319,.715,.29,c,1.2,0);t(.081,.714,'Scaled concentration',7.3,mut)
bar(.777,.715,.167,gap,.18);t(.694,.714,'A − B',7.3,mut)
line(.022,.677,.977,.677)
head(.022,.642,'b','From pixels to stress')
t(.974,.642,'80 pairs   /   8 families × 5 settings × 2 windows',7.3,mut,h='right')
i=ii[1]
def sheet(x0,y0,w,h0,V,m,lo,hi):
 a=ax(x0,y0,w,h0);a.set(xlim=(-.02,1.33),ylim=(-.035,1.03));a.axis('off')
 a0,b0=V.shape
 J,I=np.meshgrid(np.arange(b0+1)/b0,np.arange(a0+1)/a0)
 U=J+.31*I;T=.67*I+.33*(1-J)
 a.pcolormesh(U,T,V,cmap=m,vmin=lo,vmax=hi,edgecolors='#304e6444',lw=.18,shading='flat')
 a.plot([0,1,1.31,.31,0],[.33,0,.67,1,.33],lw=.55,color=ink)
for j in range(2):
 sheet(.022,.434+.082*(1-j),.172,.077,X[i,j],gap,-.18,.18)
 mid(.052,.432+.082*(1-j),['25%','75%'][j],7,mut)
mid(.108,.605,'Late exchange',8,org,'bold')
arrow(.18,.512,.217,.512)
for j in range(4):
 y=.403+.051*(3-j)
 sheet(.273,y,.165,.051,np.vstack([X[i,1],X[i,0]])*H[i,j],gap,-.18,.18)
 mid(.246,y+.024,f'{H[i,j]:.3f}',7.1,mut)
mid(.349,.607,'Feature layers',8,ink,'bold')
arrow(.452,.514,.505,.514)
mid(.589,.616,'Ridge weights',8,ink,'bold')
M=np.sqrt(np.mean(W.reshape(64,16,32,16)**2,axis=(1,3)))
tile(.567,.425,.094,np.log10(M),'magma',np.log10(120),np.log10(.2))
mid(.586,.406,'Block RMS (kPa)',7,mut)
a=ax(.625,.433,.009,.155);a.imshow(np.linspace(0,1,256)[:,None],origin='lower',cmap='magma',aspect='auto',extent=[0,1,np.log10(.2),np.log10(120)]);a.set_yticks(np.log10([.2,1,10,120]),['0.2','1','10','120']);a.yaxis.tick_right();a.set_xticks([]);a.spines[:].set_visible(False)
arrow(.678,.514,.743,.514)
mid(.851,.616,'Fitted stress gaps',8,ink,'bold')
for j in range(2):
 sheet(.747,.421+.093*(1-j),.191,.092,(Z[i]@W).reshape(16,16,2)[:,:,j],gap,-40,40)
 t(.937,.46+.093*(1-j),['YY','ZZ'][j],7.4,ink,'bold')
bar(.768,.414,.14,gap,40)
for x,l in zip([.106,.35,.589,.85],['2 × 8 × 16','256 × 4','1,024 × 512','2 × 16 × 16  (kPa)']):mid(x,.373,l,7.8,ink,'bold')
mid(.5,.336,r'$h=(1,\ ρ,\ ρ e^{-0.25/De},\ ρ e^{-0.75/De})$     /     $ρ=(1/g-1)/3$     /     $\hat{y}=(x\otimes h)W$',8.6,mut)
line(.022,.319,.977,.319)
head(.022,.287,'c','Held-out stress fields (kPa)')
t(.972,.287,'Family 108    /    Late exchange    /    De = 1.5    /    g = 0.25',7.4,mut,h='right')
for j in range(2):
 x=.033+j*.49
 mid(x+.218,.249,['In-plane YY','Out-of-plane ZZ'][j],8.4,ink,'bold')
 L=[.1,2.2][j]
 for l,V in enumerate([truth,pred[k],err[k]]):
  xx=x+.073+.148*l
  mid(xx,.226,['FEM','Prediction','Residual'][l],7.4,mut)
  tile(xx,.095,.134,V[...,j],gap if l<2 else res,30 if l<2 else L)
 bar(x+.023,.074,.248,gap,30);bar(x+.322,.074,.094,res,L)
 mid(x+.215,.023,f'Mean RMSE (500 noise draws)   {rmse[:,j].mean():.3f} kPa',7.5,ink,'bold')
line(.497,.02,.497,.255)
for ext in (['jpg','pdf','tif'] if True else ['jpg']):f.savefig('Fig4_model.'+ext,dpi=126 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))


