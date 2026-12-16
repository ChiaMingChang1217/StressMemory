from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
import numpy as np,pandas as pd, matplotlib.pyplot as plt,matplotlib as m,sys,itertools
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.colors import LinearSegmentedColormap
p=np.load('../phase4/analysis/pairs.npz')
ids=np.array([[f'base_{i:02d}_{w}' for w in 'EL'] for i in range(1,41)])
idx=np.array([[list(p['ids']).index(k) for k in pair] for pair in ids])
C=p['delta_c'][idx]*100
np.testing.assert_allclose(C,np.load('../Manuscript/npj_panels/Fig2_fields.npz')['delta_c_percent'])
np.testing.assert_allclose(p['time'],[.25,.5,.75,1])
X=C.reshape(40,2,4,8,2,16).mean(4)
G=np.max(abs(X),axis=(-2,-1));N=(abs(X)>.2).sum((3,4));D=N>0
assert np.array_equal(D,G>.2) and len(set(ids.ravel())&set(pd.read_csv('../Manuscript/npj_panels/Fig7_pairs.csv').id))==80
rows=[]
for i,j in itertools.combinations(range(4),2):
 n=D[:,:,[i,j]].sum(2)
 rows.append([(i+1)*25,(j+1)*25,*np.bincount(n.flatten(),minlength=3)])
assert rows[1][2]==rows[3][2]==0
pd.DataFrame(rows,columns=['first_pct','second_pct','neither','one','both']).to_csv('Fig3_schedules.csv',index=False)
pd.DataFrame([[ids[i,j],25*(l+1),G[i,j,l],N[i,j,l],int(D[i,j,l])] for i,j,l in np.ndindex(D.shape)],columns=['pair','time_pct','peak_abs_pct_Cstar','separating_pixels','separable']).to_csv('Fig3_pixels.csv',index=False)
np.savez_compressed('Fig3_maps.npz',ids=ids,delta_c_pct=X)
m.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
ink='#122f48';mut='#456176';teal='#008478';org='#ce5120';blue='#2865a0';red='#b43251'
f=plt.figure(figsize=(7.10,7.27))
def txt(x,y,s,n=8,c=ink,b='normal',h='left'):f.text(x,y,s,size=n,color=c,weight=b,ha=h)
def mid(x,y,s,n=8,c=ink,b='normal'):txt(x,y,s,n,c,b,'center')
def head(y,k,s):
 txt(.024,y,k,12,teal,'bold');txt(.058,y,s,9,ink,'bold')
def line(x,y,X,Y,c='#bdcfd9',w=.6):f.add_artist(Line2D([x,X],[y,Y],color=c,lw=w,transform=f.transFigure))
def ax(*v):
 a=f.add_axes(v);a.axis('off');return a
head(.962,'a','Pixels that distinguish A from B')
txt(.976,.962,'Family 24    /    8 × 16 pixels    /    ε = 0.1% of C*',7.5,mut,h='right')
cols=[.213,.435,.657,.879]
for l,x in enumerate(cols):
 mid(x,.918,str((l+1)*25)+'%',8.5,ink,'bold')
 for j in range(2):
  y=.812-.133*j
  a=ax(x-.099,y,.198,.0965);a.set(xlim=(-.5,15.5),ylim=(-.5,7.5))
  v=X[23,j,l];u,w=np.meshgrid(np.arange(16),np.arange(8))
  colors=np.where(v>.2,red,np.where(v<-.2,blue,'#cfdde6'))
  a.scatter(u,w,c=colors.ravel(),s=24,marker='o',lw=0)
  mid(x,y-.018,f'{N[23,j,l]} / 128',7.7,ink,'bold')
  if l==0:mid(.061,y+.042,['Early','Late'][j],8.3,[teal,org][j],'bold')
for x,col,l in [(.126,blue,'A below B'),(.33,red,'A above B'),(.534,'#cfdde6','Overlap')]:
 f.add_artist(Line2D([x],[.629],marker='o',ms=5,color=col,transform=f.transFigure));txt(x+.014,.624,l,7.5,mut)
txt(.972,.624,'Coloured pixels satisfy |A − B| > 2ε.',7.3,mut,h='right')
line(.025,.607,.975,.607)
head(.575,'b','Separation peaks at half time')
txt(.974,.575,'80 / 80 separable at 50%    •    17 / 80 at 100%',7.6,mut,h='right')
for l,x in enumerate(cols):mid(x,.542,f'{(l+1)*25}%',8,ink,'bold')
# Each trajectory group has fixed width proportional to its size.
groups=[]
for j in range(2):
 for pattern,num in zip(*np.unique(D[:,j],axis=0,return_counts=True)):
  groups.append((j,pattern,num))
groups.sort(key=lambda g:(g[0],-g[1].sum()))
pos=np.zeros((4,len(groups)));th=.00167
for l,x in enumerate(cols):
 for state,y in [(1,.522),(0,.354)]:
  for i,(j,pat,num) in enumerate(groups):
   if pat[l]==state:pos[l,i]=y;y-=th*num
  n=int((D[:,:,l]==state).sum())
  if n:mid(x,.522-.5*th*n-.005 if state else .354-.5*th*n-.005,str(n),8.2,'white','bold')
for l in range(3):
 for i,(j,pat,num) in enumerate(groups):
  t=np.linspace(0,1,100);u=cols[l]+.018+(cols[l+1]-cols[l]-.036)*t
  v=pos[l,i]+(pos[l+1,i]-pos[l,i])*t*t*(3-2*t)
  f.add_artist(Polygon(np.c_[np.r_[u,u[::-1]],np.r_[v,v[::-1]-th*num]],closed=True,transform=f.transFigure,fc=[teal,org][j],ec='white',lw=.45,alpha=.69,zorder=1))
for l,x in enumerate(cols):
 for state,y in [(1,.522),(0,.354)]:
  n=int((D[:,:,l]==state).sum())
  if n:f.add_artist(m.patches.Rectangle((x-.018,y-n*th),.036,n*th,fc=ink if state else '#577184',transform=f.transFigure,zorder=2))
txt(.025,.476,'Separable',8,ink,'bold');txt(.025,.319,'Overlap',8,mut,'bold')
for x,col,l in [(.047,teal,'Early'),(.047,org,'Late')]:
 y=.425 if col==teal else .391;line(x-.02,y,x,y,col,3);txt(x+.009,y-.005,l,7.6,col)
line(.025,.229,.975,.229)
head(.198,'c','How many frames resolve each pair?')
for x,col,l in [(.62,ink,'Both'),(.74,'#69c4ba','One'),(.85,'#d9e3ea','Neither')]:
 line(x,.204,x+.02,.204,col,6);txt(x+.03,.199,l,7.5,mut)
for r,(a,b,n0,n1,n2) in enumerate(rows):
 x=.028+.496*(r//3);y=.146-.049*(r%3)
 if (a,b) in [(25,75),(50,75)]:line(x-.006,y-.015,x-.006,y+.014,teal,2.2)
 txt(x,y-.005,f'{a}% + {b}%',7.6,ink,'bold')
 left=x+.111
 for num,col,fg in [(n2,ink,'white'),(n1,'#69c4ba',ink),(n0,'#d9e3ea',ink)]:
  if not num:continue
  width=.337*num/80
  f.add_artist(m.patches.Rectangle((left,y-.016),width,.032,fc=col,transform=f.transFigure))
  mid(left+width/2,y-.005,str(num),7.6,fg,'bold');left+=width
for ext in (['jpg','pdf','tif'] if True else ['jpg']):f.savefig('Fig3_timing.'+ext,dpi=126 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))
print(rows,groups)

