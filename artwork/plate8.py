from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
from pathlib import Path
import os, numpy as np, pandas as pd, matplotlib.pyplot as p
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
os.chdir(Path(__file__).resolve().parent)
d=pd.read_csv('../phase6A/comparison.csv');a=pd.read_csv('../phase6A/pair_metrics.csv')
b=a[a.model=='pooled'].reset_index(drop=True)
assert d[['family','De','window']].equals(b[['family','De','window']])
for k in ['parallel','orthogonal']:d[k]=d['noisy_'+k+'_MSE']/b['noisy_'+k+'_MSE']
d['cohort']=np.where(d.family<200,'initial','follow-up')
rng=np.random.default_rng(604);rows=[]
for group,v in d.groupby(['De','window']):
 ix=rng.integers(0,24,(20000,24))
 for field in ['alpha','cosine','noisy_fraction','delta_noisy_RMSE']:
  x=v[field].to_numpy();fn=np.mean if field=='delta_noisy_RMSE' else np.median
  rows.append([*group,field,fn(x),*np.percentile(fn(x[ix],axis=1),[2.5,97.5])])
pd.DataFrame(rows,columns='De window metric estimate low high'.split()).to_csv('intervals.csv',index=False)
d.groupby(['cohort','De','window']).agg(n=('family','size'),alpha=('alpha','median'),cosine=('cosine','median'),fraction=('noisy_fraction','median'),orthogonal_lower=('orthogonal',lambda x:sum(x<1)),total_lower=('delta_noisy_RMSE',lambda x:sum(x<0))).to_csv('cohorts.csv')
ink='#102e46';mut='#455f73';teal='#007f79';org='#c85321';purple='#6e5196'
cm=LinearSegmentedColormap.from_list('field',['#203476','#2374af','#90cadc','#faf9f4','#ffb480','#d8533f','#8a173c'])
p.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42,'svg.fonttype':'none','text.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':ink})
f=p.figure(figsize=(7.10,7.7))
def t(x,y,s,n=8,c=ink,b='normal',h='left'):f.text(x,y,s,fontsize=n,color=c,weight=b,ha=h)
def mid(x,y,s,n=8,c=ink,b='normal'):t(x,y,s,n,c,b,'center')
def head(x,y,l,s):
 t(x,y,l,12,teal,'bold');t(x+.032,y,s,9,ink,'bold')
def line(x,y,X,Y,c='#bdcfd9',lw=.6):f.add_artist(Line2D([x,X],[y,Y],color=c,lw=lw,transform=f.transFigure))
def ax(x,y,w,h):
 a=f.add_axes([x,y,w,h]);a.tick_params(labelsize=7,colors=mut,length=2,pad=2);a.spines[:].set_color(mut);return a
head(.02,.964,'a','Similar shape, excess amplitude')
t(.976,.964,'ZZ   /   De = 0.1   /   late   /   family 203',7.4,mut,h='right')
y,pr,pa,pe=np.load('../phase6A/maps.npz')['fast_203_32_800_L']
np.testing.assert_allclose(pr-y,pa+pe,atol=1e-9)
for j,V in enumerate([pr,y,pa,pe]):
 x=.134+.244*j
 mid(x,.921,['Prediction','FEM reference','Parallel error','Orthogonal error'][j],8.4,ink,'bold')
 a1=ax(x-.092,.74,.184,.1694)
 a1.imshow(V,origin='lower',cmap=cm,interpolation='nearest',vmin=-105,vmax=105);a1.set(xticks=[],yticks=[])
 for sp in a1.spines.values():sp.set_visible(True);sp.set_color('#9fb2bf');sp.set_linewidth(.45)
 mid(x,.72,f'RMS  {np.sqrt(np.mean(V**2)):.2f} kPa',7.4,mut)
 if j<3:mid(x+.122,.813,['−','=','+'][j],16,mut)
a1=ax(.247,.686,.509,.011);a1.imshow(np.linspace(0,1,256)[None],aspect='auto',extent=(-105,105,0,1),cmap=cm);a1.set_yticks([]);a1.set_xticks([-105,-50,0,50,105]);a1.spines[:].set_visible(False)
t(.041,.686,'Signed field (kPa)',7.5,mut);t(.788,.686,'Clean input',7.5,mut)
line(.02,.65,.98,.65)
head(.02,.615,'b','Amplitude relative to FEM')
head(.51,.615,'c','Parallel share of squared error')
for j in range(2):
 a1=ax(.122+j*.49,.421,.343,.145)
 a1.set(ylim=(-.48,3.5),yticks=[3,2,1,0],yticklabels=['0.1    E','0.1    L','0.2    E','0.2    L'])
 a1.set_ylabel('De  /  window',color=ink)
 a1.axhspan(1.5,3.5,color='#edf3f7')
 if j:
  a1.set(xlim=(0,1.035),xticks=[0,.25,.5,.75,1],xticklabels=['0','25','50','75','100']);a1.axvline(.5,c=mut,ls=':',lw=.75);a1.set_xlabel('Parallel MSE / total MSE (%)')
 else:
  a1.set(xlim=(.8,11.5),xscale='log');a1.set_xticks([1,2,3,5,10],['1','2','3','5','10']);a1.minorticks_off();a1.axvline(1,c=mut,ls=':',lw=.75);a1.set_xlabel('Projection coefficient α  /  1 = matched amplitude')
 for i,(_,q) in enumerate(d.groupby(['De','window'])):
  col=[teal,org][i%2];v=q[['alpha','noisy_fraction'][j]].values
  a1.plot([min(v),max(v)],[3-i]*2,color=col,lw=.75)
  a1.scatter(v,3-i+np.linspace(-.27,.27,24),marker=['o','D'][i%2],s=11,ec='white',lw=.3,c=col)
  a1.scatter(np.median(v),3-i,marker='|',s=68,lw=1.4,c=ink,zorder=4)
mid(.5,.351,'E   Early exchange      •      L   Late exchange      •      24 families per row      •      Black ticks mark medians',7.4,mut)
line(.02,.334,.98,.334)
head(.02,.3,'d','Relative error components')
head(.522,.3,'e','From De = 0.2 to 0.1')
a1=ax(.102,.083,.353,.177);a1.set(xscale='log',yscale='log',xlim=(.003,250),ylim=(.004,15))
a1.axhspan(.004,1,color='#e6f3f2');a1.axvline(1,ls='--',color=mut,lw=.7);a1.axhline(1,ls='--',color=mut,lw=.7)
for i,(_,q) in enumerate(d.groupby(['De','window'])):
 col=[teal,org][i%2]
 a1.scatter(q.parallel,q.orthogonal,s=15,marker=['o','D'][i%2],ec=col if i>1 else 'white',lw=.65 if i>1 else .3,facecolors='none' if i>1 else col,alpha=.85)
a1.set_xticks([.01,.1,1,10,100],['0.01','0.1','1','10','100']);a1.set_yticks([.01,.1,1,10],['0.01','0.1','1','10']);a1.minorticks_off()
a1.set(xlabel='Parallel MSE ratio',ylabel='Orthogonal MSE ratio')
mid(.276,.011,'Filled  De = 0.1     /     Open  De = 0.2',7.2,mut)
v=pd.read_csv('../phase6A/shift.csv').groupby('window').mean()
a1=ax(.626,.074,.315,.179);a1.set(xlim=(-.05,2.56),ylim=(-.52,2.55),yticks=[2,1,0],yticklabels=['Image','Operator','FEM target'])
for i,col in enumerate(['input','operator','target']):
 for j,c in enumerate([teal,org]):
  h=2-i+.19-.38*j;val=v[col].iloc[j];a1.barh(h,val,height=.28,color=c);a1.text(val+.05,h,f'{val:.3f}',va='center',size=7,color=c)
a1.set_xticks([0,.5,1,1.5,2]);a1.set_xlabel('Mean projected contribution')
mid(.773,.011,'Noise-free fields   /   De = 0.1 reference',7.2,mut)
for ext in ['jpg','pdf','tif']:
 f.savefig('Phase6A_ZZ.'+ext,dpi=126 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))
