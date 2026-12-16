"""Matched endpoint analysis. Fields per history are c, YY, ZZ, equilibrium ZZ and relaxing ZZ (stresses in MPa)."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
os.chdir(Path(__file__).resolve().parent)
with np.load('terminal.npz') as f:
 v=f['fields'];ids=f['ids'];coef=f['coef']
assert v.shape==(72,2,32,32,5)
np.testing.assert_allclose(v[...,2],v[...,3]+v[...,4],atol=1e-10)
assert abs(v[ids[:,2]=='elastic',:,:,:,4]).max()<1e-10
for i in range(0,72,4):assert np.all(coef[i:i+4]==coef[i])
m=(v[:,0]-v[:,1]).reshape(72,16,2,16,2,5).mean((2,4))
d=pd.DataFrame(ids,columns=['family','window','kind'])
d['gap']=np.abs(m[...,0]).max((1,2))
d['ZZ']=np.sqrt(np.mean(m[...,2]**2,axis=(1,2)))*1000
d['D']=d.gap/.002
d.to_csv('endpoint.csv',index=False)
x=d.query("kind=='elastic'").merge(d.query("kind=='base'"),on=['family','window'],validate='one_to_one')
assert len(x)==18 and (x.ZZ_y>x.ZZ_x).all()
assert ((x.D_x<=1)==(x.D_y<=1)).all()
a=x[x.D_x<=1]
assert len(a)==14
print(a[['ZZ_x','ZZ_y']].median())
for eps in [.0005,.001,.002]:
 b=x[(x.gap_x<=2*eps)&(x.gap_y<=2*eps)]
 print(eps,len(b),b.ZZ_x.median(),b.ZZ_y.median())
ink='#122f48';teal='#007e77';org='#c35320';mut='#496577';purple='#72539a'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42,'text.color':ink,'axes.edgecolor':mut,'axes.labelcolor':ink,'xtick.color':mut,'ytick.color':mut,'axes.spines.top':False,'axes.spines.right':False})
fig=plt.figure(figsize=(7.10,6.2))
def title(x,y,k,s):
 fig.text(x,y,k,size=12,weight='bold',color=teal);fig.text(x+.034,y,s,size=8.7,weight='bold')
def ax(x,y,w,h):
 r=fig.add_axes([x,y,w,h]);r.tick_params(length=2,labelsize=7);return r
title(.02,.953,'a','Matched histories at interruption')
title(.535,.953,'b','Overlap in both models')
p=ax(.103,.582,.365,.287)
p.set(xscale='log',yscale='log',xlim=(.0006,8),ylim=(.002,65),ylabel='ZZ stress gap (kPa)',xlabel='Normalised image gap,  d / (2ε)')
p.set_xticks([.001,.01,.1,1,5],['0.001','0.01','0.1','1','5']);p.minorticks_off()
p.axvspan(.0006,1,color='#e9f5f3');p.axvline(1,color=ink,ls='--',lw=.7)
p.text(.001,25,'Overlap',color=teal,weight='bold');p.text(1.2,.004,'Distinct',color=mut,size=6.6)
for _,r in x.iterrows():
 c=teal if r.window=='E' else org
 p.plot([r.D_x,r.D_y],[r.ZZ_x,r.ZZ_y],color=c,alpha=.65,lw=1)
 for xx,yy,fc in [(r.D_x,r.ZZ_x,'white'),(r.D_y,r.ZZ_y,c)]:p.scatter(xx,yy,c=fc,ec=c,s=14,lw=.9,zorder=3)
p=ax(.621,.582,.335,.287);p.set(yscale='log',ylim=(.002,65),xlim=(-.58,1.48),ylabel='ZZ stress gap (kPa)')
p.set_xticks([0,1],['Elastic','Viscoelastic']);p.minorticks_off()
for _,r in a.iterrows():
 p.plot([0,1],[r.ZZ_x,r.ZZ_y],lw=.85,color=teal if r.window=='E' else org,alpha=.65,marker='o',ms=2.7)
for j,vv in enumerate([a.ZZ_x.median(),a.ZZ_y.median()]):
 p.hlines(vv,j-.105,j+.105,lw=2.1,color=ink,zorder=5);p.text(j+(.145 if j else -.135),vv,format(vv,'.3g'),va='center',ha='left' if j else 'right',weight='bold')
p.text(.5,30,'14 / 18 pairs',ha='center',weight='bold')
for j,(s,c) in enumerate([('Early',teal),('Late',org),('Elastic',ink),('Viscoelastic',ink),('Median',ink)]):
 xx=[.09,.218,.397,.549,.795][j]
 fig.add_artist(Line2D([xx,xx+.028],[.474]*2,color=c,lw=1 if j<2 else 2 if j==4 else 0,marker='o' if j in [2,3] else None,markevery=[0],mfc='white' if j==2 else c,ms=4,transform=fig.transFigure));fig.text(xx+(.015 if j in [2,3] else .038),.468,s)
fig.add_artist(Line2D([.02,.979],[.441]*2,color='#c3d5de',lw=.7,transform=fig.transFigure))
title(.02,.397,'c','Stress remaining under overlap')
title(.535,.397,'d','Sensitivity to the pixel bound')
p=ax(.178,.095,.303,.239)
p.set(xlim=(0,2),ylim=(4,0));p.set_xticks([.5,1.5],['Early','Late']);p.xaxis.tick_top()
p.set_yticks(np.arange(4)+.5,['Elastic','De = 0.10','De = 1.00','De = 3.16'])
p.spines[:].set_visible(False);p.tick_params(length=0,pad=5)
for i,k in enumerate(['elastic','fast','base','slow']):
 for j,w in enumerate('EL'):
  b=d[(d.kind==k)&(d.window==w)&(d.D<=1)]
  val=b.ZZ.median();print(k,w,len(b),val)
  p.add_patch(plt.Rectangle((j+.01,i+.015),.98,.97,fc=plt.cm.GnBu(.10+.84*min(val/8,1))))
  p.text(j+.5,i+.42,f'{val:.2f} kPa',weight='bold',ha='center',va='center',color='white' if val>5.4 else ink)
  p.text(j+.5,i+.755,f'{len(b)} of 9 pairs',ha='center',size=6.5,color='white' if val>5.4 else ink)
fig.text(.036,.046,'Median ZZ gap among overlapping pairs',color=mut)
p=ax(.623,.107,.337,.228)
p.set(xlim=(.025,.25),ylim=(0,7),ylabel='Median ZZ gap (kPa)',xlabel='Pixel error bound (% of C*)')
t=50*np.maximum(x.gap_x,x.gap_y)
xx=np.unique(np.r_[.025,t[(t>=.025)&(t<=.25)],.25])
for arr,col,marker in [(x.ZZ_x,mut,'o'),(x.ZZ_y,purple,'D')]:
 yy=[arr[t<=u].median() for u in xx];p.step(xx,yy,where='post',color=col,lw=1.5)
 p.text(.248,yy[-1]+.4,'Elastic' if col==mut else 'Viscoelastic',ha='right',color=col,size=7)
 for u in [.05,.1,.2]:
  p.scatter(u,arr[t<=u].median(),s=17,c=col,marker=marker,zorder=4)
p.set_xticks([.05,.1,.15,.20,.25]);p.axvline(.1,color=mut,lw=.7,ls=':',zorder=-1)
for u in [.05,.1,.2]:p.text(u,6.35,'n = '+str(sum(t<=u)),ha='center',size=6.6)
for ext in ['jpg','pdf','tif']:fig.savefig('control.'+ext,dpi=135 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))

