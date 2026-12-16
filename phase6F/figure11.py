from pathlib import Path
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
os.chdir(Path(__file__).resolve().parent)
z=pd.read_csv('results/transfer.csv').query('g != 0.25')
assert len(z)==32 and sum(z.vs_original>0)==4 and sum(z.vs_hybrid>0)==4
ink,teal,violet,red,grey='#122f48','#008477','#70539f','#bd501d','#506779'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.3,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':grey,'xtick.color':grey,'ytick.color':grey})
f=plt.figure(figsize=(7.087,5.55))
def head(x,y,c,t):
 f.text(x,y,c,weight='bold',color=teal,size=12);f.text(x+.037,y,t,size=8.6,weight='bold')

for j,(g,r) in enumerate(z.groupby('g')):
 head(.023+.5*j,.944,'ab'[j],f'Error by estimator at g = {g:.2f}')
 a=f.add_axes([.098+.49*j,.58,.366,.284])
 a.set(yscale='log',ylim=(.03,80),xlim=(-.2,2.2))
 a.set_xticks([0,1,2],['Original','Hybrid','Scaled Hybrid'])
 a.set_yticks([.05,.1,.3,1,3,10,30],['0.05','0.1','0.3','1','3','10','30'])
 a.minorticks_off();a.tick_params(length=2)
 if not j:a.set_ylabel('ZZ field RMSE (kPa)')
 a.grid(axis='y',color='#dde7eb',lw=.5)
 mat=r[['original','hybrid','corrected']].values
 for row in mat:a.plot(range(3),row,lw=.67,color='#90acbb',alpha=.62)
 a.plot(range(3),mat.mean(0),lw=1.75,color=ink,zorder=4)
 for k,(c,m) in enumerate(zip([ink,violet,teal],['o','s','D'])):
  a.scatter(np.repeat(k,len(r)),mat[:,k],s=10,c=c,marker=m,lw=.2,ec='white')
  a.scatter(k,mat[:,k].mean(),s=39,marker=m,ec='white',color=c,lw=.7,zorder=5)
  a.text(k,45,f'{mat[:,k].mean():.2f}',ha='center',va='center',weight='bold',size=7.3,color=c,bbox=dict(fc='white',ec='none',alpha=.9,pad=.5),zorder=6)
f.text(.5,.492,'Thin lines connect the same pair across estimators. Dark lines connect arithmetic means over 16 pairs.',ha='center',color=grey)
for j,(g,r) in enumerate(z.groupby('g')):
 head(.023+.50*j,.434,'cd'[j],f'Scaled versus original at g = {g:.2f}')
 a=f.add_axes([.144+.49*j,.115,.316,.26])
 for i,((de,w),q) in enumerate(r.groupby(['De','window'])):
  if i%2==0:a.axhspan(i-.5,i+.5,color='#eef4f6',zorder=-3)
  for k,(_,v) in enumerate(q.iterrows()):
   y=i+(k-1.5)*.175
   col=red if v.vs_original>0 else teal
   a.hlines(y,0,100*v.vs_original/v.original,color=col,lw=.85)
   a.scatter(100*v.vs_original/v.original,y,s=13,c=col,marker='D' if w=='L' else 'o',ec='white',lw=.3,zorder=3)
 a.axvspan(0,115,color='#fdf1e6',alpha=.7,zorder=-1);a.axvline(0,color=ink,lw=.75)
 a.set(xlim=(-110,115),xticks=[-100,-50,0,50,100],ylim=(3.5,-.5),yticks=range(4),yticklabels=['0.1   Early','0.1   Late','0.2   Early','0.2   Late'],xlabel='Change from original RMSE (%)')
 a.tick_params(length=2,labelsize=6.9)
 a.text(-.39,1.04,'De    Window',transform=a.transAxes,size=6.6,color=grey)
f.text(.5,.016,'Within each condition, families 305–308 run from top to bottom. Orange indicates an increase in error.',size=6.6,ha='center',color=grey)
for ext in ['pdf','jpg','tif']:f.savefig('Fig11.'+ext,dpi=140 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))



