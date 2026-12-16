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
head(.024,.942,'a','Changing the equilibrium modulus fraction')
f.text(.974,.943,'32 pairs  /  4 families',ha='right',color=grey)
a=f.add_axes([.185,.595,.775,.235])
for i,(k,t,c,m) in enumerate(zip(['original','hybrid','corrected'],['Original','Hybrid','Scaled Hybrid'],[ink,violet,teal],['o','s','D'])):
 x=.24+.19*i
 f.add_artist(Line2D([x],[.883],marker=m,c=c,ms=4,transform=f.transFigure));f.text(x+.015,.876,t)
 for j,(g,r) in enumerate(z.groupby('g')):
  y=1-j+.22*(1-i);avg=r[k].mean()
  a.scatter(r[k],y+np.linspace(-.048,.048,len(r)),s=10,alpha=.48,color=c,marker=m,linewidth=0)
  a.scatter(avg,y,marker=m,s=39,c=c,ec='white',lw=.7,zorder=4)
  a.text(101,y,f'{avg:.2f}',ha='right',va='center',weight='bold',color=c)
a.axhspan(.51,1.46,color='#eef4f6',zorder=-3)
a.set(yticks=[0,1],yticklabels=['g = 0.70','g = 0.45'],ylim=(-.48,1.48),xlabel='ZZ field RMSE (kPa, logarithmic scale)',xscale='log',xlim=(.025,125))
a.set_xticks([.03,.1,.3,1,3,10,30],['0.03','0.1','0.3','1','3','10','30'])
a.minorticks_off();a.grid(axis='x',color='#d4e1e5',lw=.5);a.tick_params(length=2)
f.text(.945,.835,'Mean',ha='right',size=6.6)
for j,(g,r) in enumerate(z.groupby('g')):
 head(.023+.50*j,.434,'bc'[j],f'Paired change at g = {g:.2f}')
 a=f.add_axes([.144+.49*j,.115,.316,.26])
 for i,((de,w),q) in enumerate(r.groupby(['De','window'])):
  if i%2==0:a.axhspan(i-.5,i+.5,color='#eef4f6',zorder=-3)
  for k,(_,v) in enumerate(q.iterrows()):
   y=i+(k-1.5)*.175
   col=red if v.vs_original>0 else teal
   a.hlines(y,0,v.vs_original,color=col,lw=.85)
   a.scatter(v.vs_original,y,s=13,c=col,marker='D' if w=='L' else 'o',ec='white',lw=.3,zorder=3)
 a.axvline(0,color=ink,lw=.75)
 a.set(xlim=(-20,3),xticks=[-20,-15,-10,-5,0],ylim=(3.5,-.5),yticks=range(4),yticklabels=['0.1   Early','0.1   Late','0.2   Early','0.2   Late'],xlabel='Scaled Hybrid − original (kPa)')
 a.tick_params(length=2,labelsize=6.9)
 a.text(-.39,1.04,'De    Window',transform=a.transAxes,size=6.6,color=grey)
f.text(.5,.016,'Each row shows families 305–308 from top to bottom. Orange marks higher error after scaling relative to Original.',size=6.6,ha='center',color=grey)
for ext in ['pdf','jpg','tif']:f.savefig('Fig11.'+ext,dpi=140 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))

