import numpy as np,csv
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
d=Path(__file__).parent/'analysis'
def read(n):
    with (d/n).open() as f:return list(csv.DictReader(f))
a=read('material_folds.csv');b=read('scores.csv')
groups=['fast','slow','soft','stiff']
fig,ax=plt.subplots(1,3,figsize=(14,5.3));fig.subplots_adjust(top=.71,bottom=.25,left=.072,right=.974,wspace=.46)
ink='#19344a';teal='#087f7b';orange='#c4512c'
fig.text(.065,.9,'Material mismatch outweighs the choice of sampling schedule',weight='bold',fontsize=19,color=ink)
fig.text(.065,.805,'Two-frame ridge estimates   /   Eight matched mask families   /   Both loading windows held out together   /   Noise bound ±0.1% of reference concentration',fontsize=10,color=teal)
for j,k in enumerate(['YY','ZZ']):
    x=ax[j]
    for i,g in enumerate(groups):
        vals=[np.mean([float(r[k]) for r in a if r['group']==g and r['model']=='fit_'+source and r['strategy']=='25+75']) for source in ['base',g]]
        x.plot(vals,[i,i],color='#94a5ab',lw=2)
        for t,c,label in zip(vals,[orange,teal],['Base fit','Matched fit']):
            x.scatter(t,i,color=c,s=54,label=label if i==0 else None,zorder=3)
    x.set(xscale='log',yticks=range(4),yticklabels=['De 0.316','De 3.162','g 0.50','g 0.75'],xlabel='Mean paired RMSE (kPa)',ylim=(3.55,-.55))
    x.margins(x=.15);x.grid(axis='x',alpha=.2)
    x.legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=2,frameon=False,fontsize=9)
x=ax[2]
for i,mod in enumerate(['three','mixed']):
    items=[r for r in b if r['model']==mod and r['strategy']=='25+75' and r['fourth']=='True' and r['group']=='base']
    y=[float(r['ZZ']) for r in items]
    x.bar(i,np.mean(y),color=[orange,teal][i],alpha=.8,width=.57)
    x.scatter(i+np.linspace(-.14,.14,8),y,s=15,color=ink)
    print(mod,np.mean(y))
x.set(xticks=[0,1],xticklabels=['Modes 1–3','Mixed 1–4'],ylabel='Out-of-plane RMSE (kPa)',xlabel='Training masks')
for x,title in zip(ax,['A   In-plane stress (YY)','B   Out-of-plane stress (ZZ)','C   Fourth-mode test pairs']):
    x.set_title(title,loc='left',weight='bold',color=ink,fontsize=12,pad=11);x.spines[['top','right']].set_visible(False)
fig.text(.065,.032,'A–B: only one parameter varies from De = 1, g = 0.25. C: both fits use 16 training families. Dots represent eight pairs from four unseen families at the base material.',fontsize=9)
for ext in ['pdf','png','svg']:fig.savefig(d/('transfer.'+ext),dpi=180)
Image.open(d/'transfer.png').resize((1050,398)).save(d/'preview.png')
r=[v for v in b if v['model']=='frozen' and v['group']=='base']
for st in ['75','25+75','all']:
    y=np.array([float(v['YY']) for v in r if v['strategy']==st])
    print(st,y[::2].mean(),y[1::2].mean())

