from conditioned import *
import matplotlib.pyplot as plt
from PIL import Image
with (dest/'scores.csv').open() as fp:rows=list(csv.DictReader(fp))
def get(label,key,group=None,f=None,s='two'):
    return np.mean([float(r[key]) for r in rows if r['model']==label and r['schedule']==s and (not group or r['material']==group) and (not f or int(r['family'])==f)])
for k in ['YY','ZZ']:
    dif=np.array([get('decay',k,f=f)-get('pooled',k,f=f) for f in fam])
    print(k,dif,100*(1-get('decay',k)/get('pooled',k)))
    print('two-four',[round(get('decay',k,g)-get('decay',k,g,s='four'),3) for g in groups])
X=design(C,'two');sens=[]
for scale in [1e-4,1e-3,1e-2]:
    for label,h in features(de,g).items():
        Z=(X[:,:,None]*h[:,None,:]).reshape(len(X),-1)
        for group in groups:
            errors=[]
            for f in fam:
                tr=use&(G!=group)&(F!=f);te=(G==group)&(F==f)
                K=Z[tr]@Z[tr].T
                pred=Z[te]@Z[tr].T@np.linalg.solve(K+scale*np.trace(K)/len(K)*np.eye(len(K)),Y[tr].reshape(56,-1))
                errors.extend(np.sqrt(np.mean((pred.reshape(2,256,2)-Y[te])**2,axis=1)))
            y,z=np.mean(errors,axis=0)
            sens.append(dict(scale=scale,model=label,group=group,cleanYY=y,cleanZZ=z))
            if scale==.001:np.testing.assert_allclose([y,z],[get(label,k,group) for k in ['cleanYY','cleanZZ']],atol=1e-7)
        print(scale,label, np.round([np.mean([v[k] for v in sens[-5:]]) for k in ['cleanYY','cleanZZ']],3))
save('ridge_check.csv',sens)
h=features(de,g)['decay']
Z=(X[:,:,None]*h[:,None,:]).reshape(len(X),-1)[use]
K=Z@Z.T
B=Z.T@np.linalg.solve(K+.001*np.trace(K)/len(K)*np.eye(len(K)),Y[use].reshape(80,-1))
np.savez_compressed(dest/'decay_ridge.npz',coef=B,train_ids=ids[use])
from predict import predict
np.testing.assert_allclose(predict(C[use][0,[0,2]],de[use][0],g[use][0]).ravel(),Z[0]@B,atol=1e-9)
ink='#17354a';teal='#087d7c';orange='#c55431'
fig,axes=plt.subplots(1,3,figsize=(14,5.2))
fig.subplots_adjust(left=.078,right=.97,top=.72,bottom=.26,wspace=.5)
fig.text(.065,.91,'Material conditioning helps on average but misses fast relaxation',weight='bold',size=19,color=ink)
fig.text(.065,.82,'Held-out material and mask family   /   80 pairs   /   Two frames at 25% and 75%   /   Test noise ±0.1% of reference concentration',color=teal,size=11)
labels=['Base','De 0.316','De 3.162','g 0.50','g 0.75']
for ax,k in zip(axes,['YY','ZZ']):
    for i,group in enumerate(groups):
        v=[get(m,k,group) for m in ['pooled','decay']]
        ax.plot(v,[i,i],lw=2,color='#aabac3')
        for num,c,mark,title in zip(v,[orange,teal],['s','o'],['Images only','With decay']):
            ax.scatter(num,i,c=c,s=46,marker=mark,label=title if i==0 else None,zorder=3)
    ax.set(yticks=range(5),yticklabels=labels,ylim=(4.5,-.5),xlabel='Mean paired RMSE (kPa)',xlim=(0,2.8 if k=='YY' else 21))
    ax.grid(axis='x',alpha=.2)
ax=axes[2]
for i,m in enumerate(['pooled','direct','ratio','decay']):
    v=get(m,'YY')
    ax.barh(i,v,height=.57,color=[orange,'#92adb7','#557688',teal][i])
    ax.text(v+.04,i,f'{v:.3f}',va='center',size=9)
ax.set(yticks=range(4),yticklabels=['Images only','De and g','Modulus ratio','Decay terms'],ylim=(3.5,-.5),xlim=(0,2.53),xlabel='Mean YY RMSE (kPa)')
for ax,t in zip(axes,['A   In-plane stress (YY)','B   Out-of-plane stress (ZZ)','C   Feature comparison']):
    ax.set_title(t,loc='left',color=ink,weight='bold',pad=12)
    ax.spines[['top','right']].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
fig.text(.065,.102,'Each test group contains 16 pairs. Base: De = 1, g = 0.25. Other groups vary one parameter at a time. Predictions are field differences at shutoff.',size=9)
for ext in ['png','pdf','svg']:fig.savefig(dest/('conditioned.'+ext),dpi=180)
Image.open(dest/'conditioned.png').resize((1050,390)).save(dest/'preview.png')
