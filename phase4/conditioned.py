from cases import *
from pathlib import Path
import csv
dest=ROOT/'analysis'/'conditioned';dest.mkdir(exist_ok=True)
with np.load(dest.parent/'pairs.npz') as data:
    ids=data['ids'];C=data['delta_c'];Y=data['delta_stress_kPa'].reshape(-1,256,2)
G=np.array([i.split('_')[0] for i in ids]);F=np.array([int(i.split('_')[1]) for i in ids])
groups=['base','fast','slow','soft','stiff']
fam=np.array([i for i in np.unique(F) if all(((G==g)&(F==i)).sum()==2 for g in groups)])
use=np.isin(F,fam)
assert len(fam)==8 and use.sum()==80
J={j['id']:j for j in jobs}
for key in ids:
    for p in 'AB':
        assert json.loads((base/(key+p)/'summary.json').read_text())['job']==J[key+p]
de,g=np.array([(J[i+'A']['de'],J[i+'A']['g']) for i in ids]).T
def features(de,g):
    r=(1/g-1)/3
    ones=np.ones_like(de)
    return dict(pooled=ones[:,None],direct=np.column_stack([ones,np.log(de),4*g-1]),
        ratio=np.column_stack([ones,np.log(de),r]),
        decay=np.column_stack([ones,r,r*np.exp(-.25/de),r*np.exp(-.75/de)]))
def design(C,s):
    n=len(C)
    if s=='two':return C[:,[0,2]].reshape(n,2,8,2,16).mean(3).reshape(n,-1)
    if s=='four':return C.reshape(n,4,8,2,8,2).mean((3,5)).reshape(n,-1)
    return C[:,2].reshape(n,-1)
def save(name,rows):
    with (dest/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run():
    rows=[];preds=[];folds=[]
    for s in ['one','two','four']:
        X=design(C,s)
        for group in groups:
            for f in fam:
                train=np.flatnonzero(use&(F!=f)&(G!=group))
                test=np.flatnonzero((F==f)&(G==group))
                assert len(train)==56 and len(test)==2 and not set(G[train])&set(G[test]) and not set(F[train])&set(F[test])
                if s=='two':folds.append(dict(material=group,family=f,test=' '.join(ids[test]),train=' '.join(ids[train])))
                xt=X[train];y=Y[train];xx=xt@xt.T
                yy=np.stack([v@v.T for v in (y[:,:,0],y[:,:,1])])
                tests=[]
                for i in test:
                    rng=np.random.default_rng(1500+2*int(f)+int(ids[i][-1]=='L'))
                    e=rng.uniform(-.001,.001,(2,500,256));noisy=X[i]+e[0]-e[1]
                    tests.append((i,noisy,np.vstack([X[i],noisy])@xt.T))
                for label,H in features(de,g).items():
                    h=H[train];K=xx*(h@h.T)
                    ridge=.001*np.trace(K)/len(train)
                    A=np.linalg.solve(K+ridge*np.eye(len(K)),np.eye(len(K)))
                    for i,noisy,cross in tests:
                        W=(cross*(H[i]@h.T))@A
                        err=W[0]@y.reshape(len(y),-1)-Y[i].ravel()
                        norm=(Y[i]**2).sum(0)
                        sq=np.column_stack([((W@yy[k])*W).sum(1)-2*W@(y[:,:,k]@Y[i,:,k])+norm[k] for k in range(2)])
                        scores=np.sqrt(np.maximum(0,sq)/256)
                        if s=='two' and group=='fast' and f==1:
                            phi=lambda x,h:(x[:,:,None]*h[:,None,:]).reshape(len(x),-1)
                            Xtr=phi(xt,h)
                            coef=Xtr.T@np.linalg.solve(K+ridge*np.eye(len(K)),y.reshape(len(y),-1))
                            direct=(phi(noisy[:3],np.tile(H[i],(3,1)))@coef).reshape(3,256,2)
                            np.testing.assert_allclose(scores[1:4],np.sqrt(np.mean((direct-Y[i])**2,axis=1)),atol=1e-7)
                        rows.append(dict(id=ids[i],material=group,family=f,De=de[i],g=g[i],schedule=s,model=label,
                            YY=scores[1:,0].mean(),ZZ=scores[1:,1].mean(),cleanYY=scores[0,0],cleanZZ=scores[0,1],
                            zeroYY=np.sqrt(norm[0]/256),zeroZZ=np.sqrt(norm[1]/256)))
                        if s=='two':preds.append((ids[i],label,err.reshape(16,16,2)))
    save('folds.csv',folds);save('scores.csv',rows)
    np.savez_compressed(dest/'clean_residuals.npz',ids=[r[0] for r in preds],models=[r[1] for r in preds],errors=[r[2] for r in preds])
    summary=[]
    for s in ['two','one','four']:
        for group in ['all']+groups:
            for label in features(de,g):
                r=[v for v in rows if v['model']==label and v['schedule']==s and (group=='all' or v['material']==group)]
                assert len(r)==(80 if group=='all' else 16)
                summary.append(dict(schedule=s,material=group,model=label,**{k:np.mean([z[k] for z in r]) for k in ['YY','ZZ','zeroYY','zeroZZ']}))
                if s=='two' or group=='all':print(s,group,label,*[round(summary[-1][k],4) for k in ['YY','ZZ']])
    save('summary.csv',summary)
if __name__=='__main__':run()
