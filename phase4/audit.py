from cases import *
import csv
sys.path.insert(0,str(ROOT.parent/'phase3'))
from sensitivity import design,target,fit,out
dest=ROOT/'analysis';dest.mkdir(exist_ok=True)
def save(name,rows):
    with (dest/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
audit=[];data={};mass=[];secs=[]
for j in jobs:
    p=base/j['id'];s=json.loads((p/'summary.json').read_text())
    assert s['job']==j and s['mass_error']<1e-8
    mass.append(s['mass_error']);secs.append(s['seconds'])
    n=j['n']
    with np.load(p/'fields.npz') as f:
        v=f['fields']
        assert v.shape==(4,n,n,8) and np.isfinite(v).all() and v[...,6].min()>0 and np.allclose(f['time'],[.25,.5,.75,1])
    if j['audit']:
        t,en,w,l,err,diff,vis,tr=np.loadtxt(p/'energy.csv',delimiter=',',skiprows=1).T
        assert len(t)==s['steps'] and np.all(np.diff(t)>0) and abs(t[-1]-1)<1e-9
        assert min(diff.min(),vis.min())>=-1e-7 and np.allclose(en-w+l,err,atol=1e-6)
        assert np.isclose(max(abs(err))/abs(w[-1]),s['balance']) and np.isclose(max(tr),s['traction_Pa'])
        audit.append(dict(case=j['id'],energy_pct=100*s['balance'],traction_Pa=max(tr),diff_min=min(diff),visc_min=min(vis)))
    else:data[j['id']]=v[:,:,:,2:6].reshape(4,16,2,16,2,4).mean(axis=(2,4))
print(base,len(data),max(mass),sum(secs)/3600)
save('diagnostics.csv',audit)
ids=[k[:-1] for k in data if k.endswith('A')]
D=np.stack([data[k+'A']-data[k+'B'] for k in ids]);Y=target(D)
assert len(ids)==144
np.savez_compressed(dest/'pairs.npz',ids=ids,delta_c=D[...,0],delta_stress_kPa=Y.reshape(-1,16,16,2),time=[.25,.5,.75,1])
model=out/'frozen.npz'
assert hashlib.sha256(model.read_bytes()).hexdigest()=='59236a9e8a8a0bf4282d28b9aa67b65a671ef61232ca5cb05e9036f6c273be0c'
names=['base','fast','slow','soft','stiff']
G=np.array([k.split('_')[0] for k in ids]);F=np.array([int(k.split('_')[1]) for k in ids])
test=F%5==1
def evaluate(B,st,mask,label):
    X=design(D,st)
    U,S,V=np.linalg.svd(B,full_matrices=False)
    r=sum(S>S[0]*1e-12)
    A=U[:,:r]*S[:r];V=V[:r]
    assert np.allclose(A@V,B,atol=1e-8)
    gram=np.stack([V[:,j::2]@V[:,j::2].T for j in (0,1)])
    for i in np.flatnonzero(mask):
        noise=np.random.default_rng(1500+2*F[i]+int(ids[i][-1]=='L')).uniform(-.001,.001,(2,500,256))
        z=(noise[0]-noise[1])@A
        e=(X[i]@B).reshape(256,2)-Y[i]
        q=np.stack([((z@gram[j])*z).sum(1)+2*z@(V[:,j::2]@e[:,j]) for j in (0,1)],1)
        rmse=np.sqrt(np.maximum(0,(q+(e**2).sum(0))/256)).mean(0)
        if i==0:
            full=((X[i]+noise[0]-noise[1])@B).reshape(-1,256,2)
            assert np.allclose(rmse,np.sqrt(np.mean((full-Y[i])**2,axis=1)).mean(0))
        rows.append(dict(model=label,id=ids[i],group=G[i],family=F[i],fourth=F[i]%2==0,strategy=st,YY=rmse[0],ZZ=rmse[1],zeroYY=np.sqrt(np.mean(Y[i,:,0]**2)),zeroZZ=np.sqrt(np.mean(Y[i,:,1]**2))))
rows=[]
with np.load(model) as m:
    for st in ['75','25+75','all']:evaluate(m[st],st,np.ones(len(G),bool),'frozen')
for tag,train in [('three',~test&(G=='base')&(F%2==1)),('mixed',~test&(G=='base')&((F-1)%10<5))]:
    assert train.sum()==32
    for st in ['25+75','all']:evaluate(fit(design(D[train],st),Y[train]),st,test,tag)
save('scores.csv',rows)
summary=[]
for label in ['frozen','three','mixed']:
    for g in ['all_base','three_base','fourth_base']+names:
        for st in ['75','25+75','all']:
            r=[v for v in rows if v['model']==label and v['strategy']==st and v['group']==g.split('_')[-1] and (('_' in g and (g=='all_base' or (g=='fourth_base')==v['fourth'])) or ('_' not in g and v['family']%5==1))]
            if not r:continue
            summary.append(dict(model=label,group=g,strategy=st,pairs=len(r),**{k:np.mean([v[k] for v in r]) for k in ['YY','ZZ','zeroYY','zeroZZ']}))
            if label=='frozen' or st=='25+75' and g=='fourth_base':print(label,g,st,len(r),*[round(summary[-1][k],5) for k in ['YY','ZZ','zeroYY','zeroZZ']])
save('summary.csv',summary)
# Identical training families for the baseline-material and matched-material fits.
rows=[]
for g in names:
    for i in np.unique(F[test]):
        for source in dict.fromkeys(['base',g]):
            keep=(G==source)&test&(F!=i)
            assert keep.sum()==14
            for st in ['75','25+75','all']:
                evaluate(fit(design(D[keep],st),Y[keep]),st,test&(G==g)&(F==i),'fit_'+source)
save('material_folds.csv',rows)
for g in names:
    for source in dict.fromkeys(['base',g]):
        vals=[r for r in rows if r['group']==g and r['model']=='fit_'+source and r['strategy']=='25+75']
        print('matched',g,source,*[round(np.mean([r[k] for r in vals]),5) for k in ['YY','ZZ']])
