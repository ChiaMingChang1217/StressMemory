from blind_cases import *
def verify():
    assert hashlib.sha256((home/'locked.npz').read_bytes()).hexdigest()=='22845ef9f90989adac3187032fd409404df55d6b6ee0d02e4d6d113c1549edb3'
    assert json.loads((home/'jobs.json').read_text())==jobs
def write(root,name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def images(c,s):
    if s=='one':return c[2].ravel()
    if s=='two':return c[[0,2]].reshape(2,8,2,16).mean(2).ravel()
    return c.reshape(4,8,2,8,2).mean((2,4)).ravel()
def score(test=False):
    verify()
    root=testbase if test else base
    rows=[];checks=[];ref={}
    with np.load(home/'locked.npz') as f:
        models={k:f[k] for k in f.files if k!='ids'}
    for j in (tests if test else jobs):
        d=root/j['id'];n=j['n']
        info=json.loads((d/'summary.json').read_text())
        assert info['job']==j and info['mass_error']<1e-8
        with np.load(d/'fields.npz') as f:
            v=f['fields']
            assert v.shape==(4,n,n,8) and np.isfinite(v).all() and v[...,6].min()>0 and np.allclose(f['time'],[.25,.5,.75,1])
            v=v[:,:,:,2:5].reshape(4,16,n//16,16,n//16,3).mean((2,4))
        if j['id'][-1]=='A':
            a=v;continue
        pair=j['id'][:-1];diff=a-v
        if pair.endswith('L'):assert abs(diff[0]).max()<1e-8
        if pair.startswith('main00_101'):ref[pair[-1]]=diff
        if pair.startswith('fine'):
            rms=lambda z:np.sqrt(np.mean(z[-1]**2,axis=(0,1)))
            r=ref[pair[-1]]
            for k,x,y in zip(['C','YY','ZZ'],rms(diff-r),rms(r)):
                checks.append(dict(pair=pair,field=k,change=x,relative_pct=100*x/y))
            continue
        target=diff[-1,:,:,1:].reshape(256,2)*1000
        rng=np.random.default_rng(41000+2*j['family']+int(pair.endswith('L')))
        e=rng.uniform(-.001,.001,(2,500,256))
        u=rng.uniform(-1,1,(500,2))
        for name,coef in models.items():
            s,label=name.split('_')
            x=images(diff[...,0],s)+e[0]-e[1]
            for eps in ([0,.05,.10] if name=='two_decay' else [0]):
                de=j['de']*(1+eps*u[:,0]);g=j['g']*(1+eps*u[:,1])
                r=(1/g-1)/3
                h=np.column_stack([np.ones(500),r,r*np.exp(-.25/de),r*np.exp(-.75/de)]) if label=='decay' else np.ones((500,1))
                pred=(x[:,:,None]*h[:,None,:]).reshape(500,-1)@coef
                err=np.sqrt(np.mean((pred.reshape(500,256,2)-target)**2,axis=1)).mean(0)
                assert np.isfinite(err).all()
                rows.append(dict(pair=pair,group=j['group'],De=j['de'],g=j['g'],family=j['family'],model=name,param_noise=eps,YY_kPa=err[0],ZZ_kPa=err[1]))
    assert len(rows)==(16 if test else 1280)
    write(root,'scores.csv',rows)
    if checks:write(root,'time_check.csv',checks)
    agg=[]
    for de,g in sorted(set((r['De'],r['g']) for r in rows)):
        block=[r for r in rows if r['De']==de and r['g']==g and r['param_noise']==0]
        def avg(m,k):return np.mean([r[k+'_kPa'] for r in block if r['model']==m])
        agg.append(dict(De=de,g=g,pairs=len(block)//6,**{m+'_'+k:avg(m,k) for m in models for k in ['YY','ZZ']}))
    write(root,'by_material.csv',agg)
    print('Scored',len(rows),'rows in',root,flush=True)
