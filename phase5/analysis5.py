import csv,json,numpy as np
def post(base,jobs,testing):
    pix=8 if testing else 16
    mesh,step=(8,16) if testing else (32,800)
    def write(name,rows):
        with (base/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    def read(j):
        d=base/j['id'];s=json.loads((d/'summary.json').read_text())
        assert s['job']==j and s['mass_error']<1e-8
        with np.load(d/'fields.npz') as f:
            v=f['fields'];n=j['n'];k=n//pix
            assert v.shape==(4,n,n,15) and np.isfinite(v).all() and v[...,6].min()>0
            np.testing.assert_allclose(v[...,3:5],v[...,8:10]+v[...,10:12],atol=1e-10,rtol=1e-9)
            if j['kind']=='elastic':assert np.max(abs(v[...,10:12]))<1e-10
            a=v[...,[2,3,4,8,9,10,11]].reshape(4,pix,k,pix,k,7).mean((2,4))
            a[...,1:]*=1000
            return a
    rms=lambda x:float(np.sqrt(np.mean(x*x)))
    pairs={};rows=[];comp=[];conv=[]
    for ja,jb in zip(jobs[::2],jobs[1::2]):
        name=ja['id'][:-1];assert ja['id']==name+'A' and jb['id']==name+'B'
        w=name[-1];kind=ja['kind'];i=ja['family'];n=ja['n'];t=round(1/ja['dt'])
        arr=read(ja)-read(jb)
        if w=='L':assert abs(arr[0]).max()<1e-8
        key=(i,w,kind,n,t);pairs[key]=arr
        for time,v in enumerate(arr,1):
            for h in [1,2]:
                tot,e,r=v[...,h],v[...,h+2],v[...,h+4];cross=float(2*np.mean(e*r))
                assert np.isclose(rms(tot)**2,rms(e)**2+rms(r)**2+cross,rtol=1e-7,atol=1e-8)
                rows.append(dict(pair=name,family=i,window=w,kind=kind,n=n,dt=1/t,time=time/4,
                    component=['YY','ZZ'][h-1],max_gap=float(abs(v[...,0]).max()),total_kPa=rms(tot),
                    equilibrium_kPa=rms(e),relaxing_kPa=rms(r),cross_kPa2=cross))
    for (i,w,kind,n,t),a in pairs.items():
        if n==mesh and t==step:
            b=pairs[i,w,'elastic',mesh,step]
            for h in [1,2]:
                comp.append(dict(family=i,window=w,kind=kind,component=['YY','ZZ'][h-1],
                    terminal_gap=abs(a[-1,...,0]).max(),overlap=abs(a[-1,...,0]).max()<=.002,
                    total_kPa=rms(a[-1,...,h]),elastic_kPa=rms(b[-1,...,h]),
                    field_distance_kPa=rms(a[-1,...,h]-b[-1,...,h]),concentration_distance=rms(a[-1,...,0]-b[-1,...,0])))
        for axis in ['mesh','time']:
            if (axis=='mesh' and t!=step) or (axis=='time' and n!=mesh):continue
            keys=sorted(k for k in pairs if k[:3]==(i,w,kind) and (k[4]==step if axis=='mesh' else k[3]==mesh))
            if len(keys)<2:continue
            for ref in dict.fromkeys([keys[-1],keys[min(len(keys)-1,keys.index((i,w,kind,n,t))+1)]]):
                if ref==(i,w,kind,n,t):continue
                b=pairs[ref]
                for h,field in enumerate(['C','YY','ZZ','eqYY','eqZZ','relYY','relZZ']):
                    change=rms(a[-1,...,h]-b[-1,...,h]);den=rms(b[-1,...,h])
                    conv.append(dict(family=i,window=w,kind=kind,axis=axis,n=n,dt=1/t,ref_n=ref[3],ref_dt=1/ref[4],
                        field=field,change=change,unit='scaled' if h==0 else 'kPa',relative_pct=100*change/den if den>1e-12 else '',
                        threshold_flip=(abs(a[-1,...,0]).max()>.002)!=(abs(b[-1,...,0]).max()>.002)))
    write('branches.csv',rows);write('controls.csv',comp);write('convergence.csv',conv)
    np.savez_compressed(base/'pair_fields.npz',ids=[j['id'][:-1] for j in jobs[::2]],fields=np.stack(list(pairs.values())),channels=['C','YY','ZZ','eqYY','eqZZ','relYY','relZZ'])
    print('Audited pairs',len(pairs),'branch rows',len(rows),'comparisons',len(conv))

