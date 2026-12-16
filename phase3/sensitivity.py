import pilot_model as early,timing_model as late
import numpy as np,json,csv
out=late.folder()/'comparison'
def read(mod,k,level):
    pair=[]
    for letter in 'AB':
        p=mod.folder()/'production'/f'{k}_{level}_{letter}'
        s=json.loads((p/'summary.json').read_text())
        assert (s['nx'],s['ny'],s['protocol'],s['dt'],s['coefficients'])==(32,32,k+letter,.00125 if level=='fine' else .0025,mod.schedule(k+letter).tolist())
        assert s['mass_error']<1e-8
        with np.load(p/'fields.npz') as f:
            v=f['fields']
            assert np.allclose(f['time'],[.25,.5,.75,1]) and v.shape==(4,32,32,8) and np.isfinite(v).all() and v[...,6].min()>0
            pair.append(v[:,:,:,2:6].reshape(4,16,2,16,2,4).mean(axis=(2,4)))
    return pair[0]-pair[1]
def design(d,name):
    c=d[...,0];n=len(c)
    if name=='25+75':return c[:,[0,2]].reshape(n,2,8,2,16).mean(3).reshape(n,256)
    if name=='all':return c.reshape(n,4,8,2,8,2).mean((3,5)).reshape(n,256)
    return c[:,int(name)//25-1].reshape(n,256)
def target(d):return d[:,-1,:,:,1:3].reshape(len(d),256,2)*1000
def fit(x,y):
    gram=x@x.T
    return x.T@np.linalg.solve(gram+.001*np.trace(gram)/len(x)*np.eye(len(x)),y.reshape(len(x),-1))
def score(x,y,b,e):
    pred=((x+e)@b).reshape(-1,256,2)
    return np.sqrt(np.mean((pred-y)**2,axis=1)).mean(axis=0)
def training():return np.stack([read(m,k,'main') for m,keys in [(early,'123456'),(late,'abcdef')] for k in keys])
if __name__=='__main__':
    D=training();Y=target(D)
    rows=[]
    for i,k in enumerate('12ab'):
        ix=[0,1,6,7][i];keep=np.arange(12)%6!=ix%6
        fine=read(early if i<2 else late,k,'fine')[None]
        z=target(fine)[0]
        noise=np.random.default_rng(42+i).uniform(-.001,.001,(2,500,256))
        for name in ['75','25+75','all']:
            X=design(D,name);b=fit(X[keep],Y[keep])
            row=dict(pair=k,frames=name)
            for label,x,y in [('base',X[ix],Y[ix]),('label_only',X[ix],z),('fine',design(fine,name)[0],z)]:
                for key,v in zip(['YY','ZZ'],score(x,y,b,noise[0]-noise[1])):row[label+'_'+key]=v
            rows.append(row)
            if i>=2:print(k,name,np.round(list(row.values())[2:],4))
    with (out/'sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for name in ['75','25+75','all']:
        print(name,[round(np.mean([r[key] for r in rows if r['frames']==name]),4) for key in list(rows[0])[2:]])
