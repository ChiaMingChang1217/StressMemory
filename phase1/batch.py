from pathlib import Path
import csv, json, math, time, sys, hashlib, itertools
import numpy as np
ROOT=Path(__file__).resolve().parent
PROTO=ROOT.parent/'protocols.csv'
def schedules():
    with PROTO.open() as f:
        rows=list(csv.DictReader(f))
    out={'C':[(1.,1.),(6.,0.)]}
    for key in 'AB':
        js=[float(r[key]) for r in rows]
        if len(js)!=4 or min(js)<0 or abs(sum(js)-4)>1e-12 or js[-1]!=1:
            raise ValueError('Invalid protocol')
        out[key]=[((i+1)/4,j) for i,j in enumerate(js)]+[(6.,0.)]
    return out
P=schedules()
DE=[1/math.pi**2,math.sqrt(.1),1.]
LEVELS=[(48,.005),(96,.0025)]
def cases():
    for i,on,l,p in itertools.product(range(3),[True,False],range(2),'ABC'):
        yield f'd{i}_on{int(on)}_L{l}_{p}',(*LEVELS[l],on,.25,DE[i],P[p])
def signature():
    return hashlib.sha256(b''.join(f.read_bytes() for f in [ROOT/'film.py',Path(__file__),PROTO,ROOT/'reference.json'])).hexdigest()
BASE=ROOT/'results'/signature()[:16]
def solve(name,args):
    import film
    if film.MPI.COMM_WORLD.size!=1: raise RuntimeError('Serial only')
    folder=BASE/name
    marker=folder/'verified.json'
    if all((folder/f).exists() for f in ['verified.json','fields.npz','summary.json','history.csv']):
        if json.loads(marker.read_text())['version']==film.dolfinx.__version__:
            print('Resume',name);return
        raise RuntimeError('Changed DOLFINx version')
    start=time.monotonic()
    film.run(*args,folder)
    s=json.loads((folder/'summary.json').read_text())
    if not(s['mass_error']<1e-8 and s['min_stretch']>0): raise RuntimeError(name)
    with np.load(folder/'fields.npz') as fields:
        if not all(np.isfinite(fields[k]).all() for k in fields): raise RuntimeError(name)
        for t,_ in args[-1]:
            if not np.any(abs(fields['time']-t)<1e-10): raise RuntimeError('Missing endpoint')
    if name=='reference':
        ref=json.loads((ROOT/'reference.json').read_text())
        for key in ['H','S','steps','energy_balance_relative']:
            if not math.isclose(s[key],ref[key],rel_tol=1e-6):raise RuntimeError(key)
    marker.write_text(json.dumps(dict(version=s['dolfinx'],seconds=time.monotonic()-start,signature=signature())))
def main(mode):
    print(BASE,flush=True)
    if mode=='plan':
        with (ROOT/'cases.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['case','n','dtmax','on','g','De','schedule'])
            for name,args in cases(): w.writerow([name,*args])
        return
    if mode not in ('check','run','analyze'): raise ValueError(mode)
    if mode!='analyze':
        solve('reference',(24,.005,True,.5,1.,P['C']))
        for p in 'AB':solve('smoke_'+p,(12,.04,True,.25,1.,P[p]))
        if mode=='check':return
        for i,(name,args) in enumerate(cases(),1):
            print(f'{i}/36 {name}',flush=True);solve(name,args)
    from analyze import report
    report(BASE,list(cases()))
if __name__=='__main__':main(sys.argv[1])
