from pathlib import Path
import sys,fcntl,csv
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import cases5 as c
from cases5 import np,json,hashlib,solve
ROOT=here
assert c.version=='75748f503084'
def series(i,k):
    for j in c.expand([(i,'fast' if k=='mid' else k,32,800)]):
        if k=='mid':
            j.update(kind=k,de=.2,id=j['id'].replace('fast','mid'))
        yield j
jobs=[j for i in range(201,217) for k in ['fast','mid','base','slow'] for j in series(i,k)]
assert len(set(j['id'] for j in jobs))==256
base=here/'results'
def gate():
    base.mkdir(exist_ok=True)
    f=(here/'waiting.lock').open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    g=(c.base/'.lock').open('a')
    print('Waiting for Phase 5 completion',flush=True)
    while True:
        fcntl.flock(g,fcntl.LOCK_EX)
        status=(c.base/'status.txt').read_text().splitlines()
        if 'Completed' in status and '192/192' in status[1] and 'failed 0' in status[1]:break
        if 'Time budget reached' not in status:sys.exit('Phase 5 incomplete. Inspect status.')
        fcntl.flock(g,fcntl.LOCK_UN)
        import time
        time.sleep(30)
    if (c.base/'pause.flag').exists():sys.exit('Paused')
    return f,g
def post(base,jobs,testing):
    rows=[]
    for j in jobs[::2]:
        def read(l):
            with np.load(base/(j['id'][:-1]+l)/'fields.npz') as z:
                return z['fields'][-1].reshape(16,2,16,2,15).mean((1,3))
        v=(read('A')-read('B'))*1000
        for h,label in enumerate(['YY','ZZ']):
            x,y=v[...,8+h],v[...,10+h]
            cross=2*np.mean(x*y)
            rows.append([j['family'],j['de'],j['id'][-2],label,cross,np.sqrt(np.mean(v[...,3+h]**2)), -cross/(np.mean(x*x+y*y))])
    with (base/'branches.csv').open('w',newline='') as out:
        w=csv.writer(out);w.writerow(['family','De','window','component','cross_kPa2','rms_kPa','cancellation_fraction']);w.writerows(rows)
if __name__=='__main__':
    j=jobs[int(sys.argv[1])]
    solve(j,base/j['id'])
