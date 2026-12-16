from pathlib import Path
import sys,fcntl,csv
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'phase5'))
import cases5 as c
from cases5 import np,json,hashlib,solve
ROOT=here
assert c.version=='75748f503084'

levels=[100,200,110,125,140,150,175,190]
jobs=[]
for i in range(301,317):
 for num in levels:
  for j in c.expand([(i,'fast',32,800)]):
   name='de%03d'%num
   j.update(kind=name,de=num/1000,id=j['id'].replace('fast',name))
   jobs.append(j)
assert len(set(j['id'] for j in jobs))==512
base=here/'results'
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
