from pathlib import Path
import sys,fcntl,csv
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'phase5'))
import cases5 as c
from cases5 import np,json,hashlib,solve
ROOT=here
assert c.version=='75748f503084'

jobs=[]
for n,cap in [(32,1600),(32,3200),(48,800),(64,800)]:
 for i,num in [(204,200),(301,150),(302,200)]:
  for j in c.expand([(i,'fast',n,cap)]):
   name='de%03d'%num
   j.update(kind=name,de=num/1000,id=j['id'].replace('fast',name))
   old=here.parent/('phase5/night_check/results' if i==204 else 'phase6B/results')
   stem=('mid' if i==204 else name)+f'_{i}_32_800_'+j['id'][-2:]
   ref=json.loads((old/stem/'summary.json').read_text())['job']
   for key in ('coef','g','de','family'):assert ref[key]==j[key],(key,stem)
   jobs.append(j)
assert len(set(j['id'] for j in jobs))==48
base=here/'results'
def post(base,jobs,testing):
    (base/'validated.txt').write_text('48')
if __name__=='__main__':
    j=jobs[int(sys.argv[1])]
    solve(j,base/j['id'])
