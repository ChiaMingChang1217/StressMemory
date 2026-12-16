from pathlib import Path
import sys,fcntl,csv
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'phase5'))
import cases5 as c
from cases5 import np,json,hashlib,solve
ROOT=here
assert c.version=='75748f503084'

jobs=[]
for i in range(301,305):
 for num in [100,200]:
  for g in [.375,.625]:
   for j in c.expand([(i,'fast',32,800)]):
    key=f'de{num}'
    name=key+f'g{int(g*1000)}'
    stem=j['id'].replace('fast',key)
    ref=json.loads((here.parent/'phase6B/results'/stem/'summary.json').read_text())['job']
    j.update(kind=key,id=stem,de=num/1000)
    assert j==ref,stem
    j.update(kind=name,id=stem.replace(key,name),g=g)
    jobs.append(j)
assert len(set(j['id'] for j in jobs))==len(jobs)==64
base=here/'results'
def post(base,jobs,testing):
    (base/'validated.txt').write_text('64')
if __name__=='__main__':
    j=jobs[int(sys.argv[1])]
    solve(j,base/j['id'])
