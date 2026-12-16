import subprocess,sys,time,pathlib
from cases import *
procs=[]
for i in [0,8,12,20]:
    f=open(ROOT/f'test{i}.log','w')
    procs.append(subprocess.Popen([sys.executable,'-u','cases.py',str(i),sys.argv[1]],stdout=f,stderr=subprocess.STDOUT))
while any(p.poll() is None for p in procs):
    avail=int(next(l for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable')).split()[1])
    print(round(avail/1048576,2),'GiB free',flush=True)
    time.sleep(3)
print([p.wait() for p in procs])

