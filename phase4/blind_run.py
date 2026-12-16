from blind_cases import *
from blind_score import verify,score
verify()
import subprocess,fcntl,time,shutil,csv,signal
from pathlib import Path
mode=sys.argv[1];limit=int(sys.argv[2]);hours=float(sys.argv[3])
testing=mode=='test'
if testing:
    base=testbase
    jobs=tests

    mode='run'
base.mkdir(exist_ok=True,parents=True)
def valid(j):
    d=base/j['id']
    try:
        s=json.loads((d/'summary.json').read_text())
        if s['job']!=j or not s['mass_error']<1e-8:return False
        if j['audit'] and not (np.isfinite(s['balance']) and (d/'energy.csv').is_file()):return False
        with np.load(d/'fields.npz') as f:
            v=f['fields']
            return v.shape==(4,j['n'],j['n'],8) and np.isfinite(v).all() and v[...,6].min()>0 and np.allclose(f['time'],[.25,.5,.75,1])
    except Exception:return False
def mem():
    return int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable')).split()[1])/1048576
def banner():
    print(base,flush=True)
    print('Smoke test' if testing else '324 cases | 320 new + 4 time checks |',limit,'workers |',hours,'hours')
if mode=='plan':
    banner()
    print('Available memory GiB',round(mem(),2))
    print('Completed',sum(valid(j) for j in jobs));sys.exit()
status=base/'status.txt'
if mode=='status':
    print(status.read_text() if status.exists() else 'Not started');sys.exit()
lock=(base/'.lock').open('a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:sys.exit('Already running. Use -Mode status')
banner()
def dump():
    dest=base/'summary.csv'
    with (base/'temp.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','n','dt','g','De','family','seconds','mass_error','balance','traction_Pa'])
        for i in sorted(done):
            j=jobs[i];s=json.loads((base/j['id']/'summary.json').read_text())
            w.writerow([j[k] for k in ('id','n','dt','g','de','family')]+[s.get(k) for k in ('seconds','mass_error','balance','traction_Pa')])
    try:(base/'temp.csv').replace(dest)
    except PermissionError:print('Close summary.csv to refresh it.')
done={i for i,j in enumerate(jobs) if valid(j)}
if mode=='report':
    dump();print(len(done),'validated')
    if len(done)==len(jobs):score()
    sys.exit()
assert mode=='run'
queue=[i for i in range(len(jobs)) if i not in done]
active={};failed=[];start=time.monotonic();last=0;stop=''
def terminate(p):
    if p.poll() is None:
        p.terminate()
        try:p.wait(timeout=8)
        except subprocess.TimeoutExpired:p.kill();p.wait()
def progress(path):
    try:
        with path.open('rb') as f:
            f.seek(max(0,path.stat().st_size-4000))
            for l in reversed(f.read().splitlines()):
                if l.startswith(b'progress '):return float(l.split()[1])
    except Exception:pass
    return 0.
def display(final=False):
    global last
    now=time.monotonic()
    if not final and now-last<4:return
    last=now
    perc={jobs[i]['id']:progress(path) for i,(p,t,path) in active.items()}
    r=(len(done)+sum(perc.values()))/len(jobs)
    h=int(r*20)
    line=f"[{'#'*h}{'-'*(20-h)}] {r:5.1%} {len(done)}/{len(jobs)} | running {len(active)} | failed {len(failed)} | {(now-start)/3600:.2f}h | {mem():.1f} GiB free"
    details='  '.join(f'{k} {v:.0%}' for k,v in perc.items())
    msg=time.strftime('%Y-%m-%d %H:%M:%S')+'\n'+line+'\n'+details+'\n'+stop+'\n'+str(failed)
    try:status.write_text(msg)
    except PermissionError:pass
    print(line,details,stop,flush=True)
try:
    while active or queue:
        now=time.monotonic()
        for i,(p,t,path) in list(active.items()):
            if now-t>2400:terminate(p)
            if p.poll() is None:continue
            del active[i]
            if p.returncode==0 and valid(jobs[i]):done.add(i)
            else:failed.append(jobs[i]['id'])
            if len(done)%8==0:dump()
        if (base/'pause.flag').exists():stop='Pause requested'
        if now-start>=hours*3600:stop='Time budget reached'
        if shutil.disk_usage(base).free<2*1024**3:stop='Low disk'
        if len(failed)>=3 or (failed and len(done)<8):stop='Inspect failed cases'
        while queue and len(active)<limit and not stop and mem()>1.5:
            if queue[0]>=8 and len(done.intersection(range(8)))<8:
                if not active:stop='Missing diagnostic'
                break
            i=queue.pop(0);j=jobs[i];path=base/(j['id']+'.log')
            with path.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'blind_cases.py'),str(i),'test' if testing else 'run'],stdout=f,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            active[i]=(proc,time.monotonic(),path)
        display()
        if not active and (stop or not queue):break
        time.sleep(2)
except KeyboardInterrupt:
    stop='Interrupted'
finally:
    for p,t,path in active.values():terminate(p)
    active.clear();dump()
    if len(done)==len(jobs):stop='Completed'
    display(True)
if failed:sys.exit(1)
if len(done)==len(jobs):score(testing)


