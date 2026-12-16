import numpy as np,pandas as pd,json
from pathlib import Path
base=Path('../../phase5/results/75748f503084')
rms=lambda a:np.sqrt((a*a).mean((0,1)))
rows=[]
for k in ['fast_101','base_24']:
 for w in 'EL':
  def load(n,t):
   def read(l):
    p=base/f'{k}_{n}_{t}_{w}{l}'
    if not (p/'summary.json').exists():raise FileNotFoundError
    assert json.loads((p/'summary.json').read_text())['mass_error']<1e-8
    a=np.load(p/'fields.npz')['fields'][-1]
    return a.reshape(16,n//16,16,n//16,15).mean((1,3))
   a=read('A')-read('B');x=a[...,8:10];y=a[...,10:12]
   np.testing.assert_allclose(a[...,3:5],x+y,atol=1e-10)
   return a[...,3:5]*1000,abs(a[...,2]).max()*100,-2*(x*y).mean((0,1))/(rms(x)**2+rms(y)**2)
  for n,t,m,u in [(16,800,32,800),(32,800,48,800),(48,800,64,800),(32,800,64,800),(32,400,32,800),(32,800,32,1600),(32,1600,32,3200)]:
   try:a,g,c=load(n,t);b,h,d=load(m,u)
   except FileNotFoundError:continue
   rows.append([k,w,f'{n}-{m}' if n!=m else f'{t}-{u}',*rms(a-b),*(100*rms(a-b)/rms(b)),g,h,*c,*d])
df=pd.DataFrame(rows,columns='case w compare YY_kPa ZZ_kPa YY_pct ZZ_pct gap1_pct gap2_pct Cyy1 Czz1 Cyy2 Czz2'.split());df.to_csv('mesh_check.csv',index=False);print(df.round(5).to_string(index=False))
