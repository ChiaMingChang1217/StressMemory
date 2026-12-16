from pathlib import Path
import numpy as np,pandas as pd, hashlib
import matplotlib.pyplot as p,sys
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap as CM
from matplotlib.collections import PolyCollection
root=Path('../../phase4/blind/fb6a6b48c1bc')
assert hashlib.sha256((root.parent/'locked.npz').read_bytes()).hexdigest()=='22845ef9f90989adac3187032fd409404df55d6b6ee0d02e4d6d113c1549edb3'
lock=np.load(root.parent/'locked.npz');W=lock['two_decay']
u=np.load('training.npz');ids=list(u['ids']);assert ids==list(lock['ids'])
X=u['X'];H=u['features'];Y=u['Y_kPa']
np.testing.assert_allclose(u['A']-u['B'],X,atol=1e-12)
Z=(X.reshape(80,256,1)*H[:,None,:]).reshape(80,1024);K=Z@Z.T
np.testing.assert_allclose(Z.T@np.linalg.solve(K+.001*np.trace(K)/80*np.eye(80),Y.reshape(80,512)),W,atol=1e-8)
d=pd.read_csv(root/'paired_effects.csv');assert len(d)==160
row=d.sort_values('ZZ1').iloc[79];key=row.pair
def read(l):
 v=np.load(root/(key+l)/'fields.npz');assert np.allclose(v['time'],[.25,.5,.75,1])
 return v['fields'][...,2:5].reshape(4,16,2,16,2,3).mean((2,4))
v=read('A')-read('B');truth=v[-1,:,:,1:]*1000
x=v[[0,2],:,:,0].reshape(2,8,2,16).mean(2).ravel()
noise=np.random.default_rng(41000+2*row.family+int(key.endswith('L'))).uniform(-.001,.001,(2,500,256))
r=(1/row.g-1)/3;h=np.array([1,r,r*np.exp(-.25/row.De),r*np.exp(-.75/row.De)])
pred=(((x+noise[0]-noise[1])[:,:,None]*h).reshape(500,1024)@W).reshape(500,16,16,2)
err=pred-truth;rmse=np.sqrt(np.mean(err**2,(1,2)))
np.testing.assert_allclose(rmse.mean(0),[row.YY1,row.ZZ1],atol=1e-8)
k=rmse[:,1].argsort()[249]
print(key,k,rmse[k],rmse.mean(0),np.max(abs(err[k]),(0,1)),np.max(abs(truth),(0,1)),np.max(abs(pred[k]),(0,1)))
np.savez_compressed('Fig4_data.npz',pair=key,draw=k,truth=truth,prediction=pred[k],residual=err[k],rmse=rmse,blind_input=x+noise[0,k]-noise[1,k],features=h,training_ids=ids,training_A=u['A'],training_B=u['B'],training_H=H,training_Y=Y)
if 'test' in sys.argv:quit()
exec(open('fig4plot.py',encoding='utf-8-sig').read())
