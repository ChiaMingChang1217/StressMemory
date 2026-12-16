from pulse import *
import json
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
def infer(images,de,g=.25):
 """Return ZZ gap in kPa. Input [...,2,8,16] normalized A-B, 25% then 75%."""
 x=np.asarray(images,dtype=float)
 if x.shape[-3:]!=(2,8,16) or not np.isfinite(x).all() or de<=0 or not 0<g<=1:raise ValueError('Invalid input')
 x=x.reshape(-1,256)
 with np.load('candidate.npz') as m:p=x@operator(m['W'],de,g)
 if .1<=de<=.2 and g==.25:
  with np.load('pulse.npz') as b:p=scaled(p,pulse(x,de,list(zip(b['B'],b['norm']))))
 return p.reshape((*np.shape(images)[:-3],16,16))
if __name__=='__main__':
 d=pd.read_csv('retrospective.csv');c=pd.read_csv('extrapolation.csv')
 assert d.shape[0]==96 and c.shape[0]==16
 print(d.loc[d.hybrid>=d.raw,['family','De','window','raw','hybrid']]);print(d.groupby(['De','window']).hybrid.mean())
 for de in [.1,.2,.316228,1]:
  v=infer(data['X'],de);assert v.shape==(80,16,16) and np.isfinite(v).all()
  if de>.2:np.testing.assert_allclose(v.reshape(80,256),X@operator(np.load('candidate.npz')['W'],de,.25))
 for f in [101,205]:
  for w in 'EL':
   for de in [.1,.2]:
    def rd(l):
     path=Path('../phase4/blind/fb6a6b48c1bc')/f'main0{int(de==.2)}_{f}_{w}{l}' if f<200 else Path('../phase5/night_check/results')/(('fast' if de==.1 else 'mid')+f'_{f}_32_800_{w}{l}')
     return np.load(path/'fields.npz')['fields'].reshape(4,16,2,16,2,-1).mean((2,4))
    v=rd('A')-rd('B');xx=v[[0,2],:,:,2].reshape(2,8,2,16).mean(2).ravel()+noise(f,w)
    e=rms(infer(xx.reshape(500,2,8,16),de).reshape(500,256)-v[-1,:,:,4].ravel()*1000).mean()
    np.testing.assert_allclose(e,d[(d.family==f)&(d.window==w)&(d.De==de)].hybrid.iloc[0],atol=1e-9)
 names=['model.py','pulse.py','evaluate.py','release.py','candidate.npz','pulse.npz','retrospective.csv','extrapolation.csv']
 manifest={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in names}
 dest=Path('v1_hashes.json')
 if dest.exists():assert json.loads(dest.read_text())==manifest
 else:dest.write_text(json.dumps(manifest,indent=2))
 ink='#132e45';mut='#486373';teal='#007f79';org='#c95323';purple='#6747a0'
 plt.rcParams.update({'font.family':'Arial','font.size':7.5,'pdf.fonttype':42,'text.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':ink})
 f=plt.figure(figsize=(7.087,5.26))
 def title(x,y,k,l):
  f.text(x,y,k,size=12,color=teal,weight='bold');f.text(x+.034,y,l,size=9,weight='bold')
 title(.02,.947,'a','ZZ stress reconstruction on previously analysed families')
 f.text(.98,.948,'24 families   /   500 draws per pair',ha='right',color=mut)
 for i,((de,w),v) in enumerate(d.groupby(['De','window'])):
  a=f.add_axes([.08+.231*i,.57,.193,.262])
  a.set_yscale('log');a.set_ylim(.035,115);a.set_xlim(-.27,1.27)
  a.set_title(f'De = {de}   /   '+('Early' if w=='E' else 'Late'),weight='bold',fontsize=8)
  for r in v.itertuples():
   co=teal if r.hybrid<r.raw else org
   a.plot([0,1],[r.raw,r.hybrid],c=co,alpha=.6,lw=.7,marker='o',ms=2.3)
  a.plot([0,1],[v.raw.mean(),v.hybrid.mean()],color=ink,marker='D',ms=4,lw=1.7)
  a.set_xticks([0,1],['Original','Hybrid']);a.set_yticks([.1,1,10,100],['0.1','1','10','100'] if i==0 else []);a.minorticks_off()
  a.tick_params(length=2,colors=mut,pad=2)
  if i==0:a.set_ylabel('Mean RMSE (kPa)')
  f.text(.176+.231*i,.485,f'{v.raw.mean():.2f}  →  {v.hybrid.mean():.2f} kPa',ha='center',weight='bold')
 for j,(co,lab) in enumerate([(teal,'Lower error'),(org,'Higher error'),(ink,'Group mean')]):
  x=.25+.19*j;f.add_artist(Line2D([x,x+.025],[.438,.438],color=co,lw=2,transform=f.transFigure));f.text(x+.034,.43,lab)
 title(.02,.36,'b','Mean error across 96 pairs')
 title(.515,.36,'c','Joint family and De holdout')
 for j,df in enumerate([d,c]):
  a=f.add_axes([.131+.49*j,.113,.31,.209])
  cols=['raw','envelope','pulse','hybrid']
  for l,col in enumerate(cols):
   z=df[col].mean();a.barh(3-l,z,color=[mut,'#a1b9c6',purple,teal][l],height=.62)
   a.text(z+.25,3-l,f'{z:.2f}',va='center',size=7.3)
  a.set(xlim=(0,15.5),yticks=[3,2,1,0],yticklabels=['Original','Envelope','Pulse','Hybrid'],xlabel='Mean RMSE (kPa)')
  a.tick_params(length=2,colors=mut,pad=2)
 f.text(.5,.013,'Panel c excludes one family and all De = 0.316228 cases from fitting in each fold (8 families, 16 pairs).',ha='center',color=mut)
 for ext in ['jpg','pdf','tif']:f.savefig('Phase6C.'+ext,dpi=136 if ext=='jpg' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}))

