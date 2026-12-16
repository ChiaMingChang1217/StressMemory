exec(open('fields.py',encoding='utf-8-sig').read().split('lock=np.load')[0])
r=pd.read_csv('error_budget.csv');data=np.load('spatial.npz')
f=plt.figure(figsize=(180/25.4,5.65))
title(f,.018,.946,'a','Out-of-plane stress difference   /   family 105, early exchange')
cm=LinearSegmentedColormap.from_list('signed',['#303880','#558fc5','#f7f7f5','#ec9765','#952833'])
for i,key in enumerate(['main00_105_E','main01_105_E']):
 field=data[key][...,1]
 for j,v in enumerate([*field,field[2]-field[0]]):
  x=.103+.201*j;yy=.695-.209*i
  a=f.add_axes([x,yy,.155,.194]);im=a.imshow(v,cmap=cm,origin='lower',vmin=-85,vmax=85,interpolation='nearest')
  a.axis('off')
  if i==0:a.set_title(['FEM','Images only','With features','Features − FEM'][j],fontsize=7.5)
  if j==0:f.text(.06,yy+.097,'De = '+['0.1','0.2'][i],va='center',rotation=90,weight='bold')
  if j==2:print(key,np.max(abs(field)))
cb=f.colorbar(im,cax=f.add_axes([.895,.49,.016,.397]),ticks=[-85,-40,0,40,85]);cb.outline.set_visible(False);cb.ax.set_title('kPa',size=7)
f.add_artist(Line2D([.018,.982],[.454,.454],color='#c8d4db',lw=.6,transform=f.transFigure))
title(f,.018,.405,'b','Clean-input error   /   early exchange')
title(f,.57,.405,'c','Error from pixel noise')
a=f.add_axes([.085,.116,.407,.24]);b=f.add_axes([.668,.116,.284,.24])
for j,de in enumerate([.1,.2]):
 v=r[(r.De==de)&(r.field=='ZZ')&(r.window=='E')]
 for fam,sub in v.groupby('family'):
  z=sub.sort_values('conditioned').clean_RMS.to_numpy()
  a.plot([j*2.6,j*2.6+1],z,color=[orange,teal][j],lw=.9,marker='o',ms=2.4,alpha=.8)
 av=v.groupby('conditioned').clean_RMS.mean().values
 a.scatter([j*2.6,j*2.6+1],av,marker='D',color=ink,s=17,zorder=5)
 a.text(j*2.6+.5,1.04,'De = '+str(de),transform=a.get_xaxis_transform(),ha='center',fontsize=7)
a.set(yscale='log',xticks=[0,1,2.6,3.6],xticklabels=['Image','+ h','Image','+ h'],ylabel='ZZ RMS (kPa)',xlim=(-.42,4.02))
a.grid(axis='y',alpha=.25)
for j,(n,de,c) in enumerate([(0,.1,gray),(1,.1,orange),(1,.2,teal)]):
 val=r[(r.De==de)&(r.field=='ZZ')&(r.conditioned==n)].noise_RMS.iloc[0]
 b.hlines(2-j,0,val,color=c,lw=2);b.scatter(val,2-j,color=c,s=24)
 b.text(val+.055,2-j,f'{val:.3f}',va='center',size=7)
b.set(yticks=[2,1,0],yticklabels=['Image','+ h, De 0.1','+ h, De 0.2'],xlim=(0,1.43),ylim=(-.55,2.55),xlabel='Noise RMS (kPa)',xticks=[0,.5,1])
f.text(.085,.024,'Image: concentration only     + h: relaxation features added     Diamonds: means over eight families',size=7)
save(f,'02_Residual')

