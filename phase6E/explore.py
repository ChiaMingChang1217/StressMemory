from pathlib import Path
s=Path(__file__).with_name('score6.py').read_text(encoding='utf-8')
exec(s.split("print('16 matched")[0].replace('rows=[]','tests=[];rows=[]').replace('    rows.append','    tests.append(rms(h*((1/g-1)/3)-y).mean())\n    rows.append'))
np.testing.assert_allclose(df.hybrid,pd.read_csv(out/'transfer.csv').hybrid)
df['scaled_test']=tests
df['worse_scaled']=df.scaled_test>df.original
df.to_csv(out/'exploratory_ratio.csv',index=False)
print(df.groupby('g').agg({'scaled_test':'mean','worse_scaled':'sum'}))
print(df.groupby(['g','De','window']).scaled_test.mean())
t=pd.read_csv(out/'summary.csv');print(t.id.nunique(),t.mass_error.abs().max())
