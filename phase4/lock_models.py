from conditioned import *
from blind_cases import home,jobs as blind_jobs
assert not set(F)&{j['family'] for j in blind_jobs}
assert not set(zip(de,g))&{(j['de'],j['g']) for j in blind_jobs}
models={}
for s in ['one','two','four']:
    X=design(C,s)
    for label,h in features(de,g).items():
        if label not in ('pooled','decay'):continue
        Z=(X[:,:,None]*h[:,None,:]).reshape(len(X),-1)[use]
        K=Z@Z.T
        B=Z.T@np.linalg.solve(K+.001*np.trace(K)/len(K)*np.eye(len(K)),Y[use].reshape(80,-1))
        if s=='two' and label=='decay':
            with np.load(dest/'decay_ridge.npz') as old:
                assert np.array_equal(old['train_ids'],ids[use])
                np.testing.assert_allclose(B,old['coef'],atol=1e-9)
                B=old['coef']
        models[s+'_'+label]=B
with (home/'locked.npz').open('xb') as f:np.savez_compressed(f,**models,ids=ids[use])
print(hashlib.sha256((home/'locked.npz').read_bytes()).hexdigest())
