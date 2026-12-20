"""Post hoc RBF support diagnostic; no changes to primary models or scores."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
ROOT=Path(__file__).resolve().parents[1]
d=pd.read_csv(ROOT/'derived/records.csv');f=np.load(ROOT/'derived/features.npz')
s=next(s for s in json.loads((ROOT/'results/split_manifest.json').read_text()) if s['fold']=='S3_0')
params=json.loads((ROOT/'results/chosen_params.json').read_text());tr=np.array(s['train_indices']);te=np.array(s['test_indices'])
rows=[]
for rep in ['raw','normalized']:
    x=f['raw'].copy()
    if rep=='normalized':
        for t in range(2):
            den=np.maximum(f['prefault_rms'][:,t*6:t*6+6],np.array(s['floor'])[t*6:t*6+6])
            x[:,t*28:t*28+24]/=np.tile(den,(1,4))
    c=next(p['parameter'] for p in params if p['fold']=='S3_0' and p['model']=='SVM' and p['representation']==rep)
    model=make_pipeline(StandardScaler(),SVC(C=c,gamma='scale',class_weight='balanced')).fit(x[tr],d.loc[tr,'label'])
    svc=model[-1];xt=model[0].transform(x[te]);maximum_kernel=np.exp(-svc._gamma*cdist(xt,svc.support_vectors_,metric='sqeuclidean').min(axis=1))
    expected=pd.read_csv(ROOT/'results/predictions.csv.gz').query("fold=='S3_0' and model=='SVM' and representation==@rep and condition=='clean'")
    assert np.array_equal(model.predict(x[te]),expected.pred.to_numpy())
    rows.append(dict(representation=rep,C=c,gamma=float(svc._gamma),n_support=int(sum(svc.n_support_)),
        median_max_support_kernel=float(np.median(maximum_kernel)),min_max_support_kernel=float(maximum_kernel.min()),
        max_max_support_kernel=float(maximum_kernel.max()),below_1e_minus12=int((maximum_kernel<1e-12).sum()),n=len(te)))
(ROOT/'results/kernel_diagnostic.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
