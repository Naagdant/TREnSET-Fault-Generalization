"""Exploratory floor ablation after observing the predeclared S3 failure.

Keep split and hyperparameter choice fixed; never select a winning floor for
the primary table. This diagnostic does not replace the original experiment.
"""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score,balanced_accuracy_score
ROOT=Path(__file__).resolve().parents[1]
d=pd.read_csv(ROOT/'derived/records.csv');f=np.load(ROOT/'derived/features.npz')
params=json.loads((ROOT/'results/chosen_params.json').read_text())
splits=json.loads((ROOT/'results/split_manifest.json').read_text())
rows=[]
for s in splits:
    if s['protocol']!='scenario_holdout' or not s['fold'].startswith('S3_'):continue
    tr=np.array(s['train_indices']);te=np.array(s['test_indices'])
    for fraction in [.001,.01,.1,1.]:
        floor=np.maximum(fraction*np.median(f['prefault_rms'][tr],axis=0),1e-8)
        def x(ids):
            z=f['raw'][ids].copy()
            for terminal in range(2):
                den=np.maximum(f['prefault_rms'][ids,terminal*6:terminal*6+6],floor[terminal*6:terminal*6+6])
                z[:,terminal*28:terminal*28+24]/=np.tile(den,(1,4))
            return z
        for name in ['RF','SVM']:
            selected=next(p['parameter'] for p in params if p['fold']==s['fold'] and p['model']==name and p['representation']=='normalized')
            model=RandomForestClassifier(n_estimators=96,min_samples_leaf=selected,class_weight='balanced',random_state=s['seed'],n_jobs=2) if name=='RF' else make_pipeline(StandardScaler(),SVC(C=selected,gamma='scale',class_weight='balanced'))
            model.fit(x(tr),d.loc[tr,'label']);yp=model.predict(x(te))
            rows.append(dict(fold=s['fold'],model=name,floor_fraction=fraction,macro_f1=f1_score(d.loc[te,'label'],yp,average='macro'),
                balanced_accuracy=balanced_accuracy_score(d.loc[te,'label'],yp),predicted_classes=','.join(sorted(set(yp)))))
pd.DataFrame(rows).to_csv(ROOT/'results/floor_sensitivity.csv',index=False)
print(pd.DataFrame(rows).groupby(['floor_fraction','model']).macro_f1.median().to_string())
