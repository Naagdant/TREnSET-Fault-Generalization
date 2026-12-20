"""Check stored splits/metrics and refit the four retained forests exactly."""
from pathlib import Path
import json
import numpy as np,pandas as pd,joblib
from sklearn.base import clone
from sklearn.metrics import f1_score,balanced_accuracy_score,accuracy_score
ROOT=Path(__file__).resolve().parents[1]
d=pd.read_csv(ROOT/'results/records_with_groups.csv');f=np.load(ROOT/'derived/features.npz')
m=pd.read_csv(ROOT/'results/metrics.csv');p=pd.read_csv(ROOT/'results/predictions.csv.gz')
splits=json.loads((ROOT/'results/split_manifest.json').read_text())
assert len(splits)==59 and len(m)==59*3*2*2
for s in splits:
    tr=d.loc[s['train_indices']];te=d.loc[s['test_indices']];paired=d.loc[s['paired_indices']]
    assert not set(tr.group)&set(te.group)
    assert not set(tr.source_sha256)&set(te.source_sha256)
    assert set(te.label)==set(d.label)
    assert np.all(te.case.to_numpy()==paired.case.to_numpy())
    assert np.all(te.topology.to_numpy()==paired.topology.to_numpy())
    if s['protocol']=='location_holdout':assert not set(tr.point)&set(te.point)
    if s['protocol']=='scenario_holdout':assert not set(tr.topology)&set(te.topology)
keys=['protocol','fold','representation','model','condition']
checked=0
for key,sub in p.groupby(keys):
    row=m.set_index(keys).loc[key]
    assert len(sub)==row.n
    for name,result in [('macro_f1',f1_score(sub.true,sub.pred,average='macro')),
                        ('balanced_accuracy',balanced_accuracy_score(sub.true,sub.pred)),
                        ('accuracy',accuracy_score(sub.true,sub.pred))]:
        assert np.isclose(result,row[name],atol=1e-12), (key,name)
    checked+=1
refits=[]
for path in sorted((ROOT/'results/models').glob('*.joblib')):
    b=joblib.load(path);tr=b['train'];te=b['test'];x=f['raw'].copy()
    if b['representation']=='normalized':
        assert np.allclose(b['floor'],np.maximum(.01*np.median(f['prefault_rms'][tr],axis=0),1e-8))
        for terminal in range(2):
            den=np.maximum(f['prefault_rms'][:,terminal*6:terminal*6+6],b['floor'][terminal*6:terminal*6+6])
            x[:,terminal*28:terminal*28+24]/=np.tile(den,(1,4))
    new=clone(b['model']).fit(x[tr],d.loc[tr,'label'])
    max_error=float(np.abs(new.predict_proba(x[te])-b['model'].predict_proba(x[te])).max())
    assert max_error==0
    refits.append(dict(file=path.name,prediction_probabilities_exact=True,max_error=max_error))
report=dict(split_checks=len(splits),metric_groups_recomputed=checked,retained_forest_refits=refits,
    primary_class_counts=d[~d.asymmetric].drop_duplicates('source_sha256').label.value_counts().to_dict(),
    outcome='PASS for the named deterministic checks; not a certificate of data authenticity or field generalization')
(ROOT/'results/validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
