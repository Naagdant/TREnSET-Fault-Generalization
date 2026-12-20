"""CPU benchmark with exact-waveform alias groups and training-only selection."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ['OMP_NUM_THREADS']='2'
import json,time
import numpy as np
import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score,balanced_accuracy_score,accuracy_score,recall_score

out=ROOT/'results';out.mkdir(exist_ok=True)
(out/'models').mkdir(exist_ok=True)
d=pd.read_csv(ROOT/'derived/records.csv'); f=np.load(ROOT/'derived/features.npz')
raw=f['raw']; refs=f['prefault_rms']; labels=sorted(d.label.unique())
assert raw.shape==(len(d),56) and np.isfinite(raw).all()
parent={c:c for c in d.case.unique()}
def find(x):
    while parent[x]!=x:
        parent[x]=parent[parent[x]];x=parent[x]
    return x
for _,g in d.groupby('source_sha256'):
    cases=list(g.case.unique())
    assert g.label.nunique()==1
    for c in cases[1:]:parent[find(c)]=find(cases[0])
d['group']=d.case.map(find)
# Keep the earliest physical representative for identical clean waveforms.
clean=d[~d.asymmetric].drop_duplicates('source_sha256').copy()
assert clean.groupby('group').label.nunique().max()==1
assert clean.groupby('group').point.nunique().max()==1
groups=clean.drop_duplicates('group').set_index('group')
asym_index={(r.case,r.topology):i for i,r in d[d.asymmetric].iterrows()}

def partition(gs,seed,fraction=.2):
    a,b=train_test_split(np.array(sorted(gs)),test_size=fraction,random_state=seed,
                         stratify=groups.loc[sorted(gs),'label'])
    return set(a),set(b)

def rows(gs,domains=None):
    mask=clean.group.isin(gs)
    if domains is not None:mask &= clean.topology.isin(domains)
    return clean.index[mask].to_numpy(dtype=int)

splits=[]
for seed in range(20):
    train_g,test_g=partition(groups.index,seed)
    splits.append(('grouped_random',f'random_{seed}',seed,rows(train_g),rows(test_g)))
for point in sorted(clean.point.unique()):
    test_g=set(groups.index[groups.point.eq(point)])
    train_g=set(groups.index)-test_g
    for seed in range(3):splits.append(('location_holdout',f'{point}_{seed}',seed,rows(train_g),rows(test_g)))
for dom in ['S1','S2','S3']:
    for seed in range(3):
        train_g,test_g=partition(groups.index,seed)
        splits.append(('scenario_holdout',f'{dom}_{seed}',seed,rows(train_g,[x for x in ['S1','S2','S3'] if x!=dom]),rows(test_g,[dom])))

def make_x(ix,rep,floor):
    x=raw[ix].copy()
    if rep=='normalized':
        for t in range(2):
            den=np.maximum(refs[ix,t*6:(t+1)*6],floor[t*6:(t+1)*6])
            x[:,t*28:t*28+24]/=np.tile(den,(1,4))
    assert np.isfinite(x).all()
    return x

def create(name,p,seed):
    if name=='DT':return DecisionTreeClassifier(min_samples_leaf=p,class_weight='balanced',random_state=seed)
    if name=='RF':return RandomForestClassifier(n_estimators=96,min_samples_leaf=p,class_weight='balanced',random_state=seed,n_jobs=2)
    return make_pipeline(StandardScaler(),SVC(C=p,gamma='scale',class_weight='balanced'))

metrics=[];predictions=[];manifest=[];params=[]
t0=time.monotonic()
for number,(protocol,fold,seed,train,test) in enumerate(splits,1):
    assert not set(d.loc[train,'group']) & set(d.loc[test,'group'])
    assert not set(d.loc[train,'source_sha256']) & set(d.loc[test,'source_sha256'])
    tg,vg=partition(set(d.loc[train,'group']),seed+1000)
    fit=train[d.loc[train,'group'].isin(tg).to_numpy()]
    val=train[d.loc[train,'group'].isin(vg).to_numpy()]
    assert not set(d.loc[fit,'group']) & set(d.loc[val,'group'])
    paired=np.array([asym_index[(d.at[i,'case'],d.at[i,'topology'])] for i in test])
    inner_floor=np.maximum(.01*np.median(refs[fit],axis=0),1e-8)
    final_floor=np.maximum(.01*np.median(refs[train],axis=0),1e-8)
    manifest.append(dict(protocol=protocol,fold=fold,seed=seed,train_indices=train.tolist(),test_indices=test.tolist(),
       paired_indices=paired.tolist(),validation_indices=val.tolist(),train_groups=sorted(set(d.loc[train,'group'])),
       test_groups=sorted(set(d.loc[test,'group'])),floor=final_floor.tolist()))
    for rep in ['raw','normalized']:
        xf=make_x(fit,rep,inner_floor);xv=make_x(val,rep,inner_floor)
        xt=make_x(train,rep,final_floor)
        ytrain=d.loc[train,'label'].to_numpy()
        for name,grid in [('DT',[1,4,12]),('RF',[1,4]),('SVM',[.1,1,10])]:
            scores=[]
            for p in grid:
                model=create(name,p,seed);model.fit(xf,d.loc[fit,'label'])
                scores.append(f1_score(d.loc[val,'label'],model.predict(xv),labels=labels,average='macro',zero_division=0))
            best=grid[int(np.argmax(scores))]
            model=create(name,best,seed);model.fit(xt,ytrain)
            params.append(dict(protocol=protocol,fold=fold,representation=rep,model=name,parameter=best,validation_scores=scores))
            for condition,ix in [('clean',test),('asymmetric',paired)]:
                yp=model.predict(make_x(ix,rep,final_floor));yt=d.loc[ix,'label'].to_numpy()
                row=dict(protocol=protocol,fold=fold,seed=seed,representation=rep,model=name,condition=condition,n=len(ix),
                    macro_f1=f1_score(yt,yp,labels=labels,average='macro',zero_division=0),
                    balanced_accuracy=balanced_accuracy_score(yt,yp),accuracy=accuracy_score(yt,yp),
                    clipped_reference_fraction=float((refs[ix]<final_floor).mean()))
                row.update({f'recall_{lab}':float(v) for lab,v in zip(labels,recall_score(yt,yp,labels=labels,average=None,zero_division=0))})
                metrics.append(row)
                for i,true,pred in zip(ix,yt,yp):predictions.append(dict(protocol=protocol,fold=fold,seed=seed,representation=rep,
                    model=name,condition=condition,record_index=int(i),group=d.at[i,'group'],case=d.at[i,'case'],topology=d.at[i,'topology'],
                    point=d.at[i,'point'],delay_us=int(d.at[i,'delay_us']),true=true,pred=pred))
            if name=='RF' and fold in ['random_0','S3_0']:
                joblib.dump(dict(model=model,floor=final_floor,train=train,test=test,paired=paired,representation=rep),out/'models'/f'{fold}_{rep}.joblib')
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    print(f'{number}/{len(splits)} {protocol} {fold}; {time.monotonic()-t0:.0f}s',flush=True)
pd.DataFrame(predictions).to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
(out/'split_manifest.json').write_text(json.dumps(manifest))
(out/'chosen_params.json').write_text(json.dumps(params))
d.to_csv(out/'records_with_groups.csv',index=False)
(out/'run_summary.json').write_text(json.dumps(dict(splits=len(splits),clean_records=len(clean),independent_groups=len(groups),
    alias_groups={k:sorted(g.case.unique()) for k,g in d.groupby('group') if g.case.nunique()>1},labels=labels,
    elapsed_s=time.monotonic()-t0),indent=2))
print(pd.DataFrame(metrics).query("condition=='clean'").groupby(['protocol','representation','model']).macro_f1.median().to_string(),flush=True)
