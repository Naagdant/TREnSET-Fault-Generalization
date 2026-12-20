"""Fixed-target paired Tree SHAP diagnostics for the predeclared RF benchmark."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'mplcache')
import json,sys
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d=pd.read_csv(ROOT/'derived/records.csv');f=np.load(ROOT/'derived/features.npz')
tag=sys.argv[1] if len(sys.argv)>1 else 'random_0'
suffix='' if tag=='random_0' else '_'+tag
bundle=joblib.load(ROOT/f'results/models/{tag}_raw.joblib')
model=bundle['model'];train=bundle['train'];test=bundle['test'];paired=bundle['paired']
rng=np.random.default_rng(20261023)
bg=[];sel=[]
for lab in model.classes_:
    choices=train[d.loc[train,'label'].eq(lab).to_numpy()]
    bg.extend(rng.choice(choices,min(25,len(choices)),replace=False))
    choices=np.flatnonzero(d.loc[test,'label'].eq(lab).to_numpy())
    sel.extend(rng.choice(choices,min(40,len(choices)),replace=False))
sel=np.array(sel);ix=test[sel];jx=paired[sel]
x=f['raw'][ix];y=f['raw'][jx]
explainer=shap.TreeExplainer(model,data=f['raw'][bg],feature_perturbation='interventional',model_output='probability')
values=explainer.shap_values(np.vstack([x,y]),check_additivity=True)
assert values.shape==(2*len(ix),56,len(model.classes_))
reconstruction=np.array(explainer.expected_value)+values.sum(axis=1)
assert np.allclose(reconstruction,model.predict_proba(np.vstack([x,y])),atol=1e-5)
rows=[];importance=[]
for k,(i,j) in enumerate(zip(ix,jx)):
    c=list(model.classes_).index(d.at[i,'label'])
    a=values[k,:,c];b=values[len(ix)+k,:,c]
    aa=set(np.argsort(np.abs(a))[-5:]);bb=set(np.argsort(np.abs(b))[-5:])
    rho=float(spearmanr(np.abs(a),np.abs(b)).statistic)
    pred=model.predict(f['raw'][[i,j]])
    rows.append(dict(record_index=int(i),paired_index=int(j),case=d.at[i,'case'],topology=d.at[i,'topology'],
        label=d.at[i,'label'],delay_us=int(d.at[j,'delay_us']),prediction_changed=bool(pred[0]!=pred[1]),
        clean_correct=bool(pred[0]==d.at[i,'label']),jaccard_top5=len(aa&bb)/len(aa|bb),spearman_abs=rho,
        l1_attribution_change=float(np.sum(np.abs(a-b))),
        probability_change=float(model.predict_proba(y[[k]])[0,c]-model.predict_proba(x[[k]])[0,c])))
    importance.append(np.abs(a))
pd.DataFrame(rows).to_csv(ROOT/f'results/shap_pairs{suffix}.csv',index=False)
np.savez_compressed(ROOT/f'results/shap_values{suffix}.npz',values=values,background_indices=np.array(bg),
    clean_indices=ix,paired_indices=jx,expected_value=explainer.expected_value,
    feature_names=f['feature_names'],classes=model.classes_)
importance=np.array(importance)
imp=np.mean([importance[d.loc[ix,'label'].eq(lab).to_numpy()].mean(axis=0) for lab in model.classes_],axis=0)
summary=dict(n=len(rows),background_n=len(bg),model='RF raw '+tag,target='true class, fixed within pair',
    additivity_max_error=float(np.abs(reconstruction-model.predict_proba(np.vstack([x,y]))).max()),
    median_top5_jaccard=float(pd.DataFrame(rows).jaccard_top5.median()),
    median_spearman_abs=float(pd.DataFrame(rows).spearman_abs.median()),
    changed_predictions=int(pd.DataFrame(rows).prediction_changed.sum()),
    sample_class_counts=pd.DataFrame(rows).label.value_counts().to_dict())
(ROOT/f'results/shap_summary{suffix}.json').write_text(json.dumps(summary,indent=2))
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'savefig.dpi':400})
fig,ax=plt.subplots(2,1,figsize=(3.42,3.5),layout='constrained')
top=np.argsort(imp)[-8:]
ax[0].barh(f['feature_names'][top],imp[top],color='#0072B2');ax[0].set_xlabel('Mean |SHAP|, true-class probability')
ax[0].set_title('(a) Class-balanced held-out explanations',fontsize=8)
p=pd.DataFrame(rows)
for n,v in enumerate([100,200,300]):
    vals=p.loc[p.delay_us.eq(v),'jaccard_top5']
    ax[1].scatter(np.full(len(vals),n),vals,s=9,alpha=.25,c='#0072B2')
    if len(vals):ax[1].plot(n,vals.median(),'D',color='#D55E00',ms=5)
ax[1].set_xticks([0,1,2],['100','200','300']);ax[1].set_ylim(-.03,1.05)
ax[1].set_ylabel('Top-5 Jaccard agreement');ax[1].set_xlabel('Supplied asymmetry (µs)')
ax[1].set_title('(b) Paired, fixed-target stability; diamond = median',fontsize=8)
fig.savefig(ROOT/f'figures/fig6_explanations{suffix}.png');plt.close(fig)
print(json.dumps(summary,indent=2),flush=True)
