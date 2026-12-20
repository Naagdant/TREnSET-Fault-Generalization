"""Regenerate compact tables, paired sensitivity statistics and research figures."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'mplcache')
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import confusion_matrix,f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'savefig.dpi':400})
m=pd.read_csv(ROOT/'results/metrics.csv');p=pd.read_csv(ROOT/'results/predictions.csv.gz')
labels=['LG','LL','LLG','LLL']
clean=m.query("condition=='clean'")
table=clean.groupby(['protocol','representation','model']).agg(median_f1=('macro_f1','median'),min_f1=('macro_f1','min'),max_f1=('macro_f1','max'),median_ba=('balanced_accuracy','median'),median_accuracy=('accuracy','median'),n_splits=('macro_f1','size')).reset_index()
table.to_csv(ROOT/'results/summary_metrics.csv',index=False)
scenarios=clean.query("protocol=='scenario_holdout'").copy();scenarios['scenario']=scenarios.fold.str.split('_').str[0]
scenario_table=scenarios.groupby(['scenario','representation','model']).agg(median_f1=('macro_f1','median'),min_f1=('macro_f1','min'),max_f1=('macro_f1','max'),median_ba=('balanced_accuracy','median')).reset_index()
scenario_table.to_csv(ROOT/'results/scenario_metrics.csv',index=False)

fig,ax=plt.subplots(figsize=(3.42,2.45),layout='constrained')
protocols=['grouped_random','location_holdout','scenario_holdout']
for mi,model in enumerate(['DT','RF','SVM']):
    for ri,rep in enumerate(['raw','normalized']):
        ys=[];lo=[];hi=[]
        for protocol in protocols:
            vals=clean.query('protocol==@protocol and model==@model and representation==@rep').macro_f1*100
            med=vals.median();ys.append(med);lo.append(med-vals.min());hi.append(vals.max()-med)
        x=np.arange(3)+(mi-1)*.19+(ri-.5)*.065
        ax.errorbar(x,ys,yerr=[lo,hi],fmt=['o','s','^'][mi],ls='none',capsize=2,ms=3,
                    color=['#0072B2','#E69F00','#009E73'][mi],mfc='white' if ri else ['#0072B2','#E69F00','#009E73'][mi],
                    label=model+(' norm.' if ri else ' raw'))
ax.set_xticks([0,1,2],['Grouped\nrandom','Location\nholdout','Scenario\nholdout'])
ax.set_ylabel('Macro-F1 (%)');ax.set_ylim(0,105);ax.legend(ncol=2,fontsize=6.5,loc='lower left')
fig.savefig(ROOT/'figures/fig3_protocols.png');plt.close(fig)

fig,ax=plt.subplots(2,1,figsize=(3.42,3.1),layout='constrained')
loc=clean.query("protocol=='location_holdout' and model=='RF'").copy();loc['point']=loc.fold.str.split('_').str[0]
for rep,c in [('raw','#0072B2'),('normalized','#D55E00')]:
    vals=loc.query('representation==@rep').groupby('point').macro_f1.median()*100
    ax[0].plot(np.arange(10),vals,'o-',ms=3,lw=.8,label=rep,color=c)
ax[0].set_xticks(np.arange(10),[f'{i:02}' for i in range(1,11)]);ax[0].set_xlabel('Held-out fault point Fxx');ax[0].set_ylabel('RF macro-F1 (%)')
ax[0].set_ylim(85,101);ax[0].legend(ncol=2);ax[0].set_title('(a) Leave-one-point-out')
for mi,model in enumerate(['DT','RF','SVM']):
    for ri,rep in enumerate(['raw','normalized']):
        vals=scenario_table.query('model==@model and representation==@rep').set_index('scenario').loc[['S1','S2','S3'],'median_f1']*100
        ax[1].plot(np.arange(3)+(mi-1)*.07,vals,['o-','s-','^-'][mi],ms=3,lw=.8,color=['#0072B2','#E69F00','#009E73'][mi],
                    mfc='white' if ri else ['#0072B2','#E69F00','#009E73'][mi],ls='--' if ri else '-',label=model+(' norm.' if ri else ' raw'))
ax[1].set_xticks([0,1,2],['S1','S2','S3']);ax[1].set_ylim(0,105);ax[1].set_ylabel('Macro-F1 (%)');ax[1].set_xlabel('Held-out operating scenario')
ax[1].set_title('(b) Three base-family-disjoint seeds per scenario');ax[1].legend(ncol=3,fontsize=5.9)
fig.savefig(ROOT/'figures/fig4_domains.png');plt.close(fig)

fig,ax=plt.subplots(1,2,figsize=(3.42,1.85),layout='constrained')
confusions={}
for j,rep in enumerate(['raw','normalized']):
    sub=p.query("model=='SVM' and protocol=='scenario_holdout' and fold=='S3_0' and condition=='clean' and representation==@rep")
    c=confusion_matrix(sub.true,sub.pred,labels=labels);cn=c/c.sum(axis=1,keepdims=True)
    confusions[rep]=c.tolist();ax[j].imshow(cn,vmin=0,vmax=1,cmap='Blues')
    for row in range(4):
        for col in range(4):ax[j].text(col,row,str(c[row,col]),ha='center',va='center',fontsize=6,color='white' if cn[row,col]>.5 else 'black')
    ax[j].set_xticks(range(4),labels,rotation=45);ax[j].set_yticks(range(4),labels);ax[j].set_xlabel('Predicted');ax[j].set_title(rep)
ax[0].set_ylabel('True class');fig.savefig(ROOT/'figures/fig5_confusion.png');plt.close(fig)

diag=[]
for model in ['DT','RF','SVM']:
    sub=clean.query("protocol=='grouped_random' and model==@model").pivot(index='seed',columns='representation',values='macro_f1')
    delta=sub.normalized-sub.raw
    w=wilcoxon(delta,zero_method='wilcox') if np.any(delta!=0) else None
    diag.append(dict(model=model,n=len(delta),normalized_wins=int((delta>0).sum()),ties=int((delta==0).sum()),
        median_normalized_minus_raw=float(delta.median()),wilcoxon_p=float(w.pvalue) if w else 1.0,
        interpretation='descriptive seed sensitivity only; overlapping cases preclude population inference'))
ordered=sorted(range(len(diag)),key=lambda i:diag[i]['wilcoxon_p']);previous=0
for rank,i in enumerate(ordered):
    previous=max(previous,min(1,diag[i]['wilcoxon_p']*(len(diag)-rank)));diag[i]['holm_p']=previous
pd.DataFrame(diag).to_csv(ROOT/'results/seed_sensitivity.csv',index=False)

# Cluster bootstrap, conditional on a single fitted seed-0 model and its test
# cases; no interpretation as simulation-model or field uncertainty.
rng=np.random.default_rng(17);intervals=[]
for protocol,fold in [('grouped_random','random_0'),('scenario_holdout','S3_0')]:
    rawp=p.query("protocol==@protocol and fold==@fold and model=='RF' and condition=='clean' and representation=='raw'").reset_index(drop=True)
    normp=p.query("protocol==@protocol and fold==@fold and model=='RF' and condition=='clean' and representation=='normalized'").set_index('record_index').loc[rawp.record_index]
    clusters=rawp.groupby('group').indices
    byclass={lab:rawp[rawp.true.eq(lab)].group.unique() for lab in labels}
    scores=[];diff=[]
    for b in range(1000):
        ids=[]
        for lab,gs in byclass.items():
            for g in rng.choice(gs,len(gs),replace=True):ids.extend(clusters[g])
        r=f1_score(rawp.true.iloc[ids],rawp.pred.iloc[ids],labels=labels,average='macro',zero_division=0)
        n=f1_score(normp.true.iloc[ids],normp.pred.iloc[ids],labels=labels,average='macro',zero_division=0)
        scores.append(r);diff.append(n-r)
    intervals.append(dict(protocol=protocol,fold=fold,clusters=len(clusters),replicates=1000,
        rf_raw_f1_interval=np.quantile(scores,[.025,.975]).tolist(),normalized_minus_raw_interval=np.quantile(diff,[.025,.975]).tolist()))
summary=dict(tables=table.to_dict('records'),scenarios=scenario_table.to_dict('records'),
    bootstrap=intervals,svm_S3_seed0_confusion=confusions,seed_diagnostics=diag)
(ROOT/'results/paper_numbers.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
