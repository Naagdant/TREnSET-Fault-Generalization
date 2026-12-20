from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'mplcache')
import io,json,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.labelsize':8,'axes.titlesize':8,
    'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'savefig.dpi':400})
out=ROOT/'figures';out.mkdir(exist_ok=True)
d=pd.read_csv(ROOT/'derived/records.csv')
f=np.load(ROOT/'derived/features.npz')
clean=~d.asymmetric
fig,ax=plt.subplots(2,1,figsize=(3.42,2.6),sharex=True,layout='constrained')
if (ROOT/'data/TREnSET_Simulations.zip').exists():
    with zipfile.ZipFile(ROOT/'data/TREnSET_Simulations.zip') as z:
        full=np.loadtxt(io.BytesIO(z.read('S1/FT0003.csv')),delimiter=',')
    mask=(full[:,0]>=.22)&(full[:,0]<.30)
    a=full[mask][:,[0,17,18,19,20,21,22]]
    pd.DataFrame(a,columns=['time_s','Va','Vb','Vc','Ia','Ib','Ic']).to_csv(ROOT/'derived/waveform_example.csv',index=False)
else:
    a=pd.read_csv(ROOT/'derived/waveform_example.csv').to_numpy()
for j,label in enumerate(['A','B','C']):
    ax[0].plot(a[:,0]*1000,a[:,1+j],lw=.8,label=label)
    ax[1].plot(a[:,0]*1000,a[:,4+j],lw=.8,label=label)
for t in ax:t.axvline(d.loc[d.file.eq('S1/FT0003.csv'),'onset'].iloc[0]*1000,c='k',ls='--',lw=.7)
ax[0].set_ylabel('Voltage (V)');ax[1].set_ylabel('Current (A)');ax[1].set_xlabel('Recorded time (ms)')
ax[0].legend(ncol=3,loc='upper right');fig.savefig(out/'fig1_waveform.png');plt.close(fig)

fig,ax=plt.subplots(2,1,figsize=(3.42,3.0),layout='constrained')
counts=d[clean].label.value_counts().reindex(['LG','LL','LLG','LLL'])
ax[0].bar(counts.index,counts.values,color=['#0072B2','#E69F00','#009E73','#CC79A7'])
ax[0].set_ylabel('Clean records');ax[0].set_title('(a) Audited four-class corpus')
reference=f['prefault_rms'][:,3:6].mean(axis=1)
for i,s in enumerate(['S1','S2','S3']):
    vals=reference[clean & d.topology.eq(s)]
    q=np.quantile(vals,[.05,.25,.5,.75,.95]); ax[1].errorbar(i,q[2],yerr=[[q[2]-q[0]],[q[4]-q[2]]],fmt='o',capsize=4,color='#0072B2')
ax[1].set_yscale('log');ax[1].set_xticks([0,1,2],['S1','S2','S3']);ax[1].set_ylabel('Local current RMS (A)')
ax[1].set_title('(b) Median and 5th–95th percentiles');fig.savefig(out/'fig2_corpus.png');plt.close(fig)

audit=json.loads((ROOT/'derived/audit.json').read_text())
audit['clean_counts']=counts.to_dict()
audit['all_waveform_hash_duplicates']=int(d.source_sha256.duplicated().sum())
audit['clean_hash_duplicates']=int(d[clean].source_sha256.duplicated().sum())
audit['prefault_local_current_medians']={s:float(np.median(reference[clean & d.topology.eq(s)])) for s in ['S1','S2','S3']}
audit['source_zip_sha256']='cf453b7495f9239facc2a36a91e7f9799ce0af7da692a20bcdaae738457499d0'
(ROOT/'derived/audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
