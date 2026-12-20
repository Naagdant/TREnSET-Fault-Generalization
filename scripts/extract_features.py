"""Extract event-cycle features directly from the unchanged public ZIP archive.

Time, filename, topology, fault point and fault resistance are audit metadata only.
Each predictor uses recorded secondary terminal signals, including a local
pre-event reference for the normalized feature representation.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import re
import csv
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT/'data/TREnSET_Simulations.zip'
OUT = ROOT/'derived'
OUT.mkdir(exist_ok=True)

def phasors(x):
    return 2*np.fft.rfft(x, axis=0)/len(x)

def terminal_features(pre, post):
    prms = np.sqrt(np.mean(pre*pre, axis=0))
    rms = np.sqrt(np.mean(post*post, axis=0))
    spec = phasors(post)
    stats = [rms, np.abs(post.mean(axis=0)), np.abs(spec[1])/np.sqrt(2),
             np.abs(spec[2])/np.sqrt(2)]
    # Symmetrical components: ABC phasor convention, sequence ratios are unitless.
    alpha = np.exp(2j*np.pi/3)
    ratios = []
    for q in [spec[1,:3], spec[1,3:]]:
        z0 = (q[0]+q[1]+q[2])/3
        z1 = (q[0]+alpha*q[1]+alpha**2*q[2])/3
        z2 = (q[0]+alpha**2*q[1]+alpha*q[2])/3
        denom = max(float(np.abs(z1)), 1e-12)
        ratios.extend([float(np.abs(z0)/denom), float(np.abs(z2)/denom)])
    raw = np.r_[np.concatenate(stats),ratios]
    normalized = np.r_[np.concatenate([s/np.maximum(prms,1e-12) for s in stats]),ratios]
    return raw, normalized, prms

with zipfile.ZipFile(ZIP) as archive:
    metadata = {}
    for ft in ['FT','FF','FFT','FFF']:
        # FFF has 10 data fields but only 9 headers; never let pandas infer the
        # first data field as an index and silently shift the metadata.
        rows = list(csv.reader(io.StringIO(archive.read(ft+'.csv').decode()),skipinitialspace=True))[1:]
        assert len({r[0] for r in rows}) == len(rows)
        for values in rows:
            metadata[values[0]] = dict(case=values[0],point=values[1],fault_type=ft,
               phase=values[4],resistance=float(values[5]),onset=float(values[-1]))
    grounded_metadata_duplicate = archive.read('FFFT.csv') == archive.read('FFF.csv')
    # FFFT's copied metadata do not identify its actual waveform cases. Exclude
    # rather than reconstruct unverified onset/location labels.
    names=[n for n in archive.namelist() if re.fullmatch(r'S[123]/(?:A_)?(?:FT|FF|FFT|FFF)\d{4}\.csv',n)]
    delay = {}
    for domain in ['S1','S2','S3']:
        for ft in ['FT','FF','FFT','FFF']:
            rows = list(csv.reader(io.StringIO(archive.read(f'{domain}/Asym{ft}.csv').decode()),skipinitialspace=True))[1:]
            delay.update({(domain,r[0]):int(r[1]) for r in rows})

def extract(name):
    with zipfile.ZipFile(ZIP) as z:
        raw_bytes=z.read(name)
    a=np.loadtxt(io.BytesIO(raw_bytes),delimiter=',')
    assert a.shape==(2001,33), (name,a.shape)
    assert np.allclose(np.diff(a[:,0]),.00025,atol=1e-10)
    basename=Path(name).stem.removeprefix('A_')
    m=metadata[basename].copy()
    assert .20<m['onset']<.30, m
    start=int(np.searchsorted(a[:,0],m['onset']+.005))
    stop_pre=int(np.searchsorted(a[:,0],m['onset']-.005))
    assert a[start,0]>=m['onset']+.005 and a[stop_pre-1,0]<m['onset']
    pre=a[stop_pre-80:stop_pre]
    post=a[start:start+80]
    assert len(pre)==len(post)==80
    raw=[]; norm=[]; baseline=[]
    for channel_slice in [slice(17,23),slice(25,31)]:
        f,g,b=terminal_features(pre[:,channel_slice],post[:,channel_slice])
        raw.extend(f);norm.extend(g);baseline.extend(b)
    # A fixed pre-fault interval quantifies repeated healthy-state variation.
    fixed=a[(a[:,0]>=.15)&(a[:,0]<.17),17:23]
    m.update(file=name,topology=name[:2],asymmetric=Path(name).stem.startswith('A_'),
       delay_us=delay[(name[:2],basename)] if Path(name).stem.startswith('A_') else 0,
       source_sha256=hashlib.sha256(raw_bytes).hexdigest(),
       fixed_prefault_sha256=hashlib.sha256(fixed.tobytes()).hexdigest(),
       post_start=float(a[start,0]),post_end=float(a[start+79,0]))
    return m,raw,norm,np.sqrt(np.mean(fixed*fixed,axis=0)),baseline

records=[];raw=[];norm=[];base=[];references=[]
with ThreadPoolExecutor(max_workers=6) as pool:
    for i,(m,f,g,b,ref) in enumerate(pool.map(extract,names),1):
        records.append(m);raw.append(f);norm.append(g);base.append(b)
        references.append(ref)
        if i%500==0: print(f'Features {i}/{len(names)}',flush=True)
df=pd.DataFrame(records)
label_map={'FT':'LG','FF':'LL','FFT':'LLG','FFF':'LLL','FFFT':'LLLG'}
df['label']=df.fault_type.map(label_map)
channels=['Va','Vb','Vc','Ia','Ib','Ic']
feature_names=[]
for terminal in ['L','R']:
    feature_names.extend([f'{terminal}_{ch}_{stat}' for stat in ['rms','dc','f1','f2'] for ch in channels])
    feature_names.extend([f'{terminal}_{n}' for n in ['V0_V1','V2_V1','I0_I1','I2_I1']])
np.savez_compressed(OUT/'features.npz',raw=np.array(raw),normalized=np.array(norm),
    feature_names=np.array(feature_names),fixed_prefault_rms=np.array(base),prefault_rms=np.array(references))
df.to_csv(OUT/'records.csv',index=False)
summary=dict(records=len(df),base_cases=df.case.nunique(),class_counts=df.label.value_counts().to_dict(),
    types=df.fault_type.value_counts().to_dict(),grounded_metadata_duplicate=grounded_metadata_duplicate,
    excluded_grounded_three_phase_records=360,
    corrected_header='FFF.csv missing total-resistance header; parsed positional fields explicitly',
    feature_count=len(feature_names),sampling_hz=4000,window_samples=80,post_onset_offset_s=.005,
    pre_fault_offset_s=.005,source_metadata_time_header='ms',observed_onset_units='seconds',
    fixed_prefault_unique_by_topology=df.groupby('topology').fixed_prefault_sha256.nunique().to_dict())
(OUT/'audit.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
