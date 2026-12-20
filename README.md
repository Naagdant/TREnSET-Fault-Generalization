# Explainable Transmission-Line Fault Classification Under Unseen Operating Conditions

Code, derived data and results for the paper of the same title, presented at
EmergIN 2027 (3rd IEEE International Conference on Emerging Technologies & Innovation for Sustainability).

Authors: Nyamasamba Gettera Missiwa and Kapil Deo Bodha, Noida International University, Greater Noida, India.

## What this repository contains

| Folder | Contents |
|---|---|
| `scripts/` | Feature extraction, benchmark, SHAP analysis, floor and kernel diagnostics, verification |
| `derived/` | 56 cycle-based features for 3594 audited records, record hashes, audit report, one waveform excerpt |
| `results/` | Split manifest (59 splits), all metrics (708 rows), predictions, selected hyperparameters, SHAP values, four retained forest models |
| `figures/` | All paper figures |

## Dataset

TREnSET v1 by G. Manassero Jr., R. R. Tiferes, D. T. Dantas and M. P. Simão Barros (CC BY 4.0).
Data: https://doi.org/10.17632/9s58y9dkdt.1 · Descriptor: https://doi.org/10.1109/IEEEDATA.2025.3566676

The 2.38 GB source archive is not included. Archive SHA-256:
`cf453b7495f9239facc2a36a91e7f9799ce0af7da692a20bcdaae738457499d0`

## Setup

Python 3.14 was used with the package versions in `requirements.txt`.

```sh
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
```

## Check the reported results (no download needed)

```sh
venv/bin/python scripts/verify_results.py
```

This recomputes all 708 metric rows from the stored predictions and refits the four retained
forests to confirm identical test probabilities.
The exact refit match needs the exact package versions in `requirements.txt`. With slightly
different NumPy or pandas versions, a refitted forest can differ by one tree vote (1/96 in probability),
while the 59 split checks and 708 metric recomputations still pass.

## Re-run the full analysis from the derived features

```sh
venv/bin/python scripts/benchmark.py
venv/bin/python scripts/audit_figures.py
venv/bin/python scripts/summarize_results.py
venv/bin/python scripts/explain.py random_0
venv/bin/python scripts/explain.py S3_0
venv/bin/python scripts/floor_sensitivity.py
venv/bin/python scripts/kernel_diagnostic.py
venv/bin/python scripts/verify_results.py
```

These steps overwrite files in `results/` and `figures/`. Work on a separate copy to keep the reference outputs.

The 59 outer splits are 20 grouped random splits, 30 fault-location holdouts (10 points × 3 seeds)
and 9 operating-scenario holdouts (S1, S2, S3 × 3 seeds). The floor sensitivity and kernel
diagnostic are exploratory analyses reported separately from the primary results.

`derived/features.npz` also holds an older, unfloored `normalized` array kept for traceability.
The benchmark does not use it: normalized features are rebuilt from `raw` and `prefault_rms`,
with the reference floor fitted on each training partition only. The 56 predictors exclude
identifiers, fault points, resistance values, scenario codes and event onset.

## Re-extract features from the source archive (optional, 2.38 GB download)

```sh
mkdir -p data
venv/bin/python scripts/download_dataset.py
venv/bin/python scripts/extract_features.py
venv/bin/python scripts/audit_figures.py
```

The downloader checks the SHA-256 above. Ambiguous grounded three-phase records are excluded,
and two pairs of case identifiers with identical waveforms are grouped before splitting.

Load the `.joblib` models only from this repository, not from untrusted copies.

## Citation

If you use this code, please cite the EmergIN 2027 paper and the TREnSET dataset.

## Licence

Code: MIT. Derived data: CC BY 4.0, following the TREnSET dataset.
