# SKAB anomaly detection: run-grouped nested validation

Detecting faults in an industrial water-circulation testbed from 8 sensors (1 Hz).

**Dataset:** SKAB, Skoltech Anomaly Benchmark: <https://github.com/waico/SKAB>
(also on Kaggle: <https://www.kaggle.com/datasets/yuriykatser/skoltech-anomaly-benchmark-skab>).
35 runs: 1 anomaly-free, 34 labelled (valve1: 16, valve2: 4, other: 14), one anomaly block per run.
The notebook downloads it automatically (`data/SKAB`), nothing to upload.

## What is done
- Features: raw value, past-only rolling mean/std (10 s, 30 s), 1-step difference (48 features, windows never cross runs).
- Validation: **whole runs** are held out (StratifiedGroupKFold), nested CV: inner loop picks hyper-parameters and the alarm threshold, outer loop scores.
- Models: dummy, logistic regression, random forest, gradient boosting (supervised); Isolation Forest (unsupervised, fitted on the anomaly-free run only).
- Metrics: PR-AUC, precision/recall/F1 at default and F1-optimal thresholds, plus event-level detection rate, delay and false alarms per hour.
- Extras: leave-one-scenario-out, cost-sensitive thresholds with bootstrap CIs, feature ablation, permutation importance (by sensor and by feature type).

## Run it
**Colab:** open `notebooks/02_experiments.ipynb` from GitHub in Colab, set `REPO_URL` in the first cell, then *Runtime → Restart session and run all*.
**Local:** `pip install -r requirements.txt`, then run the notebooks in `notebooks/` from the repo root or from `notebooks/`.

## Layout
```
src/            config · data · features · models · metrics · validation · costs · explain
notebooks/      01_eda.ipynb · 02_experiments.ipynb
figures/        PNG/CSV outputs written by the notebooks
requirements.txt
```
Every function is defined once in `src/`; notebooks only call it and explain results.
