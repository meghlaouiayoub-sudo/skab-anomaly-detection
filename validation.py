"""Run-grouped validation: the 5 outer folds, nested CV, scenario hold-out and feature ablation."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from .config import FIXED, GRIDS, N_INNER, N_OUTER, SEED, SENSORS, WINDOWS
from .metrics import best_f1_threshold, event_report, report
from .models import make_model


def make_folds(ds):
    """Outer folds. Whole runs go to either train or test, never both (no leakage between neighbouring seconds)."""
    sgkf = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
    ds.folds = list(sgkf.split(ds.lab[ds.X_cols], ds.lab.anomaly, groups=ds.lab.run_id))
    for tr, te in ds.folds:
        assert set(ds.lab.iloc[tr].run_id).isdisjoint(ds.lab.iloc[te].run_id)
    return ds.folds


def nested_scores(name, ds, fold_ids=None):
    """Outer loop = honest test score. Inner loop = hyper-parameters AND the F1 threshold (training runs only).
    Returns pooled test predictions, the chosen params per fold, and the inner out-of-fold scores
    (reused later for cost-optimal thresholds, so nothing is trained twice)."""
    outs, chosen, oofs = [], [], []
    for k, (tr, te) in enumerate(ds.folds):
        if fold_ids is not None and k not in fold_ids:      # optional: run only some folds (for quick tests)
            continue
        train, test = pd.concat([ds.lab.iloc[tr], ds.ref]), ds.lab.iloc[te]
        inner = list(StratifiedGroupKFold(N_INNER, shuffle=True, random_state=k)
                     .split(train[ds.X_cols], train.anomaly, groups=train.run_id))
        best = None
        for params in GRIDS[name]:
            oof = np.zeros(len(train))
            for itr, iva in inner:
                m = make_model(name, **params).fit(train.iloc[itr][ds.X_cols], train.iloc[itr].anomaly)
                oof[iva] = m.predict_proba(train.iloc[iva][ds.X_cols])[:, 1]
            quality = average_precision_score(train.anomaly, oof)
            if best is None or quality > best[0]:
                best = (quality, params, oof)
        _, params, oof = best
        m = make_model(name, **params).fit(train[ds.X_cols], train.anomaly)       # refit on the full training pool
        outs.append(pd.DataFrame({'fold': k, 'run_id': test.run_id.values, 't': test.t.values,
                                  'y': test.anomaly.values, 'score': m.predict_proba(test[ds.X_cols])[:, 1],
                                  'tau_f1': best_f1_threshold(train.anomaly, oof), 'tau_default': 0.5}))
        chosen.append(params)
        oofs.append(pd.DataFrame({'run_id': train.run_id.values, 't': train.t.values,
                                  'y': train.anomaly.values, 'score': oof}))
    return pd.concat(outs, ignore_index=True), chosen, oofs


def isolation_forest_scores(ds):
    """Unsupervised: fitted ONLY on the anomaly-free run. Only the threshold uses labels (training runs only)."""
    iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(ds.ref[ds.X_cols])
    s_all = -iso.score_samples(ds.lab[ds.X_cols])                       # higher = more anomalous
    outs, oofs = [], []
    for k, (tr, te) in enumerate(ds.folds):
        tr_df, te_df = ds.lab.iloc[tr], ds.lab.iloc[te]
        outs.append(pd.DataFrame({'fold': k, 'run_id': te_df.run_id.values, 't': te_df.t.values,
                                  'y': te_df.anomaly.values, 'score': s_all[te],
                                  'tau_f1': best_f1_threshold(tr_df.anomaly, s_all[tr]),
                                  'tau_default': -iso.offset_}))
        oofs.append(pd.DataFrame({'run_id': tr_df.run_id.values, 't': tr_df.t.values,
                                  'y': tr_df.anomaly.values, 'score': s_all[tr]}))
    return pd.concat(outs, ignore_index=True), oofs


def loso_scores(name, ds, scenarios=('valve1', 'valve2', 'other')):
    """Leave-one-scenario-out: train on two fault types, test on the third (a harder, more realistic test)."""
    outs = []
    for sc in scenarios:
        train, test = pd.concat([ds.lab[ds.lab.scenario != sc], ds.ref]), ds.lab[ds.lab.scenario == sc]
        m = make_model(name, **FIXED[name]).fit(train[ds.X_cols], train.anomaly)
        outs.append(pd.DataFrame({'held_out': sc, 'run_id': test.run_id.values, 't': test.t.values,
                                  'y': test.anomaly.values, 'score': m.predict_proba(test[ds.X_cols])[:, 1]}))
    return pd.concat(outs, ignore_index=True)


def feature_sets(X_cols):
    stat = [f'{s}_{k}{w}' for s in SENSORS for k in ('mean', 'std') for w in WINDOWS]
    diff = [f'{s}_diff1' for s in SENSORS]
    return {'raw (8)': SENSORS, 'raw + diff (16)': SENSORS + diff,
            'raw + rolling (40)': SENSORS + stat, 'all (48)': X_cols}


def ablation(ds, models=('logreg', 'rf', 'gb')):
    """Same outer folds, fixed hyper-parameters, 4 feature sets -> which features earn their place."""
    rows = []
    for name in models:
        for fs, cols in feature_sets(ds.X_cols).items():
            outs = []
            for tr, te in ds.folds:
                train, test = pd.concat([ds.lab.iloc[tr], ds.ref]), ds.lab.iloc[te]
                m = make_model(name, **FIXED[name]).fit(train[cols], train.anomaly)
                outs.append(pd.DataFrame({'run_id': test.run_id.values, 't': test.t.values, 'y': test.anomaly.values,
                                          'score': m.predict_proba(test[cols])[:, 1], 'tau_default': 0.5}))
            df = pd.concat(outs, ignore_index=True)
            ev, rp = event_report(name, df, 'tau_default'), report(name, df)
            rows.append({'model': name, 'features': fs, 'PR-AUC': rp['PR-AUC'], 'F1@0.5': rp['F1 default'],
                         'runs detected %': ev['runs detected %'], 'median delay (s)': ev['median delay (s)'],
                         'FAR %': ev['FAR (normal rows alarmed %)']})
    return pd.DataFrame(rows)
