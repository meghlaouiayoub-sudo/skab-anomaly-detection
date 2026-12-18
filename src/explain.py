"""Permutation importance on held-out runs. Features of one sensor are permuted TOGETHER (they are strongly
correlated, so permuting single columns would hide their importance)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .config import SEED, SENSORS
from .models import make_model


def feature_groups(X_cols):
    by_sensor = {s: [c for c in X_cols if c == s or c.startswith(s + '_')] for s in SENSORS}
    by_type = {'raw value': [c for c in X_cols if c in SENSORS],
               'rolling mean': [c for c in X_cols if '_mean' in c],
               'rolling std': [c for c in X_cols if '_std' in c],
               'diff (1 s)': [c for c in X_cols if c.endswith('_diff1')]}
    return by_sensor, by_type


def group_importance(model, X, y, groups, n_repeats, rng):
    base = average_precision_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for g, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[cols] = X[cols].values[rng.permutation(len(X))]
            drops.append(base - average_precision_score(y, model.predict_proba(Xp)[:, 1]))
        out[g] = np.mean(drops)
    return out


def rf_importance(ds, chosen_rf, n_repeats=3):
    """Random forest, outer-fold test runs only. Returns mean / std over folds of the PR-AUC drop."""
    rng = np.random.default_rng(SEED)
    by_sensor, by_type = feature_groups(ds.X_cols)
    rows = []
    for k, (tr, te) in enumerate(ds.folds):
        train, test = pd.concat([ds.lab.iloc[tr], ds.ref]), ds.lab.iloc[te]
        m = make_model('rf', **chosen_rf[k]).fit(train[ds.X_cols], train.anomaly)
        for kind, groups in [('sensor', by_sensor), ('feature type', by_type)]:
            for g, d in group_importance(m, test[ds.X_cols], test.anomaly, groups, n_repeats, rng).items():
                rows.append({'kind': kind, 'group': g, 'fold': k, 'drop': d})
    imp = pd.DataFrame(rows)
    return imp.groupby(['kind', 'group']).drop.agg(['mean', 'std']).reset_index()


def plot_importance(imp, path=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, kind in zip(ax, ['sensor', 'feature type']):
        d = imp[imp.kind == kind].sort_values('mean')
        a.barh(d.group, d['mean'], xerr=d['std'], color='tab:blue', alpha=.8)
        a.set_title(f'PR-AUC drop when permuting each {kind}'); a.set_xlabel('mean drop over 5 folds (± std)')
    plt.tight_layout()
    if path: plt.savefig(path, dpi=150)
    plt.show()
