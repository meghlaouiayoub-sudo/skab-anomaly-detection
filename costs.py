"""Cost-sensitive thresholds: what is the best alarm threshold if a missed fault costs `ratio` false alarms?"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import COST_RATIOS, SEED
from .metrics import run_outcome, split_runs


def fp_fn(runs, thr):
    """One row per run: [false-alarm events, missed anomaly (0/1)]. A normal-only run can only add false alarms."""
    rows = []
    for t, y, s in runs.values():
        has_anom, detected, _, false_events = run_outcome(t, y, s, thr)
        rows.append([false_events, int(has_anom and not detected)])
    return np.array(rows)


def tau_table(train_df, n=40):
    """Candidate thresholds on TRAINING scores and their (FP, FN) totals; 'inf' means never alarm."""
    cands = np.append(np.unique(np.quantile(train_df.score, np.linspace(0.02, 0.995, n))), np.inf)
    runs = split_runs(train_df)
    return cands, np.array([fp_fn(runs, c).sum(axis=0) for c in cands])


def cost_analysis(scores, train_oofs, models, ratios=COST_RATIOS, B=2000):
    """scores[m] = pooled test predictions; train_oofs[m][k] = training-run scores of fold k.
    Returns one table: cost per anomaly run under default / F1-optimal / cost-optimal thresholds,
    plus a paired bootstrap CI (resampling test runs) for 'cost-optimal minus default'."""
    rows, curves = [], {}
    for m in models:
        tau_tabs = [tau_table(tr) for tr in train_oofs[m]]                    # once per model and fold
        te_all = scores[m]
        for ratio in ratios:
            per_run = {'default': [], 'F1-opt': [], 'cost-opt': []}           # (fp, fn) of every test run
            for k, (cands, tot) in enumerate(tau_tabs):
                test_k = te_all[te_all.fold == k]
                runs_k = split_runs(test_k)
                thr = {'default': test_k.tau_default.iloc[0], 'F1-opt': test_k.tau_f1.iloc[0],
                       'cost-opt': cands[np.argmin(tot[:, 0] + ratio * tot[:, 1])]}
                for key, th in thr.items():
                    per_run[key].append(fp_fn(runs_k, th))             # test runs all contain an anomaly
            per_run = {k: np.vstack(v) for k, v in per_run.items()}
            cost = {k: v[:, 0] + ratio * v[:, 1] for k, v in per_run.items()}
            idx = np.random.default_rng(SEED).integers(0, len(cost['default']), (B, len(cost['default'])))
            diff = (cost['cost-opt'] - cost['default'])[idx].mean(axis=1)
            lo, hi = np.percentile(diff, [2.5, 97.5])
            co = cost['cost-opt'][idx].mean(axis=1)
            rows.append({'model': m, 'C_FN:C_FP': f'{ratio}:1', 'never alarm': float(ratio),
                         'default': cost['default'].mean(), 'F1-opt': cost['F1-opt'].mean(),
                         'cost-opt': cost['cost-opt'].mean(), 'FP events (cost-opt)': int(per_run['cost-opt'][:, 0].sum()),
                         'missed (cost-opt)': int(per_run['cost-opt'][:, 1].sum()),
                         'diff (cost-opt - default)': cost['cost-opt'].mean() - cost['default'].mean(),
                         '95% CI low': lo, '95% CI high': hi,
                         'clear gain?': 'yes' if hi < 0 else ('WORSE' if lo > 0 else 'unclear')})
            c = curves.setdefault(m, {'ratio': [], 'mean': [], 'lo': [], 'hi': [], 'default': []})
            c['ratio'].append(ratio); c['mean'].append(cost['cost-opt'].mean())
            c['lo'].append(np.percentile(co, 2.5)); c['hi'].append(np.percentile(co, 97.5))
            c['default'].append(cost['default'].mean())
    return pd.DataFrame(rows), curves


def plot_cost_curves(curves, ratios=COST_RATIOS, path=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    for m, c in curves.items():
        line, = ax.plot(c['ratio'], c['mean'], marker='o', label=f'{m} (cost-optimal τ)')
        ax.fill_between(c['ratio'], c['lo'], c['hi'], alpha=.12, color=line.get_color())
        ax.plot(c['ratio'], c['default'], ls='--', color=line.get_color(), alpha=.6)
    ax.plot(ratios, ratios, color='grey', ls=':', label='never alarm (cost = ratio)')
    ax.set_xscale('log'); ax.set_xticks(ratios); ax.set_xticklabels([f'{r}:1' for r in ratios])
    ax.set_ylim(0, 14)
    ax.set_xlabel('hypothetical C_FN : C_FP'); ax.set_ylabel('estimated cost per anomaly run (lower = better)')
    ax.set_title('Cost sensitivity (solid = cost-optimal τ with 95% CI, dashed = default τ)')
    ax.legend(); plt.tight_layout()
    if path: plt.savefig(path, dpi=150)
    plt.show()
