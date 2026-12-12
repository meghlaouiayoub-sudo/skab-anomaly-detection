import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from .config import GAP, MAX_LEN


def best_f1_threshold(y, s):
    p, r, th = precision_recall_curve(y, s)
    f1 = 2 * p * r / (p + r + 1e-12)
    return th[np.argmax(f1[:-1])]


def report(name, df):
    """Row-level metrics of pooled out-of-fold predictions at the default and the F1-optimal threshold."""
    row = {'model': name, 'PR-AUC': average_precision_score(df.y, df.score)}
    for label, thr in [('default', df.tau_default), ('F1-opt', df.tau_f1)]:
        pred = df.score >= thr
        row[f'P {label}'] = precision_score(df.y, pred, zero_division=0)
        row[f'R {label}'] = recall_score(df.y, pred)
        row[f'F1 {label}'] = f1_score(df.y, pred)
    return row


# ---------- event-level view: what an operator would actually see ----------
def merge_alerts(alerts, gap=GAP, max_len=MAX_LEN):
    """Alerts closer than `gap` seconds form one event; a long alarm is re-raised every `max_len` s."""
    events = []
    for a in alerts:
        if events and a - events[-1][1] <= gap and a - events[-1][0] < max_len:
            events[-1][1] = a
        else:
            events.append([a, a])
    return events


def run_outcome(t, y, s, thr):
    """One run -> (has_anomaly, detected, delay in s, false-alarm events)."""
    alerts = t[s >= thr]
    events = merge_alerts(alerts)
    if not (y == 1).any():
        return False, False, np.nan, len(events)             # normal-only run: every event is false
    a0, a1 = t[y == 1].min(), t[y == 1].max()                # each run has a single anomaly block
    in_block = (alerts >= a0) & (alerts <= a1)
    false_events = sum(1 for e0, e1 in events if not in_block[(alerts >= e0) & (alerts <= e1)].any())
    delay = alerts[in_block].min() - a0 if in_block.any() else np.nan
    return True, bool(in_block.any()), delay, false_events


def split_runs(df):
    """{run_id: (t, y, score)} sorted by time."""
    return {r: (g.t.values, g.y.values, g.score.values)
            for r, g in df.sort_values(['run_id', 't']).groupby('run_id')}


def event_report(name, df, thr_col):
    rows = []
    for r, (t, y, s) in split_runs(df).items():
        thr = df.loc[df.run_id == r, thr_col].iloc[0]
        _, det, delay, fe = run_outcome(t, y, s, thr)
        rows.append((det, delay, fe, int((y == 0).sum())))
    ev = pd.DataFrame(rows, columns=['detected', 'delay', 'false_events', 'normal_s'])
    pred, normal = df.score >= df[thr_col], df.y == 0
    return {'model': name, 'runs detected %': 100 * ev.detected.mean(),
            'median delay (s)': ev.delay.median(),
            'false-alarm events / normal hour': ev.false_events.sum() / (ev.normal_s.sum() / 3600),
            'FAR (normal rows alarmed %)': 100 * pred[normal].mean(),
            'MAR (anomaly rows missed %)': 100 * (~pred[~normal]).mean()}
