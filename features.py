from dataclasses import dataclass, field

import pandas as pd
from .config import META, SENSORS, WINDOWS


def make_features(df, sensors=SENSORS, windows=WINDOWS):
    """Raw value, past-only rolling mean/std and 1-step difference. Windows never cross runs."""
    g = df.groupby('run_id')
    new = {}
    for s in sensors:
        new[s] = df[s]
        for w in windows:
            new[f'{s}_mean{w}'] = g[s].transform(lambda x: x.rolling(w, min_periods=w).mean())
            new[f'{s}_std{w}'] = g[s].transform(lambda x: x.rolling(w, min_periods=w).std())
        new[f'{s}_diff1'] = g[s].diff()
    return pd.concat([df[META], pd.DataFrame(new)], axis=1)


@dataclass
class Dataset:
    ref: pd.DataFrame          # anomaly-free run: label 0, used for training only
    lab: pd.DataFrame          # the 34 labelled runs (valve1, valve2, other)
    X_cols: list               # model inputs (labels / ids are never in here)
    folds: list = field(default_factory=list)


def build_dataset(data):
    feat = make_features(data).dropna().reset_index(drop=True)     # drop warm-up rows
    X_cols = [c for c in feat.columns if c not in META]
    is_ref = feat.scenario == 'anomaly-free'
    return Dataset(ref=feat[is_ref], lab=feat[~is_ref].reset_index(drop=True), X_cols=X_cols)
