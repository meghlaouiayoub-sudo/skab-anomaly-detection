import glob, os, subprocess
import pandas as pd
from .config import SKAB_URL


def download_skab(path='data/SKAB'):
    """Clone the SKAB repository once (shallow)."""
    if not os.path.exists(path):
        subprocess.run(['git', 'clone', '-q', '--depth', '1', SKAB_URL, path], check=True)
    return path


def load_runs(path='data/SKAB'):
    """One DataFrame with every SKAB file as a separate run (run_id) and scenario = folder name."""
    files = sorted(glob.glob(f'{path}/data/**/*.csv', recursive=True))
    runs = []
    for i, f in enumerate(files):
        df = pd.read_csv(f, sep=';', parse_dates=['datetime'])
        df['run_id'] = i
        df['scenario'] = os.path.basename(os.path.dirname(f))
        runs.append(df)
    data = pd.concat(runs, ignore_index=True)
    # the anomaly-free file has no label columns -> it is all "normal"
    data[['anomaly', 'changepoint']] = data[['anomaly', 'changepoint']].fillna(0).astype(int)
    data['t'] = data.groupby('run_id').cumcount()          # seconds since run start
    return data
