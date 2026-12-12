from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .config import SEED


def make_model(name, **params):
    if name == 'dummy':
        return DummyClassifier(strategy='prior')
    if name == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=1000, class_weight='balanced', random_state=SEED))
    if name == 'rf':
        return RandomForestClassifier(n_estimators=100, max_samples=0.5, class_weight='balanced_subsample',
                                      n_jobs=-1, random_state=SEED, **params)
    if name == 'gb':
        return HistGradientBoostingClassifier(class_weight='balanced', random_state=SEED, **params)
    raise ValueError(name)
