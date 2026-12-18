"""Single place for constants, so no value is defined twice."""

SEED = 42
SKAB_URL = "https://github.com/waico/SKAB.git"   # dataset: https://github.com/waico/SKAB

SENSORS = ['Accelerometer1RMS', 'Accelerometer2RMS', 'Current', 'Pressure',
           'Temperature', 'Thermocouple', 'Voltage', 'Volume Flow RateRMS']
META = ['run_id', 'scenario', 't', 'anomaly', 'changepoint']   # never used as model input
WINDOWS = (10, 30)                                              # seconds (data is 1 Hz)

MODELS = ['dummy', 'logreg', 'rf', 'gb']
GRIDS = {'dummy': [{}], 'logreg': [{}],
         'rf': [{'min_samples_leaf': 5}, {'min_samples_leaf': 50}],
         'gb': [{'learning_rate': 0.05, 'max_depth': 3}, {'learning_rate': 0.1, 'max_depth': 6}]}
FIXED = {'logreg': {}, 'rf': {'min_samples_leaf': 50},
         'gb': {'learning_rate': 0.05, 'max_depth': 3}}         # used where no tuning is needed

N_OUTER, N_INNER = 5, 3
GAP, MAX_LEN = 10, 60          # alarm merging: alerts <10 s apart form one event; re-raise every 60 s
COST_RATIOS = [1, 5, 10, 50]   # hypothetical C_FN : C_FP

