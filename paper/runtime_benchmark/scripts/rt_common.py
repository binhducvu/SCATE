import os, sys, time, argparse, importlib.util
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.dummy import DummyRegressor

import pickle
from sklearn.metrics import r2_score, accuracy_score


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = {'reg': os.path.join(SCRIPT_DIR, '../../../data/regression'),
            'cls': os.path.join(SCRIPT_DIR, '../../../data/classification')}

CODE_DIRS = {    
    'scate': os.path.join(SCRIPT_DIR, '../../scate'),
    'lop':   os.path.join(SCRIPT_DIR, '../../other_methods/lop'),
    'fp':    os.path.join(SCRIPT_DIR, '../../other_methods/fp'),
    'fire':  os.path.join(SCRIPT_DIR, '../../other_methods/fire'),
    'te':    os.path.join(SCRIPT_DIR, '../../other_methods/tree_extract'),
    'ssf':   os.path.join(SCRIPT_DIR, '../../other_methods/ssf'),
}

SEEDS = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]   # run r uses SEEDS[r]
ORDER = np.random.default_rng(0).permutation(10)         # config order, same for all methods


def use_code_dir(method):
    """Put this method's own code folder first, so `import utils` finds its utils.py."""
    sys.path.insert(0, os.path.abspath(CODE_DIRS[method]))


def load_as(name, path):
    """Load a file as a module under a unique name (used by fp_scate.py only)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['rf', 'gbm'], required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--task', choices=['reg', 'cls'], required=True)
    p.add_argument('--run', type=int, required=True)
    p.add_argument('--n_threads', type=int, default=5)
    p.add_argument('--out', required=True)
    return p.parse_args()


def load_split(dataset, task, seed):
    df = pd.read_csv(f'{DATA_DIR[task]}/{dataset}.csv')
    X_tr, X_te, y_tr, y_te = train_test_split(df.iloc[:, :-1], df.iloc[:, -1],
                                              test_size=0.25, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.1,
                                              random_state=seed * 10)
    cat = X_tr.select_dtypes(include=['object', 'category']).columns.tolist()
    num = X_tr.select_dtypes(exclude=['object', 'category']).columns.tolist()
    pre = ColumnTransformer([('num', StandardScaler(), num),
                             ('cat', OneHotEncoder(handle_unknown='ignore',
                                                   sparse_output=False), cat)],
                            remainder='passthrough')
    X_tr, X_va, X_te = pre.fit_transform(X_tr), pre.transform(X_va), pre.transform(X_te)
    if task == 'reg':
        ys = [y.to_numpy(dtype=np.float64) for y in (y_tr, y_va, y_te)]
    else:
        enc = LabelEncoder().fit(y_tr)
        ys = [enc.transform(y).astype(np.float64) for y in (y_tr, y_va, y_te)]
    return X_tr, X_va, X_te, *ys


def fit_base_model(model, task, X_tr, y_tr, seed, n_threads, regressor_for_cls=False):
    """Deterministic refit; returns (model, seconds).
    regressor_for_cls=True reproduces the regression workaround used for binary
    classification by FP, FIRE and TE in the main benchmark.
    Constructors and random_state expressions must match your original scripts exactly."""
    t0 = time.perf_counter()
    if model == 'rf':
        use_reg = task == 'reg' or regressor_for_cls
        RF = RandomForestRegressor if use_reg else RandomForestClassifier
        base = RF(n_estimators=250, max_depth=15, random_state=seed * 2, n_jobs=n_threads)
    else:
        base = GradientBoostingRegressor(
            n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed * 2,
            init=DummyRegressor(strategy='constant', constant=0.0))
    base.fit(X_tr, y_tr)
    return base, time.perf_counter() - t0


def write_result(path, row):
    """Append one config's result, in the same CSV style as run_scate."""
    pd.DataFrame([row]).to_csv(path, mode='a', header=not os.path.exists(path), index=False)



def fit_timed(estimator, X, y):
    """Fit and return (estimator, seconds)."""
    t0 = time.perf_counter()
    estimator.fit(X, y)
    return estimator, time.perf_counter() - t0


def time_inference(predict_fn, repeats=5):
    """One warm-up call, then the median wall time over `repeats` calls."""
    out = predict_fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = predict_fn()
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times))


def evaluate(y_true, y_pred, regression, threshold=None):
    """R^2 for regression; accuracy for classification, thresholding if given."""
    y_pred = np.asarray(y_pred).ravel()
    if regression:
        return r2_score(y_true, y_pred)
    if threshold is not None:
        y_pred = (y_pred > threshold).astype(int)
    return accuracy_score(y_true, y_pred)


def size_mb(obj):
    return len(pickle.dumps(obj)) / (1024 ** 2)


def make_row(a, seed, method, cid, params, score, val_score, model_size, training_time,
             shared_time, inference_time, base_time, base_score, **extra):
    row = {'run': a.run, 'seed': seed, 'dataset': a.dataset, 'model': a.model,
           'method': method, 'config': int(cid), 'params': params,
           'score': score, 'val_score': val_score, 'model_size': model_size,
           'training_time': training_time, 'shared_time': shared_time,
           'inference_time': inference_time, 'base_time': base_time, 'base_score': base_score}
    row.update(extra)
    return row