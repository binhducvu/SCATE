# lop.py — LOP runtime benchmark (RF and GBM), merged from lop.py and lop_gbm.py
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'      # as in the original GBM script; must come first
from rt_common import *
from sklearn.metrics import root_mean_squared_error, balanced_accuracy_score
import tree_compress
import veritas

METHOD = 'lop'
TOLS = np.logspace(-2, 0, 10)       # 10 tolerances in [0.01, 1]
LOP_TIMEOUT = 10_800                # replaces the original 600 s; the 3 h run cap applies anyway


def gbm_rmse(y_true, y_pred):
    return root_mean_squared_error(y_true, y_pred.flatten())


def gbm_bacc(y_true, y_pred):
    return balanced_accuracy_score(y_true, (y_pred.flatten() > 0.5).astype(int))


def lop_compress(base, X_tr, y_tr, X_te, y_te, X_va, y_va, tol, model, regression):
    """Same criteria as the originals: absolute score drop for RF, relative RMSE / balanced
    accuracy drop for GBM."""
    at_orig = veritas.get_addtree(base, silent=True)
    data = tree_compress.Data(X_tr, y_tr, X_te, y_te, X_va, y_va)
    if model == 'rf':
        score = r2_score if regression else accuracy_score
        isworse = lambda v, ref: ref - v > tol
    elif regression:
        score, isworse = gbm_rmse, (lambda v, ref: ref * (1 + tol) < v)
    else:
        score, isworse = gbm_bacc, (lambda v, ref: ref - v > tol)
    compr = tree_compress.Compress(data, at_orig, score=score, isworse=isworse, silent=True)
    return compr.compress(max_rounds=2, timeout=LOP_TIMEOUT)


def main(a):
    seed = SEEDS[a.run]
    regression = a.task == 'reg'

    X_tr, X_va, X_te, y_tr, y_va, y_te = load_split(a.dataset, a.task, seed)
    X_tr, X_va, X_te = (np.array(X, dtype=np.float64) for X in (X_tr, X_va, X_te))
    if a.model == 'rf' and not regression:            # RF classifier used integer labels
        y_tr, y_va, y_te = (y.astype(np.int64) for y in (y_tr, y_va, y_te))

    if a.model == 'rf':
        RF = RandomForestRegressor if regression else RandomForestClassifier
        base = RF(n_estimators=250, max_depth=15, random_state=seed * 2, n_jobs=a.n_threads)
    else:
        base = GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=seed * 2,
                                         init=DummyRegressor(strategy='constant', constant=0))
    base, base_time = fit_timed(base, X_tr, y_tr)
    base_thr = 0.5 if (a.model == 'gbm' and not regression) else None
    base_score = evaluate(y_te, base.predict(X_te), regression, base_thr)

    thr = None if regression else 0.5
    for cid in ORDER:
        tol = TOLS[cid]
        t0 = time.perf_counter()
        at_pruned = lop_compress(base, X_tr, y_tr, X_te, y_te, X_va, y_va, tol, a.model, regression)
        training_time = time.perf_counter() - t0

        pred, inference_time = time_inference(lambda: at_pruned.eval(X_te).flatten())
        score = evaluate(y_te, pred, regression, thr)
        val_score = evaluate(y_va, at_pruned.eval(X_va).flatten(), regression, thr)

        write_result(a.out, make_row(
            a, seed, METHOD, cid, f'tol={tol:.4g}', score, val_score, size_mb(at_pruned),
            training_time, 0.0, inference_time, base_time, base_score))


if __name__ == '__main__':
    main(parse_args())