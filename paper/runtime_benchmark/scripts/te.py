# te.py — TreeExtract runtime benchmark (RF and GBM), merged from treeextract_rf.py and treeextract_gbm.py
import rt_common
rt_common.use_code_dir('te')

import methods
from rt_common import *

METHOD = 'te'


def lambdas_for(model, regression):
    """10 values from the original grids, in the original descending path order."""
    if model == 'gbm' and not regression:
        return np.flip(np.logspace(-3, 1, 50))[::5]
    return np.flip(np.logspace(1, 4, 50))[::5]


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
        base = GradientBoostingRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                                         random_state=seed * 2,
                                         init=DummyRegressor(strategy='constant', constant=0.0))
    base, base_time = fit_timed(base, X_tr, y_tr)
    thr = None if regression else 0.5
    base_score = evaluate(y_te, base.predict(X_te), regression,
                          thr if a.model == 'gbm' else None)

    tree_list = list(base.estimators_) if a.model == 'rf' else [e[0] for e in base.estimators_]
    y_mean = float(np.mean(y_tr)) if (regression or a.model == 'gbm') else 0.0   # as originals
    lambdas = lambdas_for(a.model, regression)

    # ---- Timed once per run: ensemble details + the whole regularisation path ----
    t0 = time.perf_counter()
    M_all, c_all, _, _, _, blocks = methods.get_ensemble_details(X_tr, tree_list)
    w_res, z_res, _, _ = methods.CBCD_path_preload(
        lambdas, y_tr - y_mean, M_all, c_all, blocks,
        lambda_ridge=0.01, a_array=[], warm_start=True, debias=False,
        ILP_tol=0.001, cbcd_tol=1e-3, early_stop_support=0)
    shared_time = time.perf_counter() - t0

    # Test decision paths: part of inference, identical for every config -> build and time once
    t0 = time.perf_counter()
    M_te = [t.decision_path(X_te).tocsc() for t in tree_list]
    t_paths = time.perf_counter() - t0
    M_va = [t.decision_path(X_va).tocsc() for t in tree_list]

    for cid in range(len(z_res)):
        z_array, w_array = z_res[cid], w_res[cid]
        pred, t_pred = time_inference(lambda: methods.get_pred(M_te, z_array, w_array))
        score = evaluate(y_te, pred + y_mean, regression, thr)
        val_score = evaluate(y_va, methods.get_pred(M_va, z_array, w_array) + y_mean,
                             regression, thr)

        sparse_rep = []
        for z, w in zip(z_array, w_array):
            z_np, w_np = np.array(z), np.array(w)
            idx = np.nonzero(z_np)[0]
            sparse_rep.append((idx, z_np[idx], w_np[idx]))
        nonzeros = sum(len(z) for _, z, _ in sparse_rep)

        write_result(a.out, make_row(
            a, seed, METHOD, cid, f'lambda={lambdas[cid]:.4g}', score, val_score,
            size_mb(sparse_rep), 0.0, shared_time, t_paths + t_pred, base_time, base_score,
            nonzeros=nonzeros))


if __name__ == '__main__':
    main(parse_args())