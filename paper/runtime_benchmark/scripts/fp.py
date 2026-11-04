import rt_common
rt_common.use_code_dir('fp')

from utils import *            # nodes_per_layer, total_nodes, get_node2value_rf/_gbm, depth_difference_list
from optimize import *         # solve_weighted, prune_polish
from minimal_tree import *     # convert_to_minimal_rf, convert_to_minimal_gbm
from rt_common import *        # last, so shared helpers are never shadowed

METHOD = 'fp'
# 10 values from each original grid, in the original descending (warm-started) order
ALPHAS = {'rf':  np.flip(np.logspace(-2, 1.5, 50))[::5],
          'gbm': np.flip(np.logspace(-6, 2.5, 100))[::10]}


def main(a):
    seed = SEEDS[a.run]
    regression = a.task == 'reg'
    is_class = not regression

    X_tr, X_va, X_te, y_tr, y_va, y_te = load_split(a.dataset, a.task, seed)
    X_tr, X_va, X_te = (np.ascontiguousarray(X, dtype=np.float64) for X in (X_tr, X_va, X_te))

    # Targets as in the originals: FP standardises regression targets
    if regression:
        y_scaler = StandardScaler().fit(y_tr.reshape(-1, 1))
        y_fit = y_scaler.transform(y_tr.reshape(-1, 1)).ravel()
        unscale = lambda p: y_scaler.inverse_transform(np.asarray(p).reshape(-1, 1)).ravel()
    else:
        y_fit = y_tr.astype(np.int64) if a.model == 'rf' else y_tr
        unscale = lambda p: p

    # Base model, as in the originals
    if a.model == 'rf':
        RF = RandomForestRegressor if regression else RandomForestClassifier
        base = RF(n_estimators=250, max_depth=15, random_state=seed * 2, n_jobs=a.n_threads)
    else:
        base = GradientBoostingRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                                         random_state=seed * 2, init='zero')
    base, base_time = fit_timed(base, X_tr, y_fit)
    base_thr = 0.5 if (a.model == 'gbm' and is_class) else None
    base_score = evaluate(y_te, unscale(base.predict(X_te)), regression, base_thr)

    # ---- Timed once per run: FP preprocessing ----
    t0 = time.perf_counter()
    if a.model == 'rf':
        tree_list = list(base.estimators_)
        learning_rate = 1.0 / base.n_estimators
        node2value = get_node2value_rf(tree_list,
                                       task='regression' if regression else 'classification')
    else:
        tree_list = [est[0] for est in base.estimators_]
        learning_rate = base.learning_rate
        node2value = get_node2value_gbm(tree_list)
    W_array = nodes_per_layer(tree_list)
    normalization = total_nodes(tree_list)
    diff_arrays = [np.ascontiguousarray(d, dtype=np.float64)
                   for d in depth_difference_list(tree_list, base.max_depth, X_tr, node2value)]
    shared_time = time.perf_counter() - t0

    # ---- Regularisation path, warm-started as in the originals ----
    warm_start = None
    for cid, alpha in enumerate(ALPHAS[a.model]):
        t0 = time.perf_counter()
        if a.model == 'rf':
            vars1 = solve_weighted(y_fit, tree_list, diff_arrays, alpha, learning_rate, W_array,
                                   normalization, is_xgb=False, is_classification=is_class,
                                   warm_start=warm_start)
            coef, _ = prune_polish(diff_arrays, y_fit, vars1, learning_rate,
                                   is_xgb=False, is_classification=is_class)
            pruned = convert_to_minimal_rf(tree_list, node2value, vars1, coef, is_class=is_class)
        else:
            vars1 = solve_weighted(y_fit, tree_list, diff_arrays, alpha, learning_rate, W_array,
                                   normalization, is_xgb=False, is_classification=False,
                                   base_score=0.0, warm_start=warm_start)
            coef, intercept = prune_polish(diff_arrays, y_fit, vars1, learning_rate,
                                           is_xgb=False, is_classification=False)
            pruned = convert_to_minimal_gbm(base, tree_list, node2value, vars1, coef, intercept,
                                            is_class=is_class)
        training_time = time.perf_counter() - t0
        warm_start = vars1

        pred, inference_time = time_inference(lambda: pruned.predict(X_te))
        score = evaluate(y_te, unscale(pred), regression)
        val_score = evaluate(y_va, unscale(pruned.predict(X_va)), regression)

        write_result(a.out, make_row(
            a, seed, METHOD, cid, f'alpha={alpha:.4g}', score, val_score, size_mb(pruned),
            training_time, shared_time, inference_time, base_time, base_score))


if __name__ == '__main__':
    main(parse_args())