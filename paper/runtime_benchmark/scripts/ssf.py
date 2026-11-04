# ssf.py — SSF runtime benchmark (RF only)
from rt_common import *
from sklearn.linear_model import Ridge, LogisticRegression

METHOD = 'ssf'
DECIMALS = 4
_GRID = np.array([0.02 * i for i in range(1, 26)])              # original grid
THRESHOLDS = _GRID[np.round(np.linspace(0, 24, 10)).astype(int)]


# ----------------------------------------------------------------------
# SSF internals, copied from ssf.py
# ----------------------------------------------------------------------
def extract_ssf_stumps(rf, threshold=0.4, decimal_places=4):
    stumps = set()
    for estimator in rf.estimators_:
        tree = estimator.tree_
        for i in range(tree.node_count):
            left, right = tree.children_left[i], tree.children_right[i]
            if left != right:
                n_left, n_right = tree.n_node_samples[left], tree.n_node_samples[right]
                total = n_left + n_right
                if total > 0 and min(n_left, n_right) / total >= threshold:
                    stumps.add((tree.feature[i],
                                np.round(tree.threshold[i], decimals=decimal_places)))
    return list(stumps)


def transform_ssf(X, stumps):
    X_prime = np.zeros((X.shape[0], len(stumps)), dtype=np.float32)
    for idx, (feat, thresh) in enumerate(stumps):
        X_prime[:, idx] = (X[:, feat] <= thresh).astype(np.float32)
    return X_prime


# ----------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------
def main(a):
    if a.model != 'rf':
        raise SystemExit('SSF is RF-only; run it with --model rf.')
    seed = SEEDS[a.run]
    regression = a.task == 'reg'

    X_tr, X_va, X_te, y_tr, y_va, y_te = load_split(a.dataset, a.task, seed)
    X_tr, X_va, X_te = (np.array(X, dtype=np.float64) for X in (X_tr, X_va, X_te))
    if not regression:                                 # RF classifier used integer labels
        y_tr, y_va, y_te = (y.astype(np.int64) for y in (y_tr, y_va, y_te))

    RF = RandomForestRegressor if regression else RandomForestClassifier
    base = RF(n_estimators=250, max_depth=15, random_state=seed * 2, n_jobs=a.n_threads)
    base, base_time = fit_timed(base, X_tr, y_tr)
    base_score = evaluate(y_te, base.predict(X_te), regression)

    for cid in ORDER:
        thresh = THRESHOLDS[cid]
        t0 = time.perf_counter()
        stumps = extract_ssf_stumps(base, threshold=thresh, decimal_places=DECIMALS)
        if len(stumps) == 0:                           # original returned -999; record NaN
            write_result(a.out, make_row(
                a, seed, METHOD, cid, f'threshold={thresh:.2f}', np.nan, np.nan, np.nan,
                time.perf_counter() - t0, 0.0, np.nan, base_time, base_score))
            continue
        lm = Ridge(alpha=1.0) if regression else LogisticRegression(max_iter=1000)
        lm.fit(transform_ssf(X_tr, stumps), y_tr)
        training_time = time.perf_counter() - t0

        # Inference now includes the stump transform (the original timed it as training)
        pred, inference_time = time_inference(lambda: lm.predict(transform_ssf(X_te, stumps)))
        score = evaluate(y_te, pred, regression)
        val_score = evaluate(y_va, lm.predict(transform_ssf(X_va, stumps)), regression)

        stumps_np = np.array(stumps, dtype=np.float32)
        lm_params = (lm.coef_.astype(np.float32), np.array(lm.intercept_, dtype=np.float32))
        model_size = size_mb(stumps_np) + size_mb(lm_params)     # original size measure

        write_result(a.out, make_row(
            a, seed, METHOD, cid, f'threshold={thresh:.2f}', score, val_score, model_size,
            training_time, 0.0, inference_time, base_time, base_score))


if __name__ == '__main__':
    main(parse_args())