

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'      # as in the original GBM script; must come first

from scate import *                               # SCATE's code path, subsample, spectral_rf,
                                                  # spectral_gbm, CONFIGS, M, EPOCHS, torch, ...
import copy
from fp_utils import (nodes_per_layer, total_nodes, get_node2value_rf, get_node2value_gbm,
                      depth_difference_list)
from optimize import solve_weighted, prune_polish
from minimal_tree import convert_to_minimal_gbm
from rt_common import *                           # last, so shared helpers are never shadowed

METHOD = 'fp_scate'
FP_ALPHAS = np.logspace(-6, 2.5, 50)             # original FP-SCATE path (ascending, warm-started)
ABSERR = {'reg': 0.02, 'cls': 0.005}             # original tolerance on the validation score


# ----------------------------------------------------------------------
# FP stage, as in the original scripts
# ----------------------------------------------------------------------
def get_scate_safe_pruned_model(original_model, vars1, coef, node2value, regression):
    """Copied from fp_scate_big.py: a depth-pruned copy of the sklearn RF, usable by SCATE."""
    pruned_rf = copy.deepcopy(original_model)
    tree_list = list(pruned_rf.estimators_)

    kept_tree_indices = np.where(np.any(vars1 > 0, axis=1))[0]
    if len(kept_tree_indices) == 0:
        kept_tree_indices = np.array([0])

    new_estimators = []
    for i in kept_tree_indices:
        t = tree_list[i]
        v_z = vars1[i]
        c = coef[i]
        cutoff = np.where(v_z > 0)[0][-1] + 1 if np.any(v_z > 0) else 1

        def get_depths(curr, d, depths):
            depths[curr] = d
            if t.tree_.children_left[curr] != -1:
                get_depths(t.tree_.children_left[curr], d + 1, depths)
                get_depths(t.tree_.children_right[curr], d + 1, depths)

        depths = np.zeros(t.tree_.node_count)
        get_depths(0, 0, depths)

        at_limit = np.where(depths == cutoff)[0]
        t.tree_.children_left[at_limit] = -1
        t.tree_.children_right[at_limit] = -1

        for node_idx in range(t.tree_.node_count):
            if depths[node_idx] <= cutoff:
                if regression:
                    t.tree_.value[node_idx, 0, 0] = node2value[i][node_idx] * c
                else:
                    t.tree_.value[node_idx, 0, 0] = (1.0 - node2value[i][node_idx]) * c
                    t.tree_.value[node_idx, 0, 1] = node2value[i][node_idx] * c
            else:
                t.tree_.children_left[node_idx] = -1
                t.tree_.children_right[node_idx] = -1
                t.tree_.value[node_idx] = 0.0
        new_estimators.append(t)

    pruned_rf.estimators_ = new_estimators
    pruned_rf.n_estimators = len(new_estimators)
    return pruned_rf


def fp_select(model, base, y_fit, X_tr, X_va, y_va_fit, regression, abserr):
    """Run FP's path and keep the model with the fewest trees whose validation score is within
    `abserr` of the base model's. Returns (pruned_model, number_of_kept_trees)."""
    if model == 'rf':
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
    diff_train = depth_difference_list(tree_list, base.max_depth,
                                       np.ascontiguousarray(X_tr), node2value)
    diff_val = depth_difference_list(tree_list, base.max_depth,
                                     np.ascontiguousarray(X_va), node2value)

    base_val_pred = base.predict(X_va)
    if regression:
        base_val_score = r2_score(y_va_fit, base_val_pred)
    elif model == 'rf':
        base_val_score = accuracy_score(y_va_fit, base_val_pred)
    else:
        base_val_score = accuracy_score(y_va_fit, (base_val_pred > 0.5).astype(int))

    warm_start, best, smallest = None, None, np.inf
    for alpha in FP_ALPHAS:
        if model == 'rf':
            vars1 = solve_weighted(y_fit, tree_list, diff_train, alpha, learning_rate, W_array,
                                   normalization, False, not regression, warm_start=warm_start)
            coef, _ = prune_polish(diff_train, y_fit, vars1, learning_rate, False, not regression)
            intercept = 0.0                         # the RF validation prediction had no intercept
        else:
            vars1 = solve_weighted(y_fit, tree_list, diff_train, alpha, learning_rate, W_array,
                                   normalization, is_xgb=False, is_classification=False,
                                   base_score=0.0, warm_start=warm_start)
            coef, intercept = prune_polish(diff_train, y_fit, vars1, learning_rate,
                                           is_xgb=False, is_classification=False)
        warm_start = vars1

        kept = np.where(np.any(vars1 > 0, axis=1))[0]
        if len(kept) == 0:
            continue
        pred_val = np.full(len(y_va_fit), float(intercept))
        for idx in kept:
            pred_val += np.dot(diff_val[idx], vars1[idx]) * learning_rate * coef[idx]
        val_score = (r2_score(y_va_fit, pred_val) if regression
                     else accuracy_score(y_va_fit, (pred_val > 0.5).astype(int)))

        if best is None:
            best = (np.copy(vars1), np.copy(coef), intercept)
        if val_score >= base_val_score - abserr and len(kept) < smallest:
            smallest = len(kept)
            best = (np.copy(vars1), np.copy(coef), intercept)

    if best is None:
        raise RuntimeError('FP kept no trees for any alpha; cannot build a pruned model.')
    vars1, coef, intercept = best
    if model == 'rf':
        pruned = get_scate_safe_pruned_model(base, vars1, coef, node2value, regression)
    else:
        pruned = convert_to_minimal_gbm(base, tree_list, node2value, vars1, coef, intercept,
                                        is_class=not regression)
    return pruned, int(np.sum(np.any(vars1 > 0, axis=1)))


# ----------------------------------------------------------------------
# One run: one seed, all 10 configurations
# ----------------------------------------------------------------------
def main(a):
    torch.set_num_threads(a.n_threads)
    torch.set_num_interop_threads(1)
    device = torch.device('cpu')                  # CPU only, by design
    seed = SEEDS[a.run]
    regression = a.task == 'reg'

    X_tr, X_va, X_te, y_tr, y_va, y_te = load_split(a.dataset, a.task, seed)
    X_tr, X_va, X_te = (np.asarray(X, dtype=np.float64) for X in (X_tr, X_va, X_te))

    # Targets as in the originals: standardised for regression, float labels for classification
    if regression:
        scaler = StandardScaler().fit(y_tr.reshape(-1, 1))
        sc = lambda y: scaler.transform(y.reshape(-1, 1)).ravel()
        y_tr_s, y_va_s, y_te_s = sc(y_tr), sc(y_va), sc(y_te)
    else:
        y_tr_s, y_va_s, y_te_s = y_tr, y_va, y_te

    # Base model, fitted on the (standardised) targets as in the originals
    if a.model == 'rf':
        RF = RandomForestRegressor if regression else RandomForestClassifier
        base = RF(n_estimators=250, max_depth=15, random_state=seed * 2, n_jobs=a.n_threads)
    else:
        base = GradientBoostingRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                                         random_state=seed * 2,
                                         init=DummyRegressor(strategy='constant', constant=0.0))
    base, base_time = fit_timed(base, X_tr, y_tr_s)
    base_thr = 0.5 if (a.model == 'gbm' and not regression) else None
    base_score = evaluate(y_te_s, base.predict(X_te), regression, base_thr)

    # SCATE targets as in the originals: RF uses standardised targets, GBM uses raw targets
    y_scate_tr, y_scate_te = (y_tr_s, y_te_s) if a.model == 'rf' else (y_tr, y_te)
    X_k, y_k = subsample(X_tr, y_scate_tr, seed)

    # ---- Timed once per run: FP stage + operator construction + decomposition ----
    t0 = time.perf_counter()
    pruned, n_kept = fp_select(a.model, base, y_tr_s, X_tr, X_va, y_va_s,
                               regression, ABSERR[a.task])
    fp_time = time.perf_counter() - t0
    spec = spectral_rf(pruned, X_k, X_va) if a.model == 'rf' else spectral_gbm(pruned, X_k, X_va)
    shared_time = time.perf_counter() - t0

    # Optional one-off check that the fast smoother matches the original on the pruned GBM
    if os.environ.get('CHECK_SMOOTHER') == '1' and a.model == 'gbm':
        S_old, V_old = create_S_from_gbm(pruned, X_k, X_va, verbose=0)
        S_new, V_new = create_S_from_gbm_fast(pruned, X_k, X_va)
        print(f'CHECK_SMOOTHER: train match={np.allclose(S_old, S_new, atol=1e-10)}  '
              f'val match={np.allclose(V_old, V_new, atol=1e-10)}  '
              f'max diff={np.abs(S_old - S_new).max():.2e}', flush=True)

    for cid in ORDER:
        width, depth = CONFIGS[cid]
        if a.model == 'rf':
            psi_M, lambda_M, psi_val = spec
            train_args = [width, depth, X_k, X_va, psi_M, lambda_M, psi_val, M, device, EPOCHS]
            score, _, t_train, t_inf, size = training_loop(
                train_args, psi_M, lambda_M, pruned, None, X_te, y_k, y_scate_te,
                None, device, 0.0, regression, compute_frob=False)
        else:
            U_M, Sigma_M, Vh_M, U_val = spec
            train_args = [width, depth, X_k, X_va, U_M, Sigma_M, U_val, M, device, EPOCHS]
            score, _, t_train, t_inf, size = training_loop_gbm(
                train_args, U_M, Sigma_M, Vh_M, None, X_te, y_k, y_scate_te,
                device, 0.0, regression=regression)

        write_result(a.out, make_row(
            a, seed, METHOD, cid, f'width={width},depth={depth}', score, np.nan, size,
            t_train, shared_time, t_inf, base_time, base_score,
            width=width, depth=depth, m=M, fp_time=fp_time, n_kept_trees=n_kept))


if __name__ == '__main__':
    main(parse_args())