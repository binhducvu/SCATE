# fire.py — FIRE runtime benchmark (RF and GBM), merged from fire_rf.py and fire_gbm.py
from rt_common import *
import scipy.sparse
import scipy.sparse.linalg
from numba import jit

METHOD = 'fire'
ALPHAS = np.logspace(np.log10(100), np.log10(0.001), num=50)[::5]   # original grid, descending


# ----------------------------------------------------------------------
# FIRE internals, copied from fire_rf.py
# ----------------------------------------------------------------------
def get_tree_matrix_sparse(X, tree1):
    X_arr = X.values if hasattr(X, 'values') else X
    leaves_index = tree1.apply(X_arr)
    values = np.ndarray.flatten(tree1.tree_.value)
    leaf_all = np.where(tree1.tree_.feature < 0)[0]
    leaf_all.sort()
    leaf_to_col = {leaf_id: col_idx for col_idx, leaf_id in enumerate(leaf_all)}
    N = len(leaves_index)
    rows = np.arange(N)
    cols = np.array([leaf_to_col[node] for node in leaves_index])
    data = values[leaves_index]
    matrix_temp = scipy.sparse.coo_matrix((data, (rows, cols)), shape=(N, len(leaf_all))).tocsc()
    return matrix_temp, leaf_all


def get_node_matrix_sparse(X, tree_list):
    matrix_full, nodes = get_tree_matrix_sparse(X, tree_list[0])
    node_list = [nodes]
    for tree1 in tree_list[1:]:
        matrix_temp, nodes = get_tree_matrix_sparse(X, tree1)
        node_list.append(nodes)
        matrix_full = scipy.sparse.hstack([matrix_full, matrix_temp])
    return matrix_full.tocsc(), node_list


@jit(nopython=True)
def compute_residual(y, y_full, M_temp, w_temp):
    return y - (y_full - M_temp @ w_temp)


@jit(nopython=True)
def evaluate_gradient(y, M, w):
    diff = y - M @ w
    return -np.transpose(M) @ diff


@jit(nopython=True)
def soft_threshold(coef, alpha_lasso):
    temp = np.abs(coef) - alpha_lasso
    temp[temp < 0] = 0
    return np.multiply(np.sign(coef), temp)


@jit(nopython=True)
def MCplus_threshold(coef, alpha_lasso, gamma, L):
    gamma1 = gamma / L
    c1 = np.abs(coef) <= alpha_lasso * gamma1
    c2 = np.abs(coef) > alpha_lasso * gamma1
    temp = np.zeros(len(coef))
    temp[c1] = soft_threshold(coef[c1], alpha_lasso / L) * (gamma1 * L) / (gamma1 * L - 1)
    temp[c2] = coef[c2]
    return temp


@jit(nopython=True)
def l2_norm(r):
    return r @ r


@jit(nopython=True)
def MCplus_loss(w, alpha_lasso, gamma):
    c1 = np.abs(w) <= alpha_lasso * gamma
    c2 = np.abs(w) > alpha_lasso * gamma
    t1 = np.sum(alpha_lasso * (np.abs(w[c1] - w[c1]**2 / (2 * alpha_lasso * gamma))))
    t2 = np.sum(c2) * 0.5 * gamma * alpha_lasso**2
    return t1 + t2


def evaluate_full_gradient(y, M, w):
    diff = y - M @ w
    return -np.transpose(M) @ diff


@jit(nopython=True)
def BGS_selection(gradient, blocks):
    gradient_l2 = np.array([l2_norm(gradient[blocks[i]:blocks[i+1]]) for i in range(len(blocks)-1)])
    return np.argmax(gradient_l2)


@jit(nopython=True)
def shrinkage_operator(x, lambda1):
    cond = (np.abs(x) >= lambda1)
    shrunk_vector = np.zeros(len(x))
    shrunk_vector[cond] = x[cond] - np.sign(x[cond]) * lambda1
    return shrunk_vector


def MCP_steepest_direction(y, M, w, alpha_lasso, gamma, L_list):
    gradient = evaluate_full_gradient(y, M, w)
    steepest_vector = np.zeros(len(w))
    cond1 = ((w != 0) & (np.abs(w) <= alpha_lasso * gamma / L_list))
    cond2 = (np.abs(w) > alpha_lasso * gamma / L_list)
    steepest_vector[cond2] = gradient[cond2]
    steepest_vector[cond1] = (gradient[cond1] + np.sign(w[cond1]) * alpha_lasso
                              - w[cond1] / (gamma / L_list[cond1]))
    steepest_vector[w == 0] = shrinkage_operator(gradient[w == 0], alpha_lasso)
    return steepest_vector


def MCP_GBCD(M, y, blocks, alpha_lasso, gamma, num_prox_iters, threshold, warm_start=[]):
    if len(warm_start) == 0:
        w = np.zeros(M.shape[1])
        y_update = np.zeros(len(y))
    else:
        w = warm_start.copy()
        y_update = M @ w

    nblocks = len(blocks) - 1
    L_dict = {}
    L_list = np.zeros(M.shape[1])
    for ind1 in range(0, nblocks):
        ind_start, ind_end = blocks[ind1], blocks[ind1 + 1]
        M_temp = np.array(M[:, ind_start:ind_end].todense())
        L = scipy.sparse.linalg.eigsh(np.transpose(M_temp) @ M_temp,
                                      k=1, which='LM', return_eigenvectors=False)[0]
        L_dict[ind1] = L
        L_list[ind_start:ind_end] = L

    iter1 = 0
    converged = False
    loss_sequence = []
    mcp_losses = np.zeros(nblocks)
    while not converged:
        gradient = MCP_steepest_direction(y, M, w, alpha_lasso, gamma, L_list)
        ind = BGS_selection(gradient, blocks)
        ind_start, ind_end = blocks[ind], blocks[ind + 1]
        w_temp = w[ind_start:ind_end]
        M_temp = np.array(M[:, ind_start:ind_end].todense())
        y_temp = compute_residual(y, y_update, M_temp, w_temp)
        L = L_dict[ind]
        for _ in range(num_prox_iters):
            theta_bar = w_temp - (1 / L) * evaluate_gradient(y_temp, M_temp, w_temp)
            w_temp = MCplus_threshold(theta_bar, alpha_lasso, gamma, L)
        w[ind_start:ind_end] = w_temp
        r = y_temp - M_temp @ w_temp
        y_update = y - r
        mcp_losses[ind] = MCplus_loss(w_temp, alpha_lasso, gamma / L)
        loss = (l2_norm(r) / 2 + np.sum(mcp_losses)) / len(r)
        loss_sequence.append(loss)
        if len(loss_sequence) >= 2:
            converged = np.abs(loss_sequence[-1] - loss_sequence[-2]) <= threshold
        iter1 += 1
    return w, iter1, loss_sequence


# ----------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------
def main(a):
    seed = SEEDS[a.run]
    regression = a.task == 'reg'

    X_tr, X_va, X_te, y_tr, y_va, y_te = load_split(a.dataset, a.task, seed)
    X_tr, X_va, X_te = (np.array(X, dtype=np.float64) for X in (X_tr, X_va, X_te))

    # Targets as in the originals: standardised (regression) or centred (classification)
    if regression:
        scaler = StandardScaler().fit(y_tr.reshape(-1, 1))
        sc = lambda y: scaler.transform(y.reshape(-1, 1)).ravel()
        y_fit = sc(y_tr)
    else:
        y_mean = float(np.mean(y_tr))
        y_fit = y_tr - y_mean

    def score_of(pred, y_raw):
        if regression:                                   # R^2 on the standardised scale
            return evaluate(sc(y_raw), pred, True)
        if a.model == 'rf':                              # un-centre, threshold at 0.5
            return evaluate(y_raw, pred + y_mean, False, threshold=0.5)
        return evaluate(((y_raw - y_mean) > 0).astype(int), pred, False, threshold=0.0)

    # Base model: a regressor for both tasks, as in the originals
    if a.model == 'rf':
        base = RandomForestRegressor(n_estimators=250, max_depth=15, random_state=seed * 2,
                                     n_jobs=a.n_threads)
    else:
        base = GradientBoostingRegressor(n_estimators=100, max_depth=6,
                                         random_state=seed * 2)       # default init, as original
    base, base_time = fit_timed(base, X_tr, y_fit)
    base_score = score_of(base.predict(X_te), y_te)
    tree_list = list(base.estimators_) if a.model == 'rf' else [e[0] for e in base.estimators_]

    # ---- Timed once per run: training node matrix ----
    t0 = time.perf_counter()
    M_train, nodes = get_node_matrix_sparse(X_tr, tree_list)
    blocks = np.insert(np.cumsum([len(n) for n in nodes]), 0, 0)
    shared_time = time.perf_counter() - t0

    # Test node matrix: part of inference and identical for every config -> build and time once
    t0 = time.perf_counter()
    M_te, _ = get_node_matrix_sparse(X_te, tree_list)
    t_te_matrix = time.perf_counter() - t0
    M_va, _ = get_node_matrix_sparse(X_va, tree_list)

    # RF warm-starts along the path (as in the original); GBM did not, so uses ORDER
    order = range(len(ALPHAS)) if a.model == 'rf' else ORDER
    w_prev = []
    for cid in order:
        alpha = ALPHAS[cid]
        t0 = time.perf_counter()
        w, _, _ = MCP_GBCD(M_train, y_fit, blocks, alpha_lasso=alpha, gamma=1.1,
                           num_prox_iters=5, threshold=1e-3,
                           warm_start=w_prev if a.model == 'rf' else [])
        training_time = time.perf_counter() - t0
        if a.model == 'rf':
            w_prev = w

        pred, t_pred = time_inference(lambda: M_te @ w)
        score = score_of(pred, y_te)
        val_score = score_of(M_va @ w, y_va)
        model_size = np.sum(w != 0) * 12 / (1024 ** 2)         # original size measure

        write_result(a.out, make_row(
            a, seed, METHOD, cid, f'alpha={alpha:.4g}', score, val_score, model_size,
            training_time, shared_time, t_te_matrix + t_pred, base_time, base_score))


if __name__ == '__main__':
    main(parse_args())