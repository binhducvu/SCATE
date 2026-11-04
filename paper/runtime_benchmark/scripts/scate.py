# scate.py — SCATE runtime benchmark for RF (kernel) and GBM (smoother).
#
# Usage (called by runtime.sh):
#   python scate.py --model {rf,gbm} --dataset <name> --task {reg,cls} \
#                   --run <0-9> --n_threads 5 --out <path>.csv
#
# Timing:
#   shared_time   = operator construction + decomposition + validation extension,
#                   paid once per run and shared by all 10 configurations
#   training_time = network training + coefficient computation, per configuration
#   base_time     = base-model fit (reported, but not part of compression time)

import rt_common
rt_common.use_code_dir('scate')       # SCATE's own model.py, utils.py, trainer.py

import torch
from scipy.sparse import csr_matrix, csr_array
from scipy.sparse.linalg import eigsh, svds
from model import *
from utils import *                   # make_adjacency, new_adjacency, ...
from trainer import *                 # training_loop, training_loop_gbm
from rt_common import *               # last, so shared helpers are never shadowed

METHOD = 'scate'
M = 50                                # number of spectral components
EPOCHS = 200
N_KERNEL_MAX = 10_000                 # operator built on at most this many training points

CONFIGS = [(4, 1), (8, 1), (8, 2), (16, 2), (16, 3),
           (32, 2), (32, 3), (64, 2), (64, 3), (128, 2)]



def subsample(X, y, seed):
    """Same RandomState and draw as the original scripts, so the subsample matches."""
    n = X.shape[0]
    if n > N_KERNEL_MAX:
        idx = np.random.RandomState(seed).choice(n, N_KERNEL_MAX, replace=False)
        return X[idx], y[idx]
    return X, y



# GBM smoother: exact leaf-averaging version of create_S_from_gbm

def create_S_from_gbm_fast(gbm, X_train, X_other):
    """Exact equivalent of utils.create_S_from_gbm, using leaf averaging instead of
    dense N x N products (about N^2 per tree instead of N^3).

    Returns (S_train, S_other): the training smoother, and the smoother rows for
    X_other against the training points."""
    lr = gbm.learning_rate
    L_tr, L_ot = gbm.apply(X_train), gbm.apply(X_other)
    if L_tr.ndim == 3:
        L_tr, L_ot = L_tr[:, :, 0], L_ot[:, :, 0]
    n_tr, n_trees = L_tr.shape
    n_ot = L_ot.shape[0]
    rows_tr, rows_ot = np.arange(n_tr), np.arange(n_ot)

    S_tr = np.zeros((n_tr, n_tr), dtype=np.float64)
    S_ot = np.zeros((n_ot, n_tr), dtype=np.float64)

    for t in range(n_trees):
        leaves, inv = np.unique(L_tr[:, t], return_inverse=True)
        n_leaf = len(leaves)
        P_tr = csr_matrix((np.ones(n_tr), (rows_tr, inv)), shape=(n_tr, n_leaf))
        counts = np.bincount(inv, minlength=n_leaf).astype(np.float64)

        # Map other points to training leaves; leaves with no training points give zero rows
        pos = np.minimum(np.searchsorted(leaves, L_ot[:, t]), n_leaf - 1)
        hit = leaves[pos] == L_ot[:, t]
        P_ot = csr_matrix((np.ones(hit.sum()), (rows_ot[hit], pos[hit])),
                          shape=(n_ot, n_leaf))

        # G = D^{-1} P^T (I - S_tr), computed from S_tr BEFORE this tree's update
        G = (P_tr.T.toarray() - P_tr.T @ S_tr) / counts[:, None]
        S_ot += lr * (P_ot @ G)
        S_tr += lr * (P_tr @ G)

    return S_tr, S_ot



def spectral_rf(rf, X_A, X_va):
    """RF kernel, eigendecomposition and validation extension (as in the original RF script)."""
    A, metadata = make_adjacency(rf, X_A)
    val, vec = eigsh(csr_array(A), k=M, which='LM')
    del A                                         # not needed once decomposed
    psi_M = vec[:, ::-1].copy().astype(np.float32)
    lambda_M = val[::-1].copy().astype(np.float32)

    A_val = new_adjacency(rf, X_va, metadata)
    lambda_inv = np.diag(1.0 / np.sqrt(np.abs(lambda_M) + 1e-8))
    psi_val = (lambda_inv @ psi_M.T @ A_val.T).T.astype(np.float32)
    return psi_M, lambda_M, psi_val


def spectral_gbm(gbm, X_S, X_va):
    """GBM smoother, SVD and Nyström validation extension (as in the original GBM script)."""
    S_train, S_val = create_S_from_gbm_fast(gbm, X_S, X_va)
    U, Sigma, Vh = svds(S_train, k=M, which='LM')
    del S_train
    U_M = U[:, ::-1].copy().astype(np.float32)
    Sigma_M = Sigma[::-1].copy().astype(np.float32)
    Vh_M = Vh[::-1, :].copy().astype(np.float32)

    Sigma_inv = np.diag(1.0 / (np.abs(Sigma_M) + 1e-8))
    U_val = ((S_val @ Vh_M.T) @ Sigma_inv).astype(np.float32)
    return U_M, Sigma_M, Vh_M, U_val



def main(a):
    torch.set_num_threads(a.n_threads)
    torch.set_num_interop_threads(1)
    device = torch.device('cpu')                  # CPU only, by design
    seed = SEEDS[a.run]
    regression = a.task == 'reg'

    # Data and base model (not timed as compression)
    X_tr, X_va, X_te, y_tr, y_va, y_te = load_split(a.dataset, a.task, seed)
    if a.model == 'rf' and not regression:        # the original RF script used integer labels
        y_tr, y_va, y_te = (y.astype(np.int64) for y in (y_tr, y_va, y_te))

    base, base_time = fit_base_model(a.model, a.task, X_tr, y_tr, seed, a.n_threads)
    X_k, y_k = subsample(X_tr, y_tr, seed)

    # Timed once per run: operator construction + decomposition + validation extension
    t0 = time.perf_counter()
    if a.model == 'rf':
        spec = spectral_rf(base, X_k, X_va)
    else:
        spec = spectral_gbm(base, X_k, X_va)
    shared_time = time.perf_counter() - t0

    # The 10 configurations, in the shared fixed order
    for cid in ORDER:
        width, depth = CONFIGS[cid]

        if a.model == 'rf':
            psi_M, lambda_M, psi_val = spec
            train_args = [width, depth, X_k, X_va, psi_M, lambda_M, psi_val, M, device, EPOCHS]
            score, _, t_train, t_inf, size = training_loop(
                train_args, psi_M, lambda_M, base, None, X_te, y_k, y_te,
                None, device, 0.0, regression, compute_frob=False)
        else:
            U_M, Sigma_M, Vh_M, U_val = spec
            train_args = [width, depth, X_k, X_va, U_M, Sigma_M, U_val, M, device, EPOCHS]
            score, _, t_train, t_inf, size = training_loop_gbm(
                train_args, U_M, Sigma_M, Vh_M, None, X_te, y_k, y_te,
                device, 0.0, regression=regression)

        write_result(a.out, {
            'run': a.run, 'seed': seed, 'dataset': a.dataset, 'model': a.model,
            'method': METHOD, 'config': int(cid), 'params': f'width={width},depth={depth}',
            'width': width, 'depth': depth, 'm': M,
            'score': score, 'model_size': size, 'training_time': t_train,
            'shared_time': shared_time, 'inference_time': t_inf, 'base_time': base_time})


if __name__ == '__main__':
    main(parse_args())