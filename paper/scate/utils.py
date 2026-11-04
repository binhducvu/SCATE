import time
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, csr_array
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, r2_score
from scipy.sparse.linalg import svds

# RF helper functions, K
def make_adjacency(rf, X):
    leafIDs = rf.apply(X)
    n_samples, n_trees = leafIDs.shape
    max_leaf_id = leafIDs.max() + 1
    # give each (tree, leaf) a unique global ID
    leafIDs_global = (leafIDs + np.arange(n_trees) * max_leaf_id).astype(int)

    # Build sparse membership matrix M
    row_ind = np.repeat(np.arange(n_samples), n_trees)
    col_ind = leafIDs_global.ravel()
    data_indicator = np.ones_like(row_ind, dtype=np.float32)
    M_counts = csr_matrix((data_indicator, (row_ind, col_ind)), shape=(n_samples, col_ind.max() + 1))

    # Calculate inverse leaf sizes safely based strictly on counts
    leaf_sizes = np.array(M_counts.sum(axis=0)).ravel()
    leaf_inverse_sizes = 1.0 / np.maximum(leaf_sizes, 1)

    if hasattr(rf, 'weights'):
        data_weighted = np.tile(rf.weights, n_samples).astype(np.float32)
        M_weighted = csr_matrix((data_weighted, (row_ind, col_ind)), shape=(n_samples, col_ind.max() + 1))
        
        # Combine tree weights with inverse leaf sizes
        M_norm = M_weighted @ diags(leaf_inverse_sizes)
        A = M_norm @ M_counts.T
    else:
        M_norm = M_counts @ diags(leaf_inverse_sizes)
        A = (M_norm @ M_counts.T) / n_trees
    # leaf sizes and weights
    metadata = {
        "leaf_inverse_sizes": leaf_inverse_sizes,
        "leafIDs": leafIDs,
        'n_trees': n_trees,
        'max_leaf_id': max_leaf_id,
        'M_train_counts': M_counts
    }
    
    return A.toarray(), metadata

def new_adjacency(rf, X_new, metadata):
    M_train_counts = metadata["M_train_counts"]
    leaf_inverse_sizes = metadata["leaf_inverse_sizes"]
    n_trees = metadata["n_trees"]
    max_leaf_id = metadata["max_leaf_id"]
    
    n_new = X_new.shape[0]
    
    # Get terminal nodes for new data using the EXACT same max_leaf_id offset as training
    leafIDs_new = rf.apply(X_new)
    leafIDs_global_new = (leafIDs_new + np.arange(n_trees) * max_leaf_id).astype(int)
    
    # Merge train and new leaves
    leafIDs_global_train = M_train_counts.indices
    leafIDs_union = np.union1d(leafIDs_global_train, leafIDs_global_new.ravel())
    
    # Map global IDs to columns
    id_map = {lid: i for i, lid in enumerate(leafIDs_union)}
    
    # Build properly mapped sparse matrix for Training Data (Indicators only)
    row_ind_train = np.repeat(np.arange(M_train_counts.shape[0]), n_trees)
    col_ind_train = np.array([id_map[lid] for lid in M_train_counts.indices])
    M_train_sparse = csr_matrix((np.ones_like(row_ind_train, dtype=np.float32), 
                                 (row_ind_train, col_ind_train)),
                                shape=(M_train_counts.shape[0], len(leafIDs_union)))
    
    # Build sparse matrix for New Data
    row_ind_new = np.repeat(np.arange(n_new), n_trees)
    col_ind_new = np.array([id_map[lid] for lid in leafIDs_global_new.ravel()])
    
    if hasattr(rf, 'weights'):
        data_weighted_new = np.tile(rf.weights, n_new).astype(np.float32)
        M_new_weighted = csr_matrix((data_weighted_new, (row_ind_new, col_ind_new)),
                                    shape=(n_new, len(leafIDs_union)))
    else:
        M_new_weighted = csr_matrix((np.ones_like(row_ind_new, dtype=np.float32), 
                                     (row_ind_new, col_ind_new)),
                                    shape=(n_new, len(leafIDs_union)))
    
    # Recompute sizes from training matrix 
    # (New points shouldn't dilute the training leaf sizes used for calculations)
    leaf_sizes = np.array(M_train_sparse.sum(axis=0)).ravel()
    leaf_inverse_sizes = 1.0 / np.maximum(leaf_sizes, 1)
    
    # Normalize new matrix
    M_new_norm = M_new_weighted @ diags(leaf_inverse_sizes)
    
    # Weighted adjacency for new data vs training
    if hasattr(rf, 'weights'):
        A_new = M_new_norm @ M_train_sparse.T
    else:
        A_new = (M_new_norm @ M_train_sparse.T) / n_trees
    return A_new.toarray()

def adaptive_sparsity(A, K_estimate):
    """Enforces structural sparsity on the reconstructed Kernel matrix."""
    sparsity = np.count_nonzero(A)
    k = int(sparsity / np.size(A) * K_estimate.shape[1])
    sorted_indices = np.argsort(K_estimate, axis=1)
    top_k_indices = sorted_indices[:, -k:]

    row_indices = np.arange(K_estimate.shape[0])[:, np.newaxis]
    K_sparse = np.zeros_like(K_estimate)

    K_sparse[row_indices, top_k_indices] = K_estimate[row_indices, top_k_indices]
    
    # Renormalize rows
    row_sums = K_sparse.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    K_sparse = K_sparse / row_sums
    
    return K_sparse


def oracle(rf, A, metadata, X_test, y_train, y_test, regression=True, M=[2], seed=42):
    """Benchmark oracle for exact eigendecomposition and linear regression decoding."""
    A_new = new_adjacency(rf, X_test, metadata)
    eigenvalues, eigenvectors = np.linalg.eigh(A)
    eigenvectors = eigenvectors[:, ::-1]
    eigenvalues = eigenvalues[::-1]

    c = eigenvectors * eigenvalues
    reg = LinearRegression(fit_intercept=False).fit(c, A_new.T)
    reg = reg.coef_
    
    scores = []
    fro_norms = []
    for m in M:
        test_M = reg[:, :m]
        psi_M = eigenvectors[:, :m]
        lambda_M = eigenvalues[:m]

        K_estimate = ((psi_M * lambda_M) @ test_M.T).T

        K_estimate = np.maximum(K_estimate, 0)
        row_sums = K_estimate.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        K_estimate = K_estimate / row_sums

        diff = A_new - K_estimate
        fro_norm = np.linalg.norm(diff, 'fro')

        results = K_estimate @ y_train
        if not regression:
            results = np.where(results > 0.5, 1, 0)
            score = accuracy_score(y_test, results)
        else:
            score = r2_score(y_test, results)
            
        scores.append(score)
        fro_norms.append(fro_norm)
        
    start_time = time.perf_counter()
    rf.predict(X_test)
    inference_time = time.perf_counter() - start_time
    
    return scores, fro_norms, inference_time


def create_S_from_gbm(gbm, X_train, X_test, verbose=0):
    """
    Constructs the full iterative smoother matrix S for an sklearn GradientBoostingRegressor.
    Based strictly on the mathematical definition: f_p = f_{p-1} + lr * H_p (y - f_{p-1}).
    """
    n_train = X_train.shape[0]
    n_test = X_test.shape[0]
    
    lr = gbm.learning_rate
    
    # Sklearn apply returns (n_samples, n_estimators) or (n_samples, n_estimators, n_classes)
    leaves_train = gbm.apply(X_train)
    leaves_test = gbm.apply(X_test)
    
    if leaves_train.ndim == 3:
        leaves_train = leaves_train[:, :, 0]
        leaves_test = leaves_test[:, :, 0]
        
    n_trees = leaves_train.shape[1]

    S_train_curr = np.zeros(shape=(n_train, n_train), dtype=np.float64)
    S_test_curr = np.zeros(shape=(n_test, n_train), dtype=np.float64)

    for n in range(n_trees):
        if verbose > 0:
            print(f'Computing S for tree {n}.')
            
        nodes_train = leaves_train[:, n:n+1]
        nodes_test = leaves_test[:, n:n+1]

        # Base H matrix for train (averaging over leaf training samples)
        S_train_base = (nodes_train.T == nodes_train).astype(np.float64)
        train_counts = S_train_base.sum(axis=1)[:, None]
        train_counts[train_counts == 0] = 1
        S_train_base /= train_counts

        # Base H matrix for test (averaging over leaf training samples for a given test sample)
        S_test_base = (nodes_train.T == nodes_test).astype(np.float64)
        test_counts = S_test_base.sum(axis=1)[:, None]
        test_counts[test_counts == 0] = 1
        S_test_base /= test_counts

        if n == 0:
            S_train_step = S_train_base
            S_test_step = S_test_base
        else:
            # H_p (I - S_{p-1}) equivalent via matrix multiplication
            S_train_step = S_train_base - S_train_base @ S_train_curr
            S_test_step = S_test_base - S_test_base @ S_train_curr
        
        S_train_curr += lr * S_train_step
        S_test_curr += lr * S_test_step

    return S_train_curr, S_test_curr


def oracle_gbm(gbm_model, S_train, S_test_gt, X_test, y_train, y_test, regression=True, M=[50], seed=42):
    """Oracle benchmark utilizing exact SVD decomposition to evaluate optimal K-rank reconstruction."""
    max_m = max(M)
    U, Sigma, Vh = svds(S_train, k=max_m, which='LM')
    U = U[:, ::-1]
    Sigma = Sigma[::-1]
    Vh = Vh[::-1, :]

    scores = []
    fro_norms = []
    for m in M:
        Sigma_m = Sigma[:m]
        Vh_m = Vh[:m, :]

        Sigma_inv = np.diag(1.0 / (np.abs(Sigma_m) + 1e-8))
        U_test = (S_test_gt @ Vh_m.T) @ Sigma_inv
        S_estimate = U_test @ np.diag(Sigma_m) @ Vh_m
        
        # Calculate Frobenius reconstruction error
        diff = S_test_gt - S_estimate
        fro_norm = np.linalg.norm(diff, 'fro')
        fro_norms.append(fro_norm)
        
        # Calculate downstream task performance
        results = S_estimate @ y_train
        if not regression:
            results = np.where(results > 0.5, 1, 0)
            score = accuracy_score(y_test, results)
        else:
            score = r2_score(y_test, results)
            
        scores.append(score)
        
    start_time = time.perf_counter()
    gbm_model.predict(X_test)
    inference_time = time.perf_counter() - start_time
    
    return scores, fro_norms, inference_time