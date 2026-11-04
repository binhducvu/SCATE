import pandas as pd
import numpy as np
from scipy.sparse import csc_matrix
from numba import jit
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
import time
import os
from joblib import Parallel, delayed
import scipy



def get_tree_matrix_sparse(X, tree1):
    leaf_all = np.where(tree1.tree_.feature < 0)[0]
    X_arr = X.values if hasattr(X, 'values') else X
    leaves_index = tree1.apply(X_arr)
    leaves = np.unique(leaves_index)
    values = np.ndarray.flatten(tree1.tree_.value)
    leaves_values = [values[i] for i in leaves_index]
    
    df = pd.DataFrame(np.column_stack((range(0, len(leaves_index)), leaves_index, leaves_values)),
                      columns=['instance', 'node', 'value'])
    setdiff = list(set(leaf_all) - set(np.unique(leaves_index)))
    
    toadd = pd.DataFrame(np.column_stack((np.zeros(len(setdiff)), setdiff, np.zeros(len(setdiff)))),
                         columns=['instance', 'node', 'value'])
    df = pd.concat([df, toadd], ignore_index=True)
    
    matrix_temp = pd.pivot_table(df, index='instance', columns='node', values='value').fillna(0)
    return csc_matrix(matrix_temp.values), matrix_temp.columns.values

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
    ind = np.argmax(gradient_l2)
    return ind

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
    steepest_vector[cond1] = gradient[cond1] + np.sign(w[cond1]) * alpha_lasso - w[cond1] / (gamma / L_list[cond1])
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
        ind_start = blocks[ind1]
        ind_end = blocks[ind1+1]

        M_temp = np.array(M[:, ind_start:ind_end].todense())
        L = scipy.sparse.linalg.eigsh(np.transpose(M_temp) @ M_temp,
                    k=1, which='LM', return_eigenvectors=False)[0]
        L_dict[ind1] = L
        L_list[ind_start:ind_end] = L

    iter1 = 0
    converged = False
    loss_sequence = []
    ind = 0
    mcp_losses = np.zeros(nblocks)

    while (converged == False):
        gradient = MCP_steepest_direction(y, M, w, alpha_lasso, gamma, L_list)
        ind = BGS_selection(gradient, blocks)

        ind_start = blocks[ind]
        ind_end = blocks[ind+1]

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
        loss = (l2_norm(r) / 2  + np.sum(mcp_losses)) / len(r)
        loss_sequence.append(loss)

        if len(loss_sequence) >= 2:
            converged = np.abs(loss_sequence[-1] - loss_sequence[-2]) <= threshold
        iter1 = iter1 + 1

    return w, iter1, loss_sequence


# ==========================================
# 4. WRAPPER & EXPERIMENT PIPELINE
# ==========================================

def fire_compress(X_train, y_train, X_test, y_test, gbm_model, alpha=0.1, regression=True):
    start_time = time.perf_counter()

    tree_list = [est[0] for est in gbm_model.estimators_]
    
    M_train, nodes = get_node_matrix_sparse(X_train, tree_list)
    blocks = np.insert(np.cumsum([len(n) for n in nodes]), 0, 0)

    gamma_val = 1.1
    num_prox_iters = 5
    threshold = 1e-3

    w, iters, loss = MCP_GBCD(
        M_train, y_train, blocks, 
        alpha_lasso=alpha, 
        gamma=gamma_val, 
        num_prox_iters=num_prox_iters, 
        threshold=threshold
    )
    
    training_time = time.perf_counter() - start_time

    active_nodes = np.sum(w != 0)
    pruned_size_bytes = (active_nodes * 12) / (1024**2) # Size in MB

    # Inference using the sparse ensemble
    start_time = time.perf_counter()
    M_test, _ = get_node_matrix_sparse(X_test, tree_list)
    y_pred_pruned = M_test @ w
    inf_time = time.perf_counter() - start_time

    if regression:
        score_pruned = r2_score(y_test, y_pred_pruned)
    else:
        # Both y_test and y_pred_pruned are zero-centered regression values.
        # Values > 0 are mapped back to class 1.
        y_pred_bin = (y_pred_pruned > 0).astype(int) 
        y_test_bin = (y_test > 0).astype(int)
        score_pruned = accuracy_score(y_test_bin, y_pred_bin)

    return score_pruned, training_time, inf_time, pruned_size_bytes


def process_seed(run, seed, filepath, dataset_name, alphas, regression):
    local_results = []
    
    dataset = pd.read_csv(f'{filepath}/{dataset_name}.csv')
    
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.iloc[:, :-1], dataset.iloc[:, -1], test_size=0.25, random_state=seed
    )

    discrete_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    continuous_cols = X_train.select_dtypes(exclude=['object', 'category']).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), continuous_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), discrete_cols)
        ], remainder='passthrough'
    )

    X_train_clean = preprocessor.fit_transform(X_train)
    X_test_clean = preprocessor.transform(X_test)

    X_train_np = np.array(X_train_clean, dtype=np.float64)
    X_test_np = np.array(X_test_clean, dtype=np.float64)

    # FIRE algorithm requires MSE loss, meaning the base estimator MUST be a Regressor
    gbm = GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=seed * 2)

    if regression:
        y_train_np = y_train.to_numpy(dtype=np.float64)
        y_test_np = y_test.to_numpy(dtype=np.float64)
        
        y_scaler = StandardScaler()
        y_train_np = y_scaler.fit_transform(y_train_np.reshape(-1, 1)).flatten()
        y_test_np = y_scaler.transform(y_test_np.reshape(-1, 1)).flatten()
    else:
        label_enc = LabelEncoder()
        y_train_np = label_enc.fit_transform(y_train).astype(np.float64)
        y_test_np = label_enc.transform(y_test).astype(np.float64)
        
        # Center classification labels without applying StandardScaler
        train_mean = np.mean(y_train_np)
        y_train_np = y_train_np - train_mean
        y_test_np = y_test_np - train_mean 
        
    gbm.fit(X_train_np, y_train_np)

    for alpha in alphas:
        score_pruned, training_time, inf_time, pruned_size = fire_compress(
            X_train_np, y_train_np,
            X_test_np, y_test_np,
            gbm, alpha=alpha,
            regression=regression
        )

        local_results.append({
            'run': run,
            'dataset': dataset_name,
            'alpha': alpha,         
            'method': 'fire_gbm',
            'score': score_pruned,
            'frob': None,
            'training_time': training_time,
            'inference_time': inf_time,
            'model_size': pruned_size
        })
    return local_results

if __name__ == '__main__':
    regression_datasets = ['abalone', 'boston', 'california', 'concrete', 'friedman_1', 'medical_cost', 'student', 'wq']
    classification_datasets = ['adult', 'banknote', 'bc', 'churn', 'diabetes', 'spambase', 'telco']
    regression_datasets = ['auto_mpg', 'diamonds']
    classification_datasets = []
    alphas = np.logspace(np.log10(100), np.log10(0.001), num=50)
    seeds = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]

    output_dir = '../../compression_rerun'
    os.makedirs(output_dir, exist_ok=True)

    num_jobs = 5

    for dataset_name in regression_datasets:
        filepath = '../../../data/regression'
        print(f"\nStarting Regression Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_seed)(run, seed, filepath, dataset_name, alphas, True)
            for run, seed in enumerate(seeds)
        )
        
        dataset_results = [res for seed_res in results_list_of_list for res in seed_res]
        results_df = pd.DataFrame(dataset_results)
        
        output_file = f'{output_dir}/fire_gbm_regression.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)

    for dataset_name in classification_datasets:
        filepath = '../../../data/classification'
        print(f"\nStarting Classification Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_seed)(run, seed, filepath, dataset_name, alphas, False)
            for run, seed in enumerate(seeds)
        )
        
        dataset_results = [res for seed_res in results_list_of_list for res in seed_res]
        results_df = pd.DataFrame(dataset_results)
        
        output_file = f'{output_dir}/fire_gbm_classification.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)

    print("\nAll sweeps complete.")
