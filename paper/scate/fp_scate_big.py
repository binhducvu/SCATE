import os
import argparse
import pickle
import time
import torch
import pandas as pd
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.linalg import eigsh
from joblib import Parallel, delayed
import copy
import multiprocessing

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.metrics import accuracy_score, r2_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from fp_utils import nodes_per_layer, total_nodes, get_node2value_rf, depth_difference_list
from optimize import solve_weighted, prune_polish
from minimal_tree import convert_to_minimal_rf

from trainer import training_loop
from utils import make_adjacency, oracle, new_adjacency


def get_scate_safe_pruned_model(original_model, vars1, coef, node2value, regression):
    """Modifies a copy of the sklearn model to be depth-pruned and SCATE-compatible."""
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
        
        # truncate structure: Turn nodes AT the cutoff into leaves
        at_limit = np.where(depths == cutoff)[0]
        t.tree_.children_left[at_limit] = -1
        t.tree_.children_right[at_limit] = -1
        
        # polish Values: Nodes deeper than cutoff are zeroed out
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

def process_fp_scate_seed(run, seed, filepath, dataset_name, widths, depths, m, epochs, run_oracle, regression, abserr):
    # Initialize device INSIDE the worker to prevent CUDA context crashing
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    local_results = []
    
    dataset = pd.read_csv(f'{filepath}/{dataset_name}.csv')
    
    X_train, X_test, y_train, y_test = train_test_split(dataset.iloc[:, :-1], dataset.iloc[:, -1], test_size=0.25, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=seed * 10)

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), X_train.select_dtypes(exclude=['object', 'category']).columns.tolist()),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), X_train.select_dtypes(include=['object', 'category']).columns.tolist())
    ], remainder='passthrough')

    X_train_clean = preprocessor.fit_transform(X_train).astype(np.float64)
    X_val_clean = preprocessor.transform(X_val).astype(np.float64)
    X_test_clean = preprocessor.transform(X_test).astype(np.float64)
    
    if regression:
        y_train_np = y_train.to_numpy(dtype=np.float64)
        y_scaler = StandardScaler()
        y_train_scaled = y_scaler.fit_transform(y_train_np.reshape(-1, 1)).flatten()
        y_val_scaled = y_scaler.transform(y_val.to_numpy(dtype=np.float64).reshape(-1, 1)).flatten()
        y_test_scaled = y_scaler.transform(y_test.to_numpy(dtype=np.float64).reshape(-1, 1)).flatten()
        model = RandomForestRegressor(n_estimators=250, max_depth=15, random_state=seed * 2, n_jobs=1)
    else:
        label_enc = LabelEncoder()
        y_train_scaled = label_enc.fit_transform(y_train).astype(np.float64)
        y_val_scaled = label_enc.transform(y_val).astype(np.float64)
        y_test_scaled = label_enc.transform(y_test).astype(np.float64)
        model = RandomForestClassifier(n_estimators=250, max_depth=15, random_state=seed * 2, n_jobs=1)
    
    model.fit(X_train_clean, y_train_scaled)
    base_val_score = r2_score(y_val_scaled, model.predict(X_val_clean)) if regression else accuracy_score(y_val_scaled, model.predict(X_val_clean))

    tree_list = list(model.estimators_)
    W_array = nodes_per_layer(tree_list)
    normalization = total_nodes(tree_list)
    learning_rate = 1.0 / model.n_estimators
    
    node2value = get_node2value_rf(tree_list, task=("regression" if regression else "classification"))
    diff_train = depth_difference_list(tree_list, model.max_depth, np.ascontiguousarray(X_train_clean), node2value)
    diff_val = depth_difference_list(tree_list, model.max_depth, np.ascontiguousarray(X_val_clean), node2value)
    
    start_fp = time.perf_counter()
    warm_start, best_vars1, best_coef, smallest_size = None, None, None, float('inf')
    
    for alpha in np.logspace(-6, 2.5, 50):
        vars1 = solve_weighted(y_train_scaled, tree_list, diff_train, alpha, learning_rate, W_array, normalization, False, not regression, warm_start=warm_start)
        warm_start = vars1 
        coef, _ = prune_polish(diff_train, y_train_scaled, vars1, learning_rate, False, not regression)
        
        kept_idx = np.where(np.any(vars1 > 0, axis=1))[0]
        if len(kept_idx) == 0: continue
        
        pred_val = np.zeros(len(y_val_scaled))
        for idx in kept_idx:
            pred_val += np.dot(diff_val[idx], vars1[idx]) * learning_rate * coef[idx]
        
        val_score = r2_score(y_val_scaled, pred_val) if regression else accuracy_score(y_val_scaled, (pred_val > 0.5).astype(int))
        
        if best_vars1 is None:
            best_vars1, best_coef = np.copy(vars1), np.copy(coef)

        if val_score >= base_val_score - abserr and len(kept_idx) < smallest_size:
            smallest_size = len(kept_idx)
            best_vars1, best_coef = np.copy(vars1), np.copy(coef)

    best_pruned_rf = get_scate_safe_pruned_model(model, best_vars1, best_coef, node2value, regression)
    fp_time = time.perf_counter() - start_fp

    # --- SUBSAMPLING LOGIC ADDED HERE ---
    n_train_samples = X_train_clean.shape[0]
    if n_train_samples > 10000:
        rng = np.random.RandomState(seed) # Use same seed for reproducibility
        sub_idx = rng.choice(n_train_samples, 10000, replace=False)
        X_train_for_A = X_train_clean[sub_idx]
        y_train_for_A = y_train_scaled[sub_idx]
    else:
        X_train_for_A = X_train_clean
        y_train_for_A = y_train_scaled
    # ------------------------------------

    A, metadata = make_adjacency(best_pruned_rf, X_train_for_A)
    A_csr = csr_array(A)

    # precompute decomposition
    start_decomp = time.perf_counter()
    
    val, vec = eigsh(A_csr, k=m, which='LM')
    psi_M = vec[:, ::-1].copy().astype(np.float32)
    lambda_M = val[::-1].copy().astype(np.float32)

    A_val = new_adjacency(best_pruned_rf, X_val_clean, metadata)
    lambda_inv = np.diag(1.0 / np.sqrt(np.abs(lambda_M) + 1e-8))
    psi_val = (lambda_inv @ psi_M.T @ A_val.T).T.astype(np.float32)
    
    decomp_time = time.perf_counter() - start_decomp

    if run_oracle:
        oracle_scores, oracle_frobs, oracle_inf_time = oracle(best_pruned_rf, A, metadata, X_test_clean, y_train_for_A, y_test_scaled, regression, [m], seed)
        local_results.append({
            'run': run, 'seed': seed, 'dataset': dataset_name, 'width': None, 'depth': None, 'm': m,
            'method': 'oracle_fp', 'score': oracle_scores[0], 'frob': oracle_frobs[0],
            'training_time': fp_time, 'inference_time': oracle_inf_time, 'model_size': len(pickle.dumps(best_pruned_rf)) / (1024**2)
        })
    
    for width in widths:
        for depth in depths:
            train_args = [width, depth, X_train_for_A, X_val_clean, psi_M, lambda_M, psi_val, m, device, epochs]
            
            score, frob, t_train, t_inf, mod_size = training_loop(
                train_args, psi_M, lambda_M, best_pruned_rf, A, X_test_clean, 
                y_train_for_A, y_test_scaled, metadata, device, decomp_time, regression
            )
            
            local_results.append({
                'run': run, 'seed': seed, 'dataset': dataset_name, 'width': width, 'depth': depth, 'm': m,
                'method': 'fp_scate', 'score': score, 'frob': frob,
                # t_train already includes decomp_time from trainer.py
                'training_time': fp_time + t_train, 
                'inference_time': t_inf, 'model_size': mod_size
            })
            
    return local_results


def main(args):
    regression_datasets = ['concrete', 'friedman_1', 'medical_cost', 'student', 'wq']
    classification_datasets = [ 'banknote', 'bc', 'churn', 'diabetes', 'spambase', 'telco']
    regression_datasets = ['auto_mpg', 'diamonds']
    classification_datasets = []
    seeds = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]
    widths, depths = [4, 8, 16, 32, 64, 128], [1, 2, 3, 4, 5]

    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, '../compression_rerun')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Outputs will be saved strictly to: {os.path.abspath(output_dir)}")

    num_jobs = 1 if torch.cuda.is_available() else 1

    for dataset_name in regression_datasets:
        print(f"\nProcessing FP+SCATE Regression: {dataset_name}...")
        output_file = os.path.join(output_dir, f'fp_scate_regression_m{args.m}.csv')
        def process_and_save(run, seed):
            res = process_fp_scate_seed(run, seed, '../../data/regression', dataset_name, widths, depths, args.m, args.epochs, args.run_oracle, True, 0.02)
            pd.DataFrame(res).to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
            return res

        Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_and_save)(run, seed) for run, seed in enumerate(seeds)
        )

    for dataset_name in classification_datasets:
        print(f"\nProcessing FP+SCATE Classification: {dataset_name}...")
        output_file = os.path.join(output_dir, f'fp_scate_classification_m{args.m}.csv')
        
        def process_and_save(run, seed):
            res = process_fp_scate_seed(run, seed, '../../data/classification', dataset_name, widths, depths, args.m, args.epochs, args.run_oracle, False, 0.005)
            pd.DataFrame(res).to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
            return res

        Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_and_save)(run, seed) for run, seed in enumerate(seeds)
        )

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    
    parser = argparse.ArgumentParser(description="FP+SCATE Pipeline")
    parser.add_argument('--m', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--run_oracle', action='store_true')
    main(parser.parse_args())
