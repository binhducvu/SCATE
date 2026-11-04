import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import argparse
import pickle
import time
import torch
import pandas as pd
import numpy as np
from joblib import Parallel, delayed
import multiprocessing
from scipy.sparse.linalg import svds

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.metrics import accuracy_score, r2_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.dummy import DummyRegressor

from fp_utils import nodes_per_layer, total_nodes, depth_difference_list, get_node2value_gbm
from optimize import solve_weighted, prune_polish
from minimal_tree import convert_to_minimal_gbm

# Import the specific GBM helpers defined previously
from trainer import training_loop_gbm
from utils import create_S_from_gbm, oracle_gbm


def process_fp_scate_gbm_seed(run, seed, filepath, dataset_name, widths, depths, m, epochs, run_oracle, regression, abserr):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    local_results = []
    
    dataset = pd.read_csv(f'{filepath}/{dataset_name}.csv')
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.iloc[:, :-1], dataset.iloc[:, -1], test_size=0.25, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=seed * 10
    )

    # Preprocessing X
    discrete_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    continuous_cols = X_train.select_dtypes(exclude=['object', 'category']).columns.tolist()
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), continuous_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), discrete_cols)
        ], remainder='passthrough'
    )
    X_train_clean = preprocessor.fit_transform(X_train).astype(np.float64)
    X_val_clean = preprocessor.transform(X_val).astype(np.float64)
    X_test_clean = preprocessor.transform(X_test).astype(np.float64)
    
    # Handle Targets strictly as Regression L2 tasks
    if regression:
        y_train_np = y_train.to_numpy(dtype=np.float64)
        y_val_np = y_val.to_numpy(dtype=np.float64)
        y_test_np = y_test.to_numpy(dtype=np.float64)
        
        y_scaler = StandardScaler()
        y_train_scaled = y_scaler.fit_transform(y_train_np.reshape(-1, 1)).flatten()
        y_val_scaled = y_scaler.transform(y_val_np.reshape(-1, 1)).flatten()
        y_test_scaled = y_scaler.transform(y_test_np.reshape(-1, 1)).flatten()
    else:
        label_enc = LabelEncoder()
        y_train_encoded = label_enc.fit_transform(y_train).astype(np.float64)
        y_val_encoded = label_enc.transform(y_val).astype(np.float64)
        y_test_encoded = label_enc.transform(y_test).astype(np.float64)
        
        y_train_np = y_train_scaled = y_train_encoded
        y_val_np = y_val_scaled = y_val_encoded
        y_test_np = y_test_scaled = y_test_encoded
        
    # Strictly zero baseline to mirror the mathematical S extraction correctly
    zero_init = DummyRegressor(strategy='constant', constant=0.0)
    model = GradientBoostingRegressor(
        n_estimators=100, 
        max_depth=6, 
        learning_rate=0.1, 
        random_state=seed * 2, 
        init=zero_init
    )
    model.fit(X_train_clean, y_train_scaled)
        
    base_val_pred = model.predict(X_val_clean)
    if regression:
        base_val_score = r2_score(y_val_scaled, base_val_pred)
    else:
        base_val_score = accuracy_score(y_val_scaled, (base_val_pred > 0.5).astype(int))

    # ForestPrune Extraction (Directly pulling sklearn trees from estimators)
    tree_list = [est[0] for est in model.estimators_]
    W_array = nodes_per_layer(tree_list)
    normalization = total_nodes(tree_list)
    learning_rate = model.learning_rate

    X_train_np_contig = np.ascontiguousarray(X_train_clean)
    X_val_np_contig = np.ascontiguousarray(X_val_clean)
    
    node2value = get_node2value_gbm(tree_list)
    diff_train = depth_difference_list(tree_list, model.max_depth, X_train_np_contig, node2value)
    diff_val = depth_difference_list(tree_list, model.max_depth, X_val_np_contig, node2value)

    start_fp = time.perf_counter()
    warm_start, best_vars1, best_coef, smallest_size = None, None, None, float('inf')
    
    # We strictly enforce is_xgb=False and is_classification=False 
    # since GBM naturally fits L2 regression for all setups here.
    for alpha in np.logspace(-6, 2.5, 50):
        vars1 = solve_weighted(
            y_train_scaled, tree_list, diff_train, alpha, learning_rate, W_array, normalization, 
            is_xgb=False, is_classification=False, base_score=0.0, warm_start=warm_start
        )
        warm_start = vars1 
        
        coef, intercept = prune_polish(
            diff_train, y_train_scaled, vars1, learning_rate, 
            is_xgb=False, is_classification=False
        )
        
        kept_idx = np.where(np.any(vars1 > 0, axis=1))[0]
        if len(kept_idx) == 0: continue

        pred_val = np.full(len(y_val_scaled), float(intercept))
        for idx in kept_idx:
            pred_val += np.dot(diff_val[idx], vars1[idx]) * learning_rate * coef[idx]
        
        val_score = r2_score(y_val_scaled, pred_val) if regression else accuracy_score(y_val_scaled, (pred_val > 0.5).astype(int))
        
        if best_vars1 is None:
            best_vars1, best_coef, best_intercept = np.copy(vars1), np.copy(coef), intercept

        # Track the smallest model hitting the performance threshold
        if val_score >= base_val_score - abserr and len(kept_idx) < smallest_size:
            smallest_size = len(kept_idx)
            best_vars1, best_coef, best_intercept = np.copy(vars1), np.copy(coef), intercept

    best_pruned_gbm = convert_to_minimal_gbm(
        model, tree_list, node2value, best_vars1, best_coef, best_intercept, is_class=not regression
    )
    fp_time = time.perf_counter() - start_fp

    # --- SUBSAMPLING LOGIC ADDED HERE ---
    n_train_samples = X_train_clean.shape[0]
    if n_train_samples > 10000:
        rng = np.random.RandomState(seed) # Use same seed for reproducibility
        sub_idx = rng.choice(n_train_samples, 10000, replace=False)
        X_train_for_S = X_train_clean[sub_idx]
        y_train_for_S = y_train_np[sub_idx]
    else:
        X_train_for_S = X_train_clean
        y_train_for_S = y_train_np
    # ------------------------------------
    
    # Construct S using the correctly mathematically defined GBM matrix structure
    # Use the subsampled X_train_for_S for the graph generation
    S_train, _ = create_S_from_gbm(best_pruned_gbm, X_train_for_S, X_train_for_S, verbose=0)
    _, S_val = create_S_from_gbm(best_pruned_gbm, X_train_for_S, X_val_clean, verbose=0)
    _, S_test = create_S_from_gbm(best_pruned_gbm, X_train_for_S, X_test_clean, verbose=0)

    # Decomposition time tracking
    start_decomp = time.perf_counter()
    
    # SVD
    U, Sigma, Vh = svds(S_train, k=m, which='LM')
    U_M = U[:, ::-1].copy().astype(np.float32)
    Sigma_M = Sigma[::-1].copy().astype(np.float32)
    Vh_M = Vh[::-1, :].copy().astype(np.float32)

    # Nyström extension for validation tracking
    Sigma_inv = np.diag(1.0 / (np.abs(Sigma_M) + 1e-8))
    U_val = (S_val @ Vh_M.T) @ Sigma_inv
    U_val = U_val.astype(np.float32)
    
    decomp_time = time.perf_counter() - start_decomp
    
    # Oracle Eval
    if run_oracle:
        oracle_scores, oracle_frobs, oracle_inf_time = oracle_gbm(
            gbm_model=best_pruned_gbm, S_train=S_train, S_test_gt=S_test, 
            X_test=X_test_clean, y_train=y_train_for_S, y_test=y_test_np, 
            regression=regression, M=[m], seed=seed
        )
        local_results.append({
            'run': run, 'seed': seed, 'dataset': dataset_name, 'width': None, 'depth': None, 'm': m,
            'method': 'oracle_fp_gbm', 'score': oracle_scores[0], 'frob': oracle_frobs[0],
            'training_time': fp_time, 'inference_time': oracle_inf_time, 
            'model_size': len(pickle.dumps(best_pruned_gbm)) / (1024**2)
        })
    
    # SCATE Eval
    for width in widths:
        for depth in depths:
            train_args = [width, depth, X_train_for_S, X_val_clean, U_M, Sigma_M, U_val, m, device, epochs]
            
            score, frob, t_train, t_inf, mod_size = training_loop_gbm(
                train_args, U_M, Sigma_M, Vh_M, S_test, X_test_clean, y_train_for_S, y_test_np, device, decomp_time, regression=regression
            )
            local_results.append({
                'run': run, 'seed': seed, 'dataset': dataset_name, 'width': width, 'depth': depth, 'm': m,
                'method': 'fp_scate_gbm', 'score': score, 'frob': frob,
                # t_train returns scate_time + decomp_time; add fp_time to complete pipeline tracking
                'training_time': fp_time + t_train, 
                'inference_time': t_inf, 'model_size': mod_size
            })

    return local_results


def main(args):
    regression_datasets = ['auto_mpg', 'student', 'wq']
    classification_datasets = ['banknote', 'bc', 'churn', 'diabetes', 'spambase', 'telco']
    regression_datasets = ['auto_mpg', 'diamonds']
    classification_datasets = []
    seeds = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]
    widths, depths = [4, 8, 16, 32, 64, 128], [1, 2, 3, 4, 5]

    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, '../compression_rerun')
    os.makedirs(output_dir, exist_ok=True)
    print(f"Outputs will be saved strictly to: {os.path.abspath(output_dir)}")

    num_jobs = 2 if torch.cuda.is_available() else 10

    for dataset_name in regression_datasets:
        print(f"\nProcessing FP+SCATE-GBM Regression: {dataset_name}...")
        output_file = os.path.join(output_dir, f'fp_scate_gbm_regression.csv')

        def process_and_save(run, seed):
            res = process_fp_scate_gbm_seed(run, seed, '../../data/regression', dataset_name, widths, depths, args.m, args.epochs, args.run_oracle, True, 0.02)
            pd.DataFrame(res).to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
            return res

        Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_and_save)(run, seed) for run, seed in enumerate(seeds)
        )

    for dataset_name in classification_datasets:
        print(f"\nProcessing FP+SCATE-GBM Classification: {dataset_name}...")
        output_file = os.path.join(output_dir, f'fp_scate_gbm_classification.csv')

        def process_and_save(run, seed):
            res = process_fp_scate_gbm_seed(run, seed, '../../data/classification', dataset_name, widths, depths, args.m, args.epochs, args.run_oracle, False, 0.005)
            pd.DataFrame(res).to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
            return res

        Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_and_save)(run, seed) for run, seed in enumerate(seeds)
        )

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    
    parser = argparse.ArgumentParser(description="FP+SCATE GBM Pipeline")
    parser.add_argument('--m', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--run_oracle', action='store_true')
    main(parser.parse_args())