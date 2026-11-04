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

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from trainer import training_loop
from utils import make_adjacency, oracle, new_adjacency

def process_scate_seed(run, seed, filepath, dataset_name, widths, depths, m, epochs, run_oracle, regression):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    local_results = []
    dataset = pd.read_csv(f'{filepath}/{dataset_name}.csv')
    
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.iloc[:, :-1], dataset.iloc[:, -1], test_size=0.25, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=seed * 10
    )
    # preprocess and rf
    discrete_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    continuous_cols = X_train.select_dtypes(exclude=['object', 'category']).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), continuous_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), discrete_cols)
        ], remainder='passthrough'
    )

    X_train_clean = preprocessor.fit_transform(X_train)
    X_val_clean = preprocessor.transform(X_val)
    X_test_clean = preprocessor.transform(X_test)
    
    if regression:
        y_train_np = y_train.to_numpy(dtype=np.float64)
        y_val_np = y_val.to_numpy(dtype=np.float64)
        y_test_np = y_test.to_numpy(dtype=np.float64)
        rf = RandomForestRegressor(n_estimators=250, max_depth=15, random_state=seed * 2)
    else:
        label_enc = LabelEncoder()
        y_train_np = label_enc.fit_transform(y_train)
        y_val_np = label_enc.transform(y_val)
        y_test_np = label_enc.transform(y_test)
        rf = RandomForestClassifier(n_estimators=250, max_depth=15, random_state = seed * 2)
        
    rf.fit(X_train_clean, y_train_np)
    rf_size = len(pickle.dumps(rf)) / (1024**2)
    
    # --- SUBSAMPLING LOGIC ADDED HERE ---
    n_train_samples = X_train_clean.shape[0]
    if n_train_samples > 10000:
        rng = np.random.RandomState(seed) # Use same seed for reproducibility
        sub_idx = rng.choice(n_train_samples, 10000, replace=False)
        X_train_for_A = X_train_clean[sub_idx]
        y_train_for_A = y_train_np[sub_idx]
    else:
        X_train_for_A = X_train_clean
        y_train_for_A = y_train_np
    # ------------------------------------

    A, metadata = make_adjacency(rf, X_train_for_A)
    A_csr = csr_array(A)

    # precompute decomposition
    start_decomp = time.perf_counter()
    
    val, vec = eigsh(A_csr, k=m, which='LM')
    psi_M = vec[:, ::-1].copy().astype(np.float32)
    lambda_M = val[::-1].copy().astype(np.float32)

    A_val = new_adjacency(rf, X_val_clean, metadata)
    lambda_inv = np.diag(1.0 / np.sqrt(np.abs(lambda_M) + 1e-8))
    psi_val = (lambda_inv @ psi_M.T @ A_val.T).T.astype(np.float32)
    
    decomp_time = time.perf_counter() - start_decomp
    
    # oracle
    if run_oracle:
        oracle_scores, benchmark_frobs, bench_inf_time = oracle(
            rf, A, metadata, X_test_clean, y_train_for_A, y_test_np, 
            regression, M=[m], seed=seed
        )
        
        local_results.append({
            'run': run, 'seed': seed, 'dataset': dataset_name, 
            'width': None, 'depth': None, 'm': m,
            'method': 'oracle', 'score': oracle_scores[0], 'frob': benchmark_frobs[0],
            'training_time': None, 'inference_time': bench_inf_time, 'model_size': rf_size
        })

    # scate
    for width in widths:
        for depth in depths:
            train_args = [width, depth, X_train_for_A, X_val_clean, psi_M, lambda_M, psi_val, m, device, epochs]
            
            score, frob, t_train, t_inf, mod_size = training_loop(
                train_args, psi_M, lambda_M, rf, A, X_test_clean, y_train_for_A, y_test_np, 
                metadata, device, decomp_time, regression
            )
            
            local_results.append({
                'run': run, 'seed': seed, 'dataset': dataset_name, 
                'width': width, 'depth': depth, 'm': m,
                'method': 'scate', 'score': score, 'frob': frob,
                'training_time': t_train, 'inference_time': t_inf, 'model_size': mod_size
            })

    return local_results


def main(args):
    regression_datasets = ['california', 'concrete', 'friedman_1', 'medical_cost', 'student', 'wq']
    regression_datasets = ['auto_mpg', 'diamonds']
    classification_datasets = ['banknote', 'bc', 'churn', 'diabetes', 'spambase', 'telco']
    classification_datasets = []
    seeds = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]
    
    # Define the sweep arrays natively here
    widths = [4, 8, 16, 32, 64, 128]
    depths = [1, 2, 3, 4, 5]

    output_dir = '../compression_rerun'
    os.makedirs(output_dir, exist_ok=True)
    # joblib management
    num_jobs = 2 if torch.cuda.is_available() else -1
    print(f"CUDA status: {torch.cuda.is_available()} | Running with n_jobs={num_jobs}")
    print(f"Executing Sweep -> Widths: {widths} | Depths: {depths} | m: {args.m}")
    
    for dataset_name in regression_datasets:
        filepath = '../../data/regression'
        print(f"\nStarting Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_scate_seed)(
                run, seed, filepath, dataset_name, widths, depths, args.m, args.epochs, args.run_oracle, True
            ) for run, seed in enumerate(seeds)
        )
        
        dataset_results = []
        for seed_results in results_list_of_list:
            dataset_results.extend(seed_results)
        results_df = pd.DataFrame(dataset_results)
        output_file = f'{output_dir}/scate_regression.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
        
    for dataset_name in classification_datasets:
        filepath = '../../data/classification'
        print(f"\nStarting Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_scate_seed)(
                run, seed, filepath, dataset_name, widths, depths, args.m, args.epochs, args.run_oracle, False
            ) for run, seed in enumerate(seeds)
        )
        
        dataset_results = []
        for seed_results in results_list_of_list:
            dataset_results.extend(seed_results)
        results_df = pd.DataFrame(dataset_results)
        output_file = f'{output_dir}/scate_classification.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
        
    print(f"\nAll sweeps complete. Saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="scate run")
    parser.add_argument('--m', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--run_oracle', action='store_true', help="Run benchmark oracle")
    
    args = parser.parse_args()
    main(args)
