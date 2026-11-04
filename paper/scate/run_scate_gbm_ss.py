import os
import io
import sys
import time
import pickle
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.sparse.linalg import svds
from joblib import Parallel, delayed

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.metrics import accuracy_score, r2_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.dummy import DummyRegressor

from model import *
from utils import *
from trainer import *

def process_scate_gbm_seed(run, seed, filepath, dataset_name, widths, depths, m, epochs, run_oracle, regression):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')    
    local_results = []
    
    dataset = pd.read_csv(f'{filepath}/{dataset_name}.csv')
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.iloc[:, :-1], dataset.iloc[:, -1], test_size=0.25, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=seed * 10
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
    X_val_clean = preprocessor.transform(X_val)
    X_test_clean = preprocessor.transform(X_test)
    
    if regression:
        y_train_np = y_train.to_numpy(dtype=np.float64)
        y_val_np = y_val.to_numpy(dtype=np.float64)
        y_test_np = y_test.to_numpy(dtype=np.float64)
    else:
        label_enc = LabelEncoder()
        y_train_np = label_enc.fit_transform(y_train).astype(np.float64)
        y_val_np = label_enc.transform(y_val).astype(np.float64)
        y_test_np = label_enc.transform(y_test).astype(np.float64)

    # Establish the clean f0 = 0 mathematical baseline
    zero_init = DummyRegressor(strategy='constant', constant=0.0)
    
    gbm_model = GradientBoostingRegressor(
        n_estimators=100, 
        max_depth=6,
        learning_rate=0.1,
        random_state=seed * 2, 
        init=zero_init
    )
    
    gbm_model.fit(X_train_clean, y_train_np)
    gbm_size = len(pickle.dumps(gbm_model)) / (1024**2)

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

    # Calculate Smoother Matrices S
    S_train, _ = create_S_from_gbm(gbm_model, X_train_for_S, X_train_for_S, verbose=0)
    _, S_val = create_S_from_gbm(gbm_model, X_train_for_S, X_val_clean, verbose=0)
    _, S_test = create_S_from_gbm(gbm_model, X_train_for_S, X_test_clean, verbose=0)

    # Precompute decomposition
    start_decomp = time.perf_counter()
    
    U, Sigma, Vh = svds(S_train, k=m, which='LM')
    U_M = U[:, ::-1].copy().astype(np.float32)
    Sigma_M = Sigma[::-1].copy().astype(np.float32)
    Vh_M = Vh[::-1, :].copy().astype(np.float32)

    # Nyström extension for validation
    Sigma_inv = np.diag(1.0 / (np.abs(Sigma_M) + 1e-8))
    U_val = (S_val @ Vh_M.T) @ Sigma_inv
    U_val = U_val.astype(np.float32)
    
    decomp_time = time.perf_counter() - start_decomp
    
    # Run Oracle
    if run_oracle:
        oracle_scores, oracle_frobs, oracle_inf_time = oracle_gbm(
            gbm_model=gbm_model,
            S_train=S_train,
            S_test_gt=S_test,
            X_test=X_test_clean,
            y_train=y_train_for_S,
            y_test=y_test_np,
            regression=regression,
            M=[m],
            seed=seed
        )
        
        local_results.append({
            'run': run, 'seed': seed, 'dataset': dataset_name, 
            'width': None, 'depth': None, 'm': m,
            'method': 'oracle_gbm', 'score': oracle_scores[0], 'frob': oracle_frobs[0],
            'training_time': None, 'inference_time': oracle_inf_time, 'model_size': gbm_size
        })

    # Run SCATE
    for width in widths:
        for depth in depths:
            train_args = [width, depth, X_train_for_S, X_val_clean, U_M, Sigma_M, U_val, m, device, epochs]
            
            score, frob, t_train, t_inf, mod_size = training_loop_gbm(
                train_args, U_M, Sigma_M, Vh_M, S_test, X_test_clean, y_train_for_S, y_test_np, device, decomp_time, regression=regression
            )
            
            local_results.append({
                'run': run, 'seed': seed, 'dataset': dataset_name, 
                'width': width, 'depth': depth, 'm': m,
                'method': 'scate_gbm', 'score': score, 'frob': frob,
                'training_time': t_train, 'inference_time': t_inf, 'model_size': mod_size
            })

    return local_results


def main(args):
    regression_datasets = ['abalone', 'boston', 'concrete', 'friedman_1', 'auto_mpg', 'student', 'wq']
    classification_datasets = ['banknote', 'bc', 'churn', 'diabetes', 'spambase', 'telco']
    regression_datasets = ['auto_mpg', 'diamonds']
    classification_datasets = []
    
    seeds = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]
    widths = [4, 8, 16, 32, 64, 128]
    depths = [1, 2, 3, 4, 5]

    output_dir = '../compression_rerun'
    os.makedirs(output_dir, exist_ok=True)

    num_jobs = 2 if torch.cuda.is_available() else 8
    print(f"CUDA status: {torch.cuda.is_available()} | Running with n_jobs={num_jobs}")
    print(f"Executing Sweep -> Widths: {widths} | Depths: {depths} | m: {args.m}")
    
    for dataset_name in regression_datasets:
        filepath = '../../data/regression'
        print(f"\nStarting Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_scate_gbm_seed)(
                run, seed, filepath, dataset_name, widths, depths, args.m, args.epochs, args.run_oracle, True
            ) for run, seed in enumerate(seeds)
        )
        
        dataset_results = [item for sublist in results_list_of_list for item in sublist]
        results_df = pd.DataFrame(dataset_results)
        output_file = f'{output_dir}/scate_gbm_regression.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
        
    for dataset_name in classification_datasets:
        filepath = '../../data/classification'
        print(f"\nStarting Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_scate_gbm_seed)(
                run, seed, filepath, dataset_name, widths, depths, args.m, args.epochs, args.run_oracle, False
            ) for run, seed in enumerate(seeds)
        )
        
        dataset_results = [item for sublist in results_list_of_list for item in sublist]
        results_df = pd.DataFrame(dataset_results)
        output_file = f'{output_dir}/scate_gbm_classification.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
        
    print("\nAll sweeps complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="scate_gbm benchmark")
    parser.add_argument('--m', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--run_oracle', action='store_true', help="Run exact SVD benchmark oracle")
    
    args = parser.parse_args()
    main(args)
