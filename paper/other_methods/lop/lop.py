import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from tqdm import tqdm
import numpy as np
import tree_compress
import veritas

import pickle
import time
import os
from joblib import Parallel, delayed

def lop_compress(X_train, y_train,
                 X_test, y_test,
                 X_val, y_val,
                 rf, tol=0.005,
                 max_rounds=2, timeout=180,
                 regression=True):
    at_orig = veritas.get_addtree(rf, silent=True)
    
    data = tree_compress.Data(X_train, y_train,
                              X_test, y_test,
                              X_val, y_val)
                              
    start_time = time.perf_counter()
    if regression:
        compr = tree_compress.Compress(
            data, at_orig,
            score=r2_score,
            isworse=lambda v, ref: ref-v > tol,
            silent=True)
    else:
        compr = tree_compress.Compress(
            data, at_orig,
            score=accuracy_score,
            isworse=lambda v, ref: ref-v > tol,
            silent=True)

    at_pruned = compr.compress(max_rounds=max_rounds, timeout=timeout)
    training_time = time.perf_counter() - start_time

    pruned_size_bytes = len(pickle.dumps(at_pruned))

    start_time = time.perf_counter()
    y_pred_pruned = at_pruned.eval(X_test).flatten()
    inf_time = time.perf_counter() - start_time

    if regression:
        score_pruned = r2_score(y_test, y_pred_pruned)
    else:
        y_pred_pruned = (y_pred_pruned > 0.5).astype(int)
        score_pruned = accuracy_score(y_test, y_pred_pruned)

    return score_pruned, training_time, inf_time, pruned_size_bytes/(1024**2)

def process_seed(run, seed, filepath, dataset_name, tols, regression):
    local_results = []
    
    # Worker loads the data natively to bypass joblib read-only memmap issues
    dataset = pd.read_csv(f'{filepath}/{dataset_name}.csv')
    
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.iloc[:, :-1], dataset.iloc[:, -1], test_size=0.25, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=seed*10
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

    # Convert to pure numpy float64 arrays for C++ safety net
    X_train_np = np.array(X_train_clean, dtype=np.float64)
    X_val_np = np.array(X_val_clean, dtype=np.float64)
    X_test_np = np.array(X_test_clean, dtype=np.float64)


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
        
        rf = RandomForestClassifier(n_estimators=250, max_depth=15, random_state=seed * 2)
        
    rf.fit(X_train_np, y_train_np)

    for tol in tols:
        score_pruned, training_time, inf_time, pruned_size = lop_compress(
            X_train_np, y_train_np,
            X_test_np, y_test_np,
            X_val_np, y_val_np,
            rf, tol=tol,
            max_rounds=2, timeout=600,
            regression=regression
        )

        local_results.append({
            'run': run,
            'dataset': dataset_name,
            'm': tol,
            'method': 'lop',
            'score': score_pruned,
            'frob': None,
            'training_time': training_time,
            'inference_time': inf_time,
            'model_size': pruned_size
        })
    return local_results

if __name__ == '__main__':
    regression_datasets = ['auto_mpg']
    classification_datasets = ['adult', 'banknote', 'bc', 'churn', 'diabetes', 'spambase', 'telco']
    regression_datasets = ['auto_mpg', 'diamonds']
    classification_datasets = []
    tols = [0.01 * i for i in range(0, 101)]
    seeds = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]

    output_dir = '../../compression_rerun'
    os.makedirs(output_dir, exist_ok=True)

    # Calculate optimal parallel jobs
    num_jobs = -1

    # 1. Run Regression Datasets
    for dataset_name in regression_datasets:
        filepath = '../../../data/regression'
        print(f"\nStarting Regression Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_seed)(run, seed, filepath, dataset_name, tols, True)
            for run, seed in enumerate(seeds)
        )
        
        dataset_results = []
        for seed_results in results_list_of_list:
            dataset_results.extend(seed_results)
            
        results_df = pd.DataFrame(dataset_results)
        output_file = f'{output_dir}/lop_rf_regression.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)

    # 2. Run Classification Datasets
    for dataset_name in classification_datasets:
        filepath = '../../../data/classification'
        print(f"\nStarting Classification Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_seed)(run, seed, filepath, dataset_name, tols, False)
            for run, seed in enumerate(seeds)
        )
        
        dataset_results = []
        for seed_results in results_list_of_list:
            dataset_results.extend(seed_results)
            
        results_df = pd.DataFrame(dataset_results)
        output_file = f'{output_dir}/lop_classification.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)

    print("\nAll sweeps complete.")
