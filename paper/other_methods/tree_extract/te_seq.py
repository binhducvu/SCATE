import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
import numpy as np
import pickle
import time
import os
import gc
import scipy

import methods

def treeextract_compress_path(X_train, y_train,
                              X_test, y_test,
                              rf, lambdas,
                              regression=True):
    
    # 1. Extract tree structures from the fitted Random Forest
    tree_list = rf.estimators_
    M_all, c_all, depths_ensemble, n_obs_ensemble, n_nodes_ensemble, blocks = \
        methods.get_ensemble_details(X_train, tree_list)
    
    M_test_all = [tree.decision_path(X_test).tocsc() for tree in tree_list]
    
    # centering as spec
    y_mean = np.mean(y_train) if regression else 0.0
    y_train_centered = y_train - y_mean
    
    # approximate solver with lambda value given
    start_time = time.perf_counter()
    w_res, z_res, solves, losses = methods.CBCD_path_preload(
        lambdas, 
        y_train_centered, 
        M_all, c_all, blocks, 
        lambda_ridge=0.01, 
        a_array=[],
        warm_start=True, 
        debias=False,  
        ILP_tol=0.001, 
        cbcd_tol=1e-3, 
        early_stop_support=60
    )
    training_time = time.perf_counter() - start_time
    
    # Free memory from giant training matrices once solver is done
    del M_all, c_all, blocks, y_train_centered
    gc.collect()
    
    results = []
    
    # evaluate 
    for i in range(len(z_res)):
        z_array = z_res[i]
        w_array = w_res[i]
        current_lambda = lambdas[i]
        
        # inference time
        inf_start = time.perf_counter()
        pred_test_centered = methods.get_pred(M_test_all, z_array, w_array)
        inf_time = time.perf_counter() - inf_start
        
        pred_test = pred_test_centered + y_mean
        
        # score
        if regression:
            score_pruned = r2_score(y_test, pred_test)
        else:
            # Thresholding for classification predictions
            y_pred_class = (pred_test > 0.5).astype(int)
            score_pruned = accuracy_score(y_test, y_pred_class)
            
        # size 
        sparse_representation = []
        for z, w in zip(z_array, w_array):
            z_np = np.array(z)
            w_np = np.array(w)
            
            # Find indices where z is non-zero
            active_indices = np.nonzero(z_np)[0]
            active_z = z_np[active_indices]
            active_w = w_np[active_indices]
            sparse_representation.append((active_indices, active_z, active_w))
            
        pruned_size_bytes = len(pickle.dumps(sparse_representation))
        nonzeros = sum([len(z) for _, z, _ in sparse_representation])
        
        results.append({
            'm': current_lambda,  # Equivalent to 'tol' in the LOP benchmark
            'score': score_pruned,
            'training_time': training_time, # Time to compute the *entire* path
            'inference_time': inf_time,
            'model_size': pruned_size_bytes / (1024**2),
            'nonzeros': nonzeros
        })
        
    # Free up remaining inference objects before exiting
    del M_test_all, z_res, w_res, sparse_representation
    gc.collect()
        
    return results

def process_seed(run, seed, filepath, dataset_name, lambdas, regression):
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

    # Convert to pure numpy arrays
    X_train_np = np.array(X_train_clean, dtype=np.float64)
    X_test_np = np.array(X_test_clean, dtype=np.float64)

    # Free raw pandas objects and intermediate numpy arrays immediately
    del dataset, X_train, X_test, X_train_clean, X_test_clean
    gc.collect()

    if regression:
        y_train_np = y_train.to_numpy(dtype=np.float64)
        y_test_np = y_test.to_numpy(dtype=np.float64)
        
        rf = RandomForestRegressor(n_estimators=250, max_depth=15, random_state=seed * 2)
    else:
        label_enc = LabelEncoder()
        y_train_np = label_enc.fit_transform(y_train)
        y_test_np = label_enc.transform(y_test)
        
        rf = RandomForestClassifier(n_estimators=250, max_depth=15, random_state=seed * 2)
        
    # Free raw y pandas series
    del y_train, y_test
    gc.collect()
        
    rf.fit(X_train_np, y_train_np)

    # get whole path
    path_results = treeextract_compress_path(
        X_train_np, y_train_np,
        X_test_np, y_test_np,
        rf, lambdas=lambdas,
        regression=regression
    )

    # Free up memory from RF and arrays
    del rf, X_train_np, X_test_np, y_train_np, y_test_np
    gc.collect()

    # append results
    local_results = []
    for res in path_results:
        local_results.append({
            'run': run,
            'dataset': dataset_name,
            'm': res['m'], # Lambda value parameter
            'method': 'treeextract',
            'score': res['score'],
            'frob': None,
            'training_time': res['training_time'],
            'inference_time': res['inference_time'],
            'model_size': res['model_size'],
            'nonzeros': res['nonzeros']
        })
        
    return local_results

if __name__ == '__main__':
    regression_datasets = ['california']
    classification_datasets = []
    
    # regularization path
    lambdas = np.flip(np.logspace(1, 4, 25))
    seeds = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]

    output_dir = '../../compression_benchmark'
    os.makedirs(output_dir, exist_ok=True)
    print(f"Running sequentially. Outputs will be saved strictly to: {os.path.abspath(output_dir)}")

    # Process Regression (Sequential)
    for dataset_name in regression_datasets:
        filepath = '../../../data/regression'
        print(f"\nStarting Regression Dataset: {dataset_name}...")
        output_file = os.path.join(output_dir, 'treeextract_regression.csv')
        
        for run, seed in enumerate(seeds):
            print(f"  -> Running Seed {seed} ({run+1}/{len(seeds)})")
            res = process_seed(run, seed, filepath, dataset_name, lambdas, True)
            pd.DataFrame(res).to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
            gc.collect()

    # Process Classification (Sequential)
    for dataset_name in classification_datasets:
        filepath = '../../../data/classification'
        print(f"\nStarting Classification Dataset: {dataset_name}...")
        output_file = os.path.join(output_dir, 'treeextract_classification.csv')
        
        for run, seed in enumerate(seeds):
            print(f"  -> Running Seed {seed} ({run+1}/{len(seeds)})")
            res = process_seed(run, seed, filepath, dataset_name, lambdas, False)
            pd.DataFrame(res).to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
            gc.collect()

    print("\nAll TreeExtract sweeps complete.")
