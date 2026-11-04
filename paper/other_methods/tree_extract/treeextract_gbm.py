import os
import time
import pickle
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.metrics import accuracy_score, r2_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
import scipy.sparse as sp

import methods

def process_treeextract_gbm_seed(run, seed, filepath, dataset_name, lambdas, regression=True):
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
    
    # Strictly use Regressor logic for both datasets, mapping to L2 loss natively.
    if regression:
        y_train_np = y_train.to_numpy(dtype=np.float64)
        y_test_np = y_test.to_numpy(dtype=np.float64) 
    else:
        label_enc = LabelEncoder()
        y_train_np = label_enc.fit_transform(y_train).astype(np.float64)
        y_test_np = label_enc.transform(y_test).astype(np.float64)
        
    # Set the initialization to a strict 0.0 baseline 
    zero_init = DummyRegressor(strategy='constant', constant=0.0)
    
    model = GradientBoostingRegressor(
        n_estimators=100, 
        max_depth=6, 
        learning_rate=0.1, 
        random_state=seed * 2, 
        init=zero_init
    )
    
    model.fit(X_train_clean, y_train_np)

    tree_list = [est[0] for est in model.estimators_]
    
    # TreeExtract expects scikit-learn tree structures natively
    M_all, c_all, depths_ensemble, n_obs_ensemble, n_nodes_ensemble, blocks = \
        methods.get_ensemble_details(X_train_clean, tree_list)
    
    M_test_all = [tree.decision_path(X_test_clean).tocsc() for tree in tree_list]
    
    # mean intercept
    y_train_mean = np.mean(y_train_np)
    y_train_centered = y_train_np - y_train_mean
    
    start_time = time.perf_counter()
    w_res, z_res, solves, losses = methods.CBCD_path_preload(
        lambdas, 
        y_train_centered, # Passed centered targets
        M_all, c_all, blocks, 
        lambda_ridge=0.01, 
        a_array=[],
        warm_start=True, 
        debias=False,  
        ILP_tol=0.001, 
        cbcd_tol=1e-3, 
        early_stop_support=0
    )
    training_time = time.perf_counter() - start_time
    
    for i in range(len(z_res)):
        z_array = z_res[i]
        w_array = w_res[i]
        current_lambda = lambdas[i]
        
        # Inference
        inf_start = time.perf_counter()
        pred_test_centered = methods.get_pred(M_test_all, z_array, w_array)
        inf_time = time.perf_counter() - inf_start
        
        # add intercept
        pred_test = pred_test_centered + y_train_mean
        
        # Score calculation
        if regression:
            score = r2_score(y_test_np, pred_test)
        else:
            y_pred_class = (pred_test > 0.5).astype(int)
            score = accuracy_score(y_test_np, y_pred_class)
        
        sparse_representation = []
        for z, w in zip(z_array, w_array):
            z_np = np.array(z)
            w_np = np.array(w)
            
            active_indices = np.nonzero(z_np)[0]
            active_z = z_np[active_indices]
            active_w = w_np[active_indices]
            
            sparse_representation.append((active_indices, active_z, active_w))
            
        pruned_size_bytes = len(pickle.dumps(sparse_representation))
        nonzeros = sum([len(z) for _, z, _ in sparse_representation])
        
        local_results.append({
            'run': run, 'seed': seed, 'dataset': dataset_name, 'm': current_lambda,
            'method': 'treeextract_gbm', 'score': score, 'inference_time': inf_time, 
            'training_time': training_time, 'model_size': pruned_size_bytes/(1024**2),
            'nonzeros': nonzeros
        })

    return local_results

def main():
    regression_datasets = ['auto_mpg', 'diamonds']
    classification_datasets = ['adult', 'banknote', 'bc', 'churn', 'diabetes', 'spambase', 'telco']
    classification_datasets = []
    seeds = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]
  
    lambdas_reg = np.flip(np.logspace(1, 4, 50))  
    # need different lambdas for classification
    lambdas_clf = np.flip(np.logspace(-3, 1, 50)) 

    output_dir = '../../compression_rerun'
    os.makedirs(output_dir, exist_ok=True)
    
    for dataset_name in regression_datasets:
        print(f"\nProcessing TreeExtract GBM Regression: {dataset_name}...")
        results = Parallel(n_jobs=-1, verbose=10)(
            delayed(process_treeextract_gbm_seed)(run, seed, '../../../data/regression', dataset_name, lambdas_reg, True)
            for run, seed in enumerate(seeds)
        )
        flattened = [item for sublist in results for item in sublist]
        pd.DataFrame(flattened).to_csv(f'{output_dir}/treeextract_gbm_regression.csv', mode='a', 
                                       header=not os.path.exists(f'{output_dir}/treeextract_gbm_regression.csv'), index=False)

    for dataset_name in classification_datasets:
        print(f"\nProcessing TreeExtract GBM Classification: {dataset_name}...")
        results = Parallel(n_jobs=-1, verbose=10)(
            delayed(process_treeextract_gbm_seed)(run, seed, '../../../data/classification', dataset_name, lambdas_clf, False)
            for run, seed in enumerate(seeds)
        )
        flattened = [item for sublist in results for item in sublist]
        pd.DataFrame(flattened).to_csv(f'{output_dir}/treeextract_gbm_classification.csv', mode='a', 
                                       header=not os.path.exists(f'{output_dir}/treeextract_gbm_classification.csv'), index=False)

if __name__ == "__main__":
    main()
