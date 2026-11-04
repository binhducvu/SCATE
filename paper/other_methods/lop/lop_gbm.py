import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import pandas as pd
import numpy as np
import pickle
import time
from tqdm import tqdm
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, balanced_accuracy_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
import tree_compress
import veritas

# LOP evaluation functions adapted for GBM Regressor outputs
def gbm_rmse(y_true, y_pred):
    return root_mean_squared_error(y_true, y_pred.flatten())

def gbm_bacc(y_true, y_pred):
    # Threshold shifted to 0.5 because the Regressor outputs probabilities/expected values, not log-odds
    preds = (y_pred.flatten() > 0.5).astype(int)
    return balanced_accuracy_score(y_true, preds)

def lop_compress(X_train, y_train,
                 X_test, y_test,
                 X_val, y_val,
                 model, tol=0.005,
                 max_rounds=2, timeout=180,
                 regression=True):
    
    # Veritas natively supports sklearn GradientBoostingRegressor objects
    at_orig = veritas.get_addtree(model, silent=True)
    
    data = tree_compress.Data(X_train, y_train,
                              X_test, y_test,
                              X_val, y_val)
                              
    start_time = time.perf_counter()
    if regression:
        compr = tree_compress.Compress(
            data, at_orig,
            score=gbm_rmse,
            isworse=lambda v, ref: ref * (1 + tol) < v,
            silent=True)
    else:
        compr = tree_compress.Compress(
            data, at_orig,
            score=gbm_bacc,
            isworse=lambda v, ref: ref - v > tol,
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
        # Threshold shifted to 0.5 for classification predictions
        y_pred_pruned = (y_pred_pruned > 0.5).astype(int)
        score_pruned = accuracy_score(y_test, y_pred_pruned)

    return score_pruned, training_time, inf_time, pruned_size_bytes / (1024**2)


def process_seed(run, seed, filepath, dataset_name, tols, regression):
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

    # Convert to pure numpy float64 arrays for C++ safety
    X_train_np = np.array(X_train_clean, dtype=np.float64)
    X_val_np = np.array(X_val_clean, dtype=np.float64)
    X_test_np = np.array(X_test_clean, dtype=np.float64)

    # Strictly treat both tasks using Regressor targets
    if regression:
        y_train_np = y_train.to_numpy(dtype=np.float64)
        y_val_np = y_val.to_numpy(dtype=np.float64)
        y_test_np = y_test.to_numpy(dtype=np.float64)
    else:
        label_enc = LabelEncoder()
        y_train_np = label_enc.fit_transform(y_train).astype(np.float64)
        y_val_np = label_enc.transform(y_val).astype(np.float64)
        y_test_np = label_enc.transform(y_test).astype(np.float64)
        
    # 'init="zero"' maps to base_score=0.0 in XGBoost and establishes the clean MSE baseline
    zero_init = DummyRegressor(strategy='constant', constant=0)
    gbm_model = GradientBoostingRegressor(
        n_estimators=100, 
        max_depth=6, 
        random_state=seed * 2, 
        init=zero_init
    )
        
    gbm_model.fit(X_train_np, y_train_np)

    for tol in tols:
        score_pruned, training_time, inf_time, pruned_size = lop_compress(
            X_train_np, y_train_np,
            X_test_np, y_test_np,
            X_val_np, y_val_np,
            gbm_model, tol=tol,
            max_rounds=2, timeout=600,
            regression=regression
        )

        local_results.append({
            'run': run,
            'dataset': dataset_name,
            'm': tol,
            'method': 'lop_gbm',
            'score': score_pruned,
            'frob': None,
            'training_time': training_time,
            'inference_time': inf_time,
            'model_size': pruned_size
        })
    return local_results


if __name__ == '__main__':
    classification_datasets = ['banknote', 'bc', 'churn', 'diabetes', 'spambase', 'telco', 'adult']
    regression_datasets = ['california', 'concrete', 'friedman_1', 'auto_mpg', 'student', 'wq']
    classification_datasets = []
    regression_datasets = ['auto_mpg', 'diamonds']
    
    tols = [0.01 * i for i in range(0, 101)]
    seeds = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]

    output_dir = '../../compression_rerun'
    os.makedirs(output_dir, exist_ok=True)

    # Use max jobs available locally, but safe backend
    num_jobs = 4

    # Regression
    for dataset_name in regression_datasets:
        filepath = '../../../data/regression'
        print(f"\nStarting FP-GBM Regression Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, backend='loky', verbose=10)(
            delayed(process_seed)(run, seed, filepath, dataset_name, tols, True)
            for run, seed in enumerate(seeds)
        )
        
        dataset_results = []
        for seed_results in results_list_of_list:
            dataset_results.extend(seed_results)
            
        results_df = pd.DataFrame(dataset_results)
        output_file = f'{output_dir}/lop_gbm_regression.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)

    # Classification
    for dataset_name in classification_datasets:
        filepath = '../../../data/classification'
        print(f"\nStarting FP-GBM Classification Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, backend='loky', verbose=10)(
            delayed(process_seed)(run, seed, filepath, dataset_name, tols, False)
            for run, seed in enumerate(seeds)
        )
        
        dataset_results = []
        for seed_results in results_list_of_list:
            dataset_results.extend(seed_results)
            
        results_df = pd.DataFrame(dataset_results)
        output_file = f'{output_dir}/lop_gbm_classification.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)

    print("\nAll sweeps complete.")
