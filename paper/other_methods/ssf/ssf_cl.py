import pandas as pd
import numpy as np
import pickle
import time
import os
from joblib import Parallel, delayed

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer


def extract_ssf_stumps(rf, threshold=0.4, decimal_places=4):
    """
    Extracts decision stumps from a RF, according to the SSF method
    """
    stumps = set()
    for estimator in rf.estimators_:
        tree = estimator.tree_
        for i in range(tree.node_count):
            left = tree.children_left[i]
            right = tree.children_right[i]
            
            # Check if it is an internal node (a split)
            if left != right:
                n_left = tree.n_node_samples[left]
                n_right = tree.n_node_samples[right]
                total = n_left + n_right
                
                if total > 0:
                    score = min(n_left, n_right) / total
                    if score >= threshold:
                        # Quantization Step: Round the threshold to reduce redundancy
                        quantized_thresh = np.round(tree.threshold[i], decimals=decimal_places)
                        
                        # Store unique (feature_index, quantized_threshold_value) pairs
                        stumps.add((tree.feature[i], quantized_thresh))
                        
    return list(stumps)

def transform_ssf(X, stumps):
    """
    Transforms the feature space into a multi-hot binary encoding 
    based on the extracted stumps.
    """
    X_prime = np.zeros((X.shape[0], len(stumps)), dtype=np.float32)
    for idx, (feat, thresh) in enumerate(stumps):
        X_prime[:, idx] = (X[:, feat] <= thresh).astype(np.float32)
    return X_prime

def ssf_compress(X_train, y_train, X_test, y_test, X_val, y_val, rf, threshold=0.4, decimal_places=4, regression=True):
    """
    Extracts stumps, transforms data, and trains a linear model on the binary representation.
    """
    start_time = time.perf_counter()
    
    # 1. Extract Stumps with quantization
    stumps = extract_ssf_stumps(rf, threshold=threshold, decimal_places=decimal_places)
    
    # Edge case: If threshold is too strict and no stumps are found
    if len(stumps) == 0:
        return -999.0, 0.0, 0.0, 0.0
        
    # 2. Transform Data
    X_train_prime = transform_ssf(X_train, stumps)
    X_test_prime = transform_ssf(X_test, stumps)
    
    # 3. Train Linear Layer over the Stumps
    if regression:
        lm = Ridge(alpha=1.0)
    else:
        lm = LogisticRegression(max_iter=1000)
        
    lm.fit(X_train_prime, y_train)
    training_time = time.perf_counter() - start_time

    # 4. Calculate Model Size (Stumps mapping + Linear Weights)
    stump_size = len(pickle.dumps(stumps))
    lm_size = len(pickle.dumps(lm))
    stumps_np = np.array(stumps, dtype=np.float32)
    
    # Extract ONLY the raw mathematical weights from the sklearn model
    lm_params = (
        lm.coef_.astype(np.float32), 
        np.array(lm.intercept_, dtype=np.float32)
    )
    
    stump_size = len(pickle.dumps(stumps_np))
    lm_size = len(pickle.dumps(lm_params))
    pruned_size_mb = (stump_size + lm_size) / (1024**2)

    # 5. Inference
    start_inf = time.perf_counter()
    y_pred = lm.predict(X_test_prime)
    inf_time = time.perf_counter() - start_inf

    # 6. Scoring
    if regression:
        score_pruned = r2_score(y_test, y_pred)
    else:
        score_pruned = accuracy_score(y_test, y_pred)

    return score_pruned, training_time, inf_time, pruned_size_mb

# process seed
def process_seed(run, seed, filepath, dataset_name, thresholds, decimal_places, regression):
    local_results = []
    
    # Worker loads the data natively
    dataset = pd.read_csv(f'{filepath}/{dataset_name}.csv')
    
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.iloc[:, :-1], dataset.iloc[:, -1], test_size=0.25, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=seed*10
    )

    # Clean data (parity with target pipeline)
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

    X_train_np = np.array(X_train_clean, dtype=np.float64)
    X_val_np = np.array(X_val_clean, dtype=np.float64)
    X_test_np = np.array(X_test_clean, dtype=np.float64)

    # Target logic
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

    # Sweep through SSF thresholds
    for thresh in thresholds:
        score_pruned, training_time, inf_time, pruned_size = ssf_compress(
            X_train_np, y_train_np,
            X_test_np, y_test_np,
            X_val_np, y_val_np,
            rf, 
            threshold=thresh,
            decimal_places=decimal_places,
            regression=regression
        )

        local_results.append({
            'run': run,
            'dataset': dataset_name,
            'threshold': thresh, 
            'decimal_places': decimal_places,
            'method': 'ssf',
            'score': score_pruned,
            'frob': None,
            'training_time': training_time,
            'inference_time': inf_time,
            'model_size': pruned_size
        })
    return local_results

if __name__ == '__main__':
    # New datasets pipeline
    regression_datasets = ['california', 'concrete', 'friedman_1', 'medical_cost', 'student', 'wq']
    classification_datasets = ['adult', 'banknote', 'bc', 'churn', 'diabetes', 'spambase', 'telco']
    regression_datasets = ['auto_mpg', 'diamonds']
    classfication_datasets = []
    decimal_places = 4 
    thresholds = [0.02 * i for i in range(1, 26)]
    seeds = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]

    output_dir = '../../compression_rerun'
    os.makedirs(output_dir, exist_ok=True)

    # Matches target script configuration
    num_jobs = -1
    for dataset_name in regression_datasets:
        filepath = '../../../data/regression'
        print(f"\nStarting Regression Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_seed)(run, seed, filepath, dataset_name, thresholds, decimal_places, True)
            for run, seed in enumerate(seeds)
        )
        
        dataset_results = []
        for seed_results in results_list_of_list:
            dataset_results.extend(seed_results)
            
        results_df = pd.DataFrame(dataset_results)
        output_file = f'{output_dir}/ssf_rf_regression.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)

    for dataset_name in classification_datasets:
        filepath = '../../../data/classification'
        print(f"\nStarting Classification Dataset: {dataset_name}...")
        
        results_list_of_list = Parallel(n_jobs=num_jobs, verbose=10)(
            delayed(process_seed)(run, seed, filepath, dataset_name, thresholds, decimal_places, False)
            for run, seed in enumerate(seeds)
        )
        
        dataset_results = []
        for seed_results in results_list_of_list:
            dataset_results.extend(seed_results)
            
        results_df = pd.DataFrame(dataset_results)
        output_file = f'{output_dir}/ssf_rf_classification.csv'
        results_df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)

    print("\nAll SSF sweeps complete.")
