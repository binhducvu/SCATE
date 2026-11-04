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
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from utils import nodes_per_layer, total_nodes, get_node2value_rf, depth_difference_list
from optimize import solve_weighted, prune_polish
from minimal_tree import convert_to_minimal_rf

def process_fp_rf_seed(run, seed, filepath, dataset_name, regression=True, alphas=100):
    local_results = []
    dataset = pd.read_csv(f'{filepath}/{dataset_name}.csv')
    
    # preprocessing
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
    X_test_clean = preprocessor.transform(X_test)
    
    if regression:
        # need to scale because FP takes scaled targets
        y_scaler = StandardScaler()
        y_train_np = y_scaler.fit_transform(y_train.to_numpy(dtype=np.float64).reshape(-1, 1)).flatten()
        # Keep y_test raw for final scoring
        y_test_np = y_test.to_numpy(dtype=np.float64) 
        
        # Standard parameters for this benchmark
        model = RandomForestRegressor(n_estimators=250, max_depth=15, random_state=seed * 2, n_jobs=1)
    else:
        label_enc = LabelEncoder()
        y_train_np = label_enc.fit_transform(y_train)
        y_test_np = label_enc.transform(y_test)
        model = RandomForestClassifier(n_estimators=250, max_depth=15, random_state=seed * 2, n_jobs=1)
    
    model.fit(X_train_clean, y_train_np)

    # extract information to run forestprune
    tree_list = list(model.estimators_)
    W_array = nodes_per_layer(tree_list)
    normalization = total_nodes(tree_list)
    learning_rate = 1.0 / model.n_estimators

    X_train_np = np.ascontiguousarray(X_train_clean, dtype=np.float64)
    X_test_np = np.ascontiguousarray(X_test_clean, dtype=np.float64)
    
    is_classification = not regression
    task = "regression" if regression else "classification"
    
    # node values and difference arrays (see original paper)
    node2value = get_node2value_rf(tree_list, task=task)
    raw_diff_arrays = depth_difference_list(tree_list, model.max_depth, X_train_np, node2value)
    diff_array_list_contig = [np.ascontiguousarray(arr, dtype=np.float64) for arr in raw_diff_arrays]
    
    warm_start = None
    alpha_space = np.flip(np.logspace(-2,1.5,50))
    
    # sweep through alphas
    for alpha in alpha_space:
        start_train = time.perf_counter()
        
        vars1 = solve_weighted(
            y_train_np, tree_list, diff_array_list_contig, alpha, learning_rate, 
            W_array, normalization, is_xgb=False, is_classification=is_classification, warm_start=warm_start
        )
        warm_start = vars1 
        
        # some optional hyperparameters to deal with xgb
        coef, _ = prune_polish(
            diff_array_list_contig, y_train_np, vars1, learning_rate, 
            is_xgb=False, is_classification=is_classification
        )
        
        # convert to minimal rf to pass through scate later
        pruned_model = convert_to_minimal_rf(
            tree_list, node2value, vars1, coef, is_class=is_classification
        )
        
        train_time = time.perf_counter() - start_train
        pruned_size_mb = len(pickle.dumps(pruned_model)) / (1024**2)

        start_inf = time.perf_counter()
        y_pred = pruned_model.predict(X_test_np)
        inf_time = time.perf_counter() - start_inf

        if regression:
            # inverse transform
            y_pred_unscaled = y_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
            score = r2_score(y_test_np, y_pred_unscaled)
        else:
            score = accuracy_score(y_test_np, y_pred)

        local_results.append({
            'run': run, 'seed': seed, 'dataset': dataset_name, 'alpha': alpha,
            'method': 'fp_rf', 'score': score, 'inference_time': inf_time, 
            'training_time': train_time, 'model_size': pruned_size_mb
        })

    return local_results

def main():
    regression_datasets = ['abalone', 'boston', 'california', 'concrete', 'friedman_1', 'medical_cost', 'student', 'wq']
    classification_datasets = ['adult', 'banknote', 'bc', 'churn', 'diabetes', 'spambase', 'telco']
    regression_datasets = ['auto_mpg', 'diamonds']
    classification_datasets = []
    seeds = [42, 50, 75, 100, 200, 300, 400, 500, 600, 700]

    output_dir = '../../compression_rerun'
    os.makedirs(output_dir, exist_ok=True)
    
    for dataset_name in regression_datasets:
        print(f"\nProcessing FP-RF Regression: {dataset_name}...")
        results = Parallel(n_jobs=-1, verbose=10)(
            delayed(process_fp_rf_seed)(run, seed, '../../../data/regression', dataset_name, True)
            for run, seed in enumerate(seeds)
        )
        flattened = [item for sublist in results for item in sublist]
        pd.DataFrame(flattened).to_csv(f'{output_dir}/fp_rf_regression.csv', mode='a', 
                                       header=not os.path.exists(f'{output_dir}/fp_rf_regression.csv'), index=False)
    for dataset_name in classification_datasets:
        print(f"\nProcessing FP-RF Classification: {dataset_name}...")
        results = Parallel(n_jobs=-1, verbose=10)(
            delayed(process_fp_rf_seed)(run, seed, '../../../data/classification', dataset_name, False)
            for run, seed in enumerate(seeds)
        )
        flattened = [item for sublist in results for item in sublist]
        pd.DataFrame(flattened).to_csv(f'{output_dir}/fp_rf_classification.csv', mode='a', 
                                       header=not os.path.exists(f'{output_dir}/fp_rf_classification.csv'), index=False)

if __name__ == "__main__":
    main()
