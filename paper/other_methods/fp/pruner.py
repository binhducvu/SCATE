import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from .utils import nodes_per_layer, total_nodes, difference_array_list, get_node_count
from .optimize import solve_weighted, prune_polish, evaluate_test_error_polished
from .minimal_rf import convert_to_minimal_rf

def fp_rf(model, X_train, y_train, X_val, y_val, threshold=0.05, alphas=50):
    """
    Applies Local Optimization Pruning (LOP) to a fitted Random Forest.
    Returns the optimally pruned minimal_RF instance.
    """
    # 1. Setup metadata
    tree_list = np.array(model.estimators_)
    W_array = nodes_per_layer(tree_list)
    normalization = total_nodes(tree_list)
    learning_rate = 1 / model.n_estimators

    # 2. Get baseline validation error (MSE)
    y_val_pred = model.predict(X_val)
    val_err = mean_squared_error(y_val, y_val_pred)

    # 3. Precompute Difference Arrays
    X_train_np = X_train.values if isinstance(X_train, pd.DataFrame) else X_train
    X_val_np = X_val.values if isinstance(X_val, pd.DataFrame) else X_val
    y_train_np = y_train.values if isinstance(y_train, pd.Series) else y_train
    y_val_np = y_val.values if isinstance(y_val, pd.Series) else y_val

    diff_array_list = difference_array_list(X_train_np, tree_list)
    diff_val_array_list = difference_array_list(X_val_np, tree_list)

    # 4. Alpha Sweep
    warm_start = []
    results_df = []
    
    alpha_space = np.flip(np.logspace(-2, 1.5, alphas))
    
    for alpha in alpha_space:
        vars1, _ = solve_weighted(y_train_np, tree_list, diff_array_list, alpha, learning_rate, W_array, normalization, warm_start=warm_start)
        warm_start = vars1 
        coef = prune_polish(diff_array_list, y_train_np, vars1, learning_rate)
        
        # Check validation MSE
        err = evaluate_test_error_polished(diff_val_array_list, y_val_np, vars1, coef, learning_rate)
        results_df.append({'alpha': alpha, 'err': err})

    results_df = pd.DataFrame(results_df)

    # 5. Select Best Alpha based on threshold (Max acceptable MSE = val_err + threshold)
    max_acceptable_err = val_err + threshold
    valid_alphas = results_df[results_df['err'] < max_acceptable_err]['alpha']
    
    # We want the highest alpha (most pruning) that stays under the error limit
    best_alpha = valid_alphas.max() if not valid_alphas.empty else results_df['alpha'].min()

    # 6. Final Polish
    vars_best, _ = solve_weighted(y_train_np, tree_list, diff_array_list, best_alpha, learning_rate, W_array, normalization)
    coef_best = prune_polish(diff_array_list, y_train_np, vars_best, learning_rate)

    # 7. Convert to minimal RF
    pruned_rf = convert_to_minimal_rf(model, vars_best, coef_best, learning_rate)
    final_nodes = get_node_count(tree_list, vars_best)
    
    return pruned_rf, final_nodes