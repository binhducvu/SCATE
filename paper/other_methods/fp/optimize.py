import numpy as np
import random
from numba import jit
from sklearn.linear_model import Ridge, LogisticRegression

@jit(nopython=True)
def precompute_predictions(diff_array_list, temp_vars, learning_rate, cycle_ind, base_score):
    precompute_pred = np.full(len(diff_array_list[0]), float(base_score))    
    for i in range(len(diff_array_list)):
        if i != cycle_ind:
            precompute_pred += np.dot(diff_array_list[i], temp_vars[i]) * learning_rate 
    return precompute_pred

@jit(nopython=True)
def evaluate_candidates(diff_array_list, temp_vars, learning_rate, cycle_ind, candidates, precompute_pred, Y, alpha, W_array, normalization, is_xgb, is_classification):
    scores = np.zeros(len(candidates))
    for idx in range(len(candidates)):
        candidate = candidates[idx]
        pred = precompute_pred + (np.dot(diff_array_list[cycle_ind], candidate) * learning_rate)
        
        if is_classification and is_xgb:
            loss = 0.0
            for i in range(len(Y)):
                x = min(max(pred[i], -30.0), 30.0)
                p = 1.0 / (1.0 + np.exp(-x))
                p = min(max(p, 1e-10), 1.0 - 1e-10)
                loss -= Y[i] * np.log(p) + (1.0 - Y[i]) * np.log(1.0 - p)
            loss /= len(Y)
        else:
            if not is_xgb: pred = pred / max(1.0, float(np.sum(temp_vars[:, 0] == 1)))
            loss = np.sum(0.5 * (pred - Y)**2) / len(Y)
            
        reg = (alpha / normalization) * np.sum(np.dot(W_array[cycle_ind], candidate))
        scores[idx] = loss + reg
    return scores

@jit(nopython=True)
def eval_obj(Y, diff_array_list, vars_z, learning_rate, alpha, W_array, normalization, is_xgb, is_classification, base_score):
    pred, reg = np.full(len(Y), float(base_score)), 0.0
    for i in range(len(vars_z)):
        pred += learning_rate * np.dot(diff_array_list[i], vars_z[i])
        reg += np.sum(np.dot(W_array[i], vars_z[i]))
    
    if is_classification and is_xgb:
        loss = 0.0
        for i in range(len(Y)):
            x = min(max(pred[i], -30.0), 30.0)
            p = 1.0 / (1.0 + np.exp(-x))
            p = min(max(p, 1e-10), 1.0 - 1e-10)
            loss -= Y[i] * np.log(p) + (1.0 - Y[i]) * np.log(1.0 - p)
        loss /= len(Y)
    else:
        if not is_xgb: pred = pred / max(1.0, float(np.sum(vars_z[:, 0] == 1)))
        loss = np.sum(0.5 * (pred - Y)**2) / len(Y)
        
    return loss + reg * alpha / normalization

@jit(nopython=True)
def converge_test(sequence, threshold, tail_length):
    diff = np.diff(sequence)
    if len(diff) < (tail_length + 1): return False
    return np.max(np.abs(diff[-tail_length:])) < threshold

def solve_weighted(Y, tree_list, diff_array_list, alpha, learning_rate, W_array, normalization, is_xgb, is_classification, base_score=0.0, warm_start=None):
    Y_np = Y.to_numpy() if hasattr(Y, 'to_numpy') else (Y.values if hasattr(Y, 'values') else Y)
    max_depth = tree_list[0].max_depth
    vars_z = np.zeros((len(tree_list), max_depth)) if warm_start is None else np.copy(warm_start)
    candidates = np.ascontiguousarray(np.vstack([np.zeros(max_depth), np.tril(np.ones((max_depth, max_depth)))]))
    convergence_scores = []
    converged, ind_counter, local_best, total_inds = False, 0, 1e10, 0
    
    while total_inds < 10000:
        cycle_ind = ind_counter % len(vars_z)   
        precompute_pred = precompute_predictions(diff_array_list, vars_z, learning_rate, cycle_ind, base_score)
        scores = evaluate_candidates(diff_array_list, vars_z, learning_rate, cycle_ind, candidates, precompute_pred, Y_np, alpha, W_array, normalization, is_xgb, is_classification)
        
        best = np.argmin(scores)
        vars_z[cycle_ind] = candidates[best]
        
        # THE FIX: Added `base_score` to the eval_obj function call!
        convergence_scores.append(eval_obj(Y_np, diff_array_list, vars_z, learning_rate, alpha, W_array, normalization, is_xgb, is_classification, base_score))
        
        if converge_test(np.array(convergence_scores), 1e-6, 3):
            if len(vars_z) < 10: break
            support = np.where(~np.all(vars_z == 0, axis=1))[0]
            zero = np.where(np.all(vars_z == 0, axis=1))[0]
            
            if convergence_scores[-1] > local_best: break
            elif len(support) > 0:
                vars_z[random.choice(support)] = 0.0
                if len(zero) > 0:
                    ind_counter = min(zero)
                    local_best = convergence_scores[-1]
                else: break
            elif len(support) == 0 and total_inds > len(tree_list): break
        ind_counter += 1; total_inds += 1
    return vars_z

def prune_polish(difference_array_list, Y, vars_z, learning_rate, is_xgb, is_classification):
    Y_np = Y.to_numpy() if hasattr(Y, 'to_numpy') else (Y.values if hasattr(Y, 'values') else Y)
    tree_indices = vars_z.sum(axis=1).nonzero()[0]
    
    if len(tree_indices) == 0: return np.ones(vars_z.shape[0]), 0.0
    
    pred_per_member = np.zeros((len(Y_np), len(tree_indices)))
    for i, t_idx in enumerate(tree_indices):
        pred_per_member[:, i] = np.dot(difference_array_list[t_idx], vars_z[t_idx]) * learning_rate
        
    if is_xgb:
        if is_classification:
            lr = LogisticRegression(fit_intercept=True, n_jobs=1).fit(pred_per_member, Y_np)
            coef = np.zeros(vars_z.shape[0]); coef[tree_indices] = lr.coef_[0]
            return coef, lr.intercept_[0]
        else:
            lr = Ridge(alpha=0.01, fit_intercept=True).fit(pred_per_member, Y_np)
            coef = np.zeros(vars_z.shape[0]); coef[tree_indices] = lr.coef_
            return coef, lr.intercept_
    else:
        lr = Ridge(alpha=0.01, fit_intercept=False).fit(pred_per_member, Y_np)
        coef = np.zeros(vars_z.shape[0]); coef[tree_indices] = lr.coef_
        return coef, 0.0