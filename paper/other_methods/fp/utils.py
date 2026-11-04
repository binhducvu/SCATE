import numpy as np
import warnings
from scipy.special import expit as sigmoid
from functools import partial
from sklearn.tree import DecisionTreeRegressor


def get_node_depths(tree):
    def _walk(curr, d, l, r, depths):
        depths.append(d)
        if l[curr] != -1:
            _walk(l[curr], d+1, l, r, depths)
            _walk(r[curr], d+1, l, r, depths)
    depths = []
    _walk(0, 0, tree.children_left, tree.children_right, depths)
    return np.array(depths)

def total_nodes(tree_list):
    return sum(t.tree_.node_count for t in tree_list) - len(tree_list)

def nodes_per_layer(tree_list):
    max_depth = tree_list[0].max_depth
    results = []
    for t in tree_list:
        depths = get_node_depths(t.tree_)
        _, counts = np.unique(depths, return_counts=True)
        diag = np.zeros(max_depth)
        diag[:len(counts[1:])] = counts[1:]
        results.append(np.diag(diag))
    return np.array(results)

def l2_loss(pred, y):
    return pred - y, np.ones_like(pred)


def get_node2value_rf(tree_list, task="classification"):
    node2value = []
    for t in tree_list:
        tree = t.tree_
        if task == "classification":
            node2value.append(tree.value[:, 0, 1].flatten())
        else:
            node2value.append(tree.value.flatten())
    return node2value

def get_leafvalues(tree_list, max_depth, x, node2value):
    def _traverse(t, n, mask, wmatrix, tree_idx):
        if t.children_left[n] != -1:
            split_mask = x[:, t.feature[n]] < t.threshold[n]
            _traverse(t, t.children_left[n], mask & split_mask, wmatrix, tree_idx)
            _traverse(t, t.children_right[n], mask & ~split_mask, wmatrix, tree_idx)
        
        def _get_d(curr, d, target):
            if curr == target: return d
            if t.children_left[curr] != -1:
                dl = _get_d(t.children_left[curr], d+1, target)
                if dl != -1: return dl
                return _get_d(t.children_right[curr], d+1, target)
            return -1
        
        wmatrix[mask, _get_d(0, 0, n)] = node2value[tree_idx][n]

    all_wmatrices = []
    for i, t in enumerate(tree_list):
        wmatrix = np.full((x.shape[0], max_depth + 1), np.nan, dtype=np.float64)
        _traverse(t.tree_, 0, np.ones(x.shape[0], dtype=bool), wmatrix, i)
        
        for r in range(wmatrix.shape[0]):
            for c in reversed(range(max_depth + 1)):
                if not np.isnan(wmatrix[r, c]):
                    wmatrix[r, c+1:] = wmatrix[r, c]
                    break
        all_wmatrices.append(wmatrix)
    return np.array(all_wmatrices)

def depth_difference_list(tree_list, max_depth, x, node2value):
    x_np = x.to_numpy() if hasattr(x, 'to_numpy') else x
    lv = get_leafvalues(tree_list, max_depth, x_np, node2value)
    lv[:, :, 0] = 0.0
    return np.diff(lv, axis=2)

def get_node2value_gbm(tree_list):
    """
    Because sklearn trees are already trained to minimize MSE, we do NOT need 
    to recompute gradients or Hessians. We just pull the raw leaf values.
    """
    node2value = []
    for t in tree_list:
        node2value.append(t.tree_.value.flatten())
    return node2value

