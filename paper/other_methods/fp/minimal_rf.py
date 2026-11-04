import numpy as np
from utils import get_node_depths

class minimal_RF:
    def __init__(self, rf, weights=None):
        self.left = []
        self.right = []
        self.threshold = []
        self.feature = []
        self.value = []
        self.n_estimators = rf.n_estimators

        self.weights = np.ones(self.n_estimators) / self.n_estimators if weights is None else np.array(weights)

        for i in range(self.n_estimators):
            tree = rf.estimators_[i].tree_
            self.left.append(tree.children_left.copy())
            self.right.append(tree.children_right.copy())
            self.threshold.append(tree.threshold.copy())
            self.feature.append(tree.feature.copy())
            self.value.append(tree.value.copy())

    def apply_tree(self, X, tree_idx):
        if hasattr(X, 'to_numpy'):
            X = X.to_numpy()
        n_samples = X.shape[0]
        node_ids = np.zeros(n_samples, dtype=int)

        while True:
            internal_mask = self.left[tree_idx][node_ids] != -1
            if not np.any(internal_mask):
                break
            active_rows = np.nonzero(internal_mask)[0]
            active_nodes = node_ids[active_rows]

            active_features = self.feature[tree_idx][active_nodes]
            active_thresholds = self.threshold[tree_idx][active_nodes]

            sample_values = X[active_rows, active_features]
            go_left = sample_values <= active_thresholds

            left_paths = self.left[tree_idx][active_nodes]
            right_paths = self.right[tree_idx][active_nodes]
            node_ids[active_rows] = np.where(go_left, left_paths, right_paths)
        return node_ids

    def apply(self, X):
        return np.column_stack([self.apply_tree(X, i) for i in range(self.n_estimators)])
    def predict(self, X, is_classification=True):
        """
        Predict values or classes for X.
        
        Parameters:
        X : array-like or DataFrame of shape (n_samples, n_features)
        is_classification : bool, default=True
                            Flag to determine if the task is classification (True) 
                            or regression (False).
        """
        if self.n_estimators == 0:
            # If the forest was completely pruned, predict 0 for everything.
            n_samples = X.shape[0] if hasattr(X, 'shape') else len(X)
            if is_classification:
                return np.zeros(n_samples, dtype=int)
            return np.zeros(n_samples)
        # Get the leaf node indices for each sample and each tree
        leaf_indices = self.apply(X)
        n_samples = leaf_indices.shape[0]

        # The shape of self.value[0] is typically (n_nodes, 1, n_outputs_or_classes)
        value_shape = self.value[0].shape
        aggregated_preds = np.zeros((n_samples,) + value_shape[1:])

        for i in range(self.n_estimators):
            tree_leaves = leaf_indices[:, i]
            
            # Extract the raw values (predictions or class counts) for the specific leaves
            tree_preds = self.value[i][tree_leaves]

            if is_classification:
                # Scikit-learn classifier trees store counts; normalize them to probabilities
                node_sums = tree_preds.sum(axis=-1, keepdims=True)
                node_sums[node_sums == 0] = 1.0  # Prevent division by zero
                tree_preds = tree_preds / node_sums

            # Weight the predictions for this tree and add to the aggregate array
            aggregated_preds += tree_preds * self.weights[i]

        # Remove the singleton dimension (transforms shape from (n_samples, 1, n_outputs) to (n_samples, n_outputs))
        if aggregated_preds.shape[1] == 1:
            aggregated_preds = aggregated_preds.squeeze(axis=1)

        if is_classification:
            # For classification, return the index of the highest probability class
            return np.argmax(aggregated_preds, axis=-1)

        # For regression, return the continuous prediction
        return aggregated_preds
def convert_to_minimal_rf(original_rf, vars_z, coef, learning_rate):
    min_rf = minimal_RF(original_rf)
    min_rf.left, min_rf.right, min_rf.threshold, min_rf.feature, min_rf.value = [], [], [], [], []

    min_rf.n_estimators = sum(1 for v in vars_z if np.sum(v) > 0)
    surviving_weights = []
    j = 0

    for i in range(original_rf.n_estimators):
        if np.sum(vars_z[i]) == 0:
            continue
            
        tree = original_rf.estimators_[i].tree_
        left, right = tree.children_left.copy(), tree.children_right.copy()
        threshold, feature = tree.threshold.copy(), tree.feature.copy()
        value = tree.value.copy()
        value = value - value[0].copy() # zero out root

        surviving_weights.append(coef[j] * learning_rate)
        active_depths = np.where(vars_z[i] > 0)[0]
        cutoff_depth = (active_depths[-1] if len(active_depths) > 0 else 0) + 1
        node_depths = get_node_depths(original_rf.estimators_[i])

        keep_indices = np.where(node_depths <= cutoff_depth)[0]
        old_to_new = np.full(len(left), -1, dtype=int)
        for new_idx, old_idx in enumerate(keep_indices):
            old_to_new[old_idx] = new_idx
        
        new_left, new_right = left[keep_indices], right[keep_indices]
        new_threshold, new_feature, new_value = threshold[keep_indices], feature[keep_indices], value[keep_indices]

        # Sever cutoff nodes
        forced_leaves_mask = node_depths[keep_indices] == cutoff_depth
        new_left[forced_leaves_mask] = -1
        new_right[forced_leaves_mask] = -1
        new_feature[forced_leaves_mask] = -2 
        
        # Remap parent pointers
        valid_left_mask = new_left != -1
        new_left[valid_left_mask] = old_to_new[new_left[valid_left_mask]]
        
        valid_right_mask = new_right != -1
        new_right[valid_right_mask] = old_to_new[new_right[valid_right_mask]]
        
        min_rf.left.append(new_left)
        min_rf.right.append(new_right)
        min_rf.threshold.append(new_threshold)
        min_rf.feature.append(new_feature)
        min_rf.value.append(new_value)
        
        j += 1
        
    min_rf.weights = np.array(surviving_weights)
    return min_rf