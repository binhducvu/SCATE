import numpy as np

class MinimalRF:
    def __init__(self, n_estimators, is_classification=False):
        self.left, self.right, self.threshold, self.feature, self.value = [], [], [], [], []
        self.weights = []
        self.n_estimators = n_estimators
        self.is_classification = is_classification

    def apply(self, X):
        node_ids = np.zeros((X.shape[0], self.n_estimators), dtype=int)
        for i in range(self.n_estimators):
            ids = np.zeros(X.shape[0], dtype=int)
            while True:
                mask = self.left[i][ids] != -1
                if not np.any(mask): break
                active = np.nonzero(mask)[0]
                ids[active] = np.where(X[active, self.feature[i][ids[active]]] <= self.threshold[i][ids[active]], 
                                       self.left[i][ids[active]], self.right[i][ids[active]])
            node_ids[:, i] = ids
        return node_ids

    def predict(self, X):
        preds = np.zeros(X.shape[0])
        if self.n_estimators > 0:
            leaf_indices = self.apply(X)
            ws = sum(self.weights) if sum(self.weights) > 0 else 1.0
            for i in range(self.n_estimators): preds += self.value[i][leaf_indices[:, i]] * self.weights[i]
            preds = preds / ws
        return (preds > 0.5).astype(int) if self.is_classification else preds


def _prune(t, vars_z, cutoff, node2value, lr, c):
    def get_d(curr, d, res):
        res[curr] = d
        if t.children_left[curr] != -1: 
            get_d(t.children_left[curr], d+1, res)
            get_d(t.children_right[curr], d+1, res)
    depths = np.zeros(t.node_count)
    get_d(0, 0, depths)
    keep = np.where(depths <= cutoff)[0]
    mapping = {old: new for new, old in enumerate(keep)}
    
    left = np.array([mapping.get(t.children_left[k], -1) if depths[k] < cutoff else -1 for k in keep])
    right = np.array([mapping.get(t.children_right[k], -1) if depths[k] < cutoff else -1 for k in keep])
    
    val = np.zeros(len(keep))
    for i, k in enumerate(keep):
        val[i] = node2value[k] * c * (1.0 if lr is None else lr)
        
    return left, right, t.feature[keep], t.threshold[keep], val

def convert_to_minimal_rf(tree_list, node2value, vars_z, coef, is_class):
    mrf = MinimalRF(n_estimators=sum(1 for v in vars_z if np.sum(v)>0), is_classification=is_class)
    c_idx = 0
    for i, t in enumerate(tree_list):
        if np.sum(vars_z[i]) == 0: continue
        mrf.weights.append(coef[i])
        cutoff = np.where(vars_z[i]>0)[0][-1] + 1 if np.any(vars_z[i]>0) else 1
        l, r, f, th, v = _prune(t.tree_, vars_z[i], cutoff, node2value[i], None, 1.0)
        mrf.left.append(l); mrf.right.append(r); mrf.feature.append(f); mrf.threshold.append(th); mrf.value.append(v)
        c_idx += 1
    mrf.weights = np.array(mrf.weights)
    return mrf


# GBM stuff

class MinimalGBM:
    """
    Minimal execution class for pruned scikit-learn GradientBoostingRegressor ensembles.
    """
    def __init__(self, n_estimators, learning_rate, is_classification=False, intercept=0.0):
        self.left, self.right, self.threshold, self.feature, self.value = [], [], [], [], []
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.is_classification = is_classification
        self.intercept = intercept

    def apply(self, X):
        node_ids = np.zeros((X.shape[0], self.n_estimators), dtype=int)
        for i in range(self.n_estimators):
            ids = np.zeros(X.shape[0], dtype=int)
            while True:
                mask = self.left[i][ids] != -1
                if not np.any(mask): break
                active = np.nonzero(mask)[0]
                ids[active] = np.where(X[active, self.feature[i][ids[active]]] <= self.threshold[i][ids[active]], 
                                       self.left[i][ids[active]], self.right[i][ids[active]])
            node_ids[:, i] = ids
        return node_ids

    def predict(self, X):
        preds = np.full(X.shape[0], float(self.intercept))
        if self.n_estimators > 0:
            leaf_indices = self.apply(X)
            for i in range(self.n_estimators): 
                preds += self.value[i][leaf_indices[:, i]] * self.learning_rate
                
        # Threshold at 0.5 because the underlying regressor learned on {0.0, 1.0} targets
        return (preds > 0.5).astype(int) if self.is_classification else preds

def _prune(t, vars_z, cutoff, node2value, lr, c):
    """
    Shared tree pruner algorithm (identical logic to the one in your minimal_tree.py).
    """
    def get_d(curr, d, res):
        res[curr] = d
        if t.children_left[curr] != -1: 
            get_d(t.children_left[curr], d+1, res)
            get_d(t.children_right[curr], d+1, res)
            
    depths = np.zeros(t.node_count)
    get_d(0, 0, depths)
    keep = np.where(depths <= cutoff)[0]
    mapping = {old: new for new, old in enumerate(keep)}
    
    left = np.array([mapping.get(t.children_left[k], -1) if depths[k] < cutoff else -1 for k in keep])
    right = np.array([mapping.get(t.children_right[k], -1) if depths[k] < cutoff else -1 for k in keep])
    
    val = np.zeros(len(keep))
    for i, k in enumerate(keep):
        val[i] = node2value[k] * c * (1.0 if lr is None else lr)
        
    return left, right, t.feature[keep], t.threshold[keep], val

def convert_to_minimal_gbm(gbm_model, tree_list, node2value, vars_z, coef, intercept, is_class):
    """
    Converts a pruned sklearn GBM into the MinimalGBM format.
    """
    mgbm = MinimalGBM(
        n_estimators=sum(1 for v in vars_z if np.sum(v)>0), 
        learning_rate=gbm_model.learning_rate, 
        is_classification=is_class, intercept=intercept
    )
    for i, t in enumerate(tree_list):
        if np.sum(vars_z[i]) == 0: continue
        cutoff = np.where(vars_z[i]>0)[0][-1] + 1 if np.any(vars_z[i]>0) else 1
        l, r, f, th, v = _prune(t.tree_, vars_z[i], cutoff, node2value[i], None, coef[i])
        mgbm.left.append(l); mgbm.right.append(r); mgbm.feature.append(f); mgbm.threshold.append(th); mgbm.value.append(v)
    return mgbm


def convert_unpruned_rf(rf_model, is_classification=False):
    """Converts a standard Scikit-Learn RF into a MinimalRF object directly."""
    n_trees = len(rf_model.estimators_)
    mrf = MinimalRF(n_estimators=n_trees, is_classification=is_classification)
    
    for estimator in rf_model.estimators_:
        tree = estimator.tree_
        mrf.left.append(tree.children_left)
        mrf.right.append(tree.children_right)
        mrf.feature.append(tree.feature)
        mrf.threshold.append(tree.threshold)
        
        if is_classification:
            # Extract probability of class 1 for binary classification
            val = tree.value[:, 0, 1] / tree.value[:, 0, :].sum(axis=1)
        else:
            # Standard extraction for regression
            val = tree.value[:, 0, 0]
            
        mrf.value.append(val)
        mrf.weights.append(1.0) 
        
    mrf.weights = np.array(mrf.weights)
    return mrf