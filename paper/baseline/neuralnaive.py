import os
import io
import time
import math
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from scipy.sparse import csr_array
from joblib import Parallel, delayed

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, r2_score

from model import *
from utils import *
from trainer import *
from minimal_tree import *

def get_device(use_cuda=True):
    return torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")

def normalize_kernel(K):
    row_min = np.min(K, axis=1, keepdims=True)
    K = K - row_min
    ranges = np.max(K, axis=1, keepdims=True)
    ranges[ranges == 0] = 1
    K = K / ranges
    row_sums = K.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return K / row_sums

def eval_downstream(K_test, y_train_np, y_test_np, regression):
    if regression:
        y_pred = K_test @ y_train_np
        return r2_score(y_test_np, y_pred)
    else:
        y_train_ohe = pd.get_dummies(y_train_np).values
        y_pred_probs = K_test @ y_train_ohe
        y_pred = np.argmax(y_pred_probs, axis=1)
        return accuracy_score(y_test_np, y_pred)

def oracle(rf, X_test_clean, y_test_np, regression=True):
    start_time = time.perf_counter()
    preds = rf.predict(X_test_clean)
    bench_inf_time = time.perf_counter() - start_time
    score = r2_score(y_test_np, preds) if regression else accuracy_score(y_test_np, preds)
    return score, None, bench_inf_time


# NeuralEF
class ParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, num_copies):
        super(ParallelLinear, self).__init__()
        self.register_parameter('weight', nn.Parameter(torch.randn(num_copies, out_features, in_features)))
        self.register_parameter('bias', nn.Parameter(torch.zeros(num_copies, out_features, 1)))
        for i in range(num_copies):
            nn.init.normal_(self.weight[i], 0, math.sqrt(2./in_features))
        nn.init.zeros_(self.bias)

    def forward(self, x):
        if x.dim() == 2:
            return torch.tensordot(self.weight, x, [[2], [1]]) + self.bias
        else:
            return self.weight @ x + self.bias

class SinAndCos(torch.nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return torch.cat([torch.sin(x1), torch.cos(x2)], 1)

class ParallelMLP(nn.Module):
    def __init__(self, in_features, out_features, num_copies, num_layers, hidden_size=64):
        super(ParallelMLP, self).__init__()
        if num_layers == 1:
            self.fn = nn.Sequential(ParallelLinear(in_features, out_features, num_copies))
        else:
            layers = [ParallelLinear(in_features, hidden_size, num_copies), SinAndCos(),
                      ParallelLinear(hidden_size, out_features, num_copies)]
            for _ in range(num_layers - 2):
                layers.insert(2, SinAndCos())
                layers.insert(2, ParallelLinear(hidden_size, hidden_size, num_copies))
            self.fn = nn.Sequential(*layers)

    def forward(self, x):
        return self.fn(x).permute(2, 1, 0)

class NeuralEigenFunctions(nn.Module):
    def __init__(self, k, input_size=1, hidden_size=32, num_layers=3, momentum=0.9):
        super(NeuralEigenFunctions, self).__init__()
        self.momentum = momentum
        self.fn = ParallelMLP(input_size, 1, k, num_layers, hidden_size)
        self.register_buffer('eigennorm', torch.zeros(k))
        self.register_buffer('num_calls', torch.Tensor([0]))

    def forward(self, x):
        ret_raw = self.fn(x).squeeze()
        if self.training:
            norm_ = ret_raw.norm(dim=0) / math.sqrt(ret_raw.shape[0])
            with torch.no_grad():
                if self.num_calls == 0:
                    self.eigennorm.copy_(norm_.data)
                else:
                    self.eigennorm.mul_(self.momentum).add_(norm_.data, alpha=1-self.momentum)
                self.num_calls += 1
        return ret_raw / self.eigennorm

def train_nef(X, K, m, width, depth, epochs=100, lr=1e-3, B=256, device=None):
    N = X.shape[0]
    B = min(B, N)
    start_time = time.perf_counter()
    nef = NeuralEigenFunctions(m, input_size=X.shape[1], hidden_size=width, num_layers=depth).to(device)
    optimizer = torch.optim.Adam(nef.parameters(), lr=lr)
    
    nef.train()
    eigenvalues = None
    for _ in range(epochs):
        idx = np.random.choice(N, B, replace=False)
        X_batch = X[idx]
        psis_X = nef(X_batch)
        with torch.no_grad():
            K_psis = K[idx][:, idx] @ psis_X
            psis_K_psis = psis_X.T @ K_psis
            mask = torch.eye(m, device=device) - (psis_K_psis / psis_K_psis.diag()).tril(diagonal=-1).T
            grad = K_psis @ mask
            if eigenvalues is None:
                eigenvalues = psis_K_psis.diag() / (B * B)
            else:
                eigenvalues.mul_(0.9).add_(psis_K_psis.diag() / (B * B), alpha=0.1)

        optimizer.zero_grad()
        psis_X.backward(-grad)
        optimizer.step()
        
    return nef, eigenvalues.data.cpu().numpy(), time.perf_counter() - start_time


# NeuralSVD
class NeuralSVDNetwork(nn.Module):
    def __init__(self, input_dim, d, hidden_dim=64, depth=2):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, d))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)

def get_joint_nesting_masks(d, device):
    weights = np.ones(d) / d
    vector_mask = np.cumsum(weights[::-1])[::-1].copy()
    vector_mask = torch.tensor(vector_mask, dtype=torch.float32, device=device)
    matrix_mask = torch.minimum(vector_mask.unsqueeze(1), vector_mask.unsqueeze(0))
    return vector_mask, matrix_mask

def train_neuralsvd(X, K, m, width, depth, epochs=100, lr=1e-3, B=256, device=None):
    N = X.shape[0]
    B = min(B, N)
    vector_mask, matrix_mask = get_joint_nesting_masks(m, device)
    
    start_time = time.perf_counter()
    model = NeuralSVDNetwork(input_dim=X.shape[1], d=m, hidden_dim=width, depth=depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    model.train()
    for _ in range(epochs):
        idx = np.random.choice(N, B, replace=False)
        X_batch = X[idx]
        K_batch = K[idx][:, idx]
        f = model(X_batch)
        Kf = (K_batch @ f) / B
        
        loss_operator = -2 * torch.einsum('l,bl,bl->b', vector_mask, f, Kf).mean()
        lam_f = (f.T @ f) / B 
        loss_metric = (matrix_mask * lam_f * lam_f).sum()
        loss = loss_operator + loss_metric
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    model.eval()
    with torch.no_grad():
        f_all = model(X)
        est_op_eigenvalues = (f_all ** 2).mean(dim=0).cpu().numpy()
        
    return model, est_op_eigenvalues, time.perf_counter() - start_time


# loop
def process_naive_seed(run, seed, filepath, dataset_name, widths, depths, n_trees_list, max_depth_list, m, epochs, regression):
    device = get_device()
    local_results = []
    
    dataset = pd.read_csv(f'{filepath}/{dataset_name}.csv')
    X_train, X_test, y_train, y_test = train_test_split(dataset.iloc[:, :-1], dataset.iloc[:, -1], test_size=0.25, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=seed * 10)

    # Preprocessing
    discrete_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    continuous_cols = X_train.select_dtypes(exclude=['object', 'category']).columns.tolist()
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), continuous_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), discrete_cols)
        ], remainder='passthrough')

    X_train_clean = preprocessor.fit_transform(X_train).astype(np.float32)
    X_val_clean = preprocessor.transform(X_val).astype(np.float32)
    X_test_clean = preprocessor.transform(X_test).astype(np.float32)
    
    # Train Base Random Forest
    if regression:
        y_train_np = y_train.to_numpy(dtype=np.float32)
        y_test_np = y_test.to_numpy(dtype=np.float32)
        rf = RandomForestRegressor(n_estimators=250, max_depth=15, random_state=seed*2, n_jobs=1)
    else:
        label_enc = LabelEncoder()
        y_train_np = label_enc.fit_transform(y_train)
        y_test_np = label_enc.transform(y_test)
        rf = RandomForestClassifier(n_estimators=250, max_depth=15, random_state=seed*2, n_jobs=1)
        
    rf.fit(X_train_clean, y_train_np)
    rf_size = len(pickle.dumps(rf))/(1024**2)

    # Subsample for Adjacency processing to manage RAM (Matches SCATE logic)
    num_train_samples = X_train_clean.shape[0]
    if num_train_samples > 10000:
        rng = np.random.RandomState(seed)
        subsample_idx = rng.choice(num_train_samples, size=10000, replace=False)
        X_train_for_A = X_train_clean[subsample_idx]
        y_train_for_A = y_train_np[subsample_idx]
    else:
        X_train_for_A = X_train_clean
        y_train_for_A = y_train_np

    # Generate exact kernels
    A, metadata = make_adjacency(rf, X_train_for_A)
    A_csr = csr_array(A)
    A_val_exact = new_adjacency(rf, X_val_clean, metadata)

    # Tensors for neural evaluation
    X_train_tensor = torch.tensor(X_train_for_A, dtype=torch.float32).to(device)
    X_val_tensor = torch.tensor(X_val_clean, dtype=torch.float32).to(device)
    X_test_tensor = torch.tensor(X_test_clean, dtype=torch.float32).to(device)
    A_tensor = torch.tensor(A, dtype=torch.float32).to(device)

    # 1. Base RF Oracle
    score, frob, bench_inf_time = oracle(rf, X_test_clean, y_test_np, regression=regression)
    local_results.append({
        'run': run, 'seed': seed, 'dataset': dataset_name, 'width': None, 'depth': None, 'm': m, 
        'method': 'Base RF', 'score': score, 'frob': frob,
        'training_time': None, 'inference_time': bench_inf_time, 'model_size': rf_size
    })

    # 2. Neural Networks Sweep
    for width in widths:
        for depth in depths:
            
            # SCATE
            scate_args = [width, depth, X_train_clean, X_val_clean, A_csr, metadata, rf, m, device, epochs]
            score_scate, frob_scate, t_train_scate, t_inf_scate, mod_size_scate = training_loop(
                scate_args, rf, A, X_test_clean, y_train_np, y_test_np, metadata, device, regression=regression
            )
            local_results.append({'run': run, 'seed': seed, 'dataset': dataset_name, 'width': width, 'depth': depth, 'm': m, 
                                  'method': 'SCATE', 'score': score_scate, 'frob': frob_scate, 
                                  'training_time': t_train_scate, 'inference_time': t_inf_scate, 'model_size': mod_size_scate})

            # NeuralEF
            nef, est_eig_nef, t_train_nef = train_nef(X_train_tensor, A_tensor, m, width, depth, epochs=epochs, device=device)
            nef.eval()
            
            start_inf = time.perf_counter()
            with torch.no_grad():
                f_train_nef = nef(X_train_tensor).cpu().numpy()
                f_val_nef = nef(X_val_tensor).cpu().numpy()
                f_test_nef = nef(X_test_tensor).cpu().numpy()
            t_inf_nef = time.perf_counter() - start_inf
            
            A_val_approx_nef = f_val_nef @ np.diag(est_eig_nef) @ f_train_nef.T
            frob_nef = np.linalg.norm(A_val_exact - A_val_approx_nef, 'fro')
            
            K_test_nef = normalize_kernel(f_test_nef @ np.diag(est_eig_nef) @ f_train_nef.T)
            score_nef = eval_downstream(K_test_nef, y_train_for_A, y_test_np, regression)
            
            buffer = io.BytesIO()
            torch.save(nef.state_dict(), buffer)
            mod_size_nef = len(buffer.getvalue()) / (1024**2)
            
            local_results.append({'run': run, 'seed': seed, 'dataset': dataset_name, 'width': width, 'depth': depth, 'm': m, 
                                  'method': 'NeuralEF', 'score': score_nef, 'frob': frob_nef, 
                                  'training_time': t_train_nef, 'inference_time': t_inf_nef, 'model_size': mod_size_nef})

            # NeuralSVD
            nsvd, est_eig_nsvd, t_train_nsvd = train_neuralsvd(X_train_tensor, A_tensor, m, width, depth, epochs=epochs, device=device)
            nsvd.eval()
            
            start_inf = time.perf_counter()
            with torch.no_grad():
                f_train_nsvd = nsvd(X_train_tensor).cpu().numpy()
                f_val_nsvd = nsvd(X_val_tensor).cpu().numpy()
                f_test_nsvd = nsvd(X_test_tensor).cpu().numpy()
            t_inf_nsvd = time.perf_counter() - start_inf
            
            A_val_approx_nsvd = f_val_nsvd @ f_train_nsvd.T
            frob_nsvd = np.linalg.norm(A_val_exact - A_val_approx_nsvd, 'fro')
            
            K_test_nsvd = normalize_kernel(f_test_nsvd @ f_train_nsvd.T)
            score_nsvd = eval_downstream(K_test_nsvd, y_train_for_A, y_test_np, regression)
            
            buffer = io.BytesIO()
            torch.save(nsvd.state_dict(), buffer)
            mod_size_nsvd = len(buffer.getvalue()) / (1024**2)
            
            local_results.append({'run': run, 'seed': seed, 'dataset': dataset_name, 'width': width, 'depth': depth, 'm': m, 
                                  'method': 'NeuralSVD', 'score': score_nsvd, 'frob': frob_nsvd, 
                                  'training_time': t_train_nsvd, 'inference_time': t_inf_nsvd, 'model_size': mod_size_nsvd})

    return local_results


def main():
    filepath = '../../data'
    regression_datasets = ['auto_mpg', 'student', 'boston']
    classification_datasets = ['bc', 'diabetes']
    seeds = [7, 54, 1001, 9999, 8688, 210, 1080, 30025, 23, 45]
    m = 50
    epochs = 100
    widths = [4, 8, 16, 32, 64, 128, 256]
    depths = [1, 2, 3, 4, 5, 6]
    n_trees_list = [10, 50, 100, 200, 500]
    max_depth_list = [3, 4, 5, 6, 7, 8, 9, 10, None]
    
    num_jobs = 1 if torch.cuda.is_available() else 2
    all_results = []
    
    for dataset_name in regression_datasets:
        res = Parallel(n_jobs=num_jobs, verbose=10)(delayed(process_naive_seed)(
            run, seed, f'{filepath}/regression', dataset_name, widths, depths, n_trees_list, max_depth_list, m, epochs, True
        ) for run, seed in enumerate(seeds))
        all_results.extend([item for sublist in res for item in sublist])
        
    for dataset_name in classification_datasets:
        res = Parallel(n_jobs=num_jobs, verbose=10)(delayed(process_naive_seed)(
            run, seed, f'{filepath}/classification', dataset_name, widths, depths, n_trees_list, max_depth_list, m, epochs, False
        ) for run, seed in enumerate(seeds))
        all_results.extend([item for sublist in res for item in sublist])

    df = pd.DataFrame(all_results)
    df.to_csv('naive_neural_results.csv', index=False)

if __name__ == "__main__":
    main()