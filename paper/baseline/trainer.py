import io
import sys
import time
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from scipy.sparse.linalg import eigsh, svds
from sklearn.metrics import accuracy_score, r2_score
from model import SCATE
from utils import *
from scipy.special import expit

# 1. SCATE for RF - eigendecomposition
def train_scate(width, depth, X_train, X_val, A_csr, metadata, rf, m, device, epochs=250):
    input_dim = X_train.shape[1]

    val, vec = eigsh(A_csr, k=m, which='LM')
    psi_M = vec[:, ::-1].copy().astype(np.float32)
    lambda_M = val[::-1].copy().astype(np.float32)

    A_val = new_adjacency(rf, X_val, metadata)
    lambda_inv = np.diag(1.0 / np.sqrt(np.abs(lambda_M) + 1e-8))
    psi_val = (lambda_inv @ psi_M.T @ A_val.T).T.astype(np.float32)

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), 
                                            torch.tensor(psi_M)), batch_size=128, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), 
                                          torch.tensor(psi_val)), batch_size=128, shuffle=False)
    
    model = SCATE(input_dim, m, hidden_dim=width, num_layers=depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)

    lambda_vec = torch.tensor(lambda_M, dtype=torch.float32)
    lambda_vec = lambda_vec / lambda_vec[0] 
    lambda_vec = torch.exp(-0.1 * torch.arange(m, dtype = torch.float32)).to(device)
    
    model.run_training(train_loader, val_loader, optimizer, scheduler, epochs=epochs, 
                       lambda_vec=lambda_vec, ortho_weight=1e-3)

    return model, lambda_M, psi_M

def training_loop(args, rf, A, X_test, y_train, y_test, metadata, device, regression=True):
    start_train = time.perf_counter()
    model, lambdas, psi_train = train_scate(*args)
    y_train_arr = y_train.values if hasattr(y_train, 'values') else y_train
    c = lambdas * (psi_train.T @ y_train_arr) 
    training_time = time.perf_counter() - start_train

    model.eval()
    X_test_t = torch.tensor(np.array(X_test), dtype=torch.float32).to(device)
    start_inf = time.perf_counter()
    with torch.no_grad():
        psi_test = model(X_test_t).cpu().numpy()
        
    y_pred = psi_test @ c
    inference_time = time.perf_counter() - start_inf
    
    if not regression:
        y_pred_binary = np.where(y_pred > 0.5, 1, 0)
        score = accuracy_score(y_test, y_pred_binary)
    else:
        score = r2_score(y_test, y_pred)

    if 'new_adjacency' in globals():
        A_test = new_adjacency(rf, X_test, metadata)
        K_estimate_eval = (psi_test * lambdas) @ psi_train.T
        frob_score = np.linalg.norm(K_estimate_eval - A_test, 'fro')
    else:
        frob_score = 0.0

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    extra_size = sys.getsizeof(c)
    model_size_mb = (buffer.tell() + extra_size) / (1024**2)
    
    return score, frob_score, training_time, inference_time, model_size_mb

