import io
import sys
import time
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, r2_score
from model import SCATE, SCATE_gbm
from utils import *
from scipy.special import expit

# 1. SCATE for RF - eigendecomposition precomputed
def train_scate(width, depth, X_train, X_val, psi_M, lambda_M, psi_val, m, device, epochs=250):
    input_dim = X_train.shape[1]

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), 
                                            torch.tensor(psi_M)), batch_size=128, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), 
                                          torch.tensor(psi_val)), batch_size=128, shuffle=False)
    
    model = SCATE(input_dim, m, hidden_dim=width, num_layers=depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)

    lambda_vec = torch.tensor(lambda_M, dtype=torch.float32)
    lambda_vec = lambda_vec / lambda_vec[0] 
    
    model.run_training(train_loader, val_loader, optimizer, scheduler, epochs=epochs, 
                       lambda_vec=lambda_vec, ortho_weight=1e-3)

    return model

def training_loop(args, psi_train, lambdas, rf, A, X_test, y_train, y_test, metadata, device, decomp_time, regression=True, compute_frob=True):
    start_train = time.perf_counter()
    model = train_scate(*args)
    y_train_arr = y_train.values if hasattr(y_train, 'values') else y_train
    c = lambdas * (psi_train.T @ y_train_arr) 
    
    # Add external decomposition time to loop training time
    training_time = (time.perf_counter() - start_train) + decomp_time

    model.eval()
    X_test_t = torch.tensor(np.array(X_test), dtype=torch.float32).to(device)
    with torch.no_grad():
       model(X_test_t)                                  # warm-up
       times = []
       for _ in range(5):
           t0 = time.perf_counter()
           psi_test = model(X_test_t).cpu().numpy()    
           y_pred = psi_test @ c
           times.append(time.perf_counter() - t0)
    inference_time = float(np.median(times))
    
    if not regression:
        y_pred_binary = np.where(y_pred > 0.5, 1, 0)
        score = accuracy_score(y_test, y_pred_binary)
    else:
        score = r2_score(y_test, y_pred)

    if compute_frob and 'new_adjacency' in globals():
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


def train_scate_gbm(width, depth, X_train, X_val, U_M, Sigma_M, U_val, m, device, epochs=250):
    input_dim = X_train.shape[1]

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), 
                                            torch.tensor(U_M)), batch_size=128, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), 
                                          torch.tensor(U_val)), batch_size=128, shuffle=False)
    
    model = SCATE_gbm(input_dim, m, hidden_dim=width, num_layers=depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)

    sigma_vec = torch.tensor(Sigma_M, dtype=torch.float32)
    sigma_vec = sigma_vec / sigma_vec[0] 
    
    model.run_training(train_loader, val_loader, optimizer, scheduler, epochs=epochs, 
                       sigma_vec=sigma_vec, ortho_weight=1e-3)

    return model


def training_loop_gbm(args, U_M, Sigma_M, Vh_M, S_test_ground_truth, X_test, y_train, y_test, device, decomp_time, regression=True):
    start_train = time.perf_counter()
    model = train_scate_gbm(*args)
    y_train_arr = y_train.values if hasattr(y_train, 'values') else y_train
    c = Sigma_M * (Vh_M @ y_train_arr) 
    
    training_time = (time.perf_counter() - start_train) + decomp_time
    
    model.eval()
    X_test_t = torch.tensor(np.array(X_test), dtype=torch.float32).to(device)
    start_inf = time.perf_counter()
    with torch.no_grad():
        U_test_pred = model(X_test_t).cpu().numpy()
        
    y_pred = U_test_pred @ c
    inference_time = time.perf_counter() - start_inf
    with torch.no_grad():
       model(X_test_t)                                  # warm-up
       times = []
       for _ in range(5):
           t0 = time.perf_counter()
           U_test_pred = model(X_test_t).cpu().numpy()     
           y_pred = U_test_pred @ c
           times.append(time.perf_counter() - t0)
    inference_time = float(np.median(times))
    if not regression:
        y_pred_binary = np.where(y_pred > 0.5, 1, 0)
        score = accuracy_score(y_test, y_pred_binary)
    else:
        score = r2_score(y_test, y_pred)

    if S_test_ground_truth is not None:
        S_test_approx_eval = (U_test_pred * Sigma_M) @ Vh_M
        frob_score = np.linalg.norm(S_test_approx_eval - S_test_ground_truth, 'fro')
    else:
        frob_score = 0.0

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    extra_size = sys.getsizeof(c)
    model_size_mb = (buffer.tell() + extra_size) / (1024**2)
        
    return score, frob_score, training_time, inference_time, model_size_mb