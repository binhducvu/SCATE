import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import time
import pickle
from sklearn.metrics import r2_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.sparse import csr_array
import torch
import torch.nn as nn
from utils import *
from scipy.sparse.linalg import eigsh
from torch.utils.data import Dataset, DataLoader
import sys
from tqdm import tqdm
from models import *
from sklearn.linear_model import LinearRegression

filepath = '../../data/regression'
friedman_1 = pd.read_csv(f'{filepath}/friedman_1.csv')
friedman_2 = pd.read_csv(f'{filepath}/friedman_2.csv')
friedman_3 = pd.read_csv(f'{filepath}/friedman_3.csv')
auto_mpg = pd.read_csv(f'{filepath}/auto_mpg.csv')
boston = pd.read_csv(f'{filepath}/boston.csv')
california = pd.read_csv(f'{filepath}/california.csv')
concrete = pd.read_csv(f'{filepath}/concrete.csv')
real_estate = pd.read_csv(f'{filepath}/real_estate.csv')
regress = pd.read_csv(f'{filepath}/regress.csv')
wq = pd.read_csv(f'{filepath}/wq.csv')
datasets = [friedman_1, friedman_2, friedman_3, auto_mpg, boston, california, concrete, real_estate, regress, wq]
datasets_names = ['friedman_1', 'friedman_2', 'friedman_3', 'auto_mpg', 'boston', 'california', 'concrete', 'real_estate', 'regress', 'wq']

use_cuda = True
regression = True
results = []
M = [2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200]
seeds = [7, 54, 1001, 9999, 6868]
for index, dataset in enumerate(datasets):
    for run, seed in enumerate(seeds):
        device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')
        X_train, X_test, y_train, y_test = train_test_split(
            dataset.iloc[:, :-1], dataset.iloc[:, -1], test_size=0.25, random_state=seed
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.1, random_state=seed * 10
        )
        scaler = StandardScaler()
        scaler.set_output(transform='pandas')
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
        if regression:
            rf = RandomForestRegressor(n_estimators=500, random_state=seed * 2)
        else:
            rf = RandomForestClassifier(n_estimators=500, random_state=seed * 2)
        rf.fit(X_train, y_train)
        rf_size = len(pickle.dumps(rf))/(1024**2)

        A, metadata = make_adjacency(rf, X_train)
        A_csr = csr_array(A)
        rf_scores, benchmark_frobs, inf_time = benchmark(rf, A, metadata, X_test, y_train, y_test, regression=True, M=M, seed=seed)
        for i, m in enumerate(M):
            results.append({
                'run': run, 'dataset': datasets_names[index],
                'm': m, 'method': 'benchmark', 'score': rf_scores[i], 'frob': benchmark_frobs[i],
                'training_time': None,
                'inference_time': inf_time, 'model_size': rf_size
            })   
        for m in tqdm(M, desc=f"{datasets_names[index]} at seed {seed}"):
            # first arg = width, second arg = depth
            args = [128, 4, X_train, X_val, A_csr, metadata, rf, m, device]
            score, frob, training_time, inf_time, mod_size = training_loop('eigennn', args, rf, A, X_test, y_train, y_test, metadata, device, regression)
            results.append({
                'run': run, 'dataset': datasets_names[index],
                'm': m, 'method': 'eigennn', 'score': score, 'frob': frob,
                'training_time': training_time, 'inference_time': inf_time, 
                'model_size': mod_size
            })

results = pd.DataFrame(results)
results.to_csv('r2_k.csv')
