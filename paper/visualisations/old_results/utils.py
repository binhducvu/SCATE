#utils
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, diags
import torch
import torch.nn as nn
import math
from functools import partial
from torch.utils.data import DataLoader, Dataset
from typing import Tuple

def make_adjacency(rf, X):
    leafIDs = rf.apply(X)
    n_samples, n_trees = leafIDs.shape
    max_leaf = leafIDs.max()
    # give each (tree, leaf) a unique global ID
    leafIDs_global = (leafIDs + np.arange(n_trees) * max_leaf).astype(int)

    # Build sparse membership matrix M
    row_ind = np.repeat(np.arange(n_samples), n_trees)
    col_ind = leafIDs_global.ravel()
    data = np.ones_like(row_ind, dtype=np.float32)

    M = csr_matrix((data, (row_ind, col_ind)), shape=(n_samples, col_ind.max() + 1))

    # leaf sizes and weights
    leaf_sizes = np.array(M.sum(axis=0)).ravel()
    leaf_weights = 1.0 / np.maximum(leaf_sizes, 1)  # avoid div by zero

    M_norm = M @ diags(leaf_weights)
    A = (M_norm @ M.T) / n_trees
    
    metadata = {
        "leaf_weights": leaf_weights,
        "leafIDs": leafIDs,
        'n_trees': n_trees,
        'max_leaf': max_leaf,
        'M_train': M
    }
    return A.toarray(), metadata

def new_adjacency(rf, X_new, metadata):
    M_train = metadata["M_train"]
    leaf_weights = metadata["leaf_weights"]
    n_trees = metadata["n_trees"]
    max_leaf = metadata["max_leaf"]
    
    n_new = X_new.shape[0]
    
    # Get terminal nodes for new data
    leafIDs_new = rf.apply(X_new)
    leafIDs_global_new = (leafIDs_new + np.arange(n_trees) * max_leaf).astype(int)
    
    # Merge train and new leaves
    leafIDs_global_train = M_train.indices
    leafIDs_union = np.union1d(leafIDs_global_train, leafIDs_global_new.ravel())
    
    # Map global IDs to columns
    id_map_train = {lid: i for i, lid in enumerate(leafIDs_union)}
    id_map_new = {lid: i for i, lid in enumerate(leafIDs_union)}
    
    # Sparse matrices
    row_ind_train = np.repeat(np.arange(M_train.shape[0]), n_trees)
    col_ind_train = np.array([id_map_train[lid] for lid in M_train.indices])
    M_train_sparse = csr_matrix((np.ones_like(row_ind_train), 
                                 (row_ind_train, col_ind_train)),
                                shape=(M_train.shape[0], len(leafIDs_union)))
    
    row_ind_new = np.repeat(np.arange(n_new), n_trees)
    col_ind_new = np.array([id_map_new[lid] for lid in leafIDs_global_new.ravel()])
    M_new_sparse = csr_matrix((np.ones_like(row_ind_new), 
                               (row_ind_new, col_ind_new)),
                              shape=(n_new, len(leafIDs_union)))
    
    # Normalize new matrix
    leaf_sizes = np.array(M_train_sparse.sum(axis=0)).ravel()
    leaf_weights = 1.0 / leaf_sizes
    leaf_weights[~np.isfinite(leaf_weights)] = 0
    M_new_norm = M_new_sparse @ diags(leaf_weights)
    
    # Weighted adjacency for new data vs training
    A_new = (M_train_sparse @ M_new_norm.T).T / n_trees
    return A_new.toarray()

def toeplitz(d, rho):
    idx = np.arange(d)
    return rho ** np.abs(idx[:, None] - idx[None, :])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def simulate_data(n=1000, d=10, rho=0.9, beta=None, seed=0):
    """
    Simulate data:
      X ~ N(0, Σ),  Σ_ij = rho^{|i-j|},
      Y ~ Bernoulli( sigmoid(X @ beta) ).
    """
    rng = np.random.default_rng(seed)
    sigma = toeplitz(d, rho)

    # if you give no beta, then beta is random. This can be important, as beta represents the contribution of
    # X signals towards y
    if beta is None:
        beta = rng.uniform(-1, 1, size=d)
    beta = np.asarray(beta)

    # sample X
    L = np.linalg.cholesky(sigma)
    Z = rng.standard_normal((n, d))
    X = Z @ L.T

    # sample Y
    logits = X @ beta
    p = sigmoid(logits)
    y = rng.binomial(1, p)

    return X, y, beta, sigma

class TabularDataset:
    def __init__(self, X, y):
        """
        X: DataFrame (features)
        y: numpy array (labels)
        """
        self.X = torch.tensor(np.array(X), dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class SinAndCos(torch.nn.Module):
	def __init__(self):
		super(SinAndCos, self).__init__()

	def forward(self, x):
		assert x.shape[1] % 2 == 0
		x1, x2 = x.chunk(2, dim=1)
		return torch.cat([torch.sin(x1), torch.cos(x2)], 1)
	
class Erf(torch.nn.Module):
	def __init__(self):
		super(Erf, self).__init__()

	def forward(self, x):
		return x.erf()
	

def get_device(use_cuda):
    if use_cuda and torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')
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
class ParallelMLP(nn.Module):
	def __init__(self, in_features, out_features, num_copies, num_layers, hidden_size=64, nonlinearity='relu'):
		super(ParallelMLP, self).__init__()
		# only sincos
		if nonlinearity == 'relu':
			nonlinearity=nn.ReLU
		elif 'lrelu' in nonlinearity:
			nonlinearity=partial(nn.LeakyReLU, float(nonlinearity.replace("lrelu", "")))
		elif nonlinearity == 'erf':
			nonlinearity=Erf
		elif nonlinearity == 'sin_and_cos':
			nonlinearity=SinAndCos
		else:
			raise NotImplementedError

		if num_layers == 1:
			self.fn = nn.Sequential(
				ParallelLinear(in_features, out_features, num_copies))
		else:
			layers = [ParallelLinear(in_features, hidden_size, num_copies),
					  nonlinearity(),
					  ParallelLinear(hidden_size, out_features, num_copies)]
			for _ in range(num_layers - 2):
				layers.insert(2, nonlinearity())
				layers.insert(2, ParallelLinear(hidden_size, hidden_size, num_copies))
			self.fn = nn.Sequential(*layers)
	def forward(self, x):
		return self.fn(x).permute(2, 1, 0)
def rbf_kernel(output_scale, length_scale, x1, x2=None):
	if x2 is None:
		x2 = x1

	if x1.dim() == 1:
		x1 = x1.unsqueeze(-1)
	if x2.dim() == 1:
		x2 = x2.unsqueeze(-1)

	x1 = x1.flatten(1)
	x2 = x2.flatten(1)

	#
	# (x1 ** 2).sum(-1).view(-1, 1) + (x2 ** 2).sum(-1).view(1, -1) - 2 * x1 @ x2.T
	return (- ((x1 ** 2).sum(-1).view(-1, 1) + (x2 ** 2).sum(-1).view(1, -1) - 2 * x1 @ x2.T) / 2. / length_scale).exp() * output_scale


def polynomial_kernel(degree, eta, nu, x1, x2=None):
	if x2 is None:
		x2 = x1
	if x1.dim() == 1:
		x1 = x1.unsqueeze(-1)
	if x2.dim() == 1:
		x2 = x2.unsqueeze(-1)
	x1 = x1.flatten(1)
	x2 = x2.flatten(1)
	return (x1 @ x2.T * eta + nu) ** degree

def sigmoid_kernel(eta, nu, x1, x2=None):
	if x2 is None:
		x2 = x1
	if x1.dim() == 1:
		x1 = x1.unsqueeze(-1)
	if x2.dim() == 1:
		x2 = x2.unsqueeze(-1)
	x1 = x1.flatten(1)
	x2 = x2.flatten(1)
	return ((x1.unsqueeze(1) * x2.unsqueeze(0)).sum(-1) * eta + nu).tanh()

def compute_lambda(f):
    return torch.einsum('bl...,bm...->lm', f, f) / f.shape[0]  # (L, L)
def compute_loss_metric(f, g, matrix_mask):
    lam_f = compute_lambda(f)
    lam_g = compute_lambda(g)
    # compute loss_metric = E_{p(x)p(y)}[(f^T(x) g(y))^2]
    # f: (B1, L)
    # g: (B2, L)
    # lam_f, lam_g: (L, L)
    return (matrix_mask * lam_f * lam_g).sum(), lam_f, lam_g  # O(L ** 2)
def get_joint_nesting_masks(weights: np.ndarray, set_first_mode_const: bool = False):
    vector_mask = list(np.cumsum(list(weights)[::-1])[::-1])
    if set_first_mode_const:
        vector_mask = [vector_mask[0]] + vector_mask
    vector_mask = torch.tensor(np.array(vector_mask)).float()
    matrix_mask = torch.minimum(vector_mask.unsqueeze(1), vector_mask.unsqueeze(1).T).float()
    return vector_mask, matrix_mask


def get_sequential_nesting_masks(L, set_first_mode_const: bool = False):
    if set_first_mode_const:
        L += 1
    vector_mask = torch.ones(L)
    matrix_mask = torch.triu(torch.ones(L, L))
    return vector_mask, matrix_mask

class NestedLoRALossFunctionEVD(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(
            ctx: torch.autograd.function.FunctionCtx,
            f,
            Tf,
            f1,
            f2,
            vector_mask,
            matrix_mask,
    ):
        """
        the reduction assumed here is `mean` (i.e., we take average over batch)
            f: (B, L) or (B, L, O)
            Tf: (B, L) or (B, L, O)
            f1: (B1, L) or (B1, L, O)
            f2: (B2, L) or (B2, L, O)
        warning: f1 and f2 must be independent
        """
        ctx.vector_mask = vector_mask = vector_mask.to(f.device)
        ctx.matrix_mask = matrix_mask = matrix_mask.to(f.device)
        loss_metric, lam_f1, lam_f2 = compute_loss_metric(f1, f2, matrix_mask)
        ctx.save_for_backward(f, Tf, f1, f2, lam_f1, lam_f2)
        # compute loss_operator = -2 * E_{p(x)}[\sum_{l=1}^L f_l^T(x) (Tf_l)(x)]
        loss_operator = - 2 * torch.einsum('l,bl...,bl...->b', vector_mask, f, Tf).mean()  # O(B1 * L * O)
        loss = loss_operator + loss_metric
        return loss

    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def backward(
            ctx: torch.autograd.function.FunctionCtx,
            grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        """
        Args:
            ctx: The context object to retrieve saved tensors
            grad_output: The gradient of the loss with respect to the output
        """
        f, Tf, f1, f2, lam_f1, lam_f2 = ctx.saved_tensors
        operator_f = - (4 / f.shape[0]) * torch.einsum('l,bl...->bl...', ctx.vector_mask, Tf)
        metric_f1 = (2 / f1.shape[0]) * torch.einsum('lm,lm,bl...->bm...', ctx.matrix_mask, lam_f2, f1)
        metric_f2 = (2 / f2.shape[0]) * torch.einsum('lm,lm,bl...->bm...', ctx.matrix_mask, lam_f1, f2)
        return grad_output * operator_f, None, grad_output * metric_f1, grad_output * metric_f2, None, None, None

class NestedLoRA(nn.Module):
    def __init__(
            self,
            model,
            neigs,
            step=1,
            sort=False,
            sequential=False,
    ):
        self.name = 'nestedlora'
        super().__init__()
        self.neigs = neigs
        self.sort = sort
        self.eigvals = None
        self.sort_indices = None
        self.sequential = sequential
        if sequential:
            self.vector_mask, self.matrix_mask = get_sequential_nesting_masks(self.neigs)
        else:
            end_indices = list(range(step, neigs + 1, step))
            if neigs not in end_indices:
                end_indices.append(neigs)
            step_weights = np.zeros(neigs)
            step_weights[np.array(end_indices) - 1] = 1.
            step_weights = torch.tensor(step_weights / sum(step_weights))
            self.vector_mask, self.matrix_mask = get_joint_nesting_masks(step_weights)
        self.model = model

    def forward(self, *args):
        output = self.model(*args)
        if self.sort_indices is not None and self.training:
            return output[:, self.sort_indices, ...]
        else:
            return output

    def register_eigvals(self, eigvals):
        print("NOTE: eigenvalues have been registered!")
        self.eigvals = torch.Tensor(eigvals)  # (L, )
        self.sort_indices = torch.sort(self.eigvals)[1].flip(0)

    def reset_eigvals(self):
        print("NOTE: eigenvalues have been reset!")
        self.eigvals = None
        self.sort_indices = None

    def _compute_loss(
            self,
            *args,
            evd=True,
    ) -> torch.Tensor:
        if evd:
            return NestedLoRALossFunctionEVD.apply(
                *args,
                self.vector_mask,
                self.matrix_mask,
            )

    def compute_loss_kernel(
            self,
            get_approx_kernel_op,
            x,
            importance,
            split_batch: bool,
            evd: bool = True,
    ):
        if evd:
            if split_batch:
                x1, x2 = torch.chunk(x, 2)
                Kf1, f1 = get_approx_kernel_op(x2)(self, x1, importance=importance)
                f2 = self.model(x2)
                loss = self._compute_loss(f1, Kf1, f1, f2, evd=True)
                f = f1
                Kf = Kf1
            else:
                Kf, f = get_approx_kernel_op(x)(self, x, importance=importance)
                f1, f2 = torch.chunk(f, 2)
                loss = self._compute_loss(f, Kf, f1, f2, evd=True)
            return loss, dict(f=f, Tf=Kf, eigvals=None)
        else:
            raise NotImplementedError

    def compute_loss_operator(
            self,
            operator,
            x,
            importance=None,
            evd: bool = True,
    ):
        if evd:
            Tf, f = operator(self, x, importance=importance)
            f1, f2 = torch.chunk(f, 2)
            loss = self._compute_loss(f, Tf, f1, f2, evd=True)
            return loss, dict(f=f, Tf=Tf, eigvals=None)
        else:
            raise NotImplementedError
class NeuralSVD(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Softplus(),
            nn.Linear(128, 128),
            nn.Softplus(),
            nn.Linear(128, 128),
            nn.Softplus(),
            nn.Linear(128, output_dim)
        )
    def forward(self, x):
        return self.net(x)
class MatrixOperator:
    """Wraps the Adjacency Matrix A to behave like a Kernel Operator"""
    def __init__(self, K_matrix, batch_indices):
        self.K_sub = K_matrix[batch_indices][:, batch_indices]
    
    def __call__(self, model_wrapper, x, importance=None):
        f = model_wrapper.model(x)
        # Apply Kernel: Tf = K * f / BatchSize
        Tf = torch.matmul(self.K_sub, f) / x.shape[0]
        return Tf, f

class KernelDataset(Dataset):
    """Returns data AND indices so we can slice the Kernel matrix"""
    def __init__(self, X):
        self.X = torch.tensor(X.values, dtype=torch.float32)
    def __len__(self): 
        return len(self.X)
    def __getitem__(self, idx): 
        return self.X[idx], idx

def adaptive_sparsity(A, K_estimate):
    sparsity = np.count_nonzero(A)
    k = int(sparsity/ np.size(A) * K_estimate.shape[1])
    sorted_indices = np.argsort(K_estimate, axis=1)
    top_k_indices = sorted_indices[:, -k:]

    row_indices = np.arange(K_estimate.shape[0])[:, np.newaxis]
    K_sparse = np.zeros_like(K_estimate)

    K_sparse[row_indices, top_k_indices] = K_estimate[row_indices, top_k_indices]
    # softmax sucks, go back into norm
    row_sums = K_sparse.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    K_sparse = K_sparse / row_sums
    
    return K_sparse