import torch
import torch.nn as nn
from utils import *

class SCATE(nn.Module):
    """Standard MLP for SCATE"""
    def __init__(self, input_dim, output_dim, hidden_dim=32, num_layers=3, use_cuda=True):
        super(SCATE, self).__init__()
        self.output_dim = output_dim
        
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.SiLU())
        
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.SiLU())
            
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
        # init final layer for stability
        with torch.no_grad():
            self.network[-1].weight.data.normal_(0, 1e-4)
            if self.network[-1].bias is not None:
                self.network[-1].bias.data.zero_()

        self.device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, x):
        return self.network(x)

    def train_epoch(self, train_loader, optimizer, lambda_vec, ortho_weight, log_interval):
        self.train()
        eye = torch.eye(self.output_dim, device=self.device)
        m = self.output_dim
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            output = self.forward(data)
            
            # 1. Weighted MSE 
            mse_loss = torch.mean(torch.sum(lambda_vec * (output - target)**2, dim=1))
            
            
            batch_size = output.size(0)
            inner_products = torch.matmul(output.T, output) / batch_size 
            off_diagonals = inner_products * (1 - eye)
            ortho_loss = torch.sum(off_diagonals ** 2) / (m**2)
            
            loss = mse_loss + (ortho_weight * ortho_loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def validate(self, val_loader, lambda_vec):
        self.eval()
        total_loss = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.forward(data)
                loss = torch.mean(torch.sum(lambda_vec * (output - target)**2, dim=1))
                total_loss += loss.item() * data.size(0)
        return total_loss / len(val_loader.dataset)

    def run_training(self, train_loader, val_loader, optimizer, scheduler, epochs, lambda_vec, ortho_weight=1e-3):
        lambda_vec = lambda_vec.to(self.device)
        for epoch in range(epochs):
            self.train_epoch(train_loader, optimizer, lambda_vec, ortho_weight, log_interval=20)
            val_loss = self.validate(val_loader, lambda_vec)            
            scheduler.step(val_loss)

class SCATE_gbm(nn.Module):
    """Standard MLP for SCATE-GBM approximating the left singular vectors U."""
    def __init__(self, input_dim, output_dim, hidden_dim=32, num_layers=3, use_cuda=True):
        super(SCATE_gbm, self).__init__()
        self.output_dim = output_dim
        
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.SiLU())
        
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.SiLU())
            
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize final layer for stability
        with torch.no_grad():
            self.network[-1].weight.data.normal_(0, 1e-4)
            if self.network[-1].bias is not None:
                self.network[-1].bias.data.zero_()

        self.device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, x):
        return self.network(x)

    def train_epoch(self, train_loader, optimizer, sigma_vec, ortho_weight, log_interval):
        self.train()
        eye = torch.eye(self.output_dim, device=self.device)
        m = self.output_dim
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            output = self.forward(data)
            
            mse_loss = torch.mean(torch.sum(sigma_vec * (output - target)**2, dim=1))
            batch_size = output.size(0)
            inner_products = torch.matmul(output.T, output) / batch_size 
            off_diagonals = inner_products * (1 - eye)
            ortho_loss = torch.sum(off_diagonals ** 2) / (m**2)
            
            loss = mse_loss + (ortho_weight * ortho_loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def validate(self, val_loader, sigma_vec):
        self.eval()
        total_loss = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.forward(data)
                loss = torch.mean(torch.sum(sigma_vec * (output - target)**2, dim=1))
                total_loss += loss.item() * data.size(0)
        return total_loss / len(val_loader.dataset)

    def run_training(self, train_loader, val_loader, optimizer, scheduler, epochs, sigma_vec, ortho_weight=1e-3):
        sigma_vec = sigma_vec.to(self.device)
        for epoch in range(epochs):
            self.train_epoch(train_loader, optimizer, sigma_vec, ortho_weight, log_interval=20)
            val_loss = self.validate(val_loader, sigma_vec)            
            scheduler.step(val_loss)